# ********************************************************************************
# * Copyright (c) 2026 the Qrisp authors
# *
# * This program and the accompanying materials are made available under the
# * terms of the Eclipse Public License 2.0 which is available at
# * http://www.eclipse.org/legal/epl-2.0.
# *
# * This Source Code may also be made available under the following Secondary
# * Licenses when the conditions for such availability set forth in the Eclipse
# * Public License, v. 2.0 are satisfied: GNU General Public License, version 2
# * with the GNU Classpath Exception which is
# * available at https://www.gnu.org/software/classpath/license.html.
# *
# * SPDX-License-Identifier: EPL-2.0 OR GPL-2.0 WITH Classpath-exception-2.0
# ********************************************************************************

"""Tests for the private unitary transducer core."""

import numpy as np
import pytest
from scipy.linalg import expm

from qrisp import QuantumFloat, make_jaspr, merge, p, ry, z
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings._backends._clocks import smoothed_clock
from qrisp.block_encodings._backends._unitary_transducer import (
    _allocate_error_budget,
    _hermitian_embedding,
    _oaa_one_step,
    _UnitaryTransducer,
    select_optimal_delays,
)
from qrisp.block_encodings.ancilla_layout import _qf_template
from qrisp.jasp import count_ops
from qrisp.operators import X, Z

ATOL = 1e-6
EXP_TOL = 5e-3
COARSE_TOL = 1e-2
ORDER_GAP = 0.1
TWO_OPS = 2
MIN_SKEWED_DELAY = 8
# Cayley of Y = (Z + X)/2: the catalyst weight is W = 2 (I + Y^2)^{-1} = 4/3, and the
# uniform-clock error for this transfer function is exactly W / N.
W_ZX = 4 / 3
X_SCALAR = 0.37
# Reference: uniform clock with N = 4 on the scalar Cayley junction at x = 0.37, computed classically.
G4_SCALAR = 0.431550 - 0.357337j

# ---------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------


def _block(be, n_op):
    """Return alpha * <anc = 0, o| U |anc = 0, b> for all operand basis states (static mode)."""
    d = 2**n_op
    out = np.zeros((d, d), complex)
    for b in range(d):
        op = QuantumFloat(n_op)
        if b:
            op[:] = b
        ancs = be.create_ancillas()
        merge(op, *ancs)  # an encoding may never touch the operand; keep everything in one session
        be.unitary(*ancs, op)
        amp = op.qs.statevector("function")
        # Every registered variable except the operand is an ancilla or a view into one (#1041 workspace
        # views stay registered in static mode): post-select all of them on 0.
        others = [qv for qv in op.qs.qv_list if qv is not op]
        for o in range(d):
            vals = {op: o}
            vals.update({qv: qv.decoder(0) for qv in others})
            out[o, b] = amp(vals)
    return be.alpha * out


def _pauli(kind, qubit, n):
    """Return the Pauli matrix on ``qubit`` of an n-qubit QuantumFloat (bit i of the index is qubit i)."""
    d = 2**n
    mat = np.zeros((d, d))
    for o in range(d):
        if kind == "Z":
            mat[o, o] = (-1) ** ((o >> qubit) & 1)
        else:
            mat[o ^ (1 << qubit), o] = 1
    return mat


def _clock_weights(g, h, alpha):
    """Return c_n = alpha * sum_i h_{i+n} g_i for a rank-one clock (Low eq. 1.10)."""
    N = len(g)
    return np.array([alpha * np.dot(h[n:], g[: N - n]) for n in range(N)])


def _clock_reference(S, O_hat, d_pub, c):
    """Return G~ = sum_n c_n G_n with G_0 = A, G_n = B O (D O)^{n-1} C."""
    A, B, C, D = S[:d_pub, :d_pub], S[:d_pub, d_pub:], S[d_pub:, :d_pub], S[d_pub:, d_pub:]
    G, M = [A], C
    for _ in range(1, len(c)):
        G.append(B @ O_hat @ M)
        M = D @ O_hat @ M
    return sum(cn * Gn for cn, Gn in zip(c, G))


def _weighted_cayley_reference(coeffs, unitaries, N, clock_c=None):
    """Return the reference block for WeightedCayley over ancilla-free self-inverse ports.

    Uses the uniform clock c_n = 1 - n/N unless clock weights ``clock_c`` are given.
    """
    d = unitaries[0].shape[0]
    lam = np.abs(coeffs)
    w = lam / lam.sum()
    om = np.vstack([np.sqrt(wj) * np.eye(d) for wj in w])
    m = len(coeffs)
    S = np.block([[np.zeros((d, d)), -1j * om.T], [om, 1j * (np.eye(m * d) - om @ om.T)]])
    O_hat = np.zeros((m * d, m * d), complex)
    for j, (c, U) in enumerate(zip(coeffs, unitaries)):
        O_hat[j * d : (j + 1) * d, j * d : (j + 1) * d] = np.sign(c) * U
    weights = (N - np.arange(N)) / N if clock_c is None else clock_c
    return _clock_reference(S, O_hat, d, weights)


def _cayley(Y):
    """Return the Cayley transform (I - iY)(I + iY)^{-1}."""
    eye = np.eye(Y.shape[0])
    return (eye - 1j * Y) @ np.linalg.inv(eye + 1j * Y)


def _reflection_be(x_val):
    """Return a self-inverse block encoding of the scalar x (ancilla reflection [[x, s], [s, -x]])."""
    phi = 2 * np.arccos(x_val)

    def unitary(anc, op):
        z(anc)
        ry(phi, anc)

    return BlockEncoding(1.0, [_qf_template(1)], unitary, is_hermitian=True)


def _main_for(be):
    """Return a Jasp-traceable function applying ``be`` to a one-qubit operand."""

    def main():
        be.unitary(*be.create_ancillas(), QuantumFloat(1))

    return main


BZ = BlockEncoding.from_operator(Z(0))
BX = BlockEncoding.from_operator(X(0))
Zm, Xm = _pauli("Z", 0, 1), _pauli("X", 0, 1)

# ---------------------------------------------------------------------------------------------------
# T1-T4b: exactness of the encoded block
# ---------------------------------------------------------------------------------------------------


def test_query_uniform_clock_T1():
    """A direct query with a uniform clock encodes (N - 1)/N O."""
    N = 8
    B = _block(_UnitaryTransducer.query(BX).to_block_encoding(N), 1)
    assert np.allclose(B, (N - 1) / N * Xm, atol=ATOL)


def test_cayley_scalar_reflection_T2():
    """The scalar Cayley junction matches its classical uniform-clock value at N = 4."""
    B = _block(_UnitaryTransducer.cayley(_reflection_be(X_SCALAR)).to_block_encoding(4), 1)
    assert np.allclose(B, G4_SCALAR * np.eye(2), atol=1e-5)


def test_cayley_scalar_reflection_converges_T3():
    """The scalar Cayley junction converges to (1 - ix)/(1 + ix) within the BJY bound."""
    N = 64
    B = _block(_UnitaryTransducer.cayley(_reflection_be(X_SCALAR)).to_block_encoding(N), 1)
    F = (1 - 1j * X_SCALAR) / (1 + 1j * X_SCALAR)
    W = 2 / (1 + X_SCALAR**2)
    err = abs(B[0, 0] - F)
    assert err <= 2 * np.sqrt(W / N)
    assert np.isclose(err, W / N, atol=2e-3)


@pytest.mark.parametrize("N", [4, 8])
@pytest.mark.parametrize("coeffs", [(0.5, 0.5), (0.5, -0.5), (0.3, 0.7)])
def test_weighted_cayley_exact_T4(N, coeffs):
    """WeightedCayley over two Pauli ports matches the classical reference, including signs."""
    H = coeffs[0] * BZ + coeffs[1] * BX
    B = _block(_UnitaryTransducer.weighted_cayley(H).to_block_encoding(N), 1)
    assert np.allclose(B, _weighted_cayley_reference(np.array(coeffs), [Zm, Xm], N), atol=ATOL)


def test_weighted_cayley_converges_to_cayley_T4():
    """WeightedCayley(Z, X) is W/N away from Cay((Z + X)/2)."""
    N = 32
    B = _block(_UnitaryTransducer.weighted_cayley(0.5 * BZ + 0.5 * BX).to_block_encoding(N), 1)
    assert np.isclose(np.linalg.norm(B - _cayley((Zm + Xm) / 2), 2), W_ZX / N, atol=1e-4)


def test_cayley_on_lcu_port_with_workspace():
    """One Cayley port on an LCU block encoding exercises the shared workspace (nonzero-ancilla branch)."""
    N = 32
    BY = BlockEncoding.from_operator(0.5 * Z(0) + 0.5 * X(0))
    B = _block(_UnitaryTransducer.cayley(BY).to_block_encoding(N), 1)
    assert np.isclose(np.linalg.norm(B - _cayley((Zm + Xm) / 2), 2), W_ZX / N, atol=1e-4)


def test_more_ports_than_clock_slots_T4b():
    """With m_pad = 8 > N = 4 the clock uses the lower 2 of 3 idx qubits; comparisons use the full idx."""
    n, N, m_pad, k_idx = 4, 4, 8, 3
    paulis = [(Z, "Z", i) for i in range(n)] + [(X, "X", i) for i in range(n)]
    coeffs = np.linspace(1.0, 2.0, len(paulis))
    terms = [c * BlockEncoding.from_operator(P(i)) for c, (P, _, i) in zip(coeffs, paulis)]
    T = _UnitaryTransducer.weighted_cayley(sum(terms[1:], terms[0]))
    be = T.to_block_encoding(N)
    assert T.m_pad == m_pad
    assert be._anc_templates[1].qv_size == k_idx
    ref = _weighted_cayley_reference(coeffs, [_pauli(k, i, n) for _, k, i in paulis], N)
    assert np.allclose(_block(be, n), ref, atol=ATOL)


# ---------------------------------------------------------------------------------------------------
# T5-T6: Jasp trace size and resource counts
# ---------------------------------------------------------------------------------------------------


def test_trace_size_grows_with_log_N_only_T5():
    """The round is traced once (qache inside jrange); only the log2(N)-wide idx checks grow with N."""
    T = _UnitaryTransducer.weighted_cayley(0.5 * BZ + 0.5 * BX)
    small, large = (len(str(make_jaspr(_main_for(T.to_block_encoding(N)))())) for N in (16, 256))
    assert large < 2 * small  # N grew 16x, log2(N) only 2x


@pytest.mark.parametrize("N", [8, 32])
def test_oracle_call_count_and_ancillas_T6(N):
    """Each port is called N - 1 times; ancillas are the port flag and log2(N) index qubits."""
    from qrisp import y  # noqa: PLC0415

    BY = BlockEncoding(1.0, [], y, is_hermitian=True)
    be = _UnitaryTransducer.weighted_cayley(0.5 * BY + 0.5 * BX).to_block_encoding(N)
    counts = count_ops(meas_behavior="0")(_main_for(be))()
    assert counts.get("cy", 0) == N - 1  # the Y port (last round: S only)
    assert [t.qv_size for t in be._anc_templates] == [1, int(np.log2(N))]
    assert be.alpha == 1.0


# ---------------------------------------------------------------------------------------------------
# T7: validation
# ---------------------------------------------------------------------------------------------------


def test_non_hermitian_port_rejected_T7():
    """Cayley junctions need self-inverse ports until dilation arrives (M1)."""
    non_herm = BlockEncoding(1.0, [], lambda op: None, is_hermitian=False)
    with pytest.raises(NotImplementedError, match="Hermitian"):
        _UnitaryTransducer.cayley(non_herm)


@pytest.mark.parametrize("N", [1, 8.0, True, None])
def test_invalid_horizon_rejected_T7(N):
    """The uniform clock needs a Python int horizon N >= 2."""
    with pytest.raises(ValueError, match="Python int"):
        _UnitaryTransducer.cayley(BZ).to_block_encoding(N)


@pytest.mark.parametrize(
    "clock",
    [
        (np.ones(4) / 2, np.ones(3) / np.sqrt(3), 1.0),  # length mismatch
        (np.ones(4), np.ones(4) / 2, 1.0),  # not normalized
        (np.ones(4) / 2, np.ones(4) / 2, 0.0),  # non-positive normalization
    ],
)
def test_invalid_clock_rejected_T7(clock):
    """Clock vectors must match in length, have unit norm, and come with a positive normalization."""
    with pytest.raises(ValueError):
        _UnitaryTransducer.cayley(BZ).to_block_encoding(clock=clock)


# ---------------------------------------------------------------------------------------------------
# rank-one clocks: arbitrary horizons and clock vectors
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("N", [3, 5, 6])
def test_uniform_clock_non_power_of_two_horizon(N):
    """A horizon below a power of two pads the clocks and rotates the output clock by N."""
    B = _block(_UnitaryTransducer.weighted_cayley(0.5 * BZ + 0.5 * BX).to_block_encoding(N), 1)
    assert np.allclose(B, _weighted_cayley_reference(np.array([0.5, 0.5]), [Zm, Xm], N), atol=ATOL)


@pytest.mark.parametrize("N", [5, 8])
def test_arbitrary_rank_one_clock_exact(N):
    """Any rank-one clock (g, h, alpha) encodes sum_n c_n G_n / alpha with c_n = alpha sum_i h_{i+n} g_i."""
    rng = np.random.default_rng(N)
    g, h_out = rng.random(N), rng.random(N)
    g, h_out = g / np.linalg.norm(g), h_out / np.linalg.norm(h_out)
    alpha = 1.3
    be = _UnitaryTransducer.weighted_cayley(0.3 * BZ - 0.7 * BX).to_block_encoding(clock=(g, h_out, alpha))
    assert be.alpha == alpha
    c = _clock_weights(g, h_out, alpha)
    ref = _weighted_cayley_reference(np.array([0.3, -0.7]), [Zm, Xm], N, clock_c=c)
    assert np.allclose(_block(be, 1), ref, atol=ATOL)


# ---------------------------------------------------------------------------------------------------
# port delays: G(z) = F(z^{r_1}, ..., z^{r_m})
# ---------------------------------------------------------------------------------------------------


def _delayed_coefficients(coeffs, unitaries, delays, n_max):
    """Return G_n of F(z^{r_1}, ..., z^{r_m}) for WeightedCayley over ancilla-free self-inverse ports.

    With P(z) = sum_j z^{r_j} E_j O_j: Y_n = C delta_{n0} + sum_j D E_j O_j Y_{n - r_j} and
    G_n = A delta_{n0} + sum_j B E_j O_j Y_{n - r_j}.
    """
    d, m = unitaries[0].shape[0], len(coeffs)
    w = np.abs(coeffs) / np.abs(coeffs).sum()
    om = np.vstack([np.sqrt(wj) * np.eye(d) for wj in w])
    S = np.block([[np.zeros((d, d)), -1j * om.T], [om, 1j * (np.eye(m * d) - om @ om.T)]])
    A, B, C, D = S[:d, :d], S[:d, d:], S[d:, :d], S[d:, d:]
    port_ops = []
    for j, (c, U) in enumerate(zip(coeffs, unitaries)):
        op = np.zeros((m * d, m * d), complex)
        op[j * d : (j + 1) * d, j * d : (j + 1) * d] = np.sign(c) * U
        port_ops.append(op)
    Y, G = [], []
    for n in range(n_max):
        Yn = C.astype(complex) if n == 0 else np.zeros(C.shape, complex)
        Gn = A.astype(complex) if n == 0 else np.zeros(A.shape, complex)
        for op, r in zip(port_ops, delays):
            if n >= r:
                Yn = Yn + D @ op @ Y[n - r]
                Gn = Gn + B @ op @ Y[n - r]
        Y.append(Yn)
        G.append(Gn)
    return np.array(G)


@pytest.mark.parametrize(
    ("coeffs", "delays", "N"),
    [((0.5, 0.5), (1, 2), 8), ((0.9, 0.1), (1, 4), 11), ((0.5, -0.5), (2, 1), 7), ((0.9, 0.1), (1, 2), 5)],
)
def test_delayed_ports_exact(coeffs, delays, N):
    """Delayed ports realize G(z) = F(z^{r_1}, z^{r_2}), including horizons that are not multiples of max r_j."""
    H = coeffs[0] * BZ + coeffs[1] * BX
    B = _block(_UnitaryTransducer.weighted_cayley(H, delays=list(delays)).to_block_encoding(N), 1)
    G = _delayed_coefficients(np.array(coeffs), [Zm, Xm], delays, N)
    ref = np.tensordot((N - np.arange(N)) / N, G, axes=1)
    assert np.allclose(B, ref, atol=ATOL)


@pytest.mark.parametrize(("r", "N"), [(2, 9), (4, 11), (4, 16)])
def test_delayed_port_call_count(r, N):
    """A port with delay r is called floor((N - 1)/r) times; the undelayed port N - 1 times."""
    from qrisp import y  # noqa: PLC0415

    BY = BlockEncoding(1.0, [], y, is_hermitian=True)
    be = _UnitaryTransducer.weighted_cayley(0.5 * BY + 0.5 * BX, delays=[r, 1]).to_block_encoding(N)
    counts = count_ops(meas_behavior="0")(_main_for(be))()
    assert counts.get("cy", 0) == (N - 1) // r  # the Y port


@pytest.mark.parametrize("delays", [[1, 3], [1], [0, 1], [1, 2.0]])
def test_invalid_delays_rejected(delays):
    """Delays must be one Python int power of two per port."""
    with pytest.raises(ValueError, match="delays"):
        _UnitaryTransducer.weighted_cayley(0.5 * BZ + 0.5 * BX, delays=delays)


# ---------------------------------------------------------------------------------------------------
# M-QSP extensions: non-Hermitian ports, Hermitian embedding, optimal delays, Exp, combinators, OAA
# ---------------------------------------------------------------------------------------------------


def _non_hermitian_be():
    """Return a non-Hermitian 1-qubit unitary BlockEncoding U = Ry(0.7) P(0.9)."""
    th, ph = 0.7, 0.9

    def unitary(op):
        p(ph, op)
        ry(th, op)

    P_mat = np.diag([1.0, np.exp(1j * ph)])
    R_mat = np.array([[np.cos(th / 2), -np.sin(th / 2)], [np.sin(th / 2), np.cos(th / 2)]])
    return BlockEncoding(1.0, [], unitary, is_hermitian=False), R_mat @ P_mat


def test_non_hermitian_query_and_adjoint():
    """query() supports non-Hermitian ports directly, including adjoint=True and delays."""
    be, U = _non_hermitian_be()
    N = 8
    B_fwd = _block(_UnitaryTransducer.query(be).to_block_encoding(N), 1)
    B_adj = _block(_UnitaryTransducer.query(be, adjoint=True).to_block_encoding(N), 1)
    B_del = _block(_UnitaryTransducer.query(be, delay=2).to_block_encoding(N), 1)
    assert np.allclose(B_fwd, (N - 1) / N * U, atol=ATOL)
    assert np.allclose(B_adj, (N - 1) / N * U.conj().T, atol=ATOL)
    assert np.allclose(B_del, (N - 2) / N * U, atol=ATOL)


def test_hermitian_embedding_for_non_hermitian_be():
    """_hermitian_embedding encodes [[0, A], [A^dagger, 0]] with is_hermitian=True."""
    be, U = _non_hermitian_be()
    emb = _hermitian_embedding(be)
    assert emb.is_hermitian and emb.num_ops == TWO_OPS
    # Joint matrix over (flag, op) with flag lowest bit:
    # |flag=0, op> -> |flag=1> U^dagger |op>, |flag=1, op> -> |flag=0> U |op>
    from test_transducer_time_dependent import _joint_block  # noqa: PLC0415

    M = _joint_block(emb, [1, 1])
    assert np.allclose(M, M.conj().T, atol=ATOL)
    assert np.allclose(M[0::2, 1::2], U, atol=ATOL)
    assert np.allclose(M[1::2, 0::2], U.conj().T, atol=ATOL)
    assert np.allclose(M[0::2, 0::2], 0.0, atol=ATOL)


def test_select_optimal_delays_reduces_weighted_cost():
    """Cost-aware power-of-two delays beat uniform delays on skewed multi-oracle costs."""
    weights = [0.9, 0.1]
    costs = [1.0, 100.0]
    delays = select_optimal_delays(weights, costs)
    assert delays[0] == 1 and delays[1] >= MIN_SKEWED_DELAY and (delays[1] & (delays[1] - 1)) == 0
    uniform_obj = sum(weights) * sum(costs)
    opt_obj = sum(w * r for w, r in zip(weights, delays)) * sum(c / r for c, r in zip(costs, delays))
    assert opt_obj < uniform_obj / 3


def test_exp_dyadic_converges_and_matches_naive():
    """_UnitaryTransducer.exp implements exp(-i t H) via dyadic factorization and matches naive taps."""
    t = 0.8
    H_be = 0.6 * BZ - 0.4 * BX
    H_mat = 0.6 * Zm - 0.4 * Xm
    # Exact match between dyadic and naive factorizations on a small horizon
    B_dyad_small = _block(_UnitaryTransducer.exp(H_be, t, steps=4, factorization="dyadic").to_block_encoding(4), 1)
    B_naiv_small = _block(_UnitaryTransducer.exp(H_be, t, steps=4, factorization="naive").to_block_encoding(4), 1)
    assert np.allclose(B_dyad_small, B_naiv_small, atol=ATOL)

    # Full convergence to exp(-i t H) with dyadic factorization and a smoothed clock
    T_exp = _UnitaryTransducer.exp(H_be, t, steps=8, factorization="dyadic")
    assert np.isclose(T_exp.catalyst_weight_bound(), t)
    clock = smoothed_clock(2, 0, 8, width=2, folds=2)
    B = _block(T_exp.to_block_encoding(clock=clock), 1)
    assert np.linalg.norm(B - expm(-1j * t * H_mat), 2) < EXP_TOL


def test_exp_delayed_multi_oracle_accuracy_and_call_count():
    """Multi-oracle exp with port delays converges to exp(-i t H) while reducing expensive port calls."""
    from qrisp import y  # noqa: PLC0415

    t = 0.6
    BY = BlockEncoding(1.0, [], y, is_hermitian=True)
    Ym = np.array([[0.0, -1j], [1j, 0.0]])
    T_exp = _UnitaryTransducer.exp([(0.8, BZ), (0.2, BY)], t, steps=4, delays=[1, 2])
    assert np.isclose(T_exp.catalyst_weight_bound(), t * (0.8 * 1 + 0.2 * 2))
    clock = smoothed_clock(2, 0, 10, width=2, folds=2)
    be = T_exp.to_block_encoding(clock=clock)
    B = _block(be, 1)
    assert np.linalg.norm(B - expm(-1j * t * (0.8 * Zm + 0.2 * Ym)), 2) < COARSE_TOL

    # Verify delayed Y port is queried floor((N - 1) / 2) times in Jasp.
    N = len(clock[0])
    counts = count_ops(meas_behavior="0")(_main_for(be))()
    assert counts.get("cy", 0) == (N - 1) // 2


def test_cascade_non_commuting_order_and_additive_catalyst():
    """Cascade(T_left, T_right) (T_left @ T_right) realizes F_left @ F_right under a single clock."""
    H1 = 0.6 * BZ + 0.4 * BX
    H2 = 0.3 * BZ - 0.7 * BX
    T1 = _UnitaryTransducer.weighted_cayley(H1)
    T2 = _UnitaryTransducer.weighted_cayley(H2)
    T_prod = T1 @ T2
    assert np.isclose(T_prod.catalyst_weight_bound(), T1.catalyst_weight_bound() + T2.catalyst_weight_bound())

    # Exact verification at N = 4 against product of transfer-function power series:
    # (sum_a G1_a z^a)(sum_b G2_b z^b) = sum_n (sum_{a+b=n} G1_a G2_b) z^n.
    G1 = _delayed_coefficients(np.array([0.6, 0.4]), [Zm, Xm], [1, 1], 4)
    G2 = _delayed_coefficients(np.array([0.3, -0.7]), [Zm, Xm], [1, 1], 4)
    G_prod = [sum(G1[a] @ G2[n - a] for a in range(n + 1)) for n in range(4)]
    c4 = (4 - np.arange(4)) / 4
    ref_n4 = sum(cn * Gn for cn, Gn in zip(c4, G_prod))
    B_n4 = _block(T_prod.to_block_encoding(4), 1)
    assert np.allclose(B_n4, ref_n4, atol=ATOL)

    # Non-commuting order check: T2 @ T1 differs from T1 @ T2
    G_rev = [sum(G2[a] @ G1[n - a] for a in range(n + 1)) for n in range(4)]
    ref_rev = sum(cn * Gn for cn, Gn in zip(c4, G_rev))
    assert np.linalg.norm(B_n4 - ref_rev, 2) > ORDER_GAP

    # Also verify Jasp tracing of composed cascade.
    be_jasp = T_prod.to_block_encoding(8)
    counts = count_ops(meas_behavior="0")(_main_for(be_jasp))()
    assert sum(counts.values()) > 0


def test_cascade_time_ordered_with_query_single_clock():
    """Multi-stage pipeline time_ordered(HT) @ query(U) compiles under a single clock (RFC PR 4 target)."""
    from test_transducer_time_dependent import _chain_lift_reference, _drive_oracle_matrices, rotating_drive  # noqa: PLC0415

    omega, T, J, N = 1.5, 0.8, 4, 6
    HT = rotating_drive(omega, T, J)
    be_u, U = _non_hermitian_be()
    pipe = _UnitaryTransducer.time_ordered(HT) @ _UnitaryTransducer.query(be_u)
    assert np.isclose(pipe.catalyst_weight_bound(), T + 1.0)

    # F_pipe(z) = F_chain(z) * (z U), so coefficient n of F_pipe is G_{n-1}^{chain} @ U (0 for n=0).
    c_u = (N - np.arange(N)) / N
    c_shifted = np.append(c_u[1:], 0.0)
    mats = _drive_oracle_matrices(omega, T, J)
    ref = _chain_lift_reference(mats, 2, T / J, c_shifted) @ U
    B = _block(pipe.to_block_encoding(N), 1)
    assert np.allclose(B, ref, atol=ATOL)


def test_parallel_and_linear_combination_single_clock():
    """Parallel implements diag(F_0, F_1); linear_combination is a closed single-clock node."""
    from test_transducer_time_dependent import _joint_block  # noqa: PLC0415

    T0 = _UnitaryTransducer.cayley(BZ)
    T1 = _UnitaryTransducer.cayley(BX)
    N = 6
    c = (N - np.arange(N)) / N
    ref0 = _weighted_cayley_reference(np.array([1.0]), [Zm], N, clock_c=c)
    ref1 = _weighted_cayley_reference(np.array([1.0]), [Xm], N, clock_c=c)

    be_par = _UnitaryTransducer.parallel(T0, T1).to_block_encoding(N)
    M = _joint_block(be_par, [1, 1])
    assert np.allclose(M[0::2, 0::2], ref0, atol=ATOL)
    assert np.allclose(M[1::2, 1::2], ref1, atol=ATOL)
    assert np.allclose(M[0::2, 1::2], 0.0, atol=ATOL)

    # Closed _LinearCombination node: standalone and composed with @ under ONE single clock
    lc = _UnitaryTransducer.linear_combination([0.6, -0.4], [T0, T1])
    be_lc = lc.to_block_encoding(N)
    assert np.allclose(_block(be_lc, 1), 0.6 * ref0 - 0.4 * ref1, atol=ATOL)

    # Compose (0.6 T0 - 0.4 T1) @ query(BX): single clock, alpha stays 1.0 (not multiplied)
    lc_prod = lc @ _UnitaryTransducer.query(BX)
    be_lc_prod = lc_prod.to_block_encoding(N)
    assert np.isclose(be_lc_prod.alpha, 1.0)
    c_shifted = np.append(c[1:], 0.0)
    ref0_s = _weighted_cayley_reference(np.array([1.0]), [Zm], N, clock_c=c_shifted)
    ref1_s = _weighted_cayley_reference(np.array([1.0]), [Xm], N, clock_c=c_shifted)
    assert np.allclose(_block(be_lc_prod, 1), (0.6 * ref0_s - 0.4 * ref1_s) @ Xm, atol=ATOL)

    # coherent=True raises consistently when alpha > 2 (no silent non-coherent fallback)
    lc_big = _UnitaryTransducer.linear_combination([1.5, 1.5], [T0, T1])
    with pytest.raises(ValueError, match="alpha <= 2"):
        lc_big.to_block_encoding(4, coherent=True)

    # Centralized error budget allocator splits discretization, clock, and OAA margin
    b_plain = _allocate_error_budget(1e-2, has_disc=True, has_oaa=False)
    b_oaa = _allocate_error_budget(1e-2, has_disc=True, has_oaa=True)
    assert np.isclose(b_plain.eps_disc + b_plain.eps_clk, 1e-2)
    assert b_oaa.eps_clk < b_plain.eps_clk


def test_feedback_redheffer_star_product():
    """Feedback(M, T) realizes M_00 + M_01 F_T (I - M_11 F_T)^{-1} M_10 exactly."""
    theta = 0.7
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    be_u, U = _non_hermitian_be()

    def phased_router(fb_bit, _op):
        ry(theta, fb_bit)
        p(np.pi / 2, fb_bit)

    # M = diag(1, i) @ Ry(theta) = [[c, -s], [i*s, i*c]]
    M00, M01, M10, M11 = c * np.eye(2), -s * np.eye(2), 1j * s * np.eye(2), 1j * c * np.eye(2)
    ref = M00 + M01 @ U @ np.linalg.inv(np.eye(2) - M11 @ U) @ M10

    fb = _UnitaryTransducer.feedback(phased_router, _UnitaryTransducer.query(be_u), catalyst_bound=4.0)
    clock = smoothed_clock(2, 0, 12, width=2, folds=2)
    B = _block(fb.to_block_encoding(clock=clock), 1)
    assert np.linalg.norm(B - ref, 2) < COARSE_TOL


def test_oaa_one_step_amplifies_to_unit_alpha():
    """_oaa_one_step amplifies a near-unitary block encoding with 1 < alpha <= 2 to alpha = 1.0."""
    # Exact unitary block encoding with alpha = 1.5 -> OAA restores alpha = 1.0 exactly
    be_u, U = _non_hermitian_be()
    alpha_in = 1.5

    def atten_u(anc, op):
        ry(2 * np.arccos(1.0 / alpha_in), anc)
        be_u.unitary(op)

    be_raw = BlockEncoding(alpha_in, [_qf_template(1)], atten_u, is_hermitian=False)
    be_amp = _oaa_one_step(be_raw)
    assert be_amp.alpha == 1.0
    assert np.allclose(_block(be_amp, 1), U, atol=ATOL)

    # Also verify OAA on a transducer block encoding in Jasp mode
    clock = smoothed_clock(2, 0, 6, width=2, folds=1)
    be_t = _UnitaryTransducer.weighted_cayley(0.5 * BZ + 0.5 * BX).to_block_encoding(clock=clock, coherent=True)
    assert be_t.alpha == 1.0
    counts = count_ops(meas_behavior="0")(_main_for(be_t))()
    assert sum(counts.values()) > 0
