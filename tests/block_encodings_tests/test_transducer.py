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

"""Tests for the private transducer core (milestone M0) and BlockEncoding.as_oracle."""

import jax
import numpy as np
import pytest
from jax.tree_util import tree_flatten, tree_unflatten

from qrisp import QuantumFloat, make_jaspr, merge, ry, z
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings._transducer import _resolve_port_costs, _Transducer
from qrisp.block_encodings.ancilla_layout import _qf_template
from qrisp.block_encodings.block_encoding_oracle import OracleBlockEncoding
from qrisp.jasp import count_ops
from qrisp.operators import X, Z

ATOL = 1e-6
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
    B = _block(_Transducer.query(BX).to_block_encoding(N), 1)
    assert np.allclose(B, (N - 1) / N * Xm, atol=ATOL)


def test_cayley_scalar_reflection_T2():
    """The scalar Cayley junction matches its classical uniform-clock value at N = 4."""
    B = _block(_Transducer.cayley(_reflection_be(X_SCALAR)).to_block_encoding(4), 1)
    assert np.allclose(B, G4_SCALAR * np.eye(2), atol=1e-5)


def test_cayley_scalar_reflection_converges_T3():
    """The scalar Cayley junction converges to (1 - ix)/(1 + ix) within the BJY bound."""
    N = 64
    B = _block(_Transducer.cayley(_reflection_be(X_SCALAR)).to_block_encoding(N), 1)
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
    B = _block(_Transducer.weighted_cayley(H).to_block_encoding(N), 1)
    assert np.allclose(B, _weighted_cayley_reference(np.array(coeffs), [Zm, Xm], N), atol=ATOL)


def test_weighted_cayley_converges_to_cayley_T4():
    """WeightedCayley(Z, X) is W/N away from Cay((Z + X)/2)."""
    N = 32
    B = _block(_Transducer.weighted_cayley(0.5 * BZ + 0.5 * BX).to_block_encoding(N), 1)
    assert np.isclose(np.linalg.norm(B - _cayley((Zm + Xm) / 2), 2), W_ZX / N, atol=1e-4)


def test_cayley_on_lcu_port_with_workspace():
    """One Cayley port on an LCU block encoding exercises the shared workspace (nonzero-ancilla branch)."""
    N = 32
    BY = BlockEncoding.from_operator(0.5 * Z(0) + 0.5 * X(0))
    B = _block(_Transducer.cayley(BY).to_block_encoding(N), 1)
    assert np.isclose(np.linalg.norm(B - _cayley((Zm + Xm) / 2), 2), W_ZX / N, atol=1e-4)


def test_more_ports_than_clock_slots_T4b():
    """With m_pad = 8 > N = 4 the clock uses the lower 2 of 3 idx qubits; comparisons use the full idx."""
    n, N, m_pad, k_idx = 4, 4, 8, 3
    paulis = [(Z, "Z", i) for i in range(n)] + [(X, "X", i) for i in range(n)]
    coeffs = np.linspace(1.0, 2.0, len(paulis))
    terms = [c * BlockEncoding.from_operator(P(i)) for c, (P, _, i) in zip(coeffs, paulis)]
    T = _Transducer.weighted_cayley(sum(terms[1:], terms[0]))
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
    T = _Transducer.weighted_cayley(0.5 * BZ + 0.5 * BX)
    small, large = (len(str(make_jaspr(_main_for(T.to_block_encoding(N)))())) for N in (16, 256))
    assert large < 2 * small  # N grew 16x, log2(N) only 2x


@pytest.mark.parametrize("N", [8, 32])
def test_oracle_call_count_and_ancillas_T6(N):
    """Each port is called N - 1 times; ancillas are the port flag and log2(N) index qubits."""
    be = _Transducer.weighted_cayley(0.5 * BZ + 0.5 * BX).to_block_encoding(N)
    counts = count_ops(meas_behavior="0")(_main_for(be))()
    assert counts.get("cz", 0) == N - 1  # the Z port (last round: S only)
    assert [t.qv_size for t in be._anc_templates] == [1, int(np.log2(N))]
    assert be.alpha == 1.0


# ---------------------------------------------------------------------------------------------------
# T7: validation
# ---------------------------------------------------------------------------------------------------


def test_non_hermitian_port_rejected_T7():
    """Cayley junctions need self-inverse ports until dilation arrives (M1)."""
    non_herm = BlockEncoding(1.0, [], lambda op: None, is_hermitian=False)
    with pytest.raises(NotImplementedError, match="Hermitian"):
        _Transducer.cayley(non_herm)


@pytest.mark.parametrize("N", [1, 8.0, True, None])
def test_invalid_horizon_rejected_T7(N):
    """The uniform clock needs a Python int horizon N >= 2."""
    with pytest.raises(ValueError, match="Python int"):
        _Transducer.cayley(BZ).to_block_encoding(N)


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
        _Transducer.cayley(BZ).to_block_encoding(clock=clock)


# ---------------------------------------------------------------------------------------------------
# rank-one clocks: arbitrary horizons and clock vectors
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("N", [3, 5, 6])
def test_uniform_clock_non_power_of_two_horizon(N):
    """A horizon below a power of two pads the clocks and rotates the output clock by N."""
    B = _block(_Transducer.weighted_cayley(0.5 * BZ + 0.5 * BX).to_block_encoding(N), 1)
    assert np.allclose(B, _weighted_cayley_reference(np.array([0.5, 0.5]), [Zm, Xm], N), atol=ATOL)


@pytest.mark.parametrize("N", [5, 8])
def test_arbitrary_rank_one_clock_exact(N):
    """Any rank-one clock (g, h, alpha) encodes sum_n c_n G_n / alpha with c_n = alpha sum_i h_{i+n} g_i."""
    rng = np.random.default_rng(N)
    g, h_out = rng.random(N), rng.random(N)
    g, h_out = g / np.linalg.norm(g), h_out / np.linalg.norm(h_out)
    alpha = 1.3
    be = _Transducer.weighted_cayley(0.3 * BZ - 0.7 * BX).to_block_encoding(clock=(g, h_out, alpha))
    assert be.alpha == alpha
    c = _clock_weights(g, h_out, alpha)
    ref = _weighted_cayley_reference(np.array([0.3, -0.7]), [Zm, Xm], N, clock_c=c)
    assert np.allclose(_block(be, 1), ref, atol=ATOL)


def test_cost_resolution_T7():
    """Costs come from costs=[...] or as_oracle; mismatches and conflicts raise."""
    expensive = 100.0
    H = BZ + BX.as_oracle(cost=expensive)
    assert _resolve_port_costs(H.terms) == [1.0, expensive]
    assert _resolve_port_costs(H.terms, [5, None]) == [5.0, expensive]
    with pytest.raises(ValueError, match="2 terms after flattening"):
        _resolve_port_costs(H.terms, [1, 2, 3])
    with pytest.raises(ValueError, match="attached cost"):
        _resolve_port_costs(H.terms, [None, 7])


@pytest.mark.parametrize("bad", [0, -1, float("inf"), 1j])
def test_invalid_cost_rejected_T7(bad):
    """Costs must be finite, positive real numbers."""
    with pytest.raises((ValueError, TypeError)):
        BZ.as_oracle(cost=bad)


def test_traced_cost_rejected_T7():
    """A traced cost cannot fix the query schedule."""

    @jax.jit
    def f(c):
        BZ.as_oracle(cost=c)
        return c

    with pytest.raises(TypeError, match="static"):
        f(1.0)


# ---------------------------------------------------------------------------------------------------
# as_oracle contract
# ---------------------------------------------------------------------------------------------------


def test_as_oracle_stops_flattening():
    """A wrapped sum stays one term of an enclosing sum."""
    cost = 2.0
    inner = BZ + BX
    assert len((inner + BZ).terms) == len(inner.terms) + 1
    H = inner.as_oracle(cost=cost) + 0.01 * BX
    assert len(H.terms) == len(inner.terms)
    assert isinstance(H.terms[0][1], OracleBlockEncoding)
    assert H.terms[0][1].cost == cost


def test_as_oracle_preserves_block_encoding():
    """Wrapping changes neither the encoded matrix nor an existing cost unless asked."""
    cost, new_cost = 3.0, 4.0
    wrapped = (0.5 * BZ + 0.5 * BX).as_oracle(cost=cost)
    assert np.allclose(_block(wrapped, 1), _block(0.5 * BZ + 0.5 * BX, 1), atol=ATOL)
    assert wrapped.as_oracle() is wrapped
    assert wrapped.as_oracle(cost=new_cost).cost == new_cost


def test_as_oracle_pytree_roundtrip_keeps_cost():
    """The static cost survives a JAX pytree flatten/unflatten."""
    cost = 7.0
    wrapped = BZ.as_oracle(cost=cost)
    leaves, treedef = tree_flatten(wrapped)
    rebuilt = tree_unflatten(treedef, leaves)
    assert isinstance(rebuilt, OracleBlockEncoding)
    assert rebuilt.cost == cost
    assert rebuilt.alpha == wrapped.alpha
    assert rebuilt.is_hermitian == wrapped.is_hermitian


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
    B = _block(_Transducer.weighted_cayley(H, delays=list(delays)).to_block_encoding(N), 1)
    G = _delayed_coefficients(np.array(coeffs), [Zm, Xm], delays, N)
    ref = np.tensordot((N - np.arange(N)) / N, G, axes=1)
    assert np.allclose(B, ref, atol=ATOL)


@pytest.mark.parametrize(("r", "N"), [(2, 9), (4, 11), (4, 16)])
def test_delayed_port_call_count(r, N):
    """A port with delay r is called floor((N - 1)/r) times; the undelayed port N - 1 times."""
    be = _Transducer.weighted_cayley(0.5 * BZ + 0.5 * BX, delays=[r, 1]).to_block_encoding(N)
    counts = count_ops(meas_behavior="0")(_main_for(be))()
    assert counts.get("cz", 0) == (N - 1) // r  # the Z port


@pytest.mark.parametrize("delays", [[1, 3], [1], [0, 1], [1, 2.0]])
def test_invalid_delays_rejected(delays):
    """Delays must be one Python int power of two per port."""
    with pytest.raises(ValueError, match="delays"):
        _Transducer.weighted_cayley(0.5 * BZ + 0.5 * BX, delays=delays)
