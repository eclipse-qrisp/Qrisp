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

"""Tests for time-dependent Hamiltonian simulation on the transducer core (milestone H1)."""

import numpy as np
import pytest
from jax.tree_util import tree_flatten, tree_unflatten

from qrisp import QuantumFloat, control, make_jaspr, merge, ry, z
from qrisp.block_encodings import BlockEncoding, TimeDependentBlockEncoding, TimeIndexedBlockEncoding
from qrisp.block_encodings._backends._clocks import clock_weights, smoothed_clock, uniform_clock
from qrisp.block_encodings._backends._unitary_transducer import _UnitaryTransducer
from qrisp.block_encodings.ancilla_layout import _qf_template
from qrisp.jasp import count_ops
from qrisp.operators import X, Z

ATOL = 1e-6
Zm = np.diag([1.0, -1.0])
Xm = np.array([[0.0, 1.0], [1.0, 0.0]])
TWO_ANCILLAS = 2
MIN_J = 2
COARSE_PROP_ERR = 0.15
COHERENT_SIM_ERR = 1.5e-2

# ---------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------


def _joint_block(be, sizes):
    """Return alpha * <anc = 0, o| U |anc = 0, b> over the joint basis of operands of the given sizes.

    The joint index is little-endian over the operands: the first operand holds the lowest bits.
    """
    dims = [2**s for s in sizes]
    d = int(np.prod(dims))
    out = np.zeros((d, d), complex)
    for b in range(d):
        ops, rest = [], b
        for s, dim in zip(sizes, dims):
            op = QuantumFloat(s)
            if rest % dim:
                op[:] = rest % dim
            ops.append(op)
            rest //= dim
        ancs = be.create_ancillas()
        merge(*ops, *ancs)
        be.unitary(*ancs, *ops)
        amp = ops[0].qs.statevector("function")
        others = [qv for qv in ops[0].qs.qv_list if all(qv is not op for op in ops)]
        for o in range(d):
            vals, rest = {}, o
            for op, dim in zip(ops, dims):
                vals[op] = rest % dim
                rest //= dim
            vals.update({qv: qv.decoder(0) for qv in others})
            out[o, b] = amp(vals)
    return be.alpha * out


def _drive(theta):
    """H = cos(theta) Z + sin(theta) X, a Hermitian unitary."""
    return np.cos(theta) * Zm + np.sin(theta) * Xm


def _time_block_diagonal(mats):
    """Return sum_j |j><j|_t (x) M_j in the joint basis (t lowest)."""
    J, d = len(mats), mats[0].shape[0]
    out = np.zeros((J * d, J * d), complex)
    for j, M in enumerate(mats):
        out[j::J, j::J] = M
    return out


def _drive_block(theta):
    """Ancilla-free Hermitian-unitary block encoding of H = R_y(theta) Z R_y(theta)^dagger."""

    def unitary(op):
        ry(-theta, op)
        z(op)
        ry(theta, op)

    return BlockEncoding(1.0, [], unitary, is_hermitian=True)


def rotating_drive(omega, T, J, phi=None):
    """HAM-T of H(t) = cos(wt) Z + sin(wt) X with O(log J) controlled rotations (theta_j is linear in j).

    With ``phi``, the oracle also applies R_y(phi) Z to one ancilla qubit (a tensor factor with top-left
    cos(phi/2)), which exercises the workspace and the nonzero-workspace phase of the chain taps.
    """
    n_t = int(np.log2(J))
    step = omega * T / J

    def rotate(t, op, sign):
        for b in range(n_t):
            with control(t[b]):
                ry(sign * step * 2**b, op)

    def drive(t, op):
        rotate(t, op, -1)
        z(op)
        rotate(t, op, 1)

    if phi is None:
        return TimeIndexedBlockEncoding(1.0, [], drive, T, J)

    def unitary(anc, t, op):
        drive(t, op)
        z(anc)
        ry(phi, anc)

    return TimeIndexedBlockEncoding(1.0, [_qf_template(1)], unitary, T, J)


def _drive_oracle_matrices(omega, T, J, phi=None):
    """Full unitaries of the rotating-drive oracle per time step, ancilla index above the operand."""
    mats = [_drive(omega * j * T / J) for j in range(J)]
    if phi is None:
        return mats
    a = np.array([[np.cos(phi / 2), np.sin(phi / 2)], [np.sin(phi / 2), -np.cos(phi / 2)]])
    return [np.kron(a, m) for m in mats]


def _chain_lift_reference(oracles, d, w, c):
    """Classical lift of the time-ordered chain: sum_n c_n G_n on the public space of dimension d.

    Port space: J labels x (ancilla, operand) of dimension len(oracles[j]); the zero-ancilla states are the
    first d of each label. R_j couples public k with (j, 0, k) by [[c, -is], [s, ic]] and multiplies
    (j, anc != 0) by i (Chen et al., eqs. 18, 21).
    """
    J, dp = len(oracles), oracles[0].shape[0]
    D = d + J * dp
    cc, ss = (1 - w / 2) / (1 + w / 2), np.sqrt(2 * w) / (1 + w / 2)
    S = np.eye(D, dtype=complex)
    for j in range(J):
        R = np.eye(D, dtype=complex)
        base = d + j * dp
        for k in range(d):
            a, b = k, base + k
            R[a, a], R[a, b], R[b, a], R[b, b] = cc, -1j * ss, ss, 1j * cc
        for k in range(d, dp):
            R[base + k, base + k] = 1j
        S = R @ S
    O_hat = np.zeros((J * dp, J * dp), complex)
    for j, U in enumerate(oracles):
        O_hat[j * dp : (j + 1) * dp, j * dp : (j + 1) * dp] = U
    A, B, C, Dm = S[:d, :d], S[:d, d:], S[d:, :d], S[d:, d:]
    G, M = [A], C
    for _ in range(1, len(c)):
        G.append(B @ O_hat @ M)
        M = Dm @ O_hat @ M
    return sum(cn * Gn for cn, Gn in zip(c, G))


def _cayley_product(mats, w):
    """U_C = prod_j (I - i w H_j / 2)(I + i w H_j / 2)^{-1}, R_0 first (H_j already divided by alpha)."""
    d = mats[0].shape[0]
    U = np.eye(d, dtype=complex)
    for H in mats:
        U = (np.eye(d) - 0.5j * w * H) @ np.linalg.inv(np.eye(d) + 0.5j * w * H) @ U
    return U


# ---------------------------------------------------------------------------------------------------
# tier-1 HAM-T: each index j block-encodes H(t_j) / alpha
# ---------------------------------------------------------------------------------------------------


def test_from_blocks_hermitian_unitaries():
    """Ancilla-free self-inverse blocks: the encoded operator is block diagonal in t with H(t_j)."""
    J, T, omega = 4, 1.0, 1.5
    HT = TimeIndexedBlockEncoding.from_blocks([_drive_block(omega * j * T / J) for j in range(J)], T)
    assert HT.alpha == 1.0 and HT.num_ancs == 0 and HT.num_system_ops == 1 and HT.is_hermitian
    ref = _time_block_diagonal([_drive(omega * t) for t in HT.times])
    assert np.allclose(_joint_block(HT, [2, 1]), ref, atol=ATOL)


def test_direct_oracle_rotating_drive():
    """The O(log J) rotating-drive oracle equals the per-block construction."""
    J, T, omega = 8, 1.0, 1.5
    HT = rotating_drive(omega, T, J)
    ref = _time_block_diagonal([_drive(omega * t) for t in HT.times])
    assert np.allclose(_joint_block(HT, [3, 1]), ref, atol=ATOL)


def test_from_blocks_common_alpha_attenuation_and_workspace():
    """LCU blocks with different alpha_j (and different layouts) share one workspace and one common alpha."""
    J, T, omega = 4, 1.0, 1.0
    thetas = omega * np.arange(J) * T / J  # theta_0 = 0: a one-term block with a smaller layout
    blocks = []
    for th in thetas:
        op = np.cos(th) * Z(0) + (np.sin(th) * X(0) if th else 0 * Z(0))
        blocks.append(BlockEncoding.from_operator(op))
    HT = TimeIndexedBlockEncoding.from_blocks(blocks, T)
    alphas = [abs(np.cos(th)) + abs(np.sin(th)) for th in thetas]
    assert np.isclose(HT.alpha, max(alphas))
    ws = max(sum(t.qv_size for t in b._anc_templates) for b in blocks)
    assert ws > 0 and [t.qv_size for t in HT._anc_templates] == [ws, 1]
    ref = _time_block_diagonal([_drive(th) for th in thetas])
    assert np.allclose(_joint_block(HT, [2, 1]), ref, atol=ATOL)


def _amplitudes_after(HT, reps):
    """Return the (t, operand) amplitudes with all ancillas at 0 after ``reps`` calls of HT.unitary.

    The inputs are generic (t, operand) states with zero ancillas; #1041 views are post-selected on 0 too.
    """
    t, op = QuantumFloat(1), QuantumFloat(1)
    ry(1.1, t)
    ry(0.7, op)
    ancs = HT.create_ancillas()
    merge(t, op, *ancs)
    for _ in range(reps):
        HT.unitary(*ancs, t, op)
    amp = t.qs.statevector("function")
    others = [qv for qv in t.qs.qv_list if qv is not t and qv is not op]
    zeros = {qv: qv.decoder(0) for qv in others}
    return np.array([[amp({t: a, op: b, **zeros}) for b in range(2)] for a in range(2)])


def test_attenuation_keeps_the_unitary_self_inverse():
    """U^2 = I: the second call returns the ancillas (moved by the first call) to zero."""
    blocks = [2 * BlockEncoding.from_operator(Z(0)), BlockEncoding.from_operator(0.5 * Z(0) + 0.5 * X(0))]
    HT = TimeIndexedBlockEncoding.from_blocks(blocks, 1.0)
    assert HT.num_ancs == TWO_ANCILLAS  # workspace + attenuation qubit
    assert np.allclose(_amplitudes_after(HT, 2), _amplitudes_after(HT, 0), atol=ATOL)
    assert not np.allclose(_amplitudes_after(HT, 1), _amplitudes_after(HT, 0), atol=1e-2)


def test_dilation_of_non_self_inverse_blocks():
    """A block whose unitary is not self-inverse is dilated with one flag qubit; its block is unchanged."""
    phis = [0.4, 1.3]

    def make(phi):
        def unitary(anc, op):
            ry(phi, anc)  # [[c, -s], [s, c]]: encodes cos(phi/2) I, not self-inverse

        return BlockEncoding(1.0, [_qf_template(1)], unitary, is_hermitian=False)

    HT = TimeIndexedBlockEncoding.from_blocks([make(phi) for phi in phis], 1.0)
    assert HT.is_hermitian
    ref = _time_block_diagonal([np.cos(phi / 2) * np.eye(2) for phi in phis])
    assert np.allclose(_joint_block(HT, [1, 1]), ref, atol=ATOL)


def test_direct_oracle_dilated_when_not_self_inverse():
    """The general constructor dilates a non-self-inverse oracle and adds the flag as first ancilla."""

    def unitary(anc, t, op):
        ry(0.9, anc)

    HT = TimeIndexedBlockEncoding(1.0, [_qf_template(1)], unitary, 1.0, 2, is_hermitian=False)
    assert HT.num_ancs == TWO_ANCILLAS and HT.is_hermitian  # dilation flag + block ancilla
    assert np.allclose(_joint_block(HT, [1, 1]), np.cos(0.45) * np.eye(4), atol=ATOL)


def test_pytree_round_trip_keeps_grid_and_does_not_redilate():
    """Flattening keeps (T, J) static and does not wrap the dilated unitary a second time."""
    HT = TimeIndexedBlockEncoding(1.0, [_qf_template(1)], lambda a, t, o: ry(0.9, a), 2.0, 4, is_hermitian=False)
    leaves, treedef = tree_flatten(HT)
    back = tree_unflatten(treedef, leaves)
    assert isinstance(back, TimeIndexedBlockEncoding)
    assert (back.T, back.J, back.num_ancs, back.num_ops) == (2.0, 4, 2, 2)
    assert np.allclose(back.times, [0.0, 0.5, 1.0, 1.5])


def test_traces_in_jasp():
    """The rotating-drive oracle traces; its gate count grows with log J, not J."""

    def gates(J):
        HT = rotating_drive(1.5, 1.0, J)

        def main():
            HT.unitary(QuantumFloat(HT.time_qubits), QuantumFloat(1))

        counts = count_ops(meas_behavior="0")(main)()
        assert counts["z"] == 1
        return sum(counts.values())

    small, large = gates(4), gates(256)
    assert large <= 4 * small  # J grew 64x, log2(J) 4x


@pytest.mark.parametrize(("T", "J"), [(1.0, 3), (1.0, 1), (0.0, 4), (-1.0, 4), (1.0, 4.0), (True, 4)])
def test_invalid_grid_rejected(T, J):
    """J must be a Python int power of two >= 2 and T finite and positive (not bool)."""
    with pytest.raises(ValueError):
        TimeIndexedBlockEncoding(1.0, [], lambda t, o: None, T, J)


def test_from_blocks_empty_rejected():
    """Empty block list is rejected."""
    with pytest.raises(ValueError, match="power of two"):
        TimeIndexedBlockEncoding.from_blocks([], 1.0)


def test_mismatched_blocks_rejected():
    """All blocks must act on the same number of operands."""
    two_ops = BlockEncoding(1.0, [], lambda a, b: None, num_ops=2, is_hermitian=True)
    with pytest.raises(ValueError, match="same number of operands"):
        TimeIndexedBlockEncoding.from_blocks([_drive_block(0.0), two_ops], 1.0)


# ---------------------------------------------------------------------------------------------------
# time-ordered Cayley chain on an indexed HAM-T port: exactness against the classical lift
# ---------------------------------------------------------------------------------------------------


FACTORIZATIONS = ("dyadic", "naive")


@pytest.mark.parametrize("factorization", FACTORIZATIONS)
@pytest.mark.parametrize(("J", "N"), [(4, 4), (8, 4), (2, 8)])
def test_chain_matches_classical_lift_uniform_clock(J, N, factorization):
    """Ancilla-free rotating drive: the circuit block equals sum_n (1 - n/N) G_n of the classical chain.

    (J, N) = (8, 4) has a port field wider than the clock field; (2, 8) the reverse.
    """
    omega, T = 1.5, 1.0
    HT = rotating_drive(omega, T, J)
    chain = _UnitaryTransducer.time_ordered(HT, factorization)
    B = _joint_block(chain.to_block_encoding(N), [1])
    mats, c = _drive_oracle_matrices(omega, T, J), clock_weights(*uniform_clock(N))
    assert np.allclose(B, _chain_lift_reference(mats, 2, T / J, c), atol=ATOL)
    assert not np.allclose(B, _chain_lift_reference(mats[::-1], 2, T / J, c), atol=1e-2)  # order matters


@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_chain_with_workspace_matches_classical_lift(factorization):
    """A one-ancilla oracle exercises the zero-workspace rotation and the nonzero-workspace phase i."""
    omega, T, J, N, phi = 1.5, 1.0, 4, 4, 1.1
    HT = rotating_drive(omega, T, J, phi=phi)
    chain = _UnitaryTransducer.time_ordered(HT, factorization)
    assert chain.ws_size == 1
    B = _joint_block(chain.to_block_encoding(N), [1])
    ref = _chain_lift_reference(_drive_oracle_matrices(omega, T, J, phi), 2, T / J, clock_weights(*uniform_clock(N)))
    assert np.allclose(B, ref, atol=ATOL)


@pytest.mark.parametrize("factorization", FACTORIZATIONS)
def test_chain_with_rank_one_clock_matches_classical_lift(factorization):
    """A smoothed rank-one clock with a non-power-of-two horizon is exact against the classical lift."""
    omega, T, J = 1.5, 1.0, 4
    clock = smoothed_clock(2, 0, 3, 2, 1)
    assert len(clock[0]) & (len(clock[0]) - 1)  # not a power of two
    chain = _UnitaryTransducer.time_ordered(rotating_drive(omega, T, J), factorization)
    B = _joint_block(chain.to_block_encoding(clock=clock), [1])
    ref = _chain_lift_reference(_drive_oracle_matrices(omega, T, J), 2, T / J, clock_weights(*clock))
    assert np.allclose(B, ref, atol=ATOL)


def test_chain_lift_reference_reproduces_cayley_product():
    """Sanity check of the classical reference: a long uniform clock converges to U_C (W <= alpha T)."""
    omega, T, J, N = 1.5, 1.0, 4, 2000
    mats = _drive_oracle_matrices(omega, T, J)
    ref = _chain_lift_reference(mats, 2, T / J, clock_weights(*uniform_clock(N)))
    err = np.linalg.norm(ref - _cayley_product(mats, T / J), 2)
    assert err <= 2 * np.sqrt(T / N)


def test_chain_validation():
    """The chain needs a TimeIndexedBlockEncoding port and supports no delays."""
    with pytest.raises(TypeError, match="TimeIndexedBlockEncoding"):
        _UnitaryTransducer.time_ordered(_drive_block(0.0))
    with pytest.raises(NotImplementedError, match="delays"):
        _UnitaryTransducer.time_ordered(rotating_drive(1.0, 1.0, 2)).with_delay(2)
    chain = _UnitaryTransducer.time_ordered(rotating_drive(1.0, 2.0, 4))
    assert (chain.J, chain.p, chain.num_ops, chain.catalyst_weight_bound()) == (4, 2, 1, 2.0)
    assert chain.factorization == "dyadic"
    with pytest.raises(ValueError, match="factorization"):
        _UnitaryTransducer.time_ordered(rotating_drive(1.0, 1.0, 4), "binary")
    with pytest.raises(ValueError, match="J >= alpha T"):  # w = alpha T / J = 2 > 1
        _UnitaryTransducer.time_ordered(rotating_drive(1.0, 4.0, 2))
    assert _UnitaryTransducer.time_ordered(rotating_drive(1.0, 4.0, 2), "naive").w > 1  # the taps accept any w


# ---------------------------------------------------------------------------------------------------
# Jasp: query count, trace size, and the per-round cost (naive O(J), dyadic O(log J))
# ---------------------------------------------------------------------------------------------------


def _chain_counts(J, clock, factorization="dyadic"):
    be = _UnitaryTransducer.time_ordered(rotating_drive(1.5, 1.0, J), factorization).to_block_encoding(clock=clock)

    def main():
        be.unitary(*be.create_ancillas(), QuantumFloat(1))

    return be, main, count_ops(meas_behavior="0")(main)()


def test_chain_queries_and_ancillas_in_jasp():
    """N - 1 HAM-T calls (one controlled z each); ancillas are is_port and max(ceil log2 N, log2 J) idx qubits."""
    clock = smoothed_clock(2, 0, 7, 5, 1)  # the H0 clock for tau = 1, eps = 1e-3
    N = len(clock[0])
    be, _, counts = _chain_counts(32, clock, "naive")
    assert counts["cz"] == N - 1  # the oracle z, controlled on is_port
    # dyadic: plus one controlled z per M gate, 2 log2(J) per round (W_in^dagger and W_out)
    assert _chain_counts(32, clock)[2]["cz"] == N - 1 + 2 * 5 * N
    assert [t.qv_size for t in be._anc_templates] == [1, max(int(np.ceil(np.log2(N))), 5)]
    assert np.isclose(be.alpha, clock[2])


def test_chain_trace_size_independent_of_N():
    """The round is qached inside jrange: the trace does not grow with N beyond the log2(N) idx width."""
    sizes = []
    for N in (16, 256):
        be = _UnitaryTransducer.time_ordered(rotating_drive(1.5, 1.0, 16)).to_block_encoding(N)
        sizes.append(len(str(make_jaspr(lambda be=be: be.unitary(*be.create_ancillas(), QuantumFloat(1)))())))
    assert sizes[1] < 1.5 * sizes[0]


def test_naive_chain_cost_is_linear_in_J():
    """Each round applies J taps: the gate count grows about linearly in J (H2 removes this factor)."""
    clock = smoothed_clock(2, 0, 7, 5, 1)
    small, large = (sum(_chain_counts(J, clock, "naive")[2].values()) for J in (8, 32))
    J_RATIO = 4  # noqa: N806
    assert J_RATIO / 1.6 < large / small < J_RATIO * 1.1  # noqa: PLR2004


def test_dyadic_chain_cost_is_logarithmic_in_J():
    """The dyadic factorization (arXiv:2608.30629) costs O(a + log J) per round.

    J = 8 -> 64 adds a few gates per time bit, and the dyadic chain is far cheaper than the naive one at J = 32.
    """
    clock = smoothed_clock(2, 0, 7, 5, 1)
    small, large = (sum(_chain_counts(J, clock)[2].values()) for J in (8, 64))
    assert large < 2 * small  # J grew 8x, log2 J 2x
    naive = sum(_chain_counts(32, clock, "naive")[2].values())
    assert sum(_chain_counts(32, clock)[2].values()) < naive / 5


# ---------------------------------------------------------------------------------------------------
# end to end: smoothed clock -> U_C -> time-ordered propagator (rotating drive, omega T = 1.5)
# ---------------------------------------------------------------------------------------------------

E2E_OMEGA, E2E_T, E2E_J = 1.5, 1.0, 8
E2E_CLOCK = (2, 0, 7, 5, 1)  # H0 clock: N = 26, alpha = 1.194, clock error 2.9e-4 at J = 8
E2E_EPS = 1e-3


def _time_ordered_propagator(omega, T):
    """T exp(-i int_0^T H(t) dt) for the rotating drive, from solve_ivp."""
    from scipy.integrate import solve_ivp  # noqa: PLC0415

    sol = solve_ivp(
        lambda t, y: (-1j * _drive(omega * t) @ y.reshape(2, 2)).ravel(),
        (0, T),
        np.eye(2, dtype=complex).ravel(),
        rtol=1e-12,
        atol=1e-12,
    )
    return sol.y[:, -1].reshape(2, 2)


@pytest.fixture(scope="module")
def e2e_block():
    """The encoded block of the chain with the H0 smoothed clock (one static simulation, ~25 s)."""
    clock = smoothed_clock(*E2E_CLOCK)
    be = _UnitaryTransducer.time_ordered(rotating_drive(E2E_OMEGA, E2E_T, E2E_J)).to_block_encoding(clock=clock)
    return _joint_block(be, [1]), clock


def test_end_to_end_clock_error_against_cayley_product(e2e_block):
    """||G~ - U_C|| is the classical clock error and below 1e-3 with N = 26 rounds (uniform: N > 1000)."""
    B, clock = e2e_block
    mats = _drive_oracle_matrices(E2E_OMEGA, E2E_T, E2E_J)
    U_C = _cayley_product(mats, E2E_T / E2E_J)
    predicted = np.linalg.norm(_chain_lift_reference(mats, 2, E2E_T / E2E_J, clock_weights(*clock)) - U_C, 2)
    assert np.isclose(np.linalg.norm(B - U_C, 2), predicted, atol=1e-6)
    assert predicted < E2E_EPS


def test_end_to_end_against_time_ordered_propagator(e2e_block):
    """The circuit tracks the time-ordered propagator within clock + discretization error (Chen et al. eq. 13).

    The naive time-averaged exponential exp(-i int H dt) is much further off.
    """
    from scipy.linalg import expm  # noqa: PLC0415

    B, _ = e2e_block
    U_exact = _time_ordered_propagator(E2E_OMEGA, E2E_T)
    bound = E2E_OMEGA * E2E_T**2 / (2 * E2E_J) + E2E_T**3 / (12 * E2E_J**2)
    err = np.linalg.norm(B - U_exact, 2)
    assert err <= bound + E2E_EPS
    avg = (np.sin(E2E_OMEGA * E2E_T) * Zm + (1 - np.cos(E2E_OMEGA * E2E_T)) * Xm) / E2E_OMEGA
    assert np.linalg.norm(expm(-1j * avg) - U_exact, 2) > 2 * err


def test_end_to_end_lcu_blocks_with_attenuation():
    """HAM-T from LCU blocks (workspace, attenuation, alpha = max_j alpha_j > 1) still converges to U_C.

    U_C does not depend on alpha, since w H_j / alpha = T H_j / J.
    """
    J, T, omega = 4, 1.0, 1.5
    thetas = omega * np.arange(J) * T / J
    blocks = [BlockEncoding.from_operator(np.cos(th) * Z(0) + np.sin(th) * X(0)) for th in thetas[1:]]
    blocks.insert(0, BlockEncoding.from_operator(Z(0)))
    HT = TimeIndexedBlockEncoding.from_blocks(blocks, T)
    assert HT.alpha > 1 and HT.num_ancs == TWO_ANCILLAS
    B = _joint_block(_UnitaryTransducer.time_ordered(HT).to_block_encoding(clock=smoothed_clock(*E2E_CLOCK)), [1])
    U_C = _cayley_product([_drive(th) for th in thetas], T / J)
    assert np.linalg.norm(B - U_C, 2) < 5 * E2E_EPS


# ---------------------------------------------------------------------------------------------------
# tier 2 (H3): separable H(t) = sum_k f_k(t) H_k
# ---------------------------------------------------------------------------------------------------


def _separable_drive(omega, T, J):
    """H(t) = cos(wt) Z + sin(wt) X as a separable HAM-T (envelopes change sign when wT > pi/2)."""
    terms = [(lambda t: np.cos(omega * t), BZ), (lambda t: np.sin(omega * t), BX)]
    return TimeIndexedBlockEncoding.from_separable(terms, T, J)


BZ = BlockEncoding.from_operator(Z(0))
BX = BlockEncoding.from_operator(X(0))


def test_separable_matches_drive_with_sign_changes():
    """Both envelopes change sign on the grid; the block is H(t_j)/alpha with alpha = max_j |cos| + |sin|."""
    omega, T, J = 2.0, 3.0, 4  # omega t_j = 0, 1.5, 3, 4.5
    HT = _separable_drive(omega, T, J)
    th = omega * HT.times
    assert (np.cos(th) < 0).any() and (np.sin(th) < 0).any()
    assert np.isclose(HT.alpha, (np.abs(np.cos(th)) + np.abs(np.sin(th))).max())
    assert np.allclose(_joint_block(HT, [2, 1]), _time_block_diagonal([_drive(x) for x in th]), atol=ATOL)


def test_separable_is_self_inverse():
    """PREP(t)^dagger SELECT PREP(t) with a Hermitian SELECT is a Hermitian unitary."""
    HT = _separable_drive(2.0, 3.0, 2)
    assert np.allclose(_amplitudes_after(HT, 2), _amplitudes_after(HT, 0), atol=ATOL)
    assert not np.allclose(_amplitudes_after(HT, 1), _amplitudes_after(HT, 0), atol=1e-2)


def test_separable_without_empty_branch_and_constant_sign():
    """sum_k |f_k| lambda_k constant: no empty branch; a negative constant envelope is one global phase."""
    omega, T, J = 1.0, 1.0, 4
    terms = [(lambda t: -(np.cos(omega * t) ** 2), BZ), (lambda t: np.sin(omega * t) ** 2, BX)]
    HT = TimeIndexedBlockEncoding.from_separable(terms, T, J)
    assert HT.alpha == pytest.approx(1.0) and HT.num_ancs == 1  # selector only
    th = omega * HT.times
    ref = _time_block_diagonal([-(np.cos(x) ** 2) * Zm + np.sin(x) ** 2 * Xm for x in th])
    assert np.allclose(_joint_block(HT, [2, 1]), ref, atol=ATOL)


def test_separable_chain_converges_to_cayley_product():
    """The time-ordered chain on a separable HAM-T approaches U_C (independent of alpha)."""
    omega, T, J = 1.5, 1.0, 4
    HT = _separable_drive(omega, T, J)
    B = _joint_block(_UnitaryTransducer.time_ordered(HT).to_block_encoding(clock=smoothed_clock(*E2E_CLOCK)), [1])
    U_C = _cayley_product([_drive(omega * t) for t in HT.times], T / J)
    assert np.linalg.norm(B - U_C, 2) < 5 * E2E_EPS


def test_separable_validation():
    """Terms must be (callable, BlockEncoding) pairs on a valid grid, with H(t) not identically zero."""
    with pytest.raises(TypeError, match="pairs"):
        TimeIndexedBlockEncoding.from_separable([(1.0, BZ)], 1.0, 4)
    with pytest.raises(ValueError, match="vanishes"):
        TimeIndexedBlockEncoding.from_separable([(lambda t: 0.0, BZ)], 1.0, 4)
    with pytest.raises(ValueError, match="power of two"):
        TimeIndexedBlockEncoding.from_separable([(np.cos, BZ)], 1.0, 3)
    with pytest.raises(ValueError, match="finite"):
        TimeIndexedBlockEncoding.from_separable([(lambda t: np.inf, BZ)], 1.0, 4)


def test_separable_traces_in_jasp_with_linear_prep_cost():
    """Nested quantum switches trace; PREP(t) is a switch over J labels, so the call costs O(J) gates.

    Prototype: a QROM/QROAM loader from #1078 is the intended replacement.
    """

    def gates(J):
        HT = _separable_drive(2.0, 3.0, J)

        def main():
            HT.unitary(*HT.create_ancillas(), QuantumFloat(HT.time_qubits), QuantumFloat(1))

        return sum(count_ops(meas_behavior="0")(main)().values())

    small, large = gates(4), gates(16)
    assert 2 < large / small < 6  # noqa: PLR2004  (J grew 4x)


def test_separable_with_workspace_empty_branch_and_non_hermitian_block():
    """from_separable handles ancilla-bearing + non-Hermitian blocks alongside the empty branch."""
    non_herm = BlockEncoding(1.0, [_qf_template(1)], lambda anc, op: ry(0.8, anc), is_hermitian=False)
    lcu = BlockEncoding.from_operator(0.5 * Z(0) + 0.5 * X(0))
    terms = [(lambda t: 0.5 * np.cos(2.0 * t), non_herm), (lambda t: np.sin(2.0 * t), lcu)]
    HT = TimeIndexedBlockEncoding.from_separable(terms, T=1.0, J=4)
    assert HT.is_hermitian
    mats = [0.5 * np.cos(2.0 * t) * np.cos(0.4) * np.eye(2) + np.sin(2.0 * t) * 0.5 * (Zm + Xm) for t in HT.times]
    assert np.allclose(_joint_block(HT, [2, 1]), _time_block_diagonal(mats), atol=ATOL)


# ---------------------------------------------------------------------------------------------------
# Design 1 public API: TimeDependentBlockEncoding + TimeIndexedBlockEncoding arithmetic & .sim()
# ---------------------------------------------------------------------------------------------------


def test_time_dependent_constructor_eval_and_arithmetic():
    """from_time_dependent supports H_t(t), H_0 + H_t, H_t1 + H_t2 (merging terms), and c * H_t."""
    H_drive = BlockEncoding.from_time_dependent([(lambda t: np.cos(2.0 * t), BZ), (lambda t: np.sin(2.0 * t), BX)])
    assert isinstance(H_drive, TimeDependentBlockEncoding)
    assert H_drive.num_ops == 1

    # Pointwise evaluation
    assert np.allclose(_joint_block(H_drive(0.0), [1]), Zm, atol=ATOL)
    assert np.allclose(_joint_block(H_drive(np.pi / 4), [1]), Xm, atol=ATOL)

    # Composition with static BlockEncoding (drift + drive) and scalar multiplication
    H_total = 0.5 * BZ + H_drive
    assert isinstance(H_total, TimeDependentBlockEncoding)
    assert np.allclose(_joint_block(H_total(0.3), [1]), (0.5 + np.cos(0.6)) * Zm + np.sin(0.6) * Xm, atol=ATOL)

    # Adding two TimeDependentBlockEncodings merges identical BlockEncoding terms
    H_double = H_drive + H_drive
    assert len(H_double.terms) == len(H_drive.terms)
    assert np.allclose(_joint_block((2.0 * H_drive)(0.4), [1]), _joint_block(H_double(0.4), [1]), atol=ATOL)

    # Multiplying two operators (not scalar/envelope) fails immediately with TypeError
    with pytest.raises(TypeError):
        _ = H_drive * H_drive
    with pytest.raises(TypeError):
        _ = H_drive * BZ

    # Evaluating H(t0) where all envelopes vanish returns a valid zero BlockEncoding (alpha == 1.0)
    H_zero = BlockEncoding.from_time_dependent([(np.sin, BZ)])
    be_zero = H_zero(0.0)
    assert be_zero.alpha == 1.0 and be_zero.is_hermitian
    assert np.allclose(_joint_block(be_zero, [1]), np.zeros((2, 2)), atol=ATOL)


def test_time_dependent_sim_end_to_end():
    """H_t.sim(t, eps) auto-selects J and clock (or accepts explicit J) and tracks the propagator."""
    omega, T = 1.5, 1.0
    H_t = BlockEncoding.from_time_dependent([(lambda t: np.cos(omega * t), BZ), (lambda t: np.sin(omega * t), BX)])
    U_exact = _time_ordered_propagator(omega, T)
    with pytest.warns(UserWarning, match="discretization error"):
        U_sim = H_t.sim(t=T, eps=1e-2, J=8)
    assert isinstance(U_sim, BlockEncoding)
    assert np.linalg.norm(_joint_block(U_sim, [1]) - U_exact, 2) < COARSE_PROP_ERR


def test_time_indexed_lifted_arithmetic_and_sim():
    """Eager TimeIndexedBlockEncoding supports HT + B, c * HT, same-grid HT1 + HT2, and HT.sim(eps)."""
    T, J = 1.0, 4
    HT = rotating_drive(1.5, T, J)

    # Scalar multiplication preserves TimeIndexedBlockEncoding with zero extra ancillas
    HT_scaled = -2.0 * HT
    assert isinstance(HT_scaled, TimeIndexedBlockEncoding)
    assert HT_scaled.num_ancs == HT.num_ancs
    assert np.allclose(_joint_block(HT_scaled, [2, 1]), -2.0 * _joint_block(HT, [2, 1]), atol=ATOL)

    # Static BlockEncoding lifting: HT + BZ and BZ + HT
    HT_plus = HT + BZ
    assert isinstance(HT_plus, TimeIndexedBlockEncoding)
    ref = _time_block_diagonal([_drive(1.5 * t) + Zm for t in HT.times])
    assert np.allclose(_joint_block(HT_plus, [2, 1]), ref, atol=ATOL)
    assert np.allclose(_joint_block(BZ + HT, [2, 1]), ref, atol=ATOL)

    # Mismatched grids raise
    with pytest.raises(ValueError, match="different grids"):
        _ = HT + rotating_drive(1.5, T, 2)

    # Eager HT.sim(eps)
    U_sim = HT.sim(eps=1e-2)
    U_C = _cayley_product([_drive(1.5 * t) for t in HT.times], T / J)
    assert np.linalg.norm(_joint_block(U_sim, [1]) - U_C, 2) <= 1e-2 + 1e-5

    # Coherent HT.sim(eps, coherent=True) applies 1-step OAA and returns alpha == 1.0
    U_coh = HT.sim(eps=1e-2, coherent=True)
    assert U_coh.alpha == 1.0
    assert np.linalg.norm(_joint_block(U_coh, [1]) - U_C, 2) <= COHERENT_SIM_ERR

    with pytest.raises(ValueError, match="method"):
        HT.sim(eps=1e-2, method="unknown")


def test_time_dependent_sim_coherent_and_explicit_bounds():
    """H_t.sim supports coherent=True (alpha == 1.0 via OAA), explicit bounds, and method validation."""
    omega, T = 1.5, 1.0
    H_t = BlockEncoding.from_time_dependent([(lambda t: np.cos(omega * t), BZ), (lambda t: np.sin(omega * t), BX)])
    U_exact = _time_ordered_propagator(omega, T)

    with pytest.warns(UserWarning, match="discretization error"):
        U_coh = H_t.sim(t=T, eps=1e-2, J=8, coherent=True)
    assert U_coh.alpha == 1.0
    assert np.linalg.norm(_joint_block(U_coh, [1]) - U_exact, 2) < COARSE_PROP_ERR

    # Explicit alpha/lipschitz overrides work cleanly without relying on the heuristic probe
    J_auto = H_t._select_time_steps(T, 0.1, alpha=2.0, lipschitz=3.0)
    assert J_auto >= MIN_J and (J_auto & (J_auto - 1)) == 0

    with pytest.raises(ValueError, match="method"):
        H_t.sim(t=T, method="unknown")
    with pytest.raises(ValueError, match="exceeded"):
        H_t._select_time_steps(T, 1e-12, alpha=10.0, lipschitz=1e6)
