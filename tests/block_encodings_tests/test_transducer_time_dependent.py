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

from qrisp import QuantumFloat, control, merge, ry, z
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings._time_indexed import TimeIndexedBlockEncoding
from qrisp.block_encodings.ancilla_layout import _qf_template
from qrisp.jasp import count_ops
from qrisp.operators import X, Z

ATOL = 1e-6
Zm = np.diag([1.0, -1.0])
Xm = np.array([[0.0, 1.0], [1.0, 0.0]])
TWO_ANCILLAS = 2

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


def rotating_drive(omega, T, J):
    """HAM-T of H(t) = cos(wt) Z + sin(wt) X with O(log J) controlled rotations (theta_j is linear in j)."""
    n_t = int(np.log2(J))
    step = omega * T / J

    def rotate(t, op, sign):
        for b in range(n_t):
            with control(t[b]):
                ry(sign * step * 2**b, op)

    def unitary(t, op):
        rotate(t, op, -1)
        z(op)
        rotate(t, op, 1)

    return TimeIndexedBlockEncoding(1.0, [], unitary, T, J)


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


@pytest.mark.parametrize(("T", "J"), [(1.0, 3), (1.0, 1), (0.0, 4), (-1.0, 4), (1.0, 4.0)])
def test_invalid_grid_rejected(T, J):
    """J must be a Python int power of two >= 2 and T finite and positive."""
    with pytest.raises(ValueError):
        TimeIndexedBlockEncoding(1.0, [], lambda t, o: None, T, J)


def test_mismatched_blocks_rejected():
    """All blocks must act on the same number of operands."""
    two_ops = BlockEncoding(1.0, [], lambda a, b: None, num_ops=2, is_hermitian=True)
    with pytest.raises(ValueError, match="same number of operands"):
        TimeIndexedBlockEncoding.from_blocks([_drive_block(0.0), two_ops], 1.0)
