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

"""Tests for uniformly controlled rotations and gates on one or more registers."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from qrisp import QuantumBool, QuantumCircuit, QuantumVariable, control, h, invert
from qrisp.alg_primitives.uniformly_controlled_gates import (
    UCRSchedule,
    apply_ucg,
    apply_ucr,
    decompose_ucg,
    fwht,
    reduce_controls,
)
from qrisp.jasp import count_ops, terminal_sampling

ATOL = 1e-6


def _rotation_matrix(axis: str, theta: float) -> np.ndarray:
    qc = QuantumCircuit(1)
    getattr(qc, f"r{axis}")(theta, 0)
    return qc.get_unitary()


def _ucr_reference(thetas, axis: str, ctrl_pos: list[int], target_pos: int, num_qubits: int) -> np.ndarray:
    """Matrix of sum_j |j><j| (x) R(theta_j) in ``get_unitary`` order (qubit 0 is the most significant bit)."""
    dim = 1 << num_qubits
    out = np.zeros((dim, dim), dtype=np.complex128)

    def bit(idx: int, q: int) -> int:
        return (idx >> (num_qubits - 1 - q)) & 1

    t_shift = num_qubits - 1 - target_pos
    for col in range(dim):
        j = sum(bit(col, q) << b for b, q in enumerate(ctrl_pos))
        rot = _rotation_matrix(axis, thetas[j])
        t_in = bit(col, target_pos)
        for t_out in (0, 1):
            row = (col & ~(1 << t_shift)) | (t_out << t_shift)
            out[row, col] = rot[t_out, t_in]
    return out


def _compressed_angles(thetas: np.ndarray, threshold: float) -> np.ndarray:
    """Angles realized after dropping Walsh coefficients with magnitude <= threshold."""
    m = thetas.size
    walsh = fwht(thetas) / m
    walsh[np.abs(walsh) <= threshold] = 0.0
    return fwht(walsh)


def _three_registers() -> tuple[QuantumVariable, QuantumVariable, QuantumBool]:
    """Registers ``a`` (positions 0, 1), ``b`` (position 2) and ``flag`` (position 3)."""
    return QuantumVariable(2), QuantumVariable(1), QuantumBool()


# ---------------------------------------------------------------------------
# UCRSchedule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("axis", ["y", "z"])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("threshold", [0.0, 0.3])
def test_ucr_single_register_matches_definition(axis: str, k: int, threshold: float) -> None:
    """Verify the (compressed) UCR matrix on one register, controls in shuffled order."""
    thetas = np.random.default_rng(k).uniform(-3.0, 3.0, 1 << k)
    ctrl_pos = list(range(k + 1))[1:][::-1]
    qv = QuantumVariable(k + 1)
    apply_ucr(UCRSchedule.from_angles(thetas, threshold), (qv,), ctrls=ctrl_pos, target=0, axis=axis)

    expected = _ucr_reference(_compressed_angles(thetas, threshold), axis, ctrl_pos, 0, k + 1)
    np.testing.assert_allclose(qv.qs.compile().get_unitary(), expected, atol=ATOL)


@pytest.mark.parametrize("axis", ["y", "z"])
@pytest.mark.parametrize("controlled", [False, True])
def test_ucr_controls_across_registers(axis: str, controlled: bool) -> None:
    """Verify controls spread over two registers and a target in a third (the FABLE layout)."""
    thetas = np.random.default_rng(7).uniform(-3.0, 3.0, 8)
    ctrl_pos, target_pos = [2, 0, 1], 3
    schedule = UCRSchedule.from_angles(thetas)

    if controlled:
        ctrl = QuantumBool()
        regs = _three_registers()
        with control(ctrl):
            apply_ucr(schedule, regs, ctrls=ctrl_pos, target=target_pos, axis=axis)
    else:
        regs = _three_registers()
        apply_ucr(schedule, regs, ctrls=ctrl_pos, target=target_pos, axis=axis)
    qc = regs[0].qs.compile()

    u = _ucr_reference(thetas, axis, ctrl_pos, target_pos, 4)
    expected = np.block([[np.eye(16), np.zeros((16, 16))], [np.zeros((16, 16)), u]]) if controlled else u
    np.testing.assert_allclose(qc.get_unitary(), expected, atol=ATOL)
    assert set(qc.count_ops()) <= {"cx", f"r{axis}"}


@pytest.mark.parametrize("axis", ["y", "z"])
def test_ucr_jasp_traced_angles_across_registers(axis: str) -> None:
    """Verify traced angles on several registers match the concrete schedule, with 0 T-gates when controlled."""
    thetas_np = np.random.default_rng(11).uniform(-3.0, 3.0, 8)
    ctrl_pos, target_pos = [2, 0, 1], 3

    @terminal_sampling(shots=50)
    def interference(thetas):
        ctrl = QuantumBool()
        regs = _three_registers()
        h(regs[0])
        h(regs[1])
        h(ctrl)
        with control(ctrl):
            apply_ucr(UCRSchedule.from_angles(thetas), regs, ctrls=ctrl_pos, target=target_pos, axis=axis)
            with invert():
                apply_ucr(UCRSchedule.from_angles(thetas_np), regs, ctrls=ctrl_pos, target=target_pos, axis=axis)
        h(ctrl)
        return ctrl

    assert list(interference(jnp.asarray(thetas_np)).keys()) == [False]

    def controlled(thetas):
        ctrl = QuantumBool()
        regs = _three_registers()
        with control(ctrl):
            apply_ucr(UCRSchedule.from_angles(thetas), regs, ctrls=ctrl_pos, target=target_pos, axis=axis)

    ops = count_ops(meas_behavior="0")(controlled)(jnp.asarray(thetas_np))
    assert ops == {f"r{axis}": 16, "cx": 16}


@pytest.mark.parametrize("threshold", [0.0, 0.2])
def test_from_walsh_matches_from_angles(threshold: float) -> None:
    """Verify the sparse Walsh-domain constructor reproduces the dense one, with duplicates summed."""
    rng = np.random.default_rng(3)
    thetas = rng.uniform(-3.0, 3.0, 16)
    thetas -= thetas.mean()  # exact zero at mask 0, which both constructors must drop
    walsh = fwht(thetas) / 16

    masks = np.arange(16)
    # Shuffle and split every coefficient into two halves at the same mask.
    order = rng.permutation(32)
    masks2 = np.concatenate([masks, masks])[order]
    coeffs2 = np.concatenate([walsh / 2, walsh / 2])[order]

    dense = UCRSchedule.from_angles(thetas, threshold)
    sparse = UCRSchedule.from_walsh(masks2, coeffs2, 4, threshold)
    np.testing.assert_allclose(sparse.angles, dense.angles, atol=1e-12)
    np.testing.assert_array_equal(sparse.ctrl_bits, dense.ctrl_bits)
    np.testing.assert_array_equal(sparse.offsets, dense.offsets)


def test_from_angles_drops_exact_zeros_at_zero_threshold() -> None:
    """A constant angle table needs a single rotation and no CNOTs."""
    schedule = UCRSchedule.from_angles(np.full(8, 0.4))
    np.testing.assert_allclose(schedule.angles, [0.4])
    assert schedule.ctrl_bits.size == 0


def test_invalid_inputs() -> None:
    """Verify unsupported axes, malformed tables and out-of-range masks raise ValueError."""
    schedule = UCRSchedule.from_angles(np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="axis"):
        apply_ucr(schedule, (QuantumVariable(2),), ctrls=[1], target=0, axis="x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2\\*\\*k"):
        UCRSchedule.from_angles(np.ones(3))
    with pytest.raises(ValueError, match="masks must lie"):
        UCRSchedule.from_walsh(np.array([4]), np.array([0.1]), 2)
    with pytest.raises(ValueError, match="equal length"):
        UCRSchedule.from_walsh(np.array([0, 1]), np.array([0.1]), 2)
    with pytest.raises(ValueError, match="controls"):
        reduce_controls(np.ones(4), np.ones(4, dtype=bool), [0])


# ---------------------------------------------------------------------------
# UCGate
# ---------------------------------------------------------------------------


def _haar_unitaries(m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(m, 2, 2)) + 1j * rng.normal(size=(m, 2, 2))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r, axis1=-2, axis2=-1)
    return q * (d / np.abs(d))[..., None, :]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_ucg_across_registers_up_to_diagonal(k: int) -> None:
    """On target |0>, the circuit maps |j>|0> to exp(-i gphase) U_j|0> / diag[j, 0]."""
    U = _haar_unitaries(1 << k, seed=k)
    u3_params, gphase, diag = decompose_ucg(U.copy())
    ctrl_pos, target_pos = [2, 0, 1][:k], 3

    regs = _three_registers()
    apply_ucg(u3_params, regs, ctrls=ctrl_pos, target=target_pos)
    got = regs[0].qs.compile().get_unitary()

    def index(j: int, t: int) -> int:
        bits = [0, 0, 0, t]
        for b, q in enumerate(ctrl_pos):
            bits[q] = (j >> b) & 1
        return int("".join(map(str, bits)), 2)

    for j in range(1 << k):
        expected = np.exp(-1j * gphase) * U[j][:, 0] / diag[j, 0]
        col = got[:, index(j, 0)]
        np.testing.assert_allclose([col[index(j, 0)], col[index(j, 1)]], expected, atol=ATOL)
