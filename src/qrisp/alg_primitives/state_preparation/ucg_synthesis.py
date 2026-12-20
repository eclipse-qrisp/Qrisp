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

r"""Multiplexed single-qubit gate synthesis (``UCR`` and ``UCGate``).

Definitions
-----------
- **UCR (Uniformly Controlled Rotation)** — applies a single-qubit rotation around
  a fixed axis (``ry`` or ``rz``) to a target qubit with a distinct angle
  :math:`\theta_j` for each basis state :math:`\ket{j}` of :math:`k` control
  qubits:

  .. math::

      \mathrm{UCR}_a(\theta_0, \dots, \theta_{2^k - 1})
      = \sum_{j=0}^{2^k - 1} \ket{j}\bra{j} \otimes R_a(\theta_j).

  Decomposed via a Walsh-Hadamard transform and Gray-code CNOT ladder
  (:math:`2^k` CNOTs). Supports both concrete NumPy (``xp = np``) and traced
  JAX (``xp = jnp``) inputs.

- **UCG (Uniformly Controlled Gate / quantum multiplexor)** — generalizes UCR so
  each control state :math:`\ket{j}` applies an arbitrary single-qubit unitary
  :math:`U_j \in U(2)`:

  .. math::

      \mathrm{UCG}(U_0, \dots, U_{2^k - 1})
      = \sum_{j=0}^{2^k - 1} \ket{j}\bra{j} \otimes U_j.

  Decomposed ahead-of-time in NumPy up to a trailing diagonal gate using
  :math:`2^k - 1` CNOTs and :math:`2^k` single-qubit gates (Bergholm et al.,
  2005; Iten et al., 2016).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from qrisp.core.gate_application_functions import cx, mcx, ry, rz, u3
from qrisp.environments import control, custom_control
from qrisp.jasp import jrange

if TYPE_CHECKING:
    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable

EPS: float = 1e-12
_H_MAT: NDArray[np.complex128] = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Classical helpers
# ---------------------------------------------------------------------------


def fwht(values: Any, xp: Any) -> Any:
    """Compute the unnormalized 1-D Fast Walsh-Hadamard Transform using ``xp``."""
    x = xp.asarray(values, dtype=xp.float64)
    n = int(x.shape[0])
    h = 1
    while h < n:
        x = x.reshape(-1, 2, h)
        u = x[:, 0, :]
        v = x[:, 1, :]
        x = xp.stack([u + v, u - v], axis=1)
        h *= 2
    return x.reshape(n)


def ruler_control_bits(k: int) -> NDArray[np.int32]:
    """Return the ``2**k - 1`` Gray-code transition bits ``ctz(t + 1)`` for ``k`` controls."""
    idx = np.arange(1, 1 << k, dtype=np.int64)
    lsb = idx & -idx
    return np.array([int(v).bit_length() - 1 for v in lsb], dtype=np.int32)


def u2_to_u3(U: NDArray[np.complex128]) -> tuple[NDArray[np.float64], float]:
    r"""Convert a batch of 2x2 unitaries to ``(u3_params, total_gphase)``.

    Satisfies ``U[j] == exp(i * gphase[j]) * U3(theta, phi, lam)`` elementwise,
    with ``u3_params`` of shape ``(..., 3)`` containing ``(theta, phi, lam)``.
    """
    u00, u01, u10, u11 = U[..., 0, 0], U[..., 0, 1], U[..., 1, 0], U[..., 1, 1]
    c = np.abs(u00)
    s = np.abs(u10)
    theta = 2.0 * np.arctan2(s, c)

    has_c = c > EPS
    has_s = s > EPS

    gphases = np.where(has_c, np.angle(u00), 0.0)
    phi_plus_lam = np.where(has_c, np.angle(u11) - gphases, 0.0)
    phi = np.where(has_s, np.angle(u10) - gphases, phi_plus_lam)
    lam = np.where(has_s, np.angle(-u01) - gphases, 0.0)
    return np.stack([theta, phi, lam], axis=-1), float(np.sum(gphases))


# ---------------------------------------------------------------------------
# Concrete AOT redundant-control reduction (shared for UCR_y and UCGate)
# ---------------------------------------------------------------------------


def reduce_controls_np(
    gate_table: NDArray[Any],
    nonzero_mask: NDArray[np.bool_],
    ctrl_indices: list[int],
) -> tuple[NDArray[Any], list[int]]:
    r"""Propagate don't-cares and drop any control bit along which ``gate_table`` is constant.

    Parameters
    ----------
    gate_table : NDArray[Any]
        Per-control-state gate parameters: either ``UCR_y`` angles
        :math:`(\theta_0, \dots, \theta_j, \dots, \theta_{2^k - 1})` of shape
        ``(2**k,)`` or ``UCGate`` 2x2 unitaries
        :math:`(U_0, \dots, U_j, \dots, U_{2^k - 1})` of shape ``(2**k, 2, 2)``.
    nonzero_mask : NDArray[np.bool_]
        Boolean mask of shape ``(2**k,)`` where ``nonzero_mask[j]`` is ``True``
        iff the control register has nonzero amplitude on basis state
        :math:`\ket{j}` when this layer runs. Any ``False`` entry is a don't-care
        whose angle/unitary can be copied from a sibling to cancel out redundant
        controls.
    ctrl_indices : list[int]
        Physical qubit indices in ``qv`` for the ``k`` controls (little-endian).

    """
    table = gate_table.copy()
    valid = nonzero_mask.copy()
    trailing = table.shape[1:]

    # 1. Fill don't-care (zero-amplitude) slots from valid binary-tree siblings.
    if not np.all(valid):
        m = table.shape[0]
        step = 1
        while step < m and not np.all(valid):
            table_view = table.reshape(-1, 2, step, *trailing)
            valid_view = valid.reshape(-1, 2, step)
            t0, t1 = table_view[:, 0, ...], table_view[:, 1, ...]
            v0, v1 = valid_view[:, 0, :], valid_view[:, 1, :]
            fill_0 = (~v0) & v1
            fill_1 = (~v1) & v0
            t0[fill_0] = t1[fill_0]
            t1[fill_1] = t0[fill_1]
            v0 |= fill_0
            v1 |= fill_1
            step *= 2

    # 2. Drop any control bit along which the two halves are identical.
    kept_ctrls = list(ctrl_indices)
    for b in range(len(kept_ctrls) - 1, -1, -1):
        stride = 1 << b
        view = table.reshape(-1, 2, stride, *trailing)
        if np.allclose(view[:, 0, ...], view[:, 1, ...], atol=EPS, rtol=0.0):
            table = view[:, 0, ...].reshape(-1, *trailing)
            kept_ctrls.pop(b)

    return table, kept_ctrls


# ---------------------------------------------------------------------------
# UCGate up-to-diagonal decomposition (Iten et al. 2016 / Bergholm et al. 2005)
# ---------------------------------------------------------------------------


def _demux_pair_cz(
    U0: NDArray[np.complex128],
    U1: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    r"""Decompose ``diag(U0, U1) = (I x A) @ CZ @ (I x B) @ diag(I, D1)`` in NumPy."""
    M = np.conj(np.swapaxes(U0, -1, -2)) @ U1
    m00, m01, m10, m11 = M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1]

    detM = m00 * m11 - m01 * m10
    r = np.abs(m00)
    alpha = np.where(r > EPS, np.angle(m00), 0.0)
    beta = np.angle(detM) - alpha

    d10 = np.exp(1j * alpha)
    d11 = -np.exp(1j * beta)

    mp10 = m10 * np.conj(d10)
    s = np.abs(mp10)
    theta = np.arctan2(s, r)
    chi = np.where(s > EPS, np.angle(mp10), 0.0)

    c, sn = np.cos(0.5 * theta), np.sin(0.5 * theta)
    ep, em = np.exp(0.5j * chi), np.exp(-0.5j * chi)

    row0 = np.stack([c * ep, sn * em], axis=-1)
    row1 = np.stack([-sn * ep, c * em], axis=-1)
    B = np.stack([row0, row1], axis=-2)

    A = U0 @ np.conj(np.swapaxes(B, -1, -2))
    D1 = np.stack([d10, d11], axis=-1)
    return A, B, D1


def _dec_ucg_cz_rec(U: NDArray[np.complex128]) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Recursively decompose ``U`` (shape ``(2**k, 2, 2)``) into CZ-interleaved gates + diagonal."""
    m = int(U.shape[0])
    if m == 1:
        return U, np.ones((1, 2), dtype=np.complex128)

    # Decompose the top control bit into A, CZ, B, and a trailing diagonal D_k.
    half = m // 2
    A, B, D1 = _demux_pair_cz(U[:half], U[half:])
    D_k = np.concatenate([np.ones((half, 2), dtype=np.complex128), D1], axis=0)

    # Recurse on A first; its diagonal D_A commutes past CZ and folds into B before recursing on B.
    gates_A, D_A = _dec_ucg_cz_rec(A)
    Bp = D_A[..., :, None] * B
    gates_B, D_B = _dec_ucg_cz_rec(Bp)

    D_total = np.concatenate([D_B, D_B], axis=0) * D_k
    return np.concatenate([gates_B, gates_A], axis=0), D_total


def decompose_ucg(U: NDArray[np.complex128]) -> tuple[NDArray[np.float64], float, NDArray[np.complex128]]:
    """Decompose ``U`` (shape ``(2**k, 2, 2)``) into ``(u3_params, total_gphase, diag)``."""
    gates_cz, diag = _dec_ucg_cz_rec(U)
    gates_cx = gates_cz.copy()
    if gates_cx.shape[0] > 1:
        # Convert CZ entanglers to CNOTs by folding Hadamards into the adjacent 1-qubit gates.
        gates_cx[:-1] = _H_MAT @ gates_cx[:-1]
        gates_cx[1:] = gates_cx[1:] @ _H_MAT

    u3_params, total_gphase = u2_to_u3(gates_cx)
    return u3_params, total_gphase, diag


# ---------------------------------------------------------------------------
# Mode-agnostic @custom_control quantum kernels (static + Jasp)
# ---------------------------------------------------------------------------


def _make_ucr_kernel(gate_fn: Any) -> Any:
    """Create a mode-agnostic ``@custom_control`` closed-parity Gray UCR kernel for ``ry`` or ``rz``."""

    @custom_control
    def _ucr_kernel(
        qv: QuantumVariable,
        gray_angles: Any,
        ctrl_indices: Any,
        target_idx: int,
        ctrl: Qubit | None = None,
    ) -> None:
        """Apply closed-parity Gray UCR (``m`` CNOTs uncontrolled, ``2m`` CNOTs and 0 T-gates controlled)."""
        m = int(gray_angles.shape[0])
        target = qv[target_idx]

        if ctrl is None:
            for t in jrange(m):
                gate_fn(gray_angles[t], target)
                cx(qv[ctrl_indices[t]], target)
            return

        # Controlled path: forward/reverse cx(ctrl, target) sandwich gives 2m CNOTs and 0 T-gates.
        for t in jrange(m - 1):
            gate_fn(0.5 * gray_angles[t], target)
            cx(qv[ctrl_indices[t]], target)
        gate_fn(0.5 * gray_angles[m - 1], target)

        cx(ctrl, target)

        for k in jrange(m - 1):
            r = (m - 1) - k  # pyright: ignore[reportOperatorIssue]
            gate_fn(-0.5 * gray_angles[r], target)
            cx(qv[ctrl_indices[r - 1]], target)
        gate_fn(-0.5 * gray_angles[0], target)

        cx(ctrl, target)

    return _ucr_kernel


_UCR_KERNELS: dict[Any, Any] = {ry: _make_ucr_kernel(ry), rz: _make_ucr_kernel(rz)}


def _apply_u3_row(u3_params: Any, idx: Any, target: Qubit) -> None:
    """Apply ``u3`` from row ``idx`` of ``u3_params`` to ``target``."""
    u3(u3_params[idx, 0], u3_params[idx, 1], u3_params[idx, 2], target)


# https://arxiv.org/pdf/quant-ph/0410066
@custom_control
def _ucg_kernel(
    qv: QuantumVariable,
    u3_params: Any,
    ctrl_indices: Any,
    target_idx: int,
    ctrl: Qubit | None = None,
) -> None:
    """Apply ``UCGate`` up-to-diagonal (``m - 1`` CNOTs uncontrolled, 1 Toffoli when controlled)."""
    m = int(u3_params.shape[0])
    target = qv[target_idx]

    if ctrl is None:
        for t in jrange(m - 1):
            _apply_u3_row(u3_params, t, target)
            cx(qv[ctrl_indices[t]], target)
        _apply_u3_row(u3_params, m - 1, target)
        return

    # Controlled path: leave all even-parity CNOTs uncontrolled (they cancel to I when ctrl=0)
    # and only control the 1-qubit gates plus the single odd-parity midpoint CNOT.
    mid_pos = m // 2 - 1
    for t in jrange(mid_pos):
        with control(ctrl):
            _apply_u3_row(u3_params, t, target)
        cx(qv[ctrl_indices[t]], target)

    with control(ctrl):
        _apply_u3_row(u3_params, mid_pos, target)
    mcx([ctrl, qv[ctrl_indices[mid_pos]]], target)

    rem = (m - 2) - mid_pos
    for offset in jrange(rem):
        t = mid_pos + 1 + offset  # pyright: ignore[reportOperatorIssue]
        with control(ctrl):
            _apply_u3_row(u3_params, t, target)
        cx(qv[ctrl_indices[t]], target)

    with control(ctrl):
        _apply_u3_row(u3_params, m - 1, target)


def apply_ucr(  # noqa: PLR0913
    qv: QuantumVariable,
    angles: Any,
    ctrl_qubit_indices: list[int],
    target_idx: int,
    xp: Any,
    gate_fn: Any = ry,
) -> None:
    """Apply a general uniformly controlled ``ry`` or ``rz`` rotation (``2**k`` CNOTs)."""
    k = len(ctrl_qubit_indices)
    if k == 0:
        angle = angles[0]
        if xp is np and abs(float(angle)) <= EPS:
            return
        gate_fn(float(angle) if xp is np else angle, qv[target_idx])
        return

    m = 1 << k
    walsh = fwht(angles, xp) / float(m)

    gray = np.arange(m, dtype=np.int64)
    gray ^= gray >> 1
    gray_angles = walsh[xp.asarray(gray, dtype=xp.int32)]

    bit_schedule = np.append(ruler_control_bits(k), np.int32(k - 1))
    ctrl_map = np.asarray(ctrl_qubit_indices, dtype=np.int32)
    ctrl_indices = jnp.asarray(ctrl_map[bit_schedule], dtype=jnp.int32)
    _UCR_KERNELS[gate_fn](qv, gray_angles, ctrl_indices, target_idx)


def apply_ucg(
    qv: QuantumVariable,
    u3_params: NDArray[np.float64],
    ctrl_qubit_indices: list[int],
    target_idx: int,
) -> None:
    """Apply a concrete decomposed ``UCGate`` up-to-diagonal onto ``qv[target_idx]``."""
    k = len(ctrl_qubit_indices)
    if k == 0:
        th, ph, lm = float(u3_params[0, 0]), float(u3_params[0, 1]), float(u3_params[0, 2])
        if abs(th) <= EPS and abs(((ph + lm + np.pi) % (2.0 * np.pi)) - np.pi) <= EPS:
            return
        u3(th, ph, lm, qv[target_idx])
        return

    ctrl_map = np.asarray(ctrl_qubit_indices, dtype=np.int32)
    ctrl_indices = jnp.asarray(ctrl_map[ruler_control_bits(k)], dtype=jnp.int32)
    _ucg_kernel(qv, u3_params, ctrl_indices, target_idx)
