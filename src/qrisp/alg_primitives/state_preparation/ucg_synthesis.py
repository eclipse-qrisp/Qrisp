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
from qrisp.environments import control, custom_control, invert
from qrisp.jasp import check_for_tracing_mode, jrange

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable

    _FloatArray = NDArray[np.float64] | jax.Array
    _IntArray = NDArray[np.int32] | jax.Array

EPS: float = 1e-12
_H_MAT: NDArray[np.complex128] = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Classical helpers
# ---------------------------------------------------------------------------


def fwht(values: Any) -> Any:
    """Compute the unnormalized 1-D Fast Walsh-Hadamard Transform (NumPy or JAX)."""
    xp = np if isinstance(values, np.ndarray) else jnp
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
    return (np.frexp(idx & -idx)[1] - 1).astype(np.int32)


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


def reduce_controls(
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
    gates_cx, diag = _dec_ucg_cz_rec(U)
    # Convert CZ entanglers to CNOTs by folding Hadamards into the adjacent 1-qubit gates.
    gates_cx[:-1] = _H_MAT @ gates_cx[:-1]
    gates_cx[1:] = gates_cx[1:] @ _H_MAT

    u3_params, total_gphase = u2_to_u3(gates_cx)
    return u3_params, total_gphase, diag


# ---------------------------------------------------------------------------
# Mode-agnostic @custom_control quantum kernels (static + Jasp)
# ---------------------------------------------------------------------------


# FABLE-style UCR angle thresholding & CNOT parity cancellation: https://arxiv.org/abs/2205.00081
def _ucr_cx_schedule(
    kept_idx: NDArray[np.int64],
    ctrl_map: NDArray[np.int32],
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    r"""Return the (collapsed) CNOT schedule between the kept Gray-code UCR rotations.

    The exact UCR circuit (see :func:`apply_ucr`) is ``R(a_0) CX R(a_1) CX ... R(a_{m-1}) CX``
    with ``m = 2**k``, where the CNOT after step ``t - 1`` is controlled on bit ``ctz(t)`` (the
    ruler sequence) and all CNOTs share the target. Two facts make the schedule cheap to compute:

    - CNOTs on a common target commute and are self-inverse, so any run of them is fully
      described by a **bitmask** of the controls applied an odd number of times.
    - The accumulated mask before step ``t`` is the Gray code ``g(t) = t ^ (t >> 1)``
      (XOR of the ruler bits ``ctz(1), ..., ctz(t)``).

    Hence, when only the steps ``kept_idx = [t_0, ..., t_{r-1}]`` survive (FABLE thresholding),
    the CNOTs that remain between two consecutive kept rotations are just the bits of
    ``g(t_{i-1}) ^ g(t_i)``. Padding with mask ``0`` on both ends yields the leading segment
    ``g(t_0)`` and the closing segment ``g(t_{r-1})``, which returns the target to mask ``0``.
    With all steps kept (``kept_idx = arange(m)``) every segment is a single ruler CNOT and the
    exact ladder is reproduced.

    Parameters
    ----------
    kept_idx : NDArray[np.int64]
        Sorted Gray-code step indices ``t`` whose rotations are kept, shape ``(r,)``.
    ctrl_map : NDArray[np.int32]
        Physical qubit index of control bit ``b`` (little-endian), shape ``(k,)``.

    Returns
    -------
    ctrls : NDArray[np.int32]
        Flattened CNOT control qubit indices of all ``r + 1`` segments, in application order.
    cx_offsets : NDArray[np.int32]
        Segment boundaries, shape ``(r + 2,)``: ``ctrls[cx_offsets[i]:cx_offsets[i + 1]]`` are the
        CNOTs applied *before* the ``i``-th kept rotation for ``i < r``, and
        ``ctrls[cx_offsets[r]:cx_offsets[r + 1]]`` are the closing CNOTs.

    Examples
    --------
    ``k = 2`` with controls on qubits ``[10, 11]``. Exact ladder
    ``R(a0) CX(10) R(a1) CX(11) R(a2) CX(10) R(a3) CX(11)``:

    >>> c, o = _ucr_cx_schedule(np.arange(4), np.array([10, 11]))
    >>> c.tolist(), o.tolist()
    ([10, 11, 10, 11], [0, 0, 1, 2, 3, 4])

    Dropping steps 1 and 2: ``g(0) ^ g(3) = 0b00 ^ 0b10``, so the ``CX(10)`` pair cancels and the
    circuit collapses to ``R(a0) CX(11) R(a3) CX(11)``:

    >>> c, o = _ucr_cx_schedule(np.array([0, 3]), np.array([10, 11]))
    >>> c.tolist(), o.tolist()
    ([11, 11], [0, 0, 1, 2])

    """
    # Accumulated CNOT mask before each kept rotation, padded with the empty mask on both ends.
    gray = kept_idx ^ (kept_idx >> 1)
    padded = np.concatenate(([0], gray, [0]))
    # masks[i]: CNOTs needed to go from the mask of kept step i - 1 to that of kept step i
    # (masks[0] = leading segment, masks[r] = closing segment).
    masks = padded[:-1] ^ padded[1:]

    # Expand masks to a (r + 1, k) 0/1 matrix: bits[i, b] == 1 iff segment i has a CNOT on bit b.
    bits = (masks[:, None] >> np.arange(len(ctrl_map))) & 1
    # Row-major boolean selection flattens segments in order (controls ascending within a segment).
    ctrls = np.broadcast_to(ctrl_map, bits.shape)[bits.astype(bool)]
    # Segment i spans ctrls[cx_offsets[i]:cx_offsets[i + 1]] (one entry per set bit).
    cx_offsets = np.concatenate(([0], np.cumsum(bits.sum(axis=1))))
    return ctrls, cx_offsets.astype(np.int32)


def _make_ucr_kernel(gate_fn: Callable[[Any, Qubit], Any]) -> Any:
    """Create a mode-agnostic ``@custom_control`` closed-parity UCR kernel (exact or FABLE-compressed)."""

    @custom_control
    def _ucr_kernel(  # noqa: PLR0913, PLR0917
        qv: QuantumVariable,
        angles: _FloatArray,
        ctrls: _IntArray,
        cx_offsets: _IntArray,
        target_idx: int,
        ctrl: Qubit | None = None,
    ) -> None:
        r = int(angles.shape[0])
        target = qv[target_idx]

        def _cx_segment(i: Any) -> None:
            # CNOTs within a segment share the target and commute, so their order is irrelevant
            # (this also makes each segment self-inverse, which the controlled path relies on).
            start = cx_offsets[i]
            for j in jrange(cx_offsets[i + 1] - start):  # pyright: ignore[reportOptionalOperand]
                cx(qv[ctrls[start + j]], target)  # pyright: ignore[reportOperatorIssue]

        def _forward(scale: float) -> None:
            for i in jrange(r):
                _cx_segment(i)
                gate_fn(scale * angles[i], target)

        if ctrl is None:
            _forward(1.0)
            _cx_segment(r)  # closing segment restores the CNOT parity
            return

        # Controlled path: F -> cx(ctrl, target) -> F† -> cx(ctrl, target) (0 T-gates).
        _forward(0.5)
        cx(ctrl, target)

        with invert():
            _forward(0.5)

        cx(ctrl, target)

    return _ucr_kernel


_UCR_KERNELS: dict[Any, Any] = {ry: _make_ucr_kernel(ry), rz: _make_ucr_kernel(rz)}


# https://arxiv.org/pdf/quant-ph/0410066
@custom_control
def _ucg_kernel(
    qv: QuantumVariable,
    u3_params: _FloatArray,
    ctrl_indices: _IntArray,
    target_idx: int,
    ctrl: Qubit | None = None,
) -> None:
    """Apply ``UCGate`` up-to-diagonal (``m - 1`` CNOTs uncontrolled, 1 Toffoli when controlled)."""
    m = int(u3_params.shape[0])
    target = qv[target_idx]

    def _gate(t: Any) -> None:
        if ctrl is None:
            u3(u3_params[t, 0], u3_params[t, 1], u3_params[t, 2], target)
        else:
            with control(ctrl):
                u3(u3_params[t, 0], u3_params[t, 1], u3_params[t, 2], target)

    def _steps(lo: int, n: int) -> None:
        for offset in jrange(n):
            t = lo + offset  # pyright: ignore[reportOperatorIssue]
            _gate(t)
            cx(qv[ctrl_indices[t]], target)

    if ctrl is None:
        _steps(0, m - 1)
        _gate(m - 1)
        return

    # Controlled path: every control except the top one appears an even number of times in the
    # ruler sequence, so those CNOTs cancel when ctrl=0; only the 1-qubit gates and the single
    # top-bit CNOT at the midpoint need to be controlled.
    mid_pos = m // 2 - 1
    _steps(0, mid_pos)
    _gate(mid_pos)
    mcx([ctrl, qv[ctrl_indices[mid_pos]]], target)
    _steps(mid_pos + 1, (m - 2) - mid_pos)
    _gate(m - 1)


def apply_ucr(  # noqa: PLR0913, PLR0917
    qv: QuantumVariable,
    angles: _FloatArray,
    ctrl_qubit_indices: list[int],
    target_idx: int,
    gate_fn: Callable[[Any, Qubit], Any],
    threshold: float = 0.0,
) -> None:
    r"""Apply a uniformly controlled ``ry`` or ``rz`` rotation (with optional FABLE compression).

    Realizes :math:`\sum_j \ket{j}\bra{j} \otimes R(\theta_j)` as an alternating chain of
    single-axis rotations :math:`R(a_t)` on the target and CNOTs (target fixed, controls from
    ``ctrl_qubit_indices``):

    - For a fixed control state :math:`\ket{j}`, each CNOT acts on the target as :math:`X^{j_b}`, and
      :math:`X R(\alpha) X = R(-\alpha)`. If the set of CNOT controls applied (an odd number of times)
      before step :math:`t` is the bitmask :math:`s_t`, the step contributes
      :math:`(-1)^{s_t \cdot j} a_t` with the bitwise dot product
      :math:`s_t \cdot j = \mathrm{popcount}(s_t \,\&\, j)`; since all rotations share one axis, the
      effective angle is :math:`\theta_j = \sum_t (-1)^{s_t \cdot j} a_t`.
    - Visiting every mask :math:`s` once, this is :math:`\theta = H w` with :math:`H` the
      (unnormalized) Walsh-Hadamard matrix and :math:`w_s` the angle used at mask :math:`s`. As
      :math:`H^2 = 2^k I`, the required angles are the Walsh coefficients :math:`w = H\theta / 2^k`.
    - Ordering the masks by the Gray code :math:`s_t = g(t) = t \oplus (t \gg 1)` makes consecutive
      masks differ in exactly one bit (``ctz(t)``), so one CNOT per step suffices, plus one
      closing CNOT on the top control since :math:`g(2^k - 1) = 2^{k-1}`: :math:`2^k` CNOTs total.

    Example (``k = 2``): ``R(w_00) CX(c0) R(w_01) CX(c1) R(w_11) CX(c0) R(w_10) CX(c1)``.

    With ``threshold > 0`` (concrete angles only), Walsh coefficients with
    :math:`|w_s| \le` ``threshold`` are dropped and the CNOTs between the surviving steps collapse
    to :math:`g(t_a) \oplus g(t_b)` (see :func:`_ucr_cx_schedule`).
    """
    is_concrete = isinstance(angles, np.ndarray)
    k = len(ctrl_qubit_indices)
    if k == 0:
        angle = angles[0]
        if is_concrete and abs(float(angle)) <= max(EPS, threshold):
            return
        gate_fn(float(angle) if is_concrete else angle, qv[target_idx])
        return

    m = 1 << k
    # Walsh coefficients w = H @ theta / m: walsh[s] is the rotation angle to apply while the
    # accumulated CNOT mask on the target is s (sign pattern (-1)^(popcount(s & j)) on control state j).
    walsh = fwht(angles) / float(m)

    # Visit the masks in Gray-code order g(t) = t ^ (t >> 1): consecutive masks differ in one bit,
    # so a single CNOT (on control ctz(t)) moves from step t - 1 to step t.
    gray = np.arange(m, dtype=np.int64)
    gray ^= gray >> 1
    gray_angles = walsh[gray]  # gray_angles[t] = angle of the t-th rotation in the circuit

    # FABLE compression (concrete angles only): drop near-zero Gray-code angles.
    if is_concrete and threshold > 0.0:
        kept_idx = np.flatnonzero(np.abs(gray_angles) > threshold)
        if kept_idx.size == 0:
            return
    else:
        kept_idx = np.arange(m)

    ucr_angles = gray_angles[kept_idx]
    ucr_ctrls, ucr_offsets = _ucr_cx_schedule(kept_idx, np.asarray(ctrl_qubit_indices, dtype=np.int32))

    if ucr_ctrls.size == 0:
        # All CNOTs cancelled (only reachable with compression): merge into one rotation.
        total = float(np.sum(ucr_angles))
        if abs(total) > EPS:
            gate_fn(total, qv[target_idx])
        return

    # Keep index tables as NumPy arrays outside tracing to avoid per-iteration JAX dispatch overhead.
    xp: Any = jnp if check_for_tracing_mode() else np
    if is_concrete:
        ucr_angles = xp.asarray(ucr_angles, dtype=xp.float64)
    _UCR_KERNELS[gate_fn](qv, ucr_angles, xp.asarray(ucr_ctrls), xp.asarray(ucr_offsets), target_idx)


def apply_ucg(
    qv: QuantumVariable,
    u3_params: NDArray[np.float64],
    ctrl_qubit_indices: list[int],
    target_idx: int,
) -> None:
    """Apply a concrete decomposed ``UCGate`` up-to-diagonal onto ``qv[target_idx]``."""
    k = len(ctrl_qubit_indices)
    if k == 0:
        # Target is still in |0> when a 0-control layer runs, so lambda has no effect.
        th, ph = float(u3_params[0, 0]), float(u3_params[0, 1])
        if abs(th) <= EPS:
            return
        if abs(ph) <= EPS:
            ry(th, qv[target_idx])
        else:
            u3(th, ph, 0.0, qv[target_idx])
        return

    # Keep index tables as NumPy arrays outside tracing to avoid per-iteration JAX dispatch overhead.
    xp: Any = jnp if check_for_tracing_mode() else np
    ctrl_map = np.asarray(ctrl_qubit_indices, dtype=np.int32)
    ctrl_indices = xp.asarray(ctrl_map[ruler_control_bits(k)], dtype=xp.int32)
    _ucg_kernel(qv, u3_params, ctrl_indices, target_idx)
