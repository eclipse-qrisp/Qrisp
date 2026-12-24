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

r"""Uniformly controlled single-axis rotation (``UCR``) synthesis.

Implements :math:`\mathrm{UCR}_a(\theta) = \sum_{j=0}^{2^k - 1} \ket{j}\bra{j}
\otimes R_a(\theta_j)` for a fixed rotation gate (``ry`` or ``rz``) via a
Walsh-Hadamard transform and Gray-code CNOT ladder (:math:`2^k` CNOTs), with
optional FABLE-style thresholding and CNOT parity cancellation
(`Camps & Van Beeumen, 2022 <https://arxiv.org/abs/2205.00081>`_).

Supports both concrete NumPy and traced JAX angle arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from qrisp.alg_primitives.state_preparation._helpers import EPS
from qrisp.core.gate_application_functions import cx
from qrisp.environments import custom_control, invert
from qrisp.jasp import check_for_tracing_mode, jrange

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable

    _FloatArray = NDArray[np.float64] | jax.Array
    _IntArray = NDArray[np.int32] | jax.Array


class _UCRSchedule(NamedTuple):
    """Gray-code UCR angles and collapsed CNOT schedule."""

    angles: _FloatArray
    ctrls: _IntArray
    cx_offsets: _IntArray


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
        u, v = x[:, 0, :], x[:, 1, :]
        x = xp.stack([u + v, u - v], axis=1)
        h *= 2
    return x.reshape(n)


def _ucr_cx_schedule(
    kept_idx: NDArray[np.int64],
    ctrl_map: NDArray[np.int32],
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Return flattened ``(ctrls, cx_offsets)`` for the kept Gray-code steps.

    Consecutive kept steps ``t_{i-1}`` and ``t_i`` are connected by the CNOTs
    whose bits are set in ``g(t_{i-1}) ^ g(t_i)`` (with ``g(t) = t ^ (t >> 1)``),
    padded with ``0`` on both ends so the closing segment restores parity.
    """
    gray = kept_idx ^ (kept_idx >> 1)
    padded = np.concatenate(([0], gray, [0]))
    masks = padded[:-1] ^ padded[1:]

    bits = (masks[:, None] >> np.arange(len(ctrl_map))) & 1
    ctrls = np.broadcast_to(ctrl_map, bits.shape)[bits.astype(bool)]
    cx_offsets = np.concatenate(([0], np.cumsum(bits.sum(axis=1)))).astype(np.int32)
    return ctrls, cx_offsets


def _build_ucr_schedule(
    angles: _FloatArray,
    ctrl_qubit_indices: list[int],
    is_concrete: bool,
    threshold: float,
) -> _UCRSchedule | None:
    """Compute Walsh/Gray-code angles and CNOT schedule, or ``None`` if all are dropped."""
    m = 1 << len(ctrl_qubit_indices)
    walsh = fwht(angles) / float(m)

    gray = np.arange(m, dtype=np.int64)
    gray ^= gray >> 1
    gray_angles = walsh[gray]

    if is_concrete and threshold > 0.0:
        kept_idx = np.flatnonzero(np.abs(gray_angles) > threshold)
        if kept_idx.size == 0:
            return None
    else:
        kept_idx = np.arange(m)

    ucr_angles = gray_angles[kept_idx]
    ucr_ctrls, ucr_offsets = _ucr_cx_schedule(kept_idx, np.asarray(ctrl_qubit_indices, dtype=np.int32))
    return _UCRSchedule(ucr_angles, ucr_ctrls, ucr_offsets)


# ---------------------------------------------------------------------------
# Mode-agnostic @custom_control kernel (static + Jasp)
# ---------------------------------------------------------------------------


@custom_control
def _ucr_kernel(
    gate_fn: Callable[[Any, Qubit], Any],
    qv: QuantumVariable,
    schedule: _UCRSchedule,
    target: Qubit,
    ctrl: Qubit | None = None,
) -> None:
    """Apply a closed-parity UCR with no Toffolis when controlled."""
    r = int(schedule.angles.shape[0])

    def _cx_segment(i: Any) -> None:
        # CNOTs within a segment share the target and commute, so order is irrelevant
        # (and each segment is self-inverse, which invert(_forward) relies on).
        start = schedule.cx_offsets[i]
        for j in jrange(schedule.cx_offsets[i + 1] - start):  # pyright: ignore[reportOptionalOperand]
            cx(qv[schedule.ctrls[start + j]], target)  # pyright: ignore[reportOperatorIssue]

    def _forward(scale: float) -> None:
        for i in jrange(r):
            _cx_segment(i)
            gate_fn(scale * schedule.angles[i], target)

    if ctrl is None:
        _forward(1.0)
        _cx_segment(r)  # closing segment restores the CNOT parity
        return

    # Controlled path: F(0.5) -> cx(ctrl, target) -> F†(0.5) -> cx(ctrl, target).
    _forward(0.5)
    cx(ctrl, target)
    with invert():
        _forward(0.5)
    cx(ctrl, target)


def apply_ucr(  # noqa: PLR0913, PLR0917
    qv: QuantumVariable,
    angles: _FloatArray,
    ctrl_qubit_indices: list[int],
    target_idx: int,
    gate_fn: Callable[[Any, Qubit], Any],
    threshold: float = 0.0,
) -> None:
    """Apply a uniformly controlled ``ry`` or ``rz`` rotation (with optional FABLE compression)."""
    is_concrete = isinstance(angles, np.ndarray)
    target = qv[target_idx]
    if not ctrl_qubit_indices:
        angle = angles[0]
        if is_concrete and abs(float(angle)) <= max(EPS, threshold):
            return
        gate_fn(float(angle) if is_concrete else angle, target)
        return

    schedule = _build_ucr_schedule(angles, ctrl_qubit_indices, is_concrete, threshold)
    if schedule is None:
        return

    if schedule.ctrls.shape[0] == 0:
        # All CNOTs cancelled (only reachable with compression): merge into one rotation.
        total = float(np.sum(schedule.angles))
        if abs(total) > EPS:
            gate_fn(total, target)
        return

    # Keep index tables as NumPy arrays outside tracing to avoid per-iteration JAX dispatch overhead.
    xp: Any = jnp if check_for_tracing_mode() else np
    xp_schedule = _UCRSchedule(
        xp.asarray(schedule.angles, dtype=xp.float64) if is_concrete else schedule.angles,
        xp.asarray(schedule.ctrls),
        xp.asarray(schedule.cx_offsets),
    )
    _ucr_kernel(gate_fn, qv, xp_schedule, target)
