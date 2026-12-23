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

"""Native quantum state preparation via Möttönen et al. (2004).

Synthesizes normalized statevectors using uniformly controlled ``ry`` (and for
general complex states, ``rz``) rotations, with 0 ancillas:

- **Inputs:** Concrete ``np.ndarray`` inputs synthesized AOT in NumPy with zero
  runtime math ops in Jaspr; traced ``jax.Array`` inputs synthesized via
  branchless flat Möttönen in JAX (Jaspr size ``O(n^2)``).
- **CNOTs:** At most ``2**n - 2`` for real (or uniform-phase) states and
  ``2 * (2**n - 2)`` for general complex states.
- **Controlled:** Uses no Toffolis (only CNOTs and controlled single-qubit
  rotations).
- **Optimizations:** Uniform-phase factoring, don't-care propagation, redundant
  control elimination, and optional FABLE-style Walsh thresholding
  (``threshold > 0`` on concrete inputs).

Reference: https://arxiv.org/abs/quant-ph/0407010
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from qrisp.alg_primitives.state_preparation.ucg_synthesis import (
    EPS,
    apply_ucr,
    reduce_controls,
)
from qrisp.core.gate_application_functions import gphase, ry, rz

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import jax

    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable
    from qrisp.typing import NDArrayLike

    _FloatArray = NDArray[np.float64] | jax.Array
    _BoolArray = NDArray[np.bool_] | jax.Array


def _emit_gphase(phase: float, qubit: Qubit) -> None:
    """Wrap a concrete global phase to ``(-pi, pi]`` and emit ``gphase`` if non-negligible."""
    gp_w = float(((phase + np.pi) % (2.0 * np.pi)) - np.pi)
    if abs(gp_w) > EPS:
        gphase(gp_w, qubit)


def extract_uniform_phase_real(
    arr: NDArray[Any],
) -> tuple[NDArray[np.float64] | None, float]:
    """If ``arr == exp(i * phase) * real_vec`` up to ``EPS``, return ``(real_vec, phase)``."""
    max_idx = int(np.argmax(np.abs(arr)))
    tol = EPS * float(np.abs(arr[max_idx]))
    for phase in (0.0, float(np.angle(arr[max_idx]))):
        rotated = arr if phase == 0.0 else arr * np.exp(-1j * phase)
        if np.all(np.abs(rotated.imag) <= tol):
            return rotated.real.astype(np.float64, copy=False), phase
    return None, 0.0


def _emit_ucr_layers(  # noqa: PLR0913, PLR0917
    qv: QuantumVariable,
    layer_angles: Sequence[_FloatArray],
    layer_active: Sequence[_BoolArray],
    qmap: list[int],
    gate_fn: Callable[[Any, Qubit], Any],
    is_concrete: bool,
    threshold: float,
) -> None:
    """Emit UCR layers top-down (MSB -> LSB), dropping redundant controls for concrete inputs."""
    n = len(qmap)
    for layer_idx in range(n):
        target_bit = n - 1 - layer_idx
        ctrls = qmap[target_bit + 1 :]
        angles = layer_angles[layer_idx]
        if is_concrete:
            angles, ctrls = reduce_controls(angles, layer_active[layer_idx], ctrls)
        apply_ucr(qv, angles, ctrls, qmap[target_bit], gate_fn, threshold=threshold)


# https://arxiv.org/abs/quant-ph/0407010
def _prepare_real(
    qv: QuantumVariable,
    vec: Any,
    qmap: list[int],
    threshold: float = 0.0,
) -> None:
    r"""Synthesize a real statevector using Möttönen uniformly controlled ``ry`` rotations.

    Works in two passes (at most ``2**n - 2`` CNOTs):

    1. **Compute angles bottom-up:** Repeatedly pair adjacent amplitudes
       ``(a, b)``. Each pair defines an ``ry`` rotation angle
       ``2 * atan2(b, a)`` that splits their combined weight ``hypot(a, b)``
       into ``a`` and ``b``. Replace the vector with the pair norms and repeat
       until one scalar remains. Signs are captured at the bottom layer, so
       higher layers only see non-negative norms.
    2. **Emit gates top-down:** Starting from the most-significant qubit, apply
       each layer's angles conditioned on all previously prepared qubits. For
       concrete NumPy inputs, unused or constant controls are dropped first,
       and when ``threshold > 0`` small Walsh-Hadamard angles are dropped with
       FABLE-style adjacent CNOT parity cancellation.
    """
    is_concrete = isinstance(vec, np.ndarray)
    xp = np if is_concrete else jnp
    n = len(qmap)
    curr = xp.asarray(vec, dtype=xp.float64)

    # 1. Bottom-up pass (LSB -> MSB): build a binary tree of subvector norms and RY angles.
    layer_angles: list[_FloatArray] = []
    layer_active: list[_BoolArray] = []
    for _ in range(n):
        a, b = curr[0::2], curr[1::2]
        curr = xp.hypot(a, b)
        active = curr > EPS
        layer_angles.append(xp.where(active, 2.0 * xp.arctan2(b, a), 0.0))
        layer_active.append(active)

    # 2. Top-down pass (MSB -> LSB): prepare each qubit conditioned on higher bits.
    _emit_ucr_layers(qv, layer_angles[::-1], layer_active[::-1], qmap, ry, is_concrete, threshold)


# https://arxiv.org/abs/quant-ph/0407010
def _prepare_complex(
    qv: QuantumVariable,
    vec: Any,
    qmap: list[int],
    threshold: float = 0.0,
) -> None:
    r"""Synthesize a complex statevector via flat Möttönen (``ry`` then ``rz``).

    Works in two stages (at most ``2 * (2**n - 2)`` CNOTs):

    1. **Magnitudes:** Prepare the non-negative amplitudes ``|vec|`` using
       :func:`_prepare_real`.
    2. **Phases:** Extract each entry's phase (zeroed where ``|vec| <= EPS``)
       and build a bottom-up binary tree: each adjacent pair ``(p0, p1)`` gives
       an ``rz`` angle ``p1 - p0`` and passes its average ``(p0 + p1) / 2`` up
       the tree. Emit the ``rz`` layers top-down, then apply the final scalar
       average as the global phase.
    """
    is_concrete = isinstance(vec, np.ndarray)
    xp = np if is_concrete else jnp
    n = len(qmap)
    state = xp.asarray(vec, dtype=xp.complex128)

    # 1. Prepare non-negative magnitudes via Möttönen UCR_y tree.
    amps = xp.abs(state)
    _prepare_real(qv, amps, qmap, threshold=threshold)

    # 2. Bottom-up phase tree (LSB -> MSB): pair differences for UCR_z, means upward.
    curr = xp.where(amps > EPS, xp.angle(state), 0.0)
    if is_concrete and threshold > 0.0:
        # Unwrap 2*pi branch-cut jumps so smooth phases stay smooth in the Walsh basis.
        curr = np.unwrap(curr)
    curr_active = amps > EPS
    layer_deltas: list[_FloatArray] = []
    layer_active: list[_BoolArray] = []
    for _ in range(n):
        a, b = curr[0::2], curr[1::2]
        layer_deltas.append(b - a)
        curr = 0.5 * (a + b)
        curr_active = curr_active[0::2] | curr_active[1::2]
        layer_active.append(curr_active)

    # 3. Top-down phase emission (MSB -> LSB) plus exact global phase.
    _emit_ucr_layers(qv, layer_deltas[::-1], layer_active[::-1], qmap, rz, is_concrete, threshold)

    if is_concrete:
        _emit_gphase(float(curr[0]), qv[qmap[0]])
    else:
        gphase(curr[0], qv[qmap[0]])


def prepare_mottonen(
    qv: QuantumVariable,
    target_array: NDArrayLike,
    reversed: bool = False,
    threshold: float = 0.0,
) -> None:
    r"""Prepare a validated, normalized state on ``qv`` using Möttönen synthesis.

    Intended to be called through :func:`qrisp.prepare`. Uses uniformly
    controlled ``ry`` rotations for real (or uniform-phase) states, and
    ``ry`` + ``rz`` for general complex states. Always uses 0 ancillas.

    Parameters
    ----------
    qv : QuantumVariable
        Quantum variable to prepare (assumed to start in :math:`\ket{0}^{\otimes n}`).
    target_array : NDArrayLike
        Validated, normalized 1-D target amplitude vector of length :math:`2^n`
        (``np.ndarray`` for concrete AOT synthesis, or traced ``jax.Array``).
    reversed : bool, optional
        If ``True``, uses big-endian ordering (bit-reversed relative to Qrisp's
        default little-endian convention). Default is ``False``.
    threshold : float, optional
        Approximation threshold for reducing gate count on concrete inputs.
        Internal Walsh-Hadamard angles with magnitude ``<= threshold`` are
        omitted and adjacent CNOTs are cancelled by parity. Default is ``0.0``.

    """
    n = int(target_array.shape[0]).bit_length() - 1
    qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))

    if not isinstance(target_array, np.ndarray):
        if threshold > 0.0:
            raise ValueError("threshold > 0 is only supported for concrete statevectors.")
        if jnp.isrealobj(target_array):
            _prepare_real(qv, target_array, qmap)
        else:
            _prepare_complex(qv, target_array, qmap)
        return

    real_vec, global_phase = extract_uniform_phase_real(target_array)
    if real_vec is not None:
        _prepare_real(qv, real_vec, qmap, threshold=threshold)
        _emit_gphase(global_phase, qv[qmap[0]])
    else:
        _prepare_complex(qv, target_array, qmap, threshold=threshold)
