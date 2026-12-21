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

"""Native quantum state preparation via Möttönen (real/traced) and Iten et al. (concrete complex).

Called via :func:`qrisp.prepare` (which validates, normalizes, and coerces
concrete inputs — including concrete ``jax.Array``s — to ``np.ndarray``):

- Concrete ``np.ndarray`` inputs run AOT in NumPy with zero runtime math ops in
  the Jaspr, plus uniform-phase factoring, phase canonicalization, don't-care
  propagation, and redundant control elimination: real states use Möttönen
  ``UCR_y`` (at most ``2**n - 2`` CNOTs, 0 controlled T-gates) and complex
  states use Iten et al. ``UCGate`` up-to-diagonal (at most ``2**n - n - 1``
  CNOTs, ``O(n)`` controlled T-gates).
- Traced ``jax.Array`` inputs run branchless flat Möttönen synthesis in JAX
  using ``jrange`` and dynamic qubit indexing ``qv[ctrl_idx[t]]`` (``UCR_y``
  for real, ``UCR_y`` + ``UCR_z`` for complex), keeping Jaspr size ``O(n^2)``
  and controlled T-gate count at 0.
- All paths use 0 ancillas and preserve the exact analytical global phase.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from qrisp.alg_primitives.state_preparation.ucg_synthesis import (
    EPS,
    apply_ucg,
    apply_ucr,
    decompose_ucg,
    reduce_controls_np,
)
from qrisp.core.gate_application_functions import gphase, ry, rz

if TYPE_CHECKING:
    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable
    from qrisp.typing import NDArrayLike


def _emit_gphase(phase: float, qubit: Qubit) -> None:
    """Wrap a concrete global phase to ``(-pi, pi]`` and emit ``gphase`` if non-negligible."""
    gp_w = float(((phase + np.pi) % (2.0 * np.pi)) - np.pi)
    if abs(gp_w) > EPS:
        gphase(gp_w, qubit)


def _extract_uniform_phase_real(
    arr: NDArray[Any],
) -> tuple[NDArray[np.float64] | None, float]:
    """If ``arr == exp(i * phase) * real_vec`` up to ``EPS``, return ``(real_vec, phase)``."""
    max_idx = int(np.argmax(np.abs(arr)))
    max_abs = float(np.abs(arr[max_idx]))
    if float(np.max(np.abs(np.imag(arr)))) <= EPS * max_abs:
        return np.real(arr).astype(np.float64, copy=False), 0.0
    phase = float(np.angle(arr[max_idx]))
    rotated = arr * np.exp(-1j * phase)
    if float(np.max(np.abs(np.imag(rotated)))) <= EPS * max_abs:
        return np.real(rotated).astype(np.float64, copy=False), phase
    return None, 0.0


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
    is_np = isinstance(vec, np.ndarray)
    xp = np if is_np else jnp
    n = len(qmap)
    curr = xp.asarray(vec, dtype=xp.float64)

    # 1. Bottom-up pass (LSB -> MSB): build a binary tree of subvector norms and RY angles.
    layer_angles: list[Any] = [None] * n
    layer_active: list[Any] = [None] * n
    for layer_idx in range(n - 1, -1, -1):
        pairs = curr.reshape(-1, 2)
        norms = xp.hypot(pairs[:, 0], pairs[:, 1])
        active = norms > EPS
        layer_angles[layer_idx] = xp.where(active, 2.0 * xp.arctan2(pairs[:, 1], pairs[:, 0]), 0.0)
        layer_active[layer_idx] = active
        curr = norms

    # 2. Top-down pass (MSB -> LSB): prepare each qubit conditioned on higher bits.
    for layer_idx in range(n):
        target_bit = n - 1 - layer_idx
        ctrls = qmap[target_bit + 1 :]
        angles = layer_angles[layer_idx]
        if is_np:
            angles, ctrls = reduce_controls_np(angles, layer_active[layer_idx], ctrls)
        apply_ucr(qv, angles, ctrls, qmap[target_bit], ry, threshold=threshold)


# https://arxiv.org/abs/quant-ph/0407010
def _prepare_complex_mottonen(
    qv: QuantumVariable,
    vec: Any,
    qmap: list[int],
    threshold: float = 0.0,
) -> None:
    r"""Synthesize a complex statevector via flat Möttönen (``ry`` then ``rz``).

    Used for traced JAX inputs (keeping Jaspr size ``O(n^2)`` and controlled
    T-gates at 0) and for concrete complex inputs with FABLE-style Walsh
    compression (``threshold > 0``).

    Works in two stages (at most ``2 * (2**n - 2)`` CNOTs):

    1. **Magnitudes:** Prepare the non-negative amplitudes ``|vec|`` using
       :func:`_prepare_real`.
    2. **Phases:** Extract each entry's phase (zeroed where ``|vec| <= EPS``)
       and build a bottom-up binary tree: each adjacent pair ``(p0, p1)`` gives
       an ``rz`` angle ``p1 - p0`` and passes its average ``(p0 + p1) / 2`` up
       the tree. Emit the ``rz`` layers top-down, then apply the final scalar
       average as the global phase.
    """
    is_np = isinstance(vec, np.ndarray)
    xp = np if is_np else jnp
    n = len(qmap)
    state = xp.asarray(vec, dtype=xp.complex128)

    # 1. Prepare non-negative magnitudes via Möttönen UCR_y tree.
    amps = xp.abs(state)
    _prepare_real(qv, amps, qmap, threshold=threshold)

    # 2. Bottom-up phase tree (LSB -> MSB): pair differences for UCR_z, means upward.
    curr = xp.where(amps > EPS, xp.angle(state), 0.0)
    if is_np and threshold > 0.0:
        # Unwrap 2*pi branch-cut jumps so smooth phases stay smooth in the Walsh basis.
        curr = np.unwrap(curr)
    curr_active = amps > EPS
    layer_deltas: list[Any] = [None] * n
    layer_active: list[Any] = [None] * n
    for layer_idx in range(n - 1, -1, -1):
        pairs = curr.reshape(-1, 2)
        layer_deltas[layer_idx] = pairs[:, 1] - pairs[:, 0]
        curr = 0.5 * (pairs[:, 0] + pairs[:, 1])
        act_pairs = curr_active.reshape(-1, 2)
        layer_active[layer_idx] = act_pairs[:, 0] | act_pairs[:, 1]
        curr_active = layer_active[layer_idx]

    # 3. Top-down phase emission (MSB -> LSB) plus exact global phase.
    for layer_idx in range(n):
        target_bit = n - 1 - layer_idx
        ctrls = qmap[target_bit + 1 :]
        deltas = layer_deltas[layer_idx]
        if is_np:
            deltas, ctrls = reduce_controls_np(deltas, layer_active[layer_idx], ctrls)
        apply_ucr(qv, deltas, ctrls, qmap[target_bit], rz, threshold=threshold)

    if is_np:
        _emit_gphase(float(curr[0]), qv[qmap[0]])
    else:
        gphase(curr[0], qv[qmap[0]])


def _build_pair_unitaries(
    state: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.bool_], NDArray[np.complex128]]:
    """Build phase-canonicalized 2x2 preparation unitaries for adjacent amplitude pairs."""
    pairs = state.reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    abs_a, abs_b = np.abs(a), np.abs(b)
    r = np.hypot(abs_a, abs_b)
    active = r > EPS
    safe_r = np.where(active, r, 1.0)

    # Factor out each pair's common phase into the parent amplitude so separable
    # product states produce identical 2x2 unitaries across controls.
    pair_phase = np.where(abs_a > EPS, np.angle(a), np.where(abs_b > EPS, np.angle(b), 0.0))
    phase_factor = np.exp(1j * pair_phase)
    a_c = a * np.conj(phase_factor)
    b_c = b * np.conj(phase_factor)

    u00 = np.where(active, a_c / safe_r, 1.0 + 0.0j)
    u10 = np.where(active, b_c / safe_r, 0.0 + 0.0j)
    u01 = np.where(active, -np.conj(b_c) / safe_r, 0.0 + 0.0j)
    u11 = np.where(active, np.conj(a_c) / safe_r, 1.0 + 0.0j)
    U = np.stack([np.stack([u00, u01], axis=-1), np.stack([u10, u11], axis=-1)], axis=-2)
    return U, active, r * phase_factor


def _expand_diag_np(
    diag_red: NDArray[np.complex128],
    kept_ctrls: list[int],
    full_ctrls: list[int],
) -> NDArray[np.complex128]:
    """Broadcast a reduced diagonal back to the full ``2**len(full_ctrls)`` control space."""
    if len(kept_ctrls) == len(full_ctrls):
        return diag_red
    kept_set = set(kept_ctrls)
    out = diag_red
    for b, c in enumerate(full_ctrls):
        if c not in kept_set:
            stride = 1 << b
            out = np.repeat(out.reshape(-1, stride), 2, axis=0).reshape(-1)
    return out


# https://arxiv.org/pdf/1501.06911
def _prepare_complex(
    qv: QuantumVariable,
    vec: NDArray[np.complex128],
    qmap: list[int],
) -> None:
    r"""Synthesize a concrete complex statevector via Iten et al. (2016) (``<= 2**n - n - 1`` CNOTs).

    Instead of preparing magnitudes and phases in two separate passes, each
    layer prepares both at once using a single uniformly controlled 2x2 gate:

    1. **Decompose bottom-up:** For each qubit from LSB to MSB, group adjacent
       amplitude pairs ``(a, b)`` into 2x2 unitaries that map ``|0>`` to the
       normalized pair, moving each pair's common phase into the parent vector.
       Drop any redundant controls, then decompose the layer into a CNOT ladder
       *up to a trailing diagonal*. Because the target qubit starts in ``|0>``,
       that diagonal simply multiplies the parent amplitudes for the next layer
       at zero gate cost. After the last qubit, the remaining scalar's angle
       gives the leftover global phase.
    2. **Emit gates top-down:** Apply the saved layers in reverse order (MSB to
       LSB), followed by the accumulated global phase.
    """
    n = len(qmap)
    state = np.asarray(vec, dtype=np.complex128)

    layers: list[tuple[int, list[int], NDArray[np.float64]]] = []
    total_gphase = 0.0

    for j in range(n):
        U, active, parent_amp = _build_pair_unitaries(state)
        full_ctrls = qmap[j + 1 :]
        U_red, ctrl_indices = reduce_controls_np(U, active, full_ctrls)
        u3_params, layer_gp, diag_red = decompose_ucg(U_red)
        diag0 = _expand_diag_np(diag_red[:, 0], ctrl_indices, full_ctrls)

        total_gphase += layer_gp
        layers.append((qmap[j], ctrl_indices, u3_params))
        state = diag0 * parent_amp

    total_gphase += float(np.angle(state[0]))

    for target_idx, ctrl_indices, u3_params in reversed(layers):
        apply_ucg(qv, u3_params, ctrl_indices, target_idx)

    _emit_gphase(total_gphase, qv[qmap[0]])


def prepare_iten(
    qv: QuantumVariable,
    target_array: NDArrayLike,
    reversed: bool = False,
    threshold: float = 0.0,
) -> None:
    r"""Prepare a validated, normalized state on ``qv`` using native Iten/Möttönen synthesis.

    Intended to be called through :func:`qrisp.prepare` (which handles coercion,
    validation, and normalization). ``np.ndarray`` inputs run AOT in NumPy with
    zero runtime math ops in Jaspr; traced ``jax.Array`` inputs run flat
    Möttönen synthesis in branchless JAX.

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
        Internal rotation angles with magnitude ``<= threshold`` are omitted
        and adjacent CNOTs are cancelled by parity (routing complex states
        through Möttönen ``UCR_y`` + ``UCR_z``). Most effective for smooth or
        localized states (e.g. ``1e-3``–``1e-2``). Default is ``0.0`` (exact
        synthesis).

    """
    n = int(target_array.shape[0]).bit_length() - 1
    qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))

    if not isinstance(target_array, np.ndarray):
        if threshold > 0.0:
            raise ValueError("threshold > 0 is only supported for concrete statevectors.")
        if jnp.isrealobj(target_array):
            _prepare_real(qv, target_array, qmap)
        else:
            _prepare_complex_mottonen(qv, target_array, qmap)
        return

    # Route real or uniform-phase states (e.g. i * real_vec) to the simpler pure-RY path.
    real_vec, global_phase = _extract_uniform_phase_real(target_array)
    if real_vec is not None:
        _prepare_real(qv, real_vec, qmap, threshold=threshold)
        _emit_gphase(global_phase, qv[qmap[0]])
    elif threshold > 0.0:
        _prepare_complex_mottonen(qv, target_array, qmap, threshold=threshold)
    else:
        _prepare_complex(qv, target_array, qmap)
