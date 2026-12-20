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

- Concrete inputs (NumPy arrays or concrete ``jax.Array``s, even inside Jasp) are
  converted immediately to NumPy so all classical preprocessing runs AOT with
  zero runtime math ops in the Jaspr, plus uniform-phase factoring, phase
  canonicalization, don't-care propagation, and redundant control elimination:
  real states use Möttönen ``UCR_y`` (at most ``2**n - 2`` CNOTs, 0 controlled
  T-gates) and complex states use Iten et al. ``UCGate`` up-to-diagonal (at most
  ``2**n - n - 1`` CNOTs, ``O(n)`` controlled T-gates).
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


def _emit_gphase(phase: Any, qubit: Qubit, is_concrete: bool) -> None:
    """Emit ``gphase`` onto ``qubit``, wrapping and skipping negligible phases for concrete inputs."""
    if is_concrete:
        gp_w = float(((float(phase) + np.pi) % (2.0 * np.pi)) - np.pi)
        if abs(gp_w) > EPS:
            gphase(gp_w, qubit)
    else:
        gphase(phase, qubit)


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
    xp: Any,
) -> None:
    r"""Mode-agnostic Möttönen ``UCR_y`` synthesis (at most ``2**n - 2`` CNOTs).

    Algorithm
    ---------
    1. **Bottom-up pass (LSB -> MSB):** Repeatedly pair adjacent entries
       ``(a, b)``, recording ``theta = 2 * atan2(b, a)`` and replacing the vector
       with pair norms ``hypot(a, b)``. The leaf layer preserves all signs of
       ``vec`` directly (no ``rz`` or ``gphase`` needed); upper layers only see
       non-negative norms.
    2. **Top-down emission (MSB -> LSB):** Emit each qubit conditioned on all
       higher qubits via ``apply_ucr(..., ry)`` (with concrete redundant-control
       elimination when ``xp is np``).
    """
    n = len(qmap)
    curr = xp.asarray(vec, dtype=xp.float64)

    # 1. Bottom-up pass (LSB -> MSB): build a binary tree of subvector norms and RY angles.
    layer_angles: list[Any] = [None] * n
    layer_active: list[Any] = [None] * n
    for layer_idx in range(n - 1, -1, -1):
        pairs = curr.reshape(-1, 2)
        norms = xp.hypot(pairs[:, 0], pairs[:, 1])
        active = norms > EPS
        # Mask zero-norm pairs so JAX reverse-mode AD stays NaN-free.
        safe_a = xp.where(active, pairs[:, 0], 1.0)
        safe_b = xp.where(active, pairs[:, 1], 0.0)
        layer_angles[layer_idx] = xp.where(active, 2.0 * xp.arctan2(safe_b, safe_a), 0.0)
        layer_active[layer_idx] = active
        curr = norms

    # 2. Top-down pass (MSB -> LSB): prepare each qubit conditioned on higher bits.
    for layer_idx in range(n):
        target_bit = n - 1 - layer_idx
        ctrls = qmap[target_bit + 1 :]
        angles = layer_angles[layer_idx]
        if xp is np:
            angles, ctrls = reduce_controls_np(angles, layer_active[layer_idx], ctrls)
        apply_ucr(qv, angles, ctrls, qmap[target_bit], xp, ry)


# https://arxiv.org/abs/quant-ph/0407010
def _prepare_complex_mottonen(
    qv: QuantumVariable,
    vec: Any,
    qmap: list[int],
) -> None:
    r"""Flat Möttönen ``UCR_y`` + ``UCR_z`` synthesis for traced complex JAX inputs.

    Avoids the ``O(2^n)`` Jaspr unrolling of recursive ``UCGate`` demultiplexing:
    Jaspr size is ``O(n^2)``, uncontrolled CNOTs are ``2 * (2**n - 2)``, and
    controlled execution uses 0 T-gates.

    Algorithm
    ---------
    1. **Magnitude pass:** Prepare :math:`\sum_x |c_x|\ket{x}` via
       :func:`_prepare_real` (``UCR_y`` tree).
    2. **Phase tree (bottom-up, LSB -> MSB):** Extract ``phases = angle(vec)``
       (masked at zero-amplitude entries for NaN-free AD). Repeatedly pair
       adjacent phases ``(p0, p1)``, storing ``delta = p1 - p0`` for ``UCR_z``
       and propagating ``0.5 * (p0 + p1)`` upward.
    3. **Phase emission (MSB -> LSB):** Emit each qubit's ``UCR_z`` via
       ``apply_ucr(..., rz)``, and apply the final scalar mean phase as ``gphase``.
    """
    n = len(qmap)
    state = jnp.asarray(vec, dtype=jnp.complex128)

    # 1. Prepare non-negative magnitudes via Möttönen UCR_y tree.
    amps = jnp.abs(state)
    _prepare_real(qv, amps, qmap, jnp)

    # 2. Bottom-up phase tree (LSB -> MSB): pair differences for UCR_z, means upward.
    safe_state = jnp.where(amps > EPS, state, 1.0 + 0.0j)
    curr = jnp.where(amps > EPS, jnp.angle(safe_state), 0.0)
    layer_deltas: list[Any] = [None] * n
    for layer_idx in range(n - 1, -1, -1):
        pairs = curr.reshape(-1, 2)
        layer_deltas[layer_idx] = pairs[:, 1] - pairs[:, 0]
        curr = 0.5 * (pairs[:, 0] + pairs[:, 1])

    # 3. Top-down phase emission (MSB -> LSB) plus exact global phase.
    for layer_idx in range(n):
        target_bit = n - 1 - layer_idx
        apply_ucr(qv, layer_deltas[layer_idx], qmap[target_bit + 1 :], qmap[target_bit], jnp, rz)

    _emit_gphase(curr[0], qv[qmap[0]], is_concrete=False)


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
    r"""Concrete AOT Iten et al. (2016) ``UCGate`` up-to-diagonal synthesis (``<= 2**n - n - 1`` CNOTs).

    Algorithm
    ---------
    1. **Bottom-up decomposition (LSB -> MSB):** For each qubit ``j = 0 .. n - 1``,
       pair adjacent amplitudes ``(a, b)`` into phase-canonicalized 2x2 unitaries
       ``U`` (pulling each pair's common phase into ``parent_amp``), drop
       redundant controls, and decompose ``U = C_j @ diag`` via ``decompose_ucg``
       using ``2**k - 1`` CNOTs. Because ``C_j @ diag`` acts on
       ``parent_amp (x) |0>_j``, ``diag`` folds into ``parent_amp`` for the next
       layer (0 extra gates). After ``j = n - 1``, ``state`` is a single
       unit-modulus scalar whose angle gives the remaining global phase.
    2. **Top-down emission (MSB -> LSB):** Replay the saved ``C_j`` layers in
       reverse order via ``apply_ucg``, then emit the accumulated global phase.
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

    _emit_gphase(total_gphase, qv[qmap[0]], is_concrete=True)


def prepare_iten(
    qv: QuantumVariable,
    target_array: NDArrayLike,
    reversed: bool = False,
) -> None:
    r"""Prepare an arbitrary quantum state on ``qv`` using native Iten/Möttönen synthesis.

    Concrete inputs (NumPy arrays or concrete ``jax.Array``s) are converted to
    NumPy immediately so all classical synthesis runs ahead-of-time (AOT) with
    zero runtime math ops in Jaspr. Traced ``jax.Array`` inputs run flat
    Möttönen synthesis in branchless JAX.

    Parameters
    ----------
    qv : QuantumVariable
        Quantum variable to prepare (assumed to start in :math:`\ket{0}^{\otimes n}`).
    target_array : NDArrayLike
        Validated, normalized 1-D target amplitude vector of length :math:`2^n`
        (NumPy array for concrete AOT synthesis, or traced ``jax.Array``).
    reversed : bool, optional
        If ``True``, uses big-endian ordering (bit-reversed relative to Qrisp's
        default little-endian convention). Default is ``False``.

    """
    if not isinstance(target_array, np.ndarray):
        arr_jax = jnp.asarray(target_array)
        n = int(arr_jax.shape[0]).bit_length() - 1
        qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))
        if jnp.isrealobj(arr_jax):
            _prepare_real(qv, arr_jax, qmap, jnp)
        else:
            _prepare_complex_mottonen(qv, arr_jax, qmap)
        return

    n = int(target_array.shape[0]).bit_length() - 1
    qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))

    # Route real or uniform-phase states (e.g. i * real_vec) to the simpler pure-RY path.
    real_vec, global_phase = _extract_uniform_phase_real(target_array)
    if real_vec is not None:
        _prepare_real(qv, real_vec, qmap, np)
        _emit_gphase(global_phase, qv[qmap[0]], is_concrete=True)
    else:
        _prepare_complex(qv, target_array.astype(np.complex128, copy=False), qmap)
