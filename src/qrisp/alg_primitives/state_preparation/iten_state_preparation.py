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

"""Native mode-agnostic quantum state preparation via Möttönen (real) and Iten et al. (complex).

Uses a single array-API implementation shared between concrete AOT NumPy inputs
(``xp = np``) and traced JAX inputs in Jasp mode (``xp = jnp``):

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
from jax.errors import TracerArrayConversionError
from numpy.typing import NDArray

from qrisp.alg_primitives.state_preparation.ucg_synthesis import (
    apply_ucg,
    apply_ucry,
    apply_ucrz,
    decompose_ucg,
    reduce_controls_np,
)
from qrisp.core.gate_application_functions import gphase, ry, rz, u3
from qrisp.jasp import check_for_tracing_mode

if TYPE_CHECKING:
    from qrisp.core import QuantumVariable
    from qrisp.typing import NDArrayLike

_EPS: float = 1e-12


def _extract_uniform_phase_real(
    arr: NDArray[Any],
) -> tuple[NDArray[np.float64] | None, float]:
    """If ``arr == exp(i * phase) * real_vec`` up to ``_EPS``, return ``(real_vec, phase)``."""
    if np.isrealobj(arr):
        return np.real(arr).astype(np.float64, copy=False), 0.0
    max_idx = int(np.argmax(np.abs(arr)))
    max_abs = float(np.abs(arr[max_idx]))
    if max_abs == 0.0 or float(np.max(np.abs(np.imag(arr)))) <= _EPS * max_abs:
        return np.real(arr).astype(np.float64, copy=False), 0.0
    phase = float(np.angle(arr[max_idx]))
    rotated = arr * np.exp(-1j * phase)
    if float(np.max(np.abs(np.imag(rotated)))) <= _EPS * max_abs:
        return np.real(rotated).astype(np.float64, copy=False), phase
    return None, 0.0


def _apply_single_qubit(
    qv: QuantumVariable,
    state: Any,
    target_idx: int,
    xp: Any,
) -> Any:
    """Prepare a normalized 1-qubit complex state ``[a, b]`` and return its global phase."""
    a, b = state[0], state[1]
    abs_a, abs_b = xp.abs(a), xp.abs(b)
    has_a = abs_a > _EPS
    has_b = abs_b > _EPS

    safe_a = xp.where(has_a, a, 1.0 + 0.0j)
    safe_b = xp.where(has_b, b, 1.0 + 0.0j)

    gp = xp.where(has_a, xp.angle(safe_a), xp.where(has_b, xp.angle(safe_b), 0.0))
    b_rel = safe_b * xp.exp(-1j * gp)
    theta = 2.0 * xp.arctan2(abs_b, abs_a)
    phi = xp.where(has_a & has_b, xp.angle(b_rel), 0.0)

    if xp is np:
        th_f, ph_f = float(theta), float(phi)
        if abs(th_f) > _EPS:
            if abs(ph_f) <= _EPS:
                ry(th_f, qv[target_idx])
            else:
                u3(th_f, ph_f, 0.0, qv[target_idx])
        return float(gp)

    u3(theta, phi, jnp.float64(0.0), qv[target_idx])
    return gp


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
    2. **Top-down emission (MSB -> LSB):** Apply a single ``ry`` to the root MSB
       qubit, then emit each lower qubit conditioned on all higher qubits via
       ``apply_ucry`` (with concrete redundant-control elimination when
       ``xp is np``).
    """
    n = int(vec.shape[0]).bit_length() - 1
    vec_f = xp.asarray(vec, dtype=xp.float64)

    if n == 1:
        theta = 2.0 * xp.arctan2(vec_f[1], vec_f[0])
        if xp is np:
            if abs(float(theta)) > _EPS:
                ry(float(theta), qv[qmap[0]])
        else:
            ry(theta, qv[qmap[0]])
        return

    # 1. Bottom-up pass (LSB -> MSB): build a binary tree of subvector norms and RY angles.
    #    The leaf layer (n - 1) keeps the signs of vec; upper layers only see non-negative norms.
    layer_angles: list[Any] = [None] * n
    layer_active: list[Any] = [None] * n

    curr = vec_f
    for layer_idx in range(n - 1, -1, -1):
        pairs = curr.reshape(-1, 2)
        norms = xp.hypot(pairs[:, 0], pairs[:, 1])
        active = norms > _EPS
        # Mask zero-norm pairs so JAX reverse-mode AD stays NaN-free.
        safe_a = xp.where(active, pairs[:, 0], 1.0)
        safe_b = xp.where(active, pairs[:, 1], 0.0)
        layer_angles[layer_idx] = xp.where(active, 2.0 * xp.arctan2(safe_b, safe_a), 0.0)
        layer_active[layer_idx] = active
        curr = norms

    # 2. Top-down pass (MSB -> LSB): prepare the root qubit, then each child conditioned on higher bits.
    theta0 = layer_angles[0][0]
    if xp is np:
        if abs(float(theta0)) > _EPS:
            ry(float(theta0), qv[qmap[n - 1]])
    else:
        ry(theta0, qv[qmap[n - 1]])

    for layer_idx in range(1, n):
        target_bit = n - 1 - layer_idx
        ctrl_indices = [qmap[b] for b in range(target_bit + 1, n)]
        angles = layer_angles[layer_idx]
        if xp is np:
            # Drop inactive/constant controls AOT (e.g. basis, uniform, product states -> 0 CNOTs).
            angles, ctrl_indices = reduce_controls_np(angles, layer_active[layer_idx], ctrl_indices)
        apply_ucry(qv, angles, ctrl_indices, qmap[target_bit], xp)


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
    3. **Phase emission (MSB -> LSB):** Apply ``rz`` on the root MSB qubit,
       emit each lower qubit's ``UCR_z`` via :func:`apply_ucrz`, and apply the
       final scalar mean phase as ``gphase``.
    """
    n = int(vec.shape[0]).bit_length() - 1
    state = jnp.asarray(vec, dtype=jnp.complex128)

    # 1. Prepare non-negative magnitudes via Möttönen UCR_y tree.
    amps = jnp.abs(state)
    _prepare_real(qv, amps, qmap, jnp)

    # 2. Bottom-up phase tree (LSB -> MSB): pair differences for UCR_z, means upward.
    safe_state = jnp.where(amps > _EPS, state, 1.0 + 0.0j)
    phases = jnp.where(amps > _EPS, jnp.angle(safe_state), 0.0)

    layer_deltas: list[Any] = [None] * n
    curr = phases
    for layer_idx in range(n - 1, -1, -1):
        pairs = curr.reshape(-1, 2)
        layer_deltas[layer_idx] = pairs[:, 1] - pairs[:, 0]
        curr = 0.5 * (pairs[:, 0] + pairs[:, 1])

    # 3. Top-down phase emission (MSB -> LSB) plus exact global phase.
    rz(layer_deltas[0][0], qv[qmap[n - 1]])
    for layer_idx in range(1, n):
        target_bit = n - 1 - layer_idx
        ctrl_indices = [qmap[b] for b in range(target_bit + 1, n)]
        apply_ucrz(qv, layer_deltas[layer_idx], ctrl_indices, qmap[target_bit], jnp)

    gphase(curr[0], qv[qmap[0]])


def _build_pair_unitaries(state: Any, xp: Any) -> tuple[Any, Any, Any, Any]:
    """Build phase-canonicalized 2x2 preparation unitaries for adjacent amplitude pairs."""
    pairs = state.reshape(-1, 2)
    a, b = pairs[:, 0], pairs[:, 1]
    abs_a, abs_b = xp.abs(a), xp.abs(b)
    r = xp.hypot(abs_a, abs_b)
    active = r > _EPS
    safe_r = xp.where(active, r, 1.0)

    # Factor out each pair's common phase into the parent amplitude so separable
    # product states produce identical 2x2 unitaries across controls.
    has_a, has_b = abs_a > _EPS, abs_b > _EPS
    safe_a = xp.where(has_a, a, 1.0 + 0.0j)
    safe_b = xp.where(has_b, b, 1.0 + 0.0j)
    pair_phase = xp.where(has_a, xp.angle(safe_a), xp.where(has_b, xp.angle(safe_b), 0.0))
    phase_factor = xp.exp(1j * pair_phase)
    a_c = a * xp.conj(phase_factor)
    b_c = b * xp.conj(phase_factor)

    u00 = xp.where(active, a_c / safe_r, 1.0 + 0.0j)
    u10 = xp.where(active, b_c / safe_r, 0.0 + 0.0j)
    u01 = xp.where(active, -xp.conj(b_c) / safe_r, 0.0 + 0.0j)
    u11 = xp.where(active, xp.conj(a_c) / safe_r, 1.0 + 0.0j)
    U = xp.stack([xp.stack([u00, u01], axis=-1), xp.stack([u10, u11], axis=-1)], axis=-2)
    return U, active, r * phase_factor, phase_factor


# https://arxiv.org/pdf/1501.06911
def _prepare_complex(
    qv: QuantumVariable,
    vec: Any,
    qmap: list[int],
    xp: Any,
) -> None:
    r"""Mode-agnostic Iten et al. (2016) ``UCGate`` up-to-diagonal synthesis (``<= 2**n - n - 1`` CNOTs).

    Algorithm
    ---------
    1. **Bottom-up decomposition (LSB -> MSB):** For each qubit ``j = 0 .. n - 2``,
       pair adjacent amplitudes ``(a, b)`` into phase-canonicalized 2x2 unitaries
       ``U`` (pulling each pair's common phase into ``parent_amp``), optionally
       drop redundant controls (``xp is np``), and decompose ``U = C_j @ diag``
       via ``decompose_ucg`` using ``2**k - 1`` CNOTs. Because ``C_j @ diag`` acts
       on ``parent_amp (x) |0>_j``, ``diag`` reduces to multiplying the reduced
       parent state by ``diag[:, 0]`` for the next layer (0 extra gates).
    2. **Top-down emission (MSB -> LSB):** Prepare the length-2 root state on
       ``q[n - 1]``, replay the saved ``C_j`` layers in reverse order via
       ``apply_ucg``, and apply the single accumulated global phase at the end.
    """
    n = int(vec.shape[0]).bit_length() - 1
    state = xp.asarray(vec, dtype=xp.complex128)

    if n == 1:
        gp = _apply_single_qubit(qv, state, qmap[0], xp)
        if xp is np:
            gp_w = float(((float(gp) + np.pi) % (2.0 * np.pi)) - np.pi)
            if abs(gp_w) > _EPS:
                gphase(gp_w, qv[qmap[0]])
        else:
            gphase(gp, qv[qmap[0]])
        return

    # 1. Bottom-up pass (LSB -> MSB): decompose each qubit's UCG up to a trailing diagonal
    #    and fold that diagonal into the reduced parent state for the next layer.
    layers: list[tuple[int, list[int], Any]] = []
    total_gphase: Any = 0.0 if xp is np else jnp.float64(0.0)

    for j in range(n - 1):
        U, active, parent_amp, _ = _build_pair_unitaries(state, xp)
        full_ctrls = [qmap[bit] for bit in range(j + 1, n)]

        if xp is np:
            U_red, ctrl_indices = reduce_controls_np(U, active, full_ctrls)
            u3_params, layer_gp, diag_red = decompose_ucg(U_red, np)
            # Broadcast reduced diagonal back to full control space if any controls were dropped.
            diag0 = _expand_diag_np(diag_red[:, 0], ctrl_indices, full_ctrls)
        else:
            ctrl_indices = full_ctrls
            u3_params, layer_gp, diag = decompose_ucg(U, jnp)
            diag0 = diag[:, 0]

        total_gphase = total_gphase + layer_gp
        layers.append((qmap[j], ctrl_indices, u3_params))
        state = diag0 * parent_amp

    # 2. Top-down emission (MSB -> LSB): prepare the root qubit, then apply saved UCG layers.
    total_gphase = total_gphase + _apply_single_qubit(qv, state, qmap[n - 1], xp)

    for target_idx, ctrl_indices, u3_params in reversed(layers):
        apply_ucg(qv, u3_params, ctrl_indices, target_idx, xp)

    # Apply the single accumulated global phase once at the end.
    if xp is np:
        gp_w = float(((float(total_gphase) + np.pi) % (2.0 * np.pi)) - np.pi)
        if abs(gp_w) > _EPS:
            gphase(gp_w, qv[qmap[0]])
    else:
        gphase(total_gphase, qv[qmap[0]])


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
    # Broadcast along each dropped bit position (from LSB to MSB).
    for b, c in enumerate(full_ctrls):
        if c not in kept_set:
            stride = 1 << b
            out = np.repeat(out.reshape(-1, stride), 2, axis=0).reshape(-1)
    return out


def _validate_concrete(qv: QuantumVariable, arr: NDArray[Any]) -> NDArray[Any]:
    """Validate shape, finiteness, and nonzero norm of a concrete amplitude vector."""
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    length = int(arr.size)
    if not check_for_tracing_mode():
        expected = 1 << qv.size
        if length != expected:
            raise ValueError(f"Statevector length must be {expected} for {qv.size} qubits, got {length}.")
    elif length == 0 or (length & (length - 1)) != 0:
        raise ValueError(f"Statevector length must be a power of two, got {length}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("The provided statevector contains non-finite entries.")
    norm = float(np.linalg.norm(arr))
    if np.isclose(norm, 0.0):
        raise ValueError("The provided statevector has zero norm.")
    return arr / norm


def prepare_iten(
    qv: QuantumVariable,
    target_array: NDArrayLike,
    reversed: bool = False,
) -> None:
    r"""Prepare an arbitrary quantum state on ``qv`` using native Iten/Möttönen synthesis.

    Concrete inputs (NumPy arrays or concrete ``jax.Array``s) are converted to
    NumPy immediately so all classical synthesis runs ahead-of-time (AOT) with
    zero runtime math ops in Jaspr. Traced ``jax.Array`` inputs run the exact
    same algorithm in branchless JAX.

    Parameters
    ----------
    qv : QuantumVariable
        Quantum variable to prepare (assumed to start in :math:`\ket{0}^{\otimes n}`).
    target_array : NDArrayLike
        1-D target amplitude vector of length :math:`2^n`. Automatically normalized.
    reversed : bool, optional
        If ``True``, uses big-endian ordering (bit-reversed relative to Qrisp's
        default little-endian convention). Default is ``False``.

    """
    # Concrete inputs convert to NumPy for AOT synthesis; JAX tracers fall back to runtime JAX.
    try:
        arr_np = np.asarray(target_array)
    except TracerArrayConversionError:
        arr_jax = jnp.asarray(target_array)
        if arr_jax.ndim != 1:
            arr_jax = arr_jax.reshape(-1)
        length = int(arr_jax.shape[0])
        if length == 0 or (length & (length - 1)) != 0:
            raise ValueError(f"Statevector length must be a power of two, got {length}.") from None
        n = length.bit_length() - 1
        # Map logical little-endian bit b (0 = LSB) to its physical qubit index in qv.
        qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))
        norm = jnp.linalg.norm(arr_jax)
        arr_jax = arr_jax / jnp.where(norm > _EPS, norm, 1.0)
        if jnp.isrealobj(arr_jax):
            _prepare_real(qv, arr_jax, qmap, jnp)
        else:
            _prepare_complex_mottonen(qv, arr_jax, qmap)
        return

    arr_np = _validate_concrete(qv, arr_np)
    n = int(arr_np.size).bit_length() - 1
    # Map logical little-endian bit b (0 = LSB) to its physical qubit index in qv.
    qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))

    # Route real or uniform-phase states (e.g. i * real_vec) to the simpler pure-RY path.
    real_vec, global_phase = _extract_uniform_phase_real(arr_np)
    if real_vec is not None:
        _prepare_real(qv, real_vec, qmap, np)
        gp_w = float(((global_phase + np.pi) % (2.0 * np.pi)) - np.pi)
        if abs(gp_w) > _EPS:
            gphase(gp_w, qv[qmap[0]])
    else:
        _prepare_complex(qv, arr_np.astype(np.complex128, copy=False), qmap, np)
