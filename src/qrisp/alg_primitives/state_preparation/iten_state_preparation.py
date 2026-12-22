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

"""Native quantum state preparation via Iten et al. (2016) up-to-diagonal synthesis.

Synthesizes concrete normalized statevectors (real or complex) ahead-of-time in
NumPy using uniformly controlled 2x2 gates (``UCGate``) decomposed up to a
trailing diagonal:

- At most ``2**n - n - 1`` CNOTs, 0 ancillas, and exact analytical global phase.
- When controlled, uses ``O(n)`` Toffolis (one ``mcx`` per layer); for 0
  controlled T-gates or traced JAX inputs, use :func:`prepare_mottonen` (or
  ``method='auto'`` in :func:`qrisp.prepare`).
- Includes phase canonicalization, don't-care propagation, and redundant
  control elimination.

Reference: https://arxiv.org/pdf/1501.06911
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from qrisp.alg_primitives.state_preparation.ucg_synthesis import (
    EPS,
    apply_ucg,
    decompose_ucg,
    reduce_controls_np,
)
from qrisp.core.gate_application_functions import gphase

if TYPE_CHECKING:
    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable
    from qrisp.typing import NDArrayLike


def _emit_gphase(phase: float, qubit: Qubit) -> None:
    """Wrap a concrete global phase to ``(-pi, pi]`` and emit ``gphase`` if non-negligible."""
    gp_w = float(((phase + np.pi) % (2.0 * np.pi)) - np.pi)
    if abs(gp_w) > EPS:
        gphase(gp_w, qubit)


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
) -> None:
    r"""Prepare a concrete, normalized state on ``qv`` using Iten et al. (2016) synthesis.

    Intended to be called through :func:`qrisp.prepare` (which handles coercion,
    validation, and normalization). Runs AOT in NumPy with zero runtime math ops
    in Jaspr and at most ``2**n - n - 1`` CNOTs.

    Parameters
    ----------
    qv : QuantumVariable
        Quantum variable to prepare (assumed to start in :math:`\ket{0}^{\otimes n}`).
    target_array : NDArrayLike
        Concrete normalized 1-D target amplitude vector of length :math:`2^n`.
    reversed : bool, optional
        If ``True``, uses big-endian ordering (bit-reversed relative to Qrisp's
        default little-endian convention). Default is ``False``.

    """
    if not isinstance(target_array, np.ndarray):
        raise ValueError(
            "method='iten' only supports concrete statevectors; "
            "use method='auto' or 'mottonen' for traced arrays."
        )

    n = int(target_array.shape[0]).bit_length() - 1
    qmap = [n - 1 - b for b in range(n)] if reversed else list(range(n))
    _prepare_complex(qv, target_array, qmap)
