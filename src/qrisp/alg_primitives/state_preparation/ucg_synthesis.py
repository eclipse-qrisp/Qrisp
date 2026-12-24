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

r"""Uniformly controlled single-qubit gate (``UCGate``) synthesis.

Decomposes :math:`\mathrm{UCG}(U_0, \dots, U_{2^k - 1}) = \sum_{j=0}^{2^k - 1}
\ket{j}\bra{j} \otimes U_j` ahead-of-time in NumPy up to a trailing diagonal
gate using :math:`2^k - 1` CNOTs and :math:`2^k` single-qubit gates
(`Bergholm et al., 2005 <https://arxiv.org/abs/quant-ph/0410066>`_;
`Iten et al., 2016 <https://arxiv.org/abs/1501.06911>`_).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from qrisp.alg_primitives.state_preparation._helpers import EPS
from qrisp.core.gate_application_functions import cx, mcx, ry, u3
from qrisp.environments import control, custom_control
from qrisp.jasp import check_for_tracing_mode, jrange

if TYPE_CHECKING:
    import jax

    from qrisp.circuit import Qubit
    from qrisp.core import QuantumVariable

    _FloatArray = NDArray[np.float64] | jax.Array
    _IntArray = NDArray[np.int32] | jax.Array

_H_MAT: NDArray[np.complex128] = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)


# ---------------------------------------------------------------------------
# Classical decomposition (NumPy AOT)
# ---------------------------------------------------------------------------


def ruler_control_bits(k: int) -> NDArray[np.int32]:
    """Return the ``2**k - 1`` Gray-code transition bits ``ctz(t + 1)`` for ``k`` controls."""
    idx = np.arange(1, 1 << k, dtype=np.int64)
    return (np.frexp(idx & -idx)[1] - 1).astype(np.int32)


def u2_to_u3(U: NDArray[np.complex128]) -> tuple[NDArray[np.float64], float]:
    """Convert a batch of 2x2 unitaries to ``(u3_params, total_gphase)``."""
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


def _demux_pair_cz(
    U0: NDArray[np.complex128],
    U1: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    """Decompose ``diag(U0, U1) = (I x A) @ CZ @ (I x B) @ diag(I, D1)``."""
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

    half = m // 2
    A, B, D1 = _demux_pair_cz(U[:half], U[half:])
    D_k = np.concatenate([np.ones((half, 2), dtype=np.complex128), D1], axis=0)

    # Recurse on A first; its diagonal D_A commutes past CZ and folds into B.
    gates_A, D_A = _dec_ucg_cz_rec(A)
    Bp = D_A[..., :, None] * B
    gates_B, D_B = _dec_ucg_cz_rec(Bp)

    D_total = np.concatenate([D_B, D_B], axis=0) * D_k
    return np.concatenate([gates_B, gates_A], axis=0), D_total


def decompose_ucg(U: NDArray[np.complex128]) -> tuple[NDArray[np.float64], float, NDArray[np.complex128]]:
    """Decompose ``U`` (shape ``(2**k, 2, 2)``) into ``(u3_params, total_gphase, diag)``."""
    gates_cx, diag = _dec_ucg_cz_rec(U)
    # Convert CZ entanglers to CNOTs by folding Hadamards into adjacent 1-qubit gates.
    gates_cx[:-1] = _H_MAT @ gates_cx[:-1]
    gates_cx[1:] = gates_cx[1:] @ _H_MAT

    u3_params, total_gphase = u2_to_u3(gates_cx)
    return u3_params, total_gphase, diag


# ---------------------------------------------------------------------------
# Mode-agnostic @custom_control kernel (static + Jasp)
# ---------------------------------------------------------------------------


@custom_control
def _ucg_kernel(
    qv: QuantumVariable,
    u3_params: _FloatArray,
    ctrl_indices: _IntArray,
    target: Qubit,
    ctrl: Qubit | None = None,
) -> None:
    """Apply ``UCGate`` up-to-diagonal (``m - 1`` CNOTs uncontrolled, 1 Toffoli when controlled)."""
    m = int(u3_params.shape[0])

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


def apply_ucg(
    qv: QuantumVariable,
    u3_params: NDArray[np.float64],
    ctrl_qubit_indices: list[int],
    target_idx: int,
) -> None:
    """Apply a concrete decomposed ``UCGate`` up-to-diagonal onto ``qv[target_idx]``."""
    target = qv[target_idx]
    k = len(ctrl_qubit_indices)
    if k == 0:
        # Target is still in |0> when a 0-control layer runs, so lambda has no effect.
        th, ph = float(u3_params[0, 0]), float(u3_params[0, 1])
        if abs(th) <= EPS:
            return
        if abs(ph) <= EPS:
            ry(th, target)
        else:
            u3(th, ph, 0.0, target)
        return

    # Keep index tables as NumPy arrays outside tracing to avoid per-iteration JAX dispatch overhead.
    xp: Any = jnp if check_for_tracing_mode() else np
    ctrl_map = np.asarray(ctrl_qubit_indices, dtype=np.int32)
    ctrl_indices = xp.asarray(ctrl_map[ruler_control_bits(k)], dtype=xp.int32)
    _ucg_kernel(qv, u3_params, ctrl_indices, target)
