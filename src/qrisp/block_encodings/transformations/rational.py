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

"""Applies a univariate rational transformation to a block-encoded operator."""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from qrisp.block_encodings._backends._state_space import build_state_space_transducer
from qrisp.block_encodings.block_encoding_base import BlockEncoding

_ZERO_TOL = 1e-12


def _strip_trailing_zeros(coeffs: np.ndarray, tol: float = _ZERO_TOL) -> np.ndarray:
    """Drop trailing coefficients whose magnitude is at most ``tol``."""
    last = coeffs.size - 1
    while last > 0 and abs(coeffs[last]) <= tol:
        last -= 1
    return coeffs[: last + 1]


def _companion_realization(
    p: npt.ArrayLike,
    q: npt.ArrayLike,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, complex]:
    """Convert ``p(x) / q(x)`` into a balanced controllable companion realization ``(A, B, C, D)``.

    Coefficients are ordered from lowest to highest power, matching :meth:`BlockEncoding.poly`.
    """
    p_arr = np.asarray(p, dtype=complex)
    q_arr = np.asarray(q, dtype=complex)
    if p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError(f"Expected p to be a non-empty 1-D sequence, got shape {p_arr.shape}.")
    if q_arr.ndim != 1 or q_arr.size == 0:
        raise ValueError(f"Expected q to be a non-empty 1-D sequence, got shape {q_arr.shape}.")

    p_arr = _strip_trailing_zeros(p_arr)
    q_arr = _strip_trailing_zeros(q_arr)

    if abs(q_arr[0]) <= _ZERO_TOL:
        raise ValueError("Denominator polynomial q must have a nonzero constant term q[0].")

    q0 = q_arr[0]
    p_norm = p_arr / q0
    q_norm = q_arr / q0

    m = max(p_norm.size - 1, q_norm.size - 1)
    if m == 0:
        return (
            np.zeros((1, 1), dtype=complex),
            np.zeros(1, dtype=complex),
            np.zeros(1, dtype=complex),
            complex(p_norm[0]),
        )

    p_pad = np.zeros(m + 1, dtype=complex)
    p_pad[: p_norm.size] = p_norm
    q_pad = np.zeros(m + 1, dtype=complex)
    q_pad[: q_norm.size] = q_norm

    D = complex(p_pad[0])
    r = p_pad[1:] - p_pad[0] * q_pad[1:]

    # Choose diagonal similarity scale gamma so all nonzero entries of A_tilde = alpha * A have
    # magnitude <= gamma when q is non-constant, keeping ||A_tilde||_2 and alpha_A well-conditioned.
    if m == 1:
        gamma = 1.0
    else:
        scaled_q = np.abs(q_pad[1:]) * (alpha ** np.arange(1, m + 1, dtype=float))
        max_root = float(np.max(scaled_q ** (1.0 / np.arange(1, m + 1, dtype=float))))
        gamma = max_root if max_root > _ZERO_TOL else 1.0

    powers = (alpha / gamma) ** np.arange(m, dtype=float)
    A = np.zeros((m, m), dtype=complex)
    A[0, :] = -q_pad[1:] * powers
    if m > 1:
        A[np.arange(1, m), np.arange(0, m - 1)] = gamma / alpha

    B = np.zeros(m, dtype=complex)
    B[0] = 1.0
    C = r * powers

    return A, B, C, D


def apply_rational(
    self: BlockEncoding,
    p: npt.ArrayLike,
    q: npt.ArrayLike,
    *,
    eps: float = 1e-3,
    kappa: float | None = None,
    inv_method: Literal["QSVT", "GQSVT"] = "QSVT",
) -> BlockEncoding:
    r"""Returns a BlockEncoding representing a rational transformation :math:`p(X) q(X)^{-1}`.

    For a block-encoded operator :math:`X` (Hermitian or non-Hermitian) and polynomials
    :math:`p(x) = \sum_k p_k x^k`, :math:`q(x) = \sum_k q_k x^k` with :math:`q_0 \neq 0`,
    this method constructs a controllable companion-matrix state-space realization and lowers
    it via the private state-space transducer backend.

    When :math:`\max(\deg p, \deg q) = 1` (e.g., the Cayley transform
    :math:`(I + i t H)(I - i t H)^{-1}`), the 1-port scalar fast path is used with zero
    coordination qubits.

    Parameters
    ----------
    p : ArrayLike
        1-D sequence of numerator polynomial coefficients, ordered from lowest to highest degree.
    q : ArrayLike
        1-D sequence of denominator polynomial coefficients, ordered from lowest to highest degree.
        Must have a nonzero constant term ``q[0]``.
    eps : float, optional
        Target precision for QSVT/GQSVT inversion. Default is ``1e-3``.
    kappa : float, optional
        Upper bound on :math:`\|(I - A\,\Delta(X))^{-1}\|_2` for the companion state-space
        realization. If omitted, inferred automatically when :math:`\|\tilde{A}\|_2 < 1`.
    inv_method : {"QSVT", "GQSVT"}, optional
        Inversion backend forwarded to :meth:`BlockEncoding.inv`. Default is ``"QSVT"``.

    Returns
    -------
    BlockEncoding
        A new BlockEncoding representing :math:`p(X) q(X)^{-1}`.

    Examples
    --------
    Construct the Cayley transform :math:`(I + i t H)(I - i t H)^{-1}` of a Hermitian operator
    and compare the quantum simulation result against the classical matrix solution:

    >>> import numpy as np
    >>> from qrisp import QuantumVariable, h, terminal_sampling
    >>> from qrisp.block_encodings import BlockEncoding
    >>> from qrisp.operators import X, Z
    >>>
    >>> H = X(0) + 0.5 * Z(0)
    >>> BE_H = BlockEncoding.from_operator(H)
    >>> t = 0.4
    >>> BE_cayley = BE_H.rational([1.0, 1j * t], [1.0, -1j * t], eps=1e-2, kappa=1.0)
    >>>
    >>> def prep():
    ...     qv = QuantumVariable(1)
    ...     h(qv[0])
    ...     return qv
    >>>
    >>> @terminal_sampling
    ... def main():
    ...     return BE_cayley.apply_rus(prep)()
    >>>
    >>> res_dict = main()
    >>> amps = np.sqrt([res_dict.get(i, 0.0) for i in range(2)])
    >>>
    >>> M_H = H.to_array()
    >>> M_cayley = (np.eye(2) + 1j * t * M_H) @ np.linalg.inv(np.eye(2) - 1j * t * M_H)
    >>> c = M_cayley @ (np.array([1.0, 1.0]) / np.sqrt(2))
    >>> np.allclose(amps, np.abs(c) / np.linalg.norm(c), atol=2e-2)
    True

    """
    A, B, C, D = _companion_realization(p, q, float(self.alpha))
    m = A.shape[0]
    return build_state_space_transducer(
        type(self),
        A,
        B,
        C,
        D,
        [self] * m,
        eps=eps,
        kappa=kappa,
        inv_method=inv_method,
    )
