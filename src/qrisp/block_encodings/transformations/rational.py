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

from collections.abc import Sequence

import numpy as np

from qrisp.alg_primitives.state_preparation import prepare
from qrisp.block_encodings._backends._state_space import build_state_space_transducer
from qrisp.block_encodings.block_encoding_base import BlockEncoding
from qrisp.core.gate_application_functions import mcx, x
from qrisp.environments import conjugate, invert
from qrisp.jasp import q_switch, qache
from qrisp.qtypes import QuantumBool

_ZERO_TOL = 1e-12
_HERMITIAN_GRID_POINTS = 201
_HERMITIAN_SAFETY_MARGIN = 1.05


def _strip_trailing_zeros(coeffs: np.ndarray, tol: float = _ZERO_TOL) -> np.ndarray:
    """Drop trailing coefficients whose magnitude is at most ``tol``."""
    last = coeffs.size - 1
    while last > 0 and abs(coeffs[last]) <= tol:
        last -= 1
    return coeffs[: last + 1]


def _companion_realization(
    p: Sequence[complex] | np.ndarray,
    q: Sequence[complex] | np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, complex, np.ndarray, complex, float]:
    """Convert ``p(x) / q(x)`` into a balanced controllable companion realization.

    Constructs ``(A, B, C, D)`` such that ``D + x * C @ (I - x * A)^{-1} @ B == p(x) / q(x)``.
    Realizations are not unique: any similarity transform ``(S A S^{-1}, S B, C S^{-1}, D)``
    yields the same transfer function, which we exploit below for balancing:

    - **Controllable companion form:** After normalizing by ``q0 = q[0]``, the unscaled companion
      matrix ``A`` places ``[-q_tilde_1, ..., -q_tilde_m]`` in row 0 and ``1``s on the subdiagonal, with
      ``B = e_0``. Solving ``(I - x * A) s = B`` acts as a shift register producing
      ``s = [1, x, ..., x^{m-1}]^T / q_tilde(x)``, and ``C`` forms the numerator combination
      ``p_tilde_k - p_tilde_0 * q_tilde_k``.
    - **Balancing:** Applying the diagonal similarity transform
      ``S = diag(1, gamma / alpha, (gamma / alpha)^2, ...)`` with
      ``gamma = max_k (|q_tilde_k| * alpha^k)^{1/k}`` leaves the transfer function unchanged while
      bounding every nonzero entry of ``A_tilde = alpha * A`` by ``gamma``. Explicitly, for
      ``m = max(deg p, deg q) >= 1`` (with ``p_tilde = p / q0`` and ``q_tilde = q / q0`` padded
      to length ``m + 1``):

      - ``A[0, j] = -q_tilde[j + 1] * (alpha / gamma)^j``  for ``j = 0, ..., m - 1``,
      - ``A[i, i - 1] = gamma / alpha``                    for ``i = 1, ..., m - 1`` (0 elsewhere),
      - ``B = [1, 0, ..., 0]^T``,
      - ``C[j] = (p_tilde[j + 1] - p_tilde[0] * q_tilde[j + 1]) * (alpha / gamma)^j``
        for ``j = 0, ..., m - 1``,
      - ``D = p_tilde[0]``.

    Coefficients are ordered from lowest to highest power, matching :meth:`BlockEncoding.poly`.
    Returns ``(A, B, C, D, q_pad, q0, gamma)``.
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

    q0 = complex(q_arr[0])
    p_norm = p_arr / q0
    q_norm = q_arr / q0

    m = max(p_norm.size - 1, q_norm.size - 1)
    if m == 0:
        return (
            np.zeros((1, 1), dtype=complex),
            np.zeros(1, dtype=complex),
            np.zeros(1, dtype=complex),
            complex(p_norm[0]),
            q_norm,
            q0,
            1.0,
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

    return A, B, C, D, q_pad, q0, gamma


def _build_companion_encoding(
    cls: type[BlockEncoding],
    row0: np.ndarray,
    gamma: float,
    m: int,
    n_coord: int,
) -> BlockEncoding:
    """Build a structured 2-ancilla (or 1-ancilla) BlockEncoding for a padded companion matrix.

    Encodes ``A_pad = |0><v| + gamma * sum_{i=1}^{m-1} |i><i - 1|`` on ``coord`` using
    ``O(m)`` gates and at most 2 ancilla qubits (independent of ``m``), with subnormalization
    ``||v||_2 + gamma`` instead of the ``O(m^2)`` Pauli LCU from ``from_array``.
    """
    coord_dim = 1 << n_coord
    row0_pad = np.zeros(coord_dim, dtype=complex)
    row0_pad[:m] = row0
    norm_v = float(np.linalg.norm(row0_pad))

    def _apply_subdiag(b, coord):
        # Flag b = 1 for j >= m - 1 before incrementing, killing both unused padded
        # rows and wrap-around (2^n - 1 -> 0) in a single check without uncomputation.
        if m == coord_dim:
            mcx(coord, b[0])
        else:
            (b << (lambda q, c: q >= c))(coord, m - 1)
        if n_coord == 1:
            x(coord[0])
        else:
            coord += 1

    if norm_v <= _ZERO_TOL:
        # Pure polynomial (constant denominator): row 0 is zero, so only the subdiagonal remains.
        @qache
        def unitary_subdiag(b, coord):
            _apply_subdiag(b, coord)

        return cls(float(gamma), [QuantumBool().template()], unitary_subdiag, num_ops=1, is_hermitian=False)

    amps_v_conj = row0_pad.conj() / norm_v
    alpha_A = norm_v + float(gamma)
    lcu_amps = np.array([np.sqrt(norm_v / alpha_A), np.sqrt(float(gamma) / alpha_A)], dtype=float)

    def _apply_row0(b, coord):
        # invert(prepare)(coord, v^*/||v||) maps |v>/||v|| -> |0>, then flag b = 1 iff coord != 0.
        with invert():
            prepare(coord, amps_v_conj)
        x(b[0])
        mcx(coord, b[0], ctrl_state=0)

    @qache
    def unitary(a, b, coord):
        with conjugate(prepare)(a, lcu_amps):
            q_switch(a, [_apply_row0, _apply_subdiag], b, coord)

    return cls(alpha_A, [QuantumBool().template(), QuantumBool().template()], unitary, num_ops=1, is_hermitian=False)


def _convert_kappa_bound(
    kappa: float,
    q_pad: np.ndarray,
    q0: complex,
    alpha: float,
    gamma: float,
) -> float:
    """Convert an upper bound ``kappa >= ||q(X)^{-1}||_2`` to a bound on ``||(I - A_tilde ⊗ X_tilde)^{-1}||_2``.

    Uses the exact block factorization ``L = U T`` of ``L = I - A_tilde ⊗ X_tilde``, where
    ``A_tilde = alpha * A`` is the scaled companion matrix (determined solely by ``q_pad`` on its
    first row and ``gamma * S_m`` on its subdiagonal, so ``A`` is not needed explicitly),
    ``X_tilde = X / alpha``, and:

    - ``T = I - (gamma * S_m) ⊗ X_tilde`` is lower-bidiagonal (``S_m`` is the lower shift),
      with finite inverse ``T^{-1} = sum_{r=0}^{m-1} (gamma * S_m)^r ⊗ X_tilde^r``, and
    - ``U = L T^{-1}`` is block upper-triangular with ``q(X) / q0`` in its ``(0, 0)`` block,
      ``I`` on the remaining diagonal, and ``u_j = gamma^{-j} sum_{k=j+1}^m q_tilde_k alpha^k X_tilde^{k-j}``
      in the ``(0, j)`` blocks (``j >= 1``).
    """
    kappa_val = float(kappa)
    if kappa_val <= 0.0:
        raise ValueError(f"Expected kappa > 0, got {kappa}.")

    # Normalize to q_tilde(X) = q(X) / q0, so ||q_tilde(X)^{-1}||_2 <= |q0| * kappa.
    kappa_q = abs(q0) * kappa_val
    m = q_pad.size - 1
    if m <= 1:
        # For m = 1, L == q_tilde(X) directly, so the bound is exact.
        return kappa_q

    # ||T^{-1}||_2 <= sum_{r=0}^{m-1} gamma^r (since ||S_m^r||_2 = 1 and ||X_tilde||_2 <= 1).
    t_inv_bound = float(np.sum(gamma ** np.arange(m, dtype=float)))

    # Bound the block row u = [u_1, ..., u_{m-1}] via ||u||_2^2 <= sum_j ||u_j||_2^2 <= sum_j beta_j^2,
    # where scaled_q[k - 1] = |q_tilde_k| * alpha^k for k = 1..m.
    scaled_q = np.abs(q_pad[1:]) * (alpha ** np.arange(1, m + 1, dtype=float))
    beta_sq = 0.0
    for j in range(1, m):
        beta_j = float(np.sum(scaled_q[j:])) / (gamma**j)
        beta_sq += beta_j * beta_j
    beta = float(np.sqrt(beta_sq))

    # U^{-1} = diag(q_tilde(X)^{-1}, I) @ [[I, -u], [0, I]].
    # The second factor has norm <= sigma_max([[1, beta], [0, 1]]) = (beta + sqrt(beta^2 + 4)) / 2.
    u_inv_bound = max(kappa_q, 1.0) * 0.5 * (beta + float(np.sqrt(beta * beta + 4.0)))
    return t_inv_bound * u_inv_bound


def _estimate_hermitian_kappa_bound(
    A_tilde: np.ndarray,
    q_pad: np.ndarray,
    alpha: float,
) -> float | None:
    """Estimate ``max_{lam in [-1, 1]} ||(I - lam * A_tilde)^{-1}||_2`` for Hermitian ``X``.

    When ``X`` is Hermitian, all eigenvalues of ``X_tilde = X / alpha`` lie in ``[-1, 1]``, so
    ``L = I - A_tilde ⊗ X_tilde`` is unitarily equivalent to a direct sum of tiny ``m x m``
    matrices ``I - lam * A_tilde`` over ``lam in sigma(X_tilde) <= [-1, 1]``. Returns ``None``
    if ``q`` is constant (no inversion needed) or has a root on ``[-alpha, alpha]`` (pole in the
    spectral interval, requiring an explicit ``kappa``).
    """
    q_trimmed = _strip_trailing_zeros(q_pad)
    if q_trimmed.size <= 1:
        # Constant denominator -> nilpotent A -> exact unroll, no kappa needed.
        return None

    # np.roots expects highest-degree-first ordering, whereas q_trimmed is lowest-degree-first.
    roots = np.roots(q_trimmed[::-1])
    tol = 1e-6 * max(1.0, alpha)
    if any(abs(r.imag) <= tol and -alpha - tol <= r.real <= alpha + tol for r in roots):
        # A pole lies on [-alpha, alpha]; cannot bound uniformly without knowing X's spectral gap.
        return None

    # Maximize ||(I - lam * A_tilde)^{-1}||_2 = 1 / sigma_min(I - lam * A_tilde) on [-1, 1].
    m = A_tilde.shape[0]
    eye_m = np.eye(m, dtype=complex)
    lambdas = np.linspace(-1.0, 1.0, _HERMITIAN_GRID_POINTS)
    min_sv = min(float(np.linalg.svd(eye_m - lam * A_tilde, compute_uv=False)[-1]) for lam in lambdas)
    if min_sv <= _ZERO_TOL:
        return None
    return _HERMITIAN_SAFETY_MARGIN / min_sv


def apply_rational(  # noqa: D417
    self: BlockEncoding,
    p: Sequence[complex] | np.ndarray,
    q: Sequence[complex] | np.ndarray,
    *,
    eps: float = 1e-3,
    kappa: float | None = None,
) -> BlockEncoding:
    r"""Returns a BlockEncoding representing a rational transformation :math:`p(X) q(X)^{-1}`.

    For a block-encoded operator :math:`X` (Hermitian or non-Hermitian) and polynomials
    :math:`p(x) = \sum_k p_k x^k`, :math:`q(x) = \sum_k q_k x^k` with :math:`q_0 \neq 0`,
    this method returns a BlockEncoding approximating :math:`p(X) q(X)^{-1}` using a single
    inversion pass (or an exact finite evaluation when :math:`q` is constant).

    Parameters
    ----------
    p : Sequence[complex] | np.ndarray
        Static 1-D sequence or NumPy array of numerator polynomial coefficients, ordered from lowest
        to highest degree.
    q : Sequence[complex] | np.ndarray
        Static 1-D sequence or NumPy array of denominator polynomial coefficients, ordered from
        lowest to highest degree. Must have a nonzero constant term ``q[0]``.
    eps : float, optional
        Target precision for the underlying inversion. Default is ``1e-3``.
    kappa : float, optional
        Upper bound on :math:`\|q(X)^{-1}\|_2`. May be omitted (``None``, default) in three cases:

        - **Constant denominator** (:math:`\deg q = 0`): evaluated exactly without inversion.
        - **Hermitian operator** (``self.is_hermitian == True``): inferred automatically whenever
          :math:`q(x)` has no real roots on :math:`[-\alpha, \alpha]`, where :math:`\alpha` is
          ``self.alpha`` (e.g., Cayley transforms or smooth spectral filters).
        - **General / non-Hermitian operator**: inferred automatically when the denominator
          coefficients are small enough relative to :math:`\alpha` that all roots of :math:`q` lie
          well outside the complex disk :math:`|x| \le \alpha` (roughly
          :math:`\max_{k \ge 1} (|q_k / q_0|\,\alpha^k)^{1/k} < 1`, e.g., moderate-step Padé
          approximants of :math:`e^{tX}`).

        Otherwise ``kappa`` must be provided explicitly (raises ``ValueError`` if omitted).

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
    alpha = float(self.alpha)
    A, B, C, D, q_pad, q0, gamma = _companion_realization(p, q, alpha)

    if kappa is not None:
        internal_kappa: float | None = _convert_kappa_bound(kappa, q_pad, q0, alpha, gamma)
    elif self.is_hermitian:
        internal_kappa = _estimate_hermitian_kappa_bound(alpha * A, q_pad, alpha)
    else:
        internal_kappa = None

    m = A.shape[0]
    routing_encoder = None
    if m > 1:
        n_coord = (m - 1).bit_length()
        row0 = alpha * A[0, :]

        def _encode_companion(c, _A_pad):
            return _build_companion_encoding(c, row0, gamma, m, n_coord)

        routing_encoder = _encode_companion

    try:
        return build_state_space_transducer(
            BlockEncoding,
            A,
            B,
            C,
            D,
            [self] * m,
            eps=eps,
            kappa=internal_kappa,
            routing_encoder=routing_encoder,
        )
    except ValueError as err:
        if kappa is None and "Cannot infer kappa" in str(err):
            raise ValueError(
                "Cannot infer kappa automatically; pass an upper bound on ||q(X)^{-1}||_2 via kappa."
            ) from None
        raise
