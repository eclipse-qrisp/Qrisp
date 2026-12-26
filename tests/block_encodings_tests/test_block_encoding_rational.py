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

"""Tests for BlockEncoding.rational."""

import numpy as np
import pytest
from _helpers import compare_distributions, expected_distribution_from_matrix, sample_postselected

from qrisp import QuantumFloat, QuantumVariable, h, make_jaspr
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings.transformations.rational import (
    _build_companion_encoding,
    _companion_realization,
    _convert_kappa_bound,
)
from qrisp.jasp import count_ops
from qrisp.operators import X, Z


def _eval_matrix_rational(M, p, q):
    """Evaluate p(M) @ q(M)^{-1} classically."""
    n = M.shape[0]
    P = sum(c * np.linalg.matrix_power(M, k) for k, c in enumerate(p))
    Q = sum(c * np.linalg.matrix_power(M, k) for k, c in enumerate(q))
    if not isinstance(P, np.ndarray):
        P = P * np.eye(n)
    if not isinstance(Q, np.ndarray):
        Q = Q * np.eye(n)
    return P @ np.linalg.inv(Q)


def test_rational_validation():
    """rational rejects empty, non-1D, or zero-constant-term denominator polynomials."""
    be = BlockEncoding.from_operator(X(0))

    with pytest.raises(ValueError, match="non-empty 1-D"):
        be.rational([], [1.0])
    with pytest.raises(ValueError, match="non-empty 1-D"):
        be.rational([1.0], [])
    with pytest.raises(ValueError, match="non-empty 1-D"):
        be.rational([[1.0]], [1.0])
    with pytest.raises(ValueError, match="nonzero constant term"):
        be.rational([1.0, 2.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="nonzero constant term"):
        be.rational([1.0], [0.0])
    with pytest.raises(ValueError, match="kappa > 0"):
        be.rational([1.0, 0.5], [1.0, -0.5], kappa=0.0)
    be_non_herm = BlockEncoding.from_array(np.array([[0.2, 0.6], [-0.3, 0.4]], dtype=complex))
    with pytest.raises(ValueError, match=r"Cannot infer kappa automatically.*\|\|q\(X\)\^\{-1\}\|\|_2"):
        be_non_herm.rational([1.0, 1.0], [1.0, -2.0])


@pytest.mark.parametrize(
    ("p", "q"),
    [
        pytest.param([2.0, 1.0], [2.0, -0.8j], id="deg1-complex"),
        pytest.param([1.0, 0.3, 0.05], [2.5, -0.5, 0.12], id="deg2-real"),
        pytest.param([0.5, -0.2, 0.1, 0.02], [1.5, 0.3, -0.1, 0.04], id="deg3-real"),
    ],
)
def test_convert_kappa_bound_upper_bounds_companion_inverse(p, q):
    """_convert_kappa_bound rigorously upper-bounds ||(I - A_tilde ⊗ X_tilde)^{-1}||_2."""
    # Non-Hermitian contraction X_tilde with ||X_tilde||_2 <= 1, alpha = 1.5, q0 != 1.
    alpha = 1.5
    X_mat = np.array([[0.3, 0.7], [-0.4, 0.2]], dtype=complex)
    X_tilde = X_mat / alpha
    assert np.linalg.norm(X_tilde, ord=2) <= 1.0

    A, _, _, _, q_pad, q0, gamma = _companion_realization(p, q, alpha)
    A_tilde = alpha * A
    m = A.shape[0]
    Q_mat = sum(c * np.linalg.matrix_power(X_mat, k) for k, c in enumerate(q))
    kappa_true = float(np.linalg.norm(np.linalg.inv(Q_mat), ord=2))
    L = np.eye(2 * m, dtype=complex) - np.kron(A_tilde, X_tilde)
    L_inv_true = float(np.linalg.norm(np.linalg.inv(L), ord=2))

    bound = _convert_kappa_bound(kappa_true, q_pad, q0, alpha, gamma)
    assert bound >= L_inv_true - 1e-12
    if m == 1:
        assert np.isclose(bound, L_inv_true, rtol=1e-12)


def test_rational_hermitian_auto_kappa_non_contractive():
    """Hermitian Cayley transform infers kappa automatically even when |q1/q0| * alpha >= 1."""
    H = X(0) + 0.5 * Z(0)
    BE_H = BlockEncoding.from_operator(H)
    t = 1.0  # t * BE_H.alpha == 1.5 >= 1, so Neumann bound fails but Hermitian spectral bound succeeds.

    BE_cayley = BE_H.rational([1.0, 1j * t], [1.0, -1j * t], eps=1e-2)
    M_cayley = _eval_matrix_rational(H.to_array(), [1.0, 1j * t], [1.0, -1j * t])

    def prep():
        qv = QuantumVariable(1)
        h(qv[0])
        return qv

    psi = np.array([1.0, 1.0]) / np.sqrt(2)
    res = sample_postselected(BE_cayley, prep)
    compare_distributions(res, expected_distribution_from_matrix(M_cayley, psi), 1, atol=2e-2)


def test_rational_constant_and_polynomial_unroll():
    """Constant and polynomial denominators evaluate exactly without QSVT inversion."""
    H = X(0) + 0.4 * Z(0)
    BE_H = BlockEncoding.from_operator(H)
    M = H.to_array()
    psi = np.array([1.0, 0.0])

    # Constant rational: 3 / 2 * I
    BE_const = BE_H.rational([3.0], [2.0])
    res_const = sample_postselected(BE_const, lambda: QuantumVariable(1))
    compare_distributions(res_const, expected_distribution_from_matrix(1.5 * np.eye(2), psi), 1, atol=1e-6)

    # Pure polynomial (constant denominator q = [2.0]): (1 + 0.5 H + 0.25 H^2) / 2
    p = [1.0, 0.5, 0.25]
    q = [2.0]
    BE_poly = BE_H.rational(p, q)
    res_poly = sample_postselected(BE_poly, lambda: QuantumVariable(1))
    compare_distributions(
        res_poly, expected_distribution_from_matrix(_eval_matrix_rational(M, p, q), psi), 1, atol=1e-6
    )


def test_rational_cayley_transform():
    """Degree-1 rational implements the Cayley transform (I + i t H)(I - i t H)^{-1} via scalar fast path."""
    H = X(0) + 0.5 * Z(0)
    BE_H = BlockEncoding.from_operator(H)
    t = 0.4

    BE_cayley = BE_H.rational([1.0, 1j * t], [1.0, -1j * t], eps=1e-2, kappa=1.0)
    M_cayley = _eval_matrix_rational(H.to_array(), [1.0, 1j * t], [1.0, -1j * t])

    def prep():
        qv = QuantumVariable(1)
        h(qv[0])
        return qv

    psi = np.array([1.0, 1.0]) / np.sqrt(2)
    res = sample_postselected(BE_cayley, prep)
    compare_distributions(res, expected_distribution_from_matrix(M_cayley, psi), 1, atol=2e-2)


def test_rational_pade_approximant():
    """Degree-2 [2/2] Padé approximant of exp(t H) evaluates accurately with automatic kappa inference."""
    H = 0.5 * X(0) + 0.3 * Z(0)
    BE_H = BlockEncoding.from_operator(H)
    t = 0.4

    # [2/2] Padé approximant of exp(t x): (1 + (t/2) x + (t^2/12) x^2) / (1 - (t/2) x + (t^2/12) x^2)
    p = [1.0, 0.5 * t, (t**2) / 12.0]
    q = [1.0, -0.5 * t, (t**2) / 12.0]

    BE_pade = BE_H.rational(p, q, eps=1e-2)
    M_pade = _eval_matrix_rational(H.to_array(), p, q)

    psi = np.array([1.0, 0.0])
    res = sample_postselected(BE_pade, lambda: QuantumVariable(1))
    compare_distributions(res, expected_distribution_from_matrix(M_pade, psi), 1, atol=2e-2)


def test_rational_non_hermitian():
    """rational works on general non-Hermitian BlockEncodings."""
    A = np.array([[0.2, 0.6], [-0.3, 0.4]], dtype=complex)
    BE_A = BlockEncoding.from_array(A)

    p = [1.0, 0.5]
    q = [1.0, -0.25]
    BE_rat = BE_A.rational(p, q, eps=1e-2)
    M_target = _eval_matrix_rational(A, p, q)

    psi = np.array([1.0, 0.0])
    res = sample_postselected(BE_rat, lambda: QuantumVariable(1))
    compare_distributions(res, expected_distribution_from_matrix(M_target, psi), 1, atol=2e-2)


def test_rational_on_linear_combination_subclass():
    """rational works when invoked on a LinearCombinationBlockEncoding subclass."""
    BE0 = BlockEncoding.from_operator(X(0))
    BE1 = BlockEncoding.from_operator(Z(0))
    BE_sum = 0.5 * BE0 + 0.3 * BE1

    p = [1.0, 0.4]
    q = [1.0, -0.2]
    BE_rat = BE_sum.rational(p, q, eps=1e-2)
    M_sum = 0.5 * X(0).to_array() + 0.3 * Z(0).to_array()
    M_target = _eval_matrix_rational(M_sum, p, q)

    psi = np.array([1.0, 0.0])
    res = sample_postselected(BE_rat, lambda: QuantumVariable(1))
    compare_distributions(res, expected_distribution_from_matrix(M_target, psi), 1, atol=2e-2)


@pytest.mark.parametrize(
    ("p", "q"),
    [
        pytest.param([1.0], [1.0, -0.3], id="deg_p_lt_deg_q"),
        pytest.param([1.0, 0.2, 0.1], [1.0, -0.3], id="deg_p_gt_deg_q"),
    ],
)
def test_rational_unequal_degrees(p, q):
    """rational handles unequal numerator and denominator degrees (deg p < deg q and deg p > deg q)."""
    H = 0.5 * X(0) + 0.3 * Z(0)
    BE_H = BlockEncoding.from_operator(H)

    BE_rat = BE_H.rational(p, q, eps=1e-2)
    M_target = _eval_matrix_rational(H.to_array(), p, q)

    psi = np.array([1.0, 0.0])
    res = sample_postselected(BE_rat, lambda: QuantumVariable(1))
    compare_distributions(res, expected_distribution_from_matrix(M_target, psi), 1, atol=2e-2)


@pytest.mark.parametrize(
    ("row0", "gamma", "expected_ancs"),
    [
        pytest.param(np.array([0.4, -0.3]), 0.7, 2, id="m2-real"),
        pytest.param(np.array([0.3 + 0.2j, -0.4j, 0.25]), 0.6, 2, id="m3-complex-padded"),
        pytest.param(np.array([0.2, -0.1, 0.3, -0.25]), 0.5, 2, id="m4-real"),
        pytest.param(np.array([0.0, 0.0, 0.0]), 0.8, 1, id="m3-subdiag-only"),
    ],
)
def test_companion_encoding_matches_matrix(row0, gamma, expected_ancs):
    """_build_companion_encoding reproduces A_pad accurately with at most 2 ancillas."""
    m = row0.size
    n_coord = (m - 1).bit_length()
    coord_dim = 1 << n_coord

    A_pad = np.zeros((coord_dim, coord_dim), dtype=complex)
    A_pad[0, :m] = row0
    for i in range(1, m):
        A_pad[i, i - 1] = gamma

    be_A = _build_companion_encoding(BlockEncoding, row0, gamma, m, n_coord)
    assert be_A.num_ancs == expected_ancs
    assert np.isclose(float(be_A.alpha), float(np.linalg.norm(row0)) + gamma)

    def prep():
        qf = QuantumFloat(n_coord)
        h(qf)
        return qf

    psi = np.ones(coord_dim, dtype=complex) / np.sqrt(coord_dim)
    res = sample_postselected(be_A, prep)
    compare_distributions(res, expected_distribution_from_matrix(A_pad, psi), n_coord, atol=1e-6)


def test_rational_jasp_tracing_and_count_ops():
    """BlockEncoding.rational traces cleanly with make_jaspr and supports count_ops resource estimation."""
    H = X(0) + 0.5 * Z(0)
    BE_H = BlockEncoding.from_operator(H)
    BE_rat = BE_H.rational([1.0, 0.2j], [1.0, -0.2j], eps=1e-2, kappa=1.0)

    def circuit():
        operand = QuantumFloat(1)
        BE_rat.apply(operand)
        return operand

    jaspr = make_jaspr(circuit)()
    assert jaspr is not None

    ops = count_ops(meas_behavior="0")(circuit)()
    assert ops
