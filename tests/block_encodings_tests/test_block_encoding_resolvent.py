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

"""Tests the BlockEncoding.resolvent transformation and qrisp.gqsp.resolvent."""

import numpy as np
import pytest
from numpy.polynomial import chebyshev

from qrisp import QuantumFloat, QuantumVariable, prepare, terminal_sampling
from qrisp.algorithms.gqsp import resolvent, resolvent_degree
from qrisp.algorithms.gqsp.resolvent import _chebyshev_coeffs, _distance_to_interval
from qrisp.block_encodings import BlockEncoding
from qrisp.operators import X, Z
from qrisp.operators.fermionic import a, c

A = np.array(
    [
        [0.73255474, 0.14516978, -0.14510851, -0.0391581],
        [0.14516978, 0.68701415, -0.04929867, -0.00999921],
        [-0.14510851, -0.04929867, 0.76587818, -0.03420339],
        [-0.0391581, -0.00999921, -0.03420339, 0.58862043],
    ]
)
b = np.array([0.0, 1.0, 1.0, 1.0]) / np.sqrt(3)

# alpha * dist(z, [-lambda, lambda]) is 1 for an optimal block encoding. Allow headroom so that the test checks
# behaviour, not the normalization of one particular circuit construction.
MAX_NORMALIZATION_OVERHEAD = 1.6


def _block_column(BE, vec, n):
    """Return alpha * <i|<0|U|0>|vec> for all i, i.e., the encoded operator applied to vec."""
    operand = QuantumFloat(n)
    prepare(operand, vec)
    ancillas = BE.apply(operand)
    sv = operand.qs.statevector("function")
    zero = {anc: 0 for anc in ancillas}
    return np.array([sv({operand: i, **zero}) for i in range(2**n)]) * float(BE.alpha)


def _qrisp_order(H_mat):
    """Convert a big-endian matrix from QubitOperator.to_array to the little-endian order of QuantumFloat values."""
    n = int(np.log2(H_mat.shape[0]))
    perm = [int(format(i, f"0{n}b")[::-1], 2) for i in range(2**n)]
    return H_mat[np.ix_(perm, perm)]


def _assert_close(got, expected, rtol):
    assert np.max(np.abs(got - expected)) <= rtol * np.max(np.abs(expected))


@pytest.mark.parametrize("x", [0.3 + 0.1j, 0.95 + 0.02j, -0.5 + 0.3j, 1.2, -1.05, 2.0 - 1.0j])
@pytest.mark.parametrize("eps", [1e-2, 1e-4])
def test_resolvent_series_and_degree(x, eps):
    """Test that the truncated Chebyshev series meets the error bound of resolvent_degree."""
    K = resolvent_degree(x, 1.0, eps)
    assert isinstance(K, int)
    assert K >= 1

    t = np.linspace(-1, 1, 4001)
    d = float(_distance_to_interval(x))
    coeffs = np.asarray(_chebyshev_coeffs(x, K))
    err = np.max(np.abs(chebyshev.chebval(t, coeffs) - d / (x - t)))
    assert err <= eps


def test_resolvent_degree_scaling():
    """Test that the degree grows when eps or the distance of the pole from the spectrum decreases."""
    assert resolvent_degree(0.3 + 0.1j, 1.0, 1e-4) > resolvent_degree(0.3 + 0.1j, 1.0, 1e-2)
    assert resolvent_degree(0.3 + 0.01j, 1.0, 1e-3) > resolvent_degree(0.3 + 0.1j, 1.0, 1e-3)
    # Only z / lam matters.
    assert resolvent_degree(0.6 + 0.2j, 2.0, 1e-3) == resolvent_degree(0.3 + 0.1j, 1.0, 1e-3)


@pytest.mark.parametrize("z", [0.5, -1.0, 0.3 + 0.0j])
def test_resolvent_degree_pole_on_interval(z):
    """Test that a pole on the spectral interval is rejected."""
    with pytest.raises(ValueError, match="spectral interval"):
        resolvent_degree(z, 1.0)


# For |x| >~ 1e8, x * x - 1 rounds to x * x, so x - s cancels to 0 and log|r| fails.
@pytest.mark.parametrize("x", [1e4, 1e9, 2.0**30, -(2.0**30), 1e9j, 1e6 + 1e6j])
def test_resolvent_far_pole(x):
    """Test that poles far from the spectrum give a finite degree and accurate coefficients."""
    K = resolvent_degree(x, 1.0, 1e-6)
    assert isinstance(K, int)
    assert K >= 1

    r, s = 1.0 / (2.0 * x), x  # leading order of the small root and sqrt(x^2 - 1) for |x| >> 1
    coeffs = np.asarray(_chebyshev_coeffs(x, 1))
    d = float(_distance_to_interval(x))
    np.testing.assert_allclose(coeffs, [d / s, 2.0 * d * r / s], rtol=1e-6)


@pytest.mark.parametrize("eps", [0.0, 1.0, -0.1])
def test_resolvent_degree_invalid_eps(eps):
    """Test that eps outside (0, 1) is rejected."""
    with pytest.raises(ValueError, match="eps"):
        resolvent_degree(0.3 + 0.1j, 1.0, eps)


# BlockEncoding.from_array(A).alpha = 1.138, so real z must satisfy |z| > 1.138.
@pytest.mark.parametrize("z", [0.7 + 0.1j, -0.2 + 0.3j, 1.5, -1.3, 0.5 - 0.2j])
def test_block_encoding_resolvent(z):
    """Test that the encoded block equals (z - A)^{-1} including phase and normalization."""
    BR = BlockEncoding.from_array(A).resolvent(z, eps=1e-4)
    expected = np.linalg.solve(z * np.eye(4) - A, b)
    _assert_close(_block_column(BR, b, 2), expected, rtol=1e-3)


def test_block_encoding_resolvent_normalization():
    """Test that alpha is within a small factor of the optimal value 1 / dist(z, [-lambda, lambda])."""
    BA = BlockEncoding.from_array(A)
    for z in [0.7 + 0.1j, 1.5, -0.2 + 0.3j]:
        BR = BA.resolvent(z)
        alpha_times_dist = float(BR.alpha) * BA.alpha * float(_distance_to_interval(z / BA.alpha))
        assert 1.0 <= alpha_times_dist <= MAX_NORMALIZATION_OVERHEAD


@pytest.mark.parametrize("z", [0.3 + 1e-17j, 1.0 + 1e-18])
def test_resolvent_degree_pole_extremely_close(z):
    """Test that a pole whose |r| rounds to 1 raises a ValueError instead of an OverflowError."""
    with pytest.raises(ValueError, match="spectral interval"):
        resolvent_degree(z, 1.0)


def test_block_encoding_resolvent_apply_rus():
    """Test the resolvent with repeat-until-success against the normalized classical solution."""
    z = 0.7 + 0.1j
    BR = BlockEncoding.from_array(A).resolvent(z, eps=1e-3)

    def prep_b():
        operand = QuantumVariable(2)
        prepare(operand, b)
        return operand

    @terminal_sampling
    def main():
        return BR.apply_rus(prep_b)()

    res_dict = main()
    amps = np.sqrt([res_dict.get(i, 0) for i in range(4)])
    expected = np.linalg.solve(z * np.eye(4) - A, b)
    assert np.allclose(amps, np.abs(expected) / np.linalg.norm(expected), atol=1e-2)


def test_block_encoding_resolvent_explicit_K():
    """Test that an explicit degree K is used and that K < 1 is rejected."""
    BA = BlockEncoding.from_array(A)
    z = 1.5
    expected = np.linalg.solve(z * np.eye(4) - A, b)
    # The truncation error of degree 2 is about 10% for this z, far above the default eps.
    got = _block_column(BA.resolvent(z, K=2), b, 2)
    assert np.max(np.abs(got - expected)) > 1e-2 * np.max(np.abs(expected))
    _assert_close(_block_column(BA.resolvent(z, K=resolvent_degree(z, BA.alpha, 1e-4)), b, 2), expected, rtol=1e-3)

    with pytest.raises(ValueError, match="at least 1"):
        BA.resolvent(z, K=0)


def test_block_encoding_resolvent_pole_on_interval():
    """Test that a pole on the spectral interval is rejected, also if K is given."""
    BA = BlockEncoding.from_array(A)
    with pytest.raises(ValueError, match="spectral interval"):
        BA.resolvent(0.5)
    with pytest.raises(ValueError, match="spectral interval"):
        BA.resolvent(0.5, K=10)


def test_block_encoding_resolvent_dagger():
    """Test that the dagger of R(z) encodes R(conj(z))."""
    z = 0.7 + 0.1j
    BR_dg = BlockEncoding.from_array(A).resolvent(z, eps=1e-4).dagger()
    expected = np.linalg.solve(np.conj(z) * np.eye(4) - A, b)
    _assert_close(_block_column(BR_dg, b, 2), expected, rtol=1e-3)


def test_block_encoding_resolvent_matmul():
    """Test that R(z) composes with other BlockEncodings."""
    z = -0.2 + 0.3j
    BA = BlockEncoding.from_array(A)
    BRA = BA.resolvent(z, eps=1e-4) @ BA
    expected = np.linalg.solve(z * np.eye(4) - A, A @ b)
    # With the default simulator cutoff (QRISP_SIMULATOR_CUTOFF_RATIO, QRISP_SIMULATOR_FLOAT_THRESH) the error of this
    # deeper product circuit is about 1e-3 regardless of eps. With FLOAT_THRESH=1e-12 and CUTOFF_RATIO=1e-10 it is
    # about 0.6 * eps. A wrong composition (e.g., A R) differs by far more than the tolerance.
    _assert_close(_block_column(BRA, b, 2), expected, rtol=5e-3)


@pytest.mark.parametrize(
    "H",
    [
        0.7 + X(0) * X(1) + 0.3 * Z(1),
        -0.4 + 0.5 * X(0) + Z(0) * Z(1),
        c(0) * a(1) + c(1) * a(0) + 0.5 * c(0) * a(0),
    ],
)
def test_resolvent_operator_input(H):
    """Test operator inputs: the identity component is folded into z and lowers the normalization."""
    z = 0.4 + 0.25j
    BR = resolvent(H, z, eps=1e-4)

    H_qubit = H if not hasattr(H, "to_qubit_operator") else H.to_qubit_operator()
    H_mat = _qrisp_order(H_qubit.to_array())
    n = int(np.log2(H_mat.shape[0]))
    vec = np.ones(2**n) / np.sqrt(2**n)
    expected = np.linalg.solve(z * np.eye(2**n) - H_mat, vec)
    _assert_close(_block_column(BR, vec, n), expected, rtol=1e-3)

    # The identity component is removed before block-encoding, which lowers alpha.
    BR_full = resolvent(BlockEncoding.from_operator(H), z, eps=1e-4)
    assert float(BR.alpha) <= float(BR_full.alpha) + 1e-9


def test_block_encoding_resolvent_jasp():
    """Test the resolvent in Jasp mode with a traced z and explicit K."""
    BA = BlockEncoding.from_array(A)
    K = resolvent_degree(0.7 + 0.1j, BA.alpha, 1e-3)

    def prep_b():
        operand = QuantumVariable(2)
        prepare(operand, b)
        return operand

    @terminal_sampling
    def main(re):
        BR = BA.resolvent(re + 0.1j, K=K)
        return BR.apply_rus(prep_b)()

    res_dict = main(0.7)
    amps = np.sqrt([res_dict.get(i, 0) for i in range(4)])
    expected = np.linalg.solve((0.7 + 0.1j) * np.eye(4) - A, b)
    assert np.allclose(amps, np.abs(expected) / np.linalg.norm(expected), atol=1e-2)


def test_block_encoding_resolvent_jasp_concrete_z():
    """Test that a concrete z inside a Jasp-traced function works without K, and that the pole check still runs."""
    BA = BlockEncoding.from_array(A)
    z = 0.7 + 0.1j

    def prep_b():
        operand = QuantumVariable(2)
        prepare(operand, b)
        return operand

    @terminal_sampling
    def main():
        return BA.resolvent(z).apply_rus(prep_b)()

    res_dict = main()
    amps = np.sqrt([res_dict.get(i, 0) for i in range(4)])
    expected = np.linalg.solve(z * np.eye(4) - A, b)
    assert np.allclose(amps, np.abs(expected) / np.linalg.norm(expected), atol=1e-2)

    @terminal_sampling
    def main_on_interval():
        return BA.resolvent(0.5, K=10).apply_rus(prep_b)()

    with pytest.raises(ValueError, match="spectral interval"):
        main_on_interval()


def test_block_encoding_resolvent_jasp_requires_K():
    """Test that a traced z without explicit K is rejected."""
    BA = BlockEncoding.from_array(A)

    def prep_b():
        operand = QuantumVariable(2)
        prepare(operand, b)
        return operand

    @terminal_sampling
    def main(re):
        BR = BA.resolvent(re + 0.1j)
        return BR.apply_rus(prep_b)()

    with pytest.raises(ValueError, match="Pass K explicitly"):
        main(0.7)
