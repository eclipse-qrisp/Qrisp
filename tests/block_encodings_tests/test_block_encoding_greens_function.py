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

"""Tests the BlockEncoding.greens_function transformation and qrisp.gqsp.greens_function."""

import numpy as np
import pytest

from qrisp import QuantumFloat, prepare, terminal_sampling
from qrisp.algorithms.gqsp import greens_function, greens_function_degree, resolvent_degree
from qrisp.block_encodings import BlockEncoding
from qrisp.operators import X, Z

H = Z(0) * Z(1) + 0.5 * X(0) + 0.5 * X(1)
# H is symmetric under bit reversal of the computational basis, so to_array needs no reordering.
H_mat = H.to_array()


def _block_column(BE, vec, n):
    """Return alpha * <i|<0|U|0>|vec> for all i, i.e., the encoded operator applied to vec."""
    operand = QuantumFloat(n)
    prepare(operand, vec)
    ancillas = BE.apply(operand)
    sv = operand.qs.statevector("function")
    zero = {anc: 0 for anc in ancillas}
    return np.array([sv({operand: i, **zero}) for i in range(2**n)]) * float(BE.alpha)


def _success_probability(BE):
    """Return the probability that all ancillas are measured in |0> for the operand state |0>."""

    @terminal_sampling
    def main():
        operand = QuantumFloat(2)
        return BE.apply(operand)

    res_dict = main()
    return sum(p for k, p in res_dict.items() if all(v == 0 for v in k))


def _classical_greens_function(omega, Gamma, E0=0.0):
    return np.linalg.inv((omega + E0 + 1j * Gamma) * np.eye(4) - H_mat)


@pytest.mark.parametrize(("omega", "Gamma", "E0"), [(0.3, 0.2, 0.0), (-0.8, 0.1, 0.5), (2.5, 0.0, -0.2)])
def test_block_encoding_greens_function(omega, Gamma, E0):
    """Test that the encoded block equals (omega + E0 + i Gamma - H)^{-1}."""
    BG = BlockEncoding.from_operator(H).greens_function(omega, Gamma, E0=E0, eps=1e-4)
    vec = np.array([1.0, 0.5, -0.5, 1.0]) / np.sqrt(2.5)
    got = _block_column(BG, vec, 2)
    expected = _classical_greens_function(omega, Gamma, E0) @ vec
    assert np.max(np.abs(got - expected)) <= 1e-3 * np.max(np.abs(expected))


@pytest.mark.parametrize("omega", [-1.5, -0.5, 0.0, 1.0])
def test_block_encoding_greens_function_spectral_function(omega):
    """Test the spectral function from the success probability, A(omega) = Gamma/pi * alpha^2 * P_success."""
    Gamma = 0.2
    BG = BlockEncoding.from_operator(H).greens_function(omega, Gamma, eps=1e-3)
    quantum = Gamma / np.pi * float(BG.alpha) ** 2 * _success_probability(BG)
    classical = -np.imag(_classical_greens_function(omega, Gamma)[0, 0]) / np.pi
    assert np.isclose(quantum, classical, rtol=1e-2, atol=1e-3)


def test_greens_function_degree():
    """Test that greens_function_degree agrees with resolvent_degree at z = omega + E0 + i Gamma."""
    assert greens_function_degree(0.3, 0.1, 2.0, E0=0.5, eps=1e-3) == resolvent_degree(0.8 + 0.1j, 2.0, 1e-3)
    assert greens_function_degree(0.3, 0.01, 1.0) > greens_function_degree(0.3, 0.1, 1.0)


def test_greens_function_negative_gamma():
    """Test that a negative broadening is rejected."""
    BH = BlockEncoding.from_operator(H)
    with pytest.raises(ValueError, match="Gamma must be non-negative"):
        BH.greens_function(0.3, -0.1)
    with pytest.raises(ValueError, match="Gamma must be non-negative"):
        greens_function_degree(0.3, -0.1, 1.0)


def test_greens_function_zero_gamma_inside_spectrum():
    """Test that Gamma = 0 is rejected if the pole lies on the spectral interval."""
    with pytest.raises(ValueError, match="spectral interval"):
        BlockEncoding.from_operator(H).greens_function(0.3, 0.0)


def test_greens_function_operator_input():
    """Test qrisp.gqsp.greens_function with an operator whose identity component is folded into the pole."""
    H_shifted = H + 1.5
    omega, Gamma, E0 = 0.2, 0.2, 1.5
    BG = greens_function(H_shifted, omega, Gamma, E0=E0, eps=1e-4)
    # omega + E0 - (H + 1.5) = omega - H, so the result equals the Green's function of H at E0 = 0.
    vec = np.array([1.0, 0.0, 0.0, 0.0])
    expected = _classical_greens_function(omega, Gamma) @ vec
    got = _block_column(BG, vec, 2)
    assert np.max(np.abs(got - expected)) <= 1e-3 * np.max(np.abs(expected))
    # The identity component does not increase the normalization.
    BG_unshifted = BlockEncoding.from_operator(H).greens_function(omega, Gamma, eps=1e-4)
    assert np.isclose(float(BG.alpha), float(BG_unshifted.alpha))


def test_block_encoding_greens_function_jasp():
    """Test a Jasp frequency sweep with traced omega and explicit K."""
    BH = BlockEncoding.from_operator(H)
    Gamma = 0.2
    K = greens_function_degree(0.0, Gamma, BH.alpha, eps=1e-3)

    def prep():
        return QuantumFloat(2)

    @terminal_sampling
    def main(omega):
        BG = BH.greens_function(omega, Gamma, K=K)
        return BG.apply_rus(prep)()

    for omega in [-1.0, 0.5]:
        res_dict = main(omega)
        amps = np.sqrt([res_dict.get(i, 0) for i in range(4)])
        expected = _classical_greens_function(omega, Gamma)[:, 0]
        assert np.allclose(amps, np.abs(expected) / np.linalg.norm(expected), atol=1e-2)
