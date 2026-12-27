# ********************************************************************************
# * Copyright (c) 2025-2026 Contributors to the Eclipse Foundation
# *
# * See the NOTICE file(s) distributed with this work for additional
# * information regarding copyright ownership.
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

"""Tests the LCU function with Pauli Hamiltonian unitaries and coefficients."""

import numpy as np
import pytest

from qrisp import LCU, QuantumVariable, prepare, terminal_sampling
from qrisp.misc.exceptions import QrispDeprecationWarning
from qrisp.operators import A, C, QubitOperator, X, Y, Z


def test_operators_LCU():

    @terminal_sampling
    def main():

        H = 2 * X(0) * X(1) - Z(0) * Z(1)

        coeffs, unitaries, is_hermitian = H.lcu_decomposition()
        assert is_hermitian is True

        def operand_prep():
            return QuantumVariable(2)

        def state_prep(case):
            prepare(case, np.sqrt(coeffs))

        qv = LCU(operand_prep, state_prep, unitaries)
        return qv

    res_dict = main()

    for k, v in res_dict.items():
        res_dict[k] = v**0.5
    for k, v in res_dict.items():
        res_dict[k] = v / res_dict[0]

    # print(res_dict)
    # {3: 2.0000002235174685, 0: 1.0}

    assert (np.abs(res_dict[0] - 1)) < 1e-4
    assert (np.abs(res_dict[3] - 2)) < 1e-4


def test_operators_lcu_decomposition():
    """Verify QubitOperator.lcu_decomposition() for Hermitian and non-Hermitian operators."""
    op = (1 + 2j) * X(0) * X(1) - 1j * Z(0) * Z(1)
    _, _, is_hermitian = op.lcu_decomposition()
    assert is_hermitian is False
    assert (A(0) + C(0)).lcu_decomposition()[2] is True
    assert (A(0) - 0.5j * Y(0)).lcu_decomposition()[2] is True
    assert A(0).lcu_decomposition()[2] is False

    @terminal_sampling
    def main():
        coeffs, unitaries, _ = op.lcu_decomposition()

        def operand_prep():
            return QuantumVariable(2)

        def state_prep(case):
            prepare(case, np.sqrt(coeffs))

        return LCU(operand_prep, state_prep, unitaries)

    res_dict = main()
    # op |00> = (1 + 2j)|11> - 1j|00>; probabilities proportional to |1+2j|^2 = 5 and |-1j|^2 = 1
    assert np.isclose(res_dict[3], 5 / 6, atol=1e-4)
    assert np.isclose(res_dict[0], 1 / 6, atol=1e-4)


def test_operators_unitaries_deprecated():
    """Verify QubitOperator.unitaries() emits QrispDeprecationWarning and preserves hermitization."""
    H = 2 * X(0) * X(1) - Z(0) * Z(1)
    with pytest.warns(QrispDeprecationWarning, match="lcu_decomposition"):
        unitaries, coeffs = H.unitaries()

    assert len(unitaries) == 2
    assert np.allclose(sorted(coeffs), [1.0, 2.0])

    # Non-Hermitian operator is still hermitized by the deprecated unitaries() method
    with pytest.warns(QrispDeprecationWarning, match="lcu_decomposition"):
        unitaries_nh, coeffs_nh = A(0).unitaries()

    # (A(0) + C(0)) / 2 = 0.5 * X(0)
    assert len(unitaries_nh) == 1
    assert np.allclose(coeffs_nh, [0.5])


def test_operators_lcu_decomposition_relative_tolerance():
    """Verify lcu_decomposition() uses relative tolerance for large-scale Hermitian operators."""
    rng = np.random.default_rng(0)
    M = rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))
    H = 0.5 * (M + M.conj().T)

    op_herm = QubitOperator.from_matrix(1e6 * H)
    assert op_herm.lcu_decomposition()[2] is True

    op_non_herm = QubitOperator.from_matrix(1e6 * (H + 1e-8j * H))
    assert op_non_herm.lcu_decomposition()[2] is False
