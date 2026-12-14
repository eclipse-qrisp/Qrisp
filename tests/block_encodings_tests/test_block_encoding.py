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

"""Tests for the BlockEncoding class in qrisp.block_encodings."""

import warnings

import numpy as np
import pytest
from _helpers import compare_distributions, postselect_results, sample_postselected

from qrisp import (
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    cx,
    h,
    jaspify,
    measure,
    multi_measurement,
    prepare,
    ry,
    terminal_sampling,
    x,
)
from qrisp.block_encodings import BlockEncoding
from qrisp.misc.exceptions import QrispDeprecationWarning
from qrisp.operators import X, Y, Z


def test_block_encoding_from_array():
    A = np.array([[0, 1, 0, 1], [1, 0, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]])
    B = BlockEncoding.from_array(A)

    @terminal_sampling
    def main():
        return B.apply_rus(lambda: QuantumFloat(2))()

    res = main()
    assert res == {1.0: 0.5, 3.0: 0.5}


def test_block_encoding_from_lcu():
    def f0(x):
        x -= 1

    def f1(x):
        x += 1

    BE = BlockEncoding.from_lcu(np.array([1.0, 1.0]), [f0, f1])

    @terminal_sampling
    def main():
        return BE.apply_rus(lambda: QuantumFloat(2))()

    res = main()
    assert res == {1.0: 0.5, 3.0: 0.5}


def test_block_encoding_from_operator():
    H = X(0) * X(1) + 0.2 * Y(0) * Y(1)
    B = BlockEncoding.from_operator(H)

    @terminal_sampling
    def main():
        return B.apply_rus(lambda: QuantumFloat(2))()

    res = main()
    assert res == {3.0: 1.0}


def test_block_encoding_from_eye():

    # k = 0: ones on the main diagonal
    BE1 = BlockEncoding.from_eye(diagonal_index=0)

    # k = -4: ones on the fourth lower subdiagonal
    # (non-cyclic) shift |x> -> |x+4>
    BE2 = BlockEncoding.from_eye(diagonal_index=-4)

    BE3 = BE1.kron(BE2)

    def operand_prep():
        operand1 = QuantumFloat(3)
        operand2 = QuantumFloat(3)
        h(operand1)
        cx(operand1, operand2)
        return operand1, operand2

    @terminal_sampling
    def main():
        operand1, operand2 = BE3.apply_rus(operand_prep)()
        return operand1, operand2

    res_dict = main()
    assert res_dict == pytest.approx({(0.0, 4.0): 0.25, (1.0, 5.0): 0.25, (2.0, 6.0): 0.25, (3.0, 7.0): 0.25})


def test_block_encoding_from_projector():

    # Define projector P = |1><+|
    P = BlockEncoding.from_projector(1, lambda qv: h(qv))

    # Prepare operand in superposition state
    def operand_prep():
        operand = QuantumFloat(2)
        h(operand)
        return operand

    @terminal_sampling
    def main():
        return P.apply_rus(operand_prep)()

    res = main()
    assert res == {1.0: 1.0}


def test_block_encoding_from_projector_value_error():

    with pytest.raises(ValueError) as excinfo:
        P = BlockEncoding.from_projector(1, (2, 3))

    assert "Size mismatch: left has 1 elements, but right has 2" in str(excinfo.value)


def test_block_encoding_apply():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    operand = QuantumFloat(2)
    ancillas = BE.apply(operand)

    res_dict = multi_measurement(ancillas + [operand])
    assert res_dict == {(0, 0): 0.25, (0, 3): 0.25, (1, 0): 0.25, (1, 3): 0.25}


def test_block_encoding_apply_value_error():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    wrong_operands = (QuantumFloat(2), QuantumFloat(2))
    with pytest.raises(ValueError) as excinfo:
        ancillas = BE.apply(*wrong_operands)

    assert "Operation expected 1 operands, but got 2" in str(excinfo.value)


def test_block_encoding_apply_rus_type_error():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    wrong_operands = (QuantumFloat(2), QuantumFloat(2))
    with pytest.raises(TypeError) as excinfo:
        operands = BE.apply_rus(wrong_operands)()

    assert "Expected 'operand_prep' to be a callable, but got" in str(excinfo.value)


def test_block_encoding_apply_rus_value_error():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    def wrong_operand_prep():
        return QuantumFloat(2), QuantumFloat(2)

    with pytest.raises(ValueError) as excinfo:
        operands = BE.apply_rus(wrong_operand_prep)()

    assert "Operation expected 1 operands, but got 2" in str(excinfo.value)


def test_block_encoding_apply_aa_jasp():
    """apply_aa boosts ancilla-|0> probability to >= 1 - delta in Jasp mode and handles zero-ancilla encodings."""
    BE = BlockEncoding.from_operator(X(0) * X(1) + 0.5 * Z(0) * Z(1))

    def operand_prep(phi):
        qv = QuantumFloat(2)
        ry(phi, qv[0])
        return qv

    @terminal_sampling
    def run_aa(phi):
        operand, ancillas = BE.apply_aa(operand_prep, p_min=0.2, delta=0.01)(phi)
        return operand, *ancillas

    ref = sample_postselected(BE, lambda: operand_prep(np.pi / 4))
    dist, p_success = postselect_results(run_aa(np.pi / 4), return_success_prob=True)
    assert p_success >= 0.99 - 1e-3
    compare_distributions(dist, ref, 2, atol=1e-4)

    BE_no_anc = BlockEncoding(1.0, [], lambda qv: x(qv[0]))

    @terminal_sampling
    def run_no_anc():
        op, ancs = BE_no_anc.apply_aa(lambda: QuantumFloat(1), p_min=0.5)()
        assert ancs == []
        return op

    assert np.isclose(run_no_anc().get(1.0, 0.0), 1.0)


def test_block_encoding_apply_aa_static():
    """apply_aa boosts ancilla-|0> probability to >= 1 - delta and preserves the target state in static mode."""
    BE = BlockEncoding.from_operator(X(0) * X(1) + 0.5 * Z(0) * Z(1))

    def operand_prep(phi):
        qv = QuantumFloat(2)
        ry(phi, qv[0])
        return qv

    ref = sample_postselected(BE, lambda: operand_prep(np.pi / 4))
    operand, ancillas = BE.apply_aa(operand_prep, p_min=0.2, delta=0.02)(np.pi / 4)
    dist, p_success = postselect_results(multi_measurement([operand, *ancillas]), return_success_prob=True)
    assert p_success >= 0.98 - 1e-3
    compare_distributions(dist, ref, 2, atol=1e-4)


def test_block_encoding_apply_aa_low_p():
    """apply_aa amplifies a low-probability block encoding to >= 1 - delta."""
    theta = 0.25  # P(anc == 0) = sin^2(0.25) ~ 0.061

    def low_p_unitary(anc, op):
        x(anc[0])
        ry(2 * theta, anc[0])
        x(op[0])

    BE_low = BlockEncoding(1.0 / np.sin(theta), [QuantumBool()], low_p_unitary)

    @terminal_sampling
    def run_low():
        op, ancs = BE_low.apply_aa(lambda: QuantumFloat(1), p_min=0.05, delta=0.01)()
        return op, *ancs

    dist, p_success = postselect_results(run_low(), return_success_prob=True)
    assert p_success >= 0.99 - 1e-3
    assert np.isclose(dist.get(1.0, 0.0), 1.0)


def test_block_encoding_apply_aa_validation():
    """apply_aa rejects invalid operand_prep, p_min, delta, and multi-operand encodings."""
    BE = BlockEncoding.from_operator(X(0) + 0.5 * Z(0))

    with pytest.raises(TypeError, match="Expected 'operand_prep' to be a callable"):
        BE.apply_aa(QuantumFloat(1), p_min=0.1)
    with pytest.raises(ValueError, match="p_min"):
        BE.apply_aa(lambda: QuantumFloat(1), p_min=0.0)
    with pytest.raises(ValueError, match="delta"):
        BE.apply_aa(lambda: QuantumFloat(1), p_min=0.1, delta=1.0)
    with pytest.raises(ValueError, match="Operation expected 1 operands, but got 2"):
        BE.apply_aa(lambda: (QuantumFloat(1), QuantumFloat(1)), p_min=0.1)()

    BE_kron = BlockEncoding.from_operator(X(0)).kron(BlockEncoding.from_operator(Z(0)))
    with pytest.raises(ValueError, match="single-operand"):
        BE_kron.apply_aa(lambda: (QuantumFloat(1), QuantumFloat(1)), p_min=0.1)


def test_block_encoding_ev():
    H = X(0) * X(1) + 0.5 * Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    def operand_prep(phi):
        qv = QuantumFloat(2)
        ry(phi, qv[0])
        return qv

    @jaspify(terminal_sampling=True)
    def main(BE):
        ev = BE.expectation_value(operand_prep, shots=1_000_000)(np.pi / 4)
        return ev

    # Jasp mode (Dynamic Execution): Hadamard test
    be_ev_jasp = main(BE)

    # Standard mode (Static Execution): Hadamard test
    be_ev = BE.expectation_value(operand_prep, shots=1_000_000)(np.pi / 4)

    # Standard mode (Static Execution): Pauli measurements
    op_ev = H.expectation_value(operand_prep, atol=0.001)(np.pi / 4)

    assert np.abs(be_ev_jasp - be_ev) < 1e-2
    assert np.abs(be_ev - op_ev) < 1e-2


def test_block_encoding_ev_type_error():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    wrong_operands = (QuantumFloat(2), QuantumFloat(2))
    with pytest.raises(TypeError) as excinfo:
        ev = BE.expectation_value(wrong_operands)()

    assert "Expected 'operand_prep' to be a callable, but got" in str(excinfo.value)


def test_block_encoding_ev_value_error():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    def wrong_operand_prep():
        return QuantumFloat(2), QuantumFloat(2)

    with pytest.raises(ValueError) as excinfo:
        ev = BE.expectation_value(wrong_operand_prep)()

    assert "Operation expected 1 operands, but got 2" in str(excinfo.value)


def test_block_encoding_resources():
    H = X(0) * X(1) + 0.5 * Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    res_dict = BE.resources(QuantumFloat(2))
    # {'gate counts': {'x': 3, 'cz': 2, 'u3': 2, 'cx': 4, 'gphase': 2},
    # 'depth': 12, 'qubits': 4}
    assert isinstance(res_dict["gate counts"], dict)
    assert isinstance(res_dict["depth"], int)
    assert isinstance(res_dict["qubits"], int)


def test_block_encoding_resources_max_allocations_deprecated():
    """``max_allocations`` is deprecated: it warns only when passed and does not change the result."""
    H = X(0) * X(1) + 0.5 * Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    with warnings.catch_warnings():
        warnings.simplefilter("error", QrispDeprecationWarning)
        res_default = BE.resources(QuantumFloat(2))

    with pytest.warns(QrispDeprecationWarning, match="max_allocations"):
        res_deprecated = BE.resources(QuantumFloat(2), max_allocations=1)

    assert res_deprecated == res_default


def test_block_encoding_resources_value_error():
    H = X(0) * X(1) + Z(0) * Z(1)
    BE = BlockEncoding.from_operator(H)

    wrong_operands = (QuantumFloat(2), QuantumFloat(2))
    with pytest.raises(ValueError) as excinfo:
        res_dict = BE.resources(*wrong_operands)

    assert "Operation expected 1 operands, but got 2" in str(excinfo.value)


def test_block_encoding_alpha_dynamic():

    @terminal_sampling
    def main():

        a = QuantumFloat(2)
        x(a)
        # b is dynamic
        b = measure(a)

        def U(qv):
            x(qv)

        BE1 = BlockEncoding(b, [], U)
        BE2 = BlockEncoding(1, [], U)
        BE = BE1 + BE2

        return BE.apply_rus(lambda: QuantumVariable(2))()

    res = main()
    assert res == {3: 1.0}

    @terminal_sampling
    def main():

        a = QuantumFloat(1)
        x(a)
        # b is dynamic
        b = measure(a)

        def U1(qv):
            x(qv)

        def U2(qv):
            pass

        BE1 = BlockEncoding(b, [], U1)
        BE2 = BlockEncoding(1, [], U2)
        BE = BE1 + BE2

        return BE.apply_rus(lambda: QuantumVariable(2))()

    res = main()
    assert res == {0: 0.5, 3: 0.5}


def test_block_encoding_dagger():
    """This test verifies that the dagger of a block-encoding correctly implements the Hermitian conjugate of the operator.
    We construct a block-encoding for a non-Hermitian matrix A, apply the dagger to get a block-encoding for A^†,
    and then use it to perform state transformation and compare with classical results.
    """
    N = 8
    A = np.eye(N, k=1) + 1 * np.eye(N)
    A[N - 1, 0] = 1

    b = np.array([0, 1, 1, 0, 1, 0, 0, 1])

    # Define identity and shift unitaries for LCU construction
    def id(qv):
        pass

    def U(qv):
        qv -= 1

    BA = BlockEncoding.from_lcu(np.array([1.0, 1.0]), [id, U])
    BA_dg = BA.dagger()

    def operand_prep():
        operand = QuantumFloat(3)
        prepare(operand, b)
        return operand

    @terminal_sampling
    def main():
        operand = BA_dg.apply_rus(operand_prep)()
        return operand

    res_dict = main()
    amps = np.sqrt([res_dict.get(i, 0) for i in range(len(b))])
    expected = A.conj().T @ b / np.linalg.norm(A.conj().T @ b)
    assert np.allclose(amps, expected, atol=1e-6)
