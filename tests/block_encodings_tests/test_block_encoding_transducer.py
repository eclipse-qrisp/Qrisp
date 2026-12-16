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

"""Tests for the private state-space transducer backend."""

import numpy as np
import pytest
from _helpers import compare_distributions, sample_postselected

from qrisp import QuantumFloat, QuantumVariable, h, make_jaspr, x
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings._backends._state_space import build_state_space_transducer
from qrisp.jasp import count_ops, qache
from qrisp.operators import X, Y, Z


def _expected_distribution_from_matrix(M, psi):
    """Return normalized computational-basis outcome probabilities for M @ psi."""
    out = M @ psi
    probs = np.abs(out) ** 2
    probs = probs / np.sum(probs)
    return {k: float(probs[k]) for k in range(len(probs))}


def test_state_space_backend_is_private():
    """State-space transducer backend is not exposed on the public BlockEncoding API."""
    assert not hasattr(BlockEncoding, "from_transducer")


def test_state_space_validation():
    """build_state_space_transducer rejects invalid shapes, types, methods, and missing kappa."""
    be = BlockEncoding.from_operator(X(0))
    be2 = BlockEncoding(1, [], lambda a, b: None, num_ops=2)

    with pytest.raises(ValueError, match="Unknown transducer method"):
        build_state_space_transducer(BlockEncoding, [[0]], [1], [1], 0, [be], method="bad")
    with pytest.raises(ValueError, match="At least one block encoding"):
        build_state_space_transducer(BlockEncoding, np.zeros((0, 0)), [], [], 0, [])
    with pytest.raises(TypeError, match="BlockEncoding"):
        build_state_space_transducer(BlockEncoding, [[0]], [1], [1], 0, ["not_a_be"])
    with pytest.raises(ValueError, match="same number of operands"):
        build_state_space_transducer(BlockEncoding, np.zeros((2, 2)), [1, 1], [1, 1], 0, [be, be2])
    with pytest.raises(ValueError, match="shape"):
        build_state_space_transducer(BlockEncoding, np.zeros((2, 2)), [1], [1], 0, [be])
    with pytest.raises(ValueError, match="nilpotent"):
        build_state_space_transducer(BlockEncoding, [[0.5]], [1], [1], 0, [be], method="unroll")
    with pytest.raises(ValueError, match="kappa"):
        build_state_space_transducer(BlockEncoding, [[1.5]], [1], [1], 0, [be], method="qsvt")


def test_transducer_unroll_multivariate_polynomial():
    """Nilpotent transducer computes non-commuting polynomial D + X0 X1 + 0.5 X1 X0 exactly."""
    H0 = X(0) + 0.3 * Z(0)
    H1 = Y(0) + 0.4 * Z(0)
    BE0 = BlockEncoding.from_operator(H0)
    BE1 = BlockEncoding.from_operator(H1)

    # Ports: 0 -> X0, 1 -> X1, 2 -> X0, 3 -> X1
    # Feed B = [0, 1, 0.5, 0], A routes 1 -> 0 (X0 X1) and 2 -> 3 (X1 X0), C reads [1, 0, 0, 1], D = 0.25.
    A = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    B = np.array([0.0, 1.0, 0.5, 0.0])
    C = np.array([1.0, 0.0, 0.0, 1.0])
    D = 0.25

    BE_t = build_state_space_transducer(BlockEncoding, A, B, C, D, [BE0, BE1, BE0, BE1], method="unroll")

    M0 = H0.to_array()
    M1 = H1.to_array()
    M_target = D * np.eye(2) + M0 @ M1 + 0.5 * (M1 @ M0)
    psi = np.array([1.0, 0.0])

    res = sample_postselected(BE_t, lambda: QuantumVariable(1))
    expected = _expected_distribution_from_matrix(M_target, psi)
    compare_distributions(res, expected, 1, atol=1e-6)


def test_transducer_unroll_non_power_of_two_ports():
    """Non-power-of-two port count (m=3, padded to 4) evaluates D + X0 X1 + X2 accurately."""
    H0 = X(0)
    H1 = Z(0) + 0.5 * X(0)
    H2 = Y(0)
    BE0 = BlockEncoding.from_operator(H0)
    BE1 = BlockEncoding.from_operator(H1)
    BE2 = BlockEncoding.from_operator(H2)

    A = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    B = np.array([0, 1, 1], dtype=float)
    C = np.array([1, 0, 1], dtype=float)
    D = 0.5

    BE_t = build_state_space_transducer(BlockEncoding, A, B, C, D, [BE0, BE1, BE2])
    M_target = D * np.eye(2) + H0.to_array() @ H1.to_array() + H2.to_array()
    psi = np.array([1.0, 0.0])

    res = sample_postselected(BE_t, lambda: QuantumVariable(1))
    compare_distributions(res, _expected_distribution_from_matrix(M_target, psi), 1, atol=1e-6)


def test_cayley_transducer():
    """Single-port QSVT transducer implements the Cayley transform (I + i t H)(I - i t H)^{-1}."""
    H = X(0) + 0.5 * Z(0)
    BE_H = BlockEncoding.from_operator(H)
    t = 0.4

    BE_cayley = build_state_space_transducer(
        BlockEncoding,
        A=np.array([[1j * t]]),
        B=np.array([np.sqrt(2) * 1j * t]),
        C=np.array([np.sqrt(2)]),
        D=1.0,
        block_encodings=[BE_H],
        eps=1e-2,
        kappa=1.0,
    )

    M_H = H.to_array()
    M_cayley = (np.eye(2) + 1j * t * M_H) @ np.linalg.inv(np.eye(2) - 1j * t * M_H)

    def prep():
        qv = QuantumVariable(1)
        h(qv[0])
        return qv

    psi = np.array([1.0, 1.0]) / np.sqrt(2)
    res = sample_postselected(BE_cayley, prep)
    compare_distributions(res, _expected_distribution_from_matrix(M_cayley, psi), 1, atol=2e-2)


def test_transducer_qsvt_multivariate_rational():
    """Multi-port QSVT transducer implements a non-commuting rational function of two operators."""
    H0 = X(0)
    H1 = Z(0)
    BE0 = BlockEncoding.from_operator(H0)
    BE1 = BlockEncoding.from_operator(H1)

    # Contractive 2x2 feedback matrix A coupling X0 and X1.
    A = np.array([[0.1, 0.25], [-0.2, 0.15]])
    B = np.array([1.0, 0.5])
    C = np.array([0.8, -0.4])
    D = 0.3

    BE_t = build_state_space_transducer(BlockEncoding, A, B, C, D, [BE0, BE1], eps=1e-2)

    M0 = H0.to_array()
    M1 = H1.to_array()
    Delta = np.block([[M0, np.zeros((2, 2))], [np.zeros((2, 2)), M1]])
    A_kron = np.kron(A, np.eye(2))
    B_kron = np.kron(B[:, None], np.eye(2))
    C_kron = np.kron(C[None, :], np.eye(2))
    M_target = D * np.eye(2) + C_kron @ Delta @ np.linalg.inv(np.eye(4) - A_kron @ Delta) @ B_kron

    psi = np.array([1.0, 0.0])
    res = sample_postselected(BE_t, lambda: QuantumVariable(1))
    compare_distributions(res, _expected_distribution_from_matrix(M_target, psi), 1, atol=2e-2)


def test_transducer_shared_child_traced_once_and_counts_ops():
    """Repeated qached child encodings in a transducer share one trace and support resource estimation."""
    executions = []

    @qache
    def counted(operand):
        executions.append(None)
        x(operand[0])

    shared = BlockEncoding(1, [], counted)
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    BE_t = build_state_space_transducer(
        BlockEncoding, A, [0.0, 1.0], [1.0, 0.0], 0.0, [shared, shared], method="unroll"
    )

    def circuit():
        operand = QuantumFloat(2)
        BE_t.apply(operand)
        return operand

    make_jaspr(circuit)()
    assert len(executions) == 1

    ops = count_ops(meas_behavior="0")(circuit)()
    assert ops
