# ********************************************************************************
# * Copyright (c) 2024-2026 Contributors to the Eclipse Foundation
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

"""Tests for amplitude_amplification with various input types and oblivious reflection."""

import numpy as np
import pytest

from qrisp import (
    OutcomeArray,
    QuantumArray,
    QuantumBool,
    amplitude_amplification,
    fixed_point_amplitude_amplification,
    p,
    ry,
    z,
)


def test_amplitude_amplification_progression():
    """Tests the mathematical correctness of amplitude amplification over multiple iterations."""

    def state_function(qb):
        ry(np.pi / 8, qb)

    def oracle_function(qb):
        z(qb)

    qb = QuantumBool()
    state_function(qb)
    assert np.isclose(qb.get_measurement()[True], 0.04, atol=1e-2)

    amplitude_amplification([qb], state_function, oracle_function, iter=1)
    assert np.isclose(qb.get_measurement()[True], 0.31, atol=1e-2)

    amplitude_amplification([qb], state_function, oracle_function, iter=1)
    assert np.isclose(qb.get_measurement()[True], 0.69, atol=1e-2)

    amplitude_amplification([qb], state_function, oracle_function, iter=1)
    assert np.isclose(qb.get_measurement()[True], 0.96, atol=1e-2)


def test_amplitude_amplification_quantum_array():
    """Tests that amplitude amplification correctly handles QuantumArray inputs."""

    def state_function(qa):
        ry(np.pi / 8, qa[0])

    def oracle_function(qa):
        z(qa[0])

    qa = QuantumArray(QuantumBool(), shape=(2,))

    state_function(qa)
    amplitude_amplification(qa, state_function, oracle_function, iter=1)

    mes_res = qa.get_measurement()
    target_outcome = OutcomeArray([True, False])
    assert any(k == target_outcome for k in mes_res)
    target_prob = next((p for k, p in mes_res.items() if k == target_outcome), 0.0)
    assert np.isclose(target_prob, 0.31, atol=1e-2)


def test_amplitude_amplification_multiple_variables_list():
    """Tests that amplitude amplification correctly handles a list of separate variables."""

    def state_function(qb0, qb1):
        ry(np.pi / 8, qb0)

    def oracle_function(qb0, qb1):
        z(qb0)

    qb0 = QuantumBool()
    qb1 = QuantumBool()

    state_function(qb0, qb1)
    amplitude_amplification([qb0, qb1], state_function, oracle_function, iter=1)
    assert np.isclose(qb0.get_measurement()[True], 0.31, atol=1e-2)


def test_amplitude_amplification_multiple_variables_tuple():
    """Tests that amplitude amplification correctly handles a tuple of separate variables."""

    def state_function(qb0, qb1):
        ry(np.pi / 8, qb0)

    def oracle_function(qb0, qb1):
        z(qb0)

    qb0 = QuantumBool()
    qb1 = QuantumBool()

    state_function(qb0, qb1)
    amplitude_amplification((qb0, qb1), state_function, oracle_function, iter=1)
    assert np.isclose(qb0.get_measurement()[True], 0.31, atol=1e-2)


def test_amplitude_amplification_oblivious():
    """Tests oblivious amplitude amplification using reflection_indices."""

    def state_function(qa):
        ry(np.pi / 8, qa[0])
        # Act on the second qubit, which we will ignore in reflection
        ry(np.pi / 4, qa[1])

    def oracle_function(qa):
        z(qa[0])

    qa = QuantumArray(QuantumBool(), shape=(2,))

    # Perform reflection ONLY with respect to the first variable (index 0)
    state_function(qa)
    amplitude_amplification(qa, state_function, oracle_function, iter=1, reflection_indices=[0])

    # Check that the amplification still succeeded on the targeted qubit
    assert np.isclose(qa[0].get_measurement()[True], 0.31, atol=1e-2)


@pytest.mark.parametrize("p_true", [0.05, 0.2, 0.5, 0.85])
def test_fixed_point_amplitude_amplification_no_overshoot(p_true):
    """Fixed-point AA guarantees P(good) >= 1 - delta for all p >= p_min without overshooting."""
    theta = 2.0 * np.arcsin(np.sqrt(p_true))

    def state_function(qb):
        ry(theta, qb)

    def oracle_function(qb, phase):
        p(phase, qb)

    qb = QuantumBool()
    state_function(qb)
    fixed_point_amplitude_amplification([qb], state_function, oracle_function, p_min=0.05, delta=0.01)

    assert qb.get_measurement().get(True, 0.0) >= 0.99 - 1e-3


def test_fixed_point_amplitude_amplification_types_and_oblivious():
    """Fixed-point AA supports QuantumArray, multiple variables, kwargs_oracle, and reflection_indices."""

    def state_function(qa):
        ry(np.pi / 4, qa[0])
        ry(np.pi / 3, qa[1])

    def oracle_function(qa, phase, idx=0):
        p(phase, qa[idx])

    qa = QuantumArray(QuantumBool(), shape=(2,))
    state_function(qa)
    fixed_point_amplitude_amplification(
        qa,
        state_function,
        oracle_function,
        p_min=0.1,
        delta=0.02,
        kwargs_oracle={"idx": 0},
        reflection_indices=[0],
    )
    assert qa[0].get_measurement().get(True, 0.0) >= 0.98 - 1e-3

    # Multiple variables as tuple
    def state_two(qb0, qb1):
        ry(np.pi / 4, qb0)

    def oracle_two(qb0, qb1, phase):
        p(phase, qb0)

    qb0, qb1 = QuantumBool(), QuantumBool()
    state_two(qb0, qb1)
    fixed_point_amplitude_amplification((qb0, qb1), state_two, oracle_two, p_min=0.1, delta=0.02)
    assert qb0.get_measurement().get(True, 0.0) >= 0.98 - 1e-3


def test_fixed_point_amplitude_amplification_edge_cases_and_validation():
    """Fixed-point AA handles p_min >= 1 - delta as a no-op and rejects invalid p_min/delta."""
    qb = QuantumBool()
    ry(np.pi / 2, qb)
    fixed_point_amplitude_amplification(
        qb, lambda q: ry(np.pi / 2, q), lambda q, phase: p(phase, q), p_min=1.0, delta=0.01
    )
    assert np.isclose(qb.get_measurement().get(True, 0.0), 0.5, atol=1e-2)

    for bad_p in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError, match="p_min"):
            fixed_point_amplitude_amplification(qb, lambda q: None, lambda q, phase: None, p_min=bad_p)
    for bad_delta in (0.0, -0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="delta"):
            fixed_point_amplitude_amplification(qb, lambda q: None, lambda q, phase: None, p_min=0.1, delta=bad_delta)
