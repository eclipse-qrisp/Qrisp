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

"""Tests amplitude_amplification under Jasp tracing on QuantumBool, QuantumArray, and oblivious inputs."""

import numpy as np
import pytest

from qrisp import (
    QuantumArray,
    QuantumBool,
    amplitude_amplification,
    fixed_point_amplitude_amplification,
    p,
    ry,
    z,
)
from qrisp.jasp import terminal_sampling


def test_jasp_amplitude_amplification_progression():
    """Tests the mathematical correctness of amplitude amplification over multiple iterations."""

    def state_function(qb):
        ry(np.pi / 8, qb)

    def oracle_function(qb):
        z(qb)

    @terminal_sampling
    def main_jasp(i):
        qb = QuantumBool()
        state_function(qb)
        amplitude_amplification([qb], state_function, oracle_function, iter=i)
        return qb

    assert np.isclose(main_jasp(0)[True], 0.04, atol=1e-2)
    assert np.isclose(main_jasp(1)[True], 0.31, atol=1e-2)
    assert np.isclose(main_jasp(2)[True], 0.69, atol=1e-2)
    assert np.isclose(main_jasp(3)[True], 0.96, atol=1e-2)


def test_jasp_amplitude_amplification_quantum_array():
    """Tests that amplitude amplification correctly handles QuantumArray inputs."""

    def state_function(qa):
        ry(np.pi / 8, qa[0])

    def oracle_function(qa):
        z(qa[0])

    @terminal_sampling
    def main_jasp():
        qa = QuantumArray(QuantumBool(), shape=(2,))
        state_function(qa)
        amplitude_amplification(qa, state_function, oracle_function, iter=1)
        return qa[0], qa[1]

    mes_res = main_jasp()
    assert np.isclose(mes_res[(True, False)], 0.31, atol=1e-2)


def test_jasp_amplitude_amplification_multiple_variables():
    """Tests that amplitude amplification correctly handles a list of separate variables."""

    def state_function(qb0, qb1):
        ry(np.pi / 8, qb0)

    def oracle_function(qb0, qb1):
        z(qb0)

    @terminal_sampling
    def main_jasp():
        qb0 = QuantumBool()
        qb1 = QuantumBool()
        state_function(qb0, qb1)
        amplitude_amplification([qb0, qb1], state_function, oracle_function, iter=1)
        return qb0

    mes_res = main_jasp()
    assert np.isclose(mes_res[True], 0.31, atol=1e-2)


def test_jasp_amplitude_amplification_oblivious():
    """Tests oblivious amplitude amplification using reflection_indices."""

    def state_function(qa):
        ry(np.pi / 8, qa[0])
        # Act on the second qubit, which we will ignore in reflection
        ry(np.pi / 4, qa[1])

    def oracle_function(qa):
        z(qa[0])

    @terminal_sampling
    def main_jasp():
        qa = QuantumArray(QuantumBool(), shape=(2,))
        state_function(qa)
        amplitude_amplification(qa, state_function, oracle_function, iter=1, reflection_indices=[0])
        return qa[0]

    mes_res = main_jasp()
    assert np.isclose(mes_res[True], 0.31, atol=1e-2)


@pytest.mark.parametrize("p_true", [0.05, 0.2, 0.5, 0.85])
def test_jasp_fixed_point_amplitude_amplification_no_overshoot(p_true):
    """Fixed-point AA guarantees P(good) >= 1 - delta in Jasp mode for all p >= p_min."""
    theta = 2.0 * np.arcsin(np.sqrt(p_true))

    def state_function(qb):
        ry(theta, qb)

    def oracle_function(qb, phase):
        p(phase, qb)

    @terminal_sampling
    def main_jasp():
        qb = QuantumBool()
        state_function(qb)
        fixed_point_amplitude_amplification([qb], state_function, oracle_function, p_min=0.05, delta=0.01)
        return qb

    assert main_jasp().get(True, 0.0) >= 0.99 - 1e-3


def test_jasp_fixed_point_amplitude_amplification_quantum_array_and_oblivious():
    """Fixed-point AA works in Jasp mode with QuantumArray, kwargs_oracle, and reflection_indices."""

    def state_function(qa):
        ry(np.pi / 4, qa[0])
        ry(np.pi / 3, qa[1])

    def oracle_function(qa, phase, idx=0):
        p(phase, qa[idx])

    @terminal_sampling
    def main_jasp():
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
        return qa[0]

    assert main_jasp().get(True, 0.0) >= 0.98 - 1e-3
