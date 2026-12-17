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

"""Tests for the reflection primitive with various input types, including under Jasp."""

import numpy as np

from qrisp import (
    OutcomeArray,
    QuantumArray,
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    control,
    cx,
    h,
    multi_measurement,
    reflection,
    ry,
    x,
)
from qrisp.jasp import jrange, terminal_sampling


def ghz(*args):
    """Prepares a GHZ state on the provided quantum variables."""
    flattened_qargs = []
    for arg in args:
        if isinstance(arg, QuantumVariable):
            flattened_qargs.append(arg)
        elif isinstance(arg, QuantumArray):
            flattened_qargs.extend([qv for qv in arg.flatten()])

    qubits = sum([arg.reg for arg in flattened_qargs], [])
    h(qubits[0])
    for i in range(1, len(qubits)):
        cx(qubits[0], qubits[i])


def test_reflection_quantum_variable():
    """Tests that the reflection primitive correctly applies a reflection around a GHZ state."""
    qv = QuantumVariable(5)
    x(qv)
    res = qv.get_measurement()
    assert res == {"11111": 1.0}

    reflection(qv, ghz)
    res = qv.get_measurement()
    assert res == {"00000": 1.0}


def test_reflection_quantum_array():
    """Tests that the reflection primitive correctly applies a reflection around a GHZ state with QuantumArray input."""
    qa = QuantumArray(QuantumFloat(3), shape=(3,))
    x(qa)
    res = qa.get_measurement()
    assert res == {OutcomeArray([7, 7, 7]): 1.0}

    reflection(qa, ghz)
    res = qa.get_measurement()
    assert res == {OutcomeArray([0, 0, 0]): 1.0}


def test_reflection_list_quantum_variable():
    """Tests that the reflection primitive correctly applies a reflection around a GHZ state with list of QuantumVariable input."""
    qv_list = [QuantumVariable(3), QuantumVariable(2)]
    x(qv_list[0])
    x(qv_list[1])
    res = multi_measurement(qv_list)
    assert res == {("111", "11"): 1.0}

    reflection(qv_list, ghz)
    res = multi_measurement(qv_list)
    assert res == {("000", "00"): 1.0}


def test_reflection_tuple_quantum_variable():
    """Tests that the reflection primitive correctly applies a reflection around a GHZ state with tuple of QuantumVariable input."""
    qv_tuple = (QuantumVariable(3), QuantumVariable(2))
    x(qv_tuple[0])
    x(qv_tuple[1])
    res = multi_measurement(qv_tuple)
    assert res == {("111", "11"): 1.0}

    reflection(qv_tuple, ghz)
    res = multi_measurement(qv_tuple)
    assert res == {("000", "00"): 1.0}


def test_reflection_list_quantum_varaible_quantum_array():
    """Tests that the reflection primitive correctly applies a reflection around a GHZ state with list of QuantumVariable and QuantumArray input."""

    def ghz(qv, qa):
        h(qv[0])
        for i in range(1, qv.size):
            cx(qv[0], qv[i])

        for var in qa:
            for i in range(var.size):
                cx(qv[0], var[i])

    qv = QuantumVariable(5)
    qa = QuantumArray(QuantumFloat(3), shape=(3,))
    x(qv)
    x(qa)
    res = multi_measurement([qv, qa])
    assert res == {("11111", OutcomeArray([7, 7, 7])): 1.0}

    reflection([qv, qa], ghz)
    res = multi_measurement([qv, qa])
    assert res == {("00000", OutcomeArray([0, 0, 0])): 1.0}


def test_controlled_reflection_reuses_state_function_ancillas():
    """Tests that a controlled reflection reuses the state function's ancillas instead of keeping them allocated."""

    def state_function(qf, qb):
        h(qf)
        for bound in [2, 3]:
            with qf < bound:
                ry(0.1 * bound, qb)

    qf = QuantumFloat(4)
    qb = QuantumBool()
    state_function(qf, qb)
    prep_qubits = qf.qs.compile().num_qubits()

    ctrl = QuantumBool()
    with control(ctrl):
        reflection([qf, qb], state_function)

    # The inverted and the regular state preparation share their ancillas, so only the control qubit is added
    assert qf.qs.compile().num_qubits() <= prep_qubits + 1


def test_jasp_reflection():
    """Tests that the reflection primitive correctly applies a reflection around a GHZ state in Jasp."""

    def ghz(qv):
        h(qv[0])
        for i in jrange(1, qv.size):
            cx(qv[0], qv[i])

    @terminal_sampling
    def main():
        qv = QuantumVariable(5)
        x(qv)
        reflection(qv, ghz)
        return qv

    res = main()
    assert res == {0: 1.0}


def test_reflection_method_khattar():
    """method="khattar" builds the same operator as the default "auto"."""

    def run(**kwargs):
        qf = QuantumFloat(4)
        h(qf)  # generic input state so the phase is visible
        reflection(qf, ghz, phase=0.7, **kwargs)
        # Amplitudes of qf only. Different mcp methods use different numbers of
        # ancilla qubits, so the full statevectors have different sizes.
        amplitude = qf.qs.statevector("function")
        return np.array([complex(amplitude({qf: i})) for i in range(2**qf.size)])

    sv_auto = run()
    sv_khattar = run(method="khattar")
    assert np.allclose(sv_auto, sv_khattar, atol=1e-6)
    # The reduced state is normalised, so nothing is left on the ancillas.
    assert np.isclose(np.linalg.norm(sv_khattar), 1, atol=1e-5)


def test_reflection_quantum_array_global_phase():
    """A QuantumArray input gives the same operator as one flat QuantumVariable, including the global phase."""

    def unitary(make_qarg):
        qarg = make_qarg()
        reflection(qarg, ghz, phase=0.7)
        return qarg.qs.compile().get_unitary()

    u_array = unitary(lambda: QuantumArray(QuantumVariable(2), shape=(2,)))
    u_flat = unitary(lambda: QuantumVariable(4))
    assert np.allclose(u_array, u_flat, atol=1e-6)
