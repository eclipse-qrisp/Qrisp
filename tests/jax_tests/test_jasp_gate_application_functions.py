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

"""Tests of reset and barrier in Jasp mode."""

import numpy as np
import pytest

from qrisp import QuantumArray, QuantumBool, QuantumFloat, cx, h, measure, x
from qrisp.core.gate_application_functions import barrier, reset
from qrisp.jasp import boolean_simulation, jaspify, make_jaspr

# The simulators that run reset, which each implement it on their own.
SIMULATORS = {"jaspify": jaspify, "boolean_simulation": boolean_simulation}

# barrier


UNSIZED_BARRIER_ARGUMENTS = [
    lambda qf: qf,
    lambda qf: qf[0:2],
    lambda qf: qf.reg.tracer,
    lambda qf: qf[0],
]


@pytest.mark.parametrize("argument", UNSIZED_BARRIER_ARGUMENTS)
def test_jasp_barrier_without_a_static_size_does_nothing(argument):
    """In Jasp mode, such a barrier adds nothing to the Jaspr and leaves the state unchanged."""

    def program(apply):
        def main():
            qf = QuantumFloat(3)
            x(qf[0])
            apply(argument(qf))
            return measure(qf)

        return main

    without_barrier = make_jaspr(program(lambda qubits: None))()
    assert str(make_jaspr(program(barrier))()) == str(without_barrier)

    @jaspify
    def simulate():
        return program(barrier)()

    assert simulate() == 1


@pytest.mark.parametrize("argument", [lambda qf: [qf[0], qf[2]], lambda qf: (qf[0], qf[2])])
def test_jasp_barrier_on_a_list_of_qubits(argument):
    """In Jasp mode, a barrier on a list of qubits is applied as in static mode."""

    def main():
        qf = QuantumFloat(3)
        h(qf[0])
        barrier(argument(qf))
        cx(qf[0], qf[2])
        return qf

    circuit = make_jaspr(main)().to_qc()[-1]
    gates = [
        (instruction.op.name, [circuit.qubits.index(qubit) for qubit in instruction.qubits])
        for instruction in circuit.data
        if instruction.op.name in ("h", "barrier", "cx")
    ]
    assert gates == [("h", [0]), ("barrier", [0, 2]), ("cx", [0, 2])]


def test_jasp_barrier_on_a_quantum_array():
    """In Jasp mode, a barrier on a QuantumArray is applied to its qubits."""

    def main():
        qa = QuantumArray(QuantumBool(), shape=2)
        barrier(qa)
        return qa

    circuit = make_jaspr(main)().to_qc()[-1]
    barrier_qubits = {
        circuit.qubits.index(qubit)
        for instruction in circuit.data
        if instruction.op.name == "barrier"
        for qubit in instruction.qubits
    }
    assert barrier_qubits == {0, 1}


def test_jasp_barrier_rejects_classical_values():
    """Traced classical values raise a TypeError instead of being ignored."""

    def main(n):
        qf = QuantumFloat(2)
        barrier(n)
        return measure(qf)

    with pytest.raises(TypeError, match="Tried to apply a barrier to type"):
        make_jaspr(main)(1)


# reset


@pytest.mark.parametrize("simulator", SIMULATORS)
def test_jasp_reset(simulator):
    """QuantumVariables, QuantumArrays and single qubits are reset to zero."""

    @SIMULATORS[simulator]
    def main():
        qf = QuantumFloat(3)
        x(qf)
        reset(qf)
        qa = QuantumArray(QuantumBool(), shape=2)
        x(qa)
        reset(qa)
        qb = QuantumBool()
        x(qb)
        reset(qb[0])
        return measure(qf), measure(qa), measure(qb)

    qf_value, qa_values, qb_value = main()
    assert qf_value == 0
    assert not np.any(qa_values)
    assert not qb_value


# Qubit arrays of a QuantumFloat of three qubits in the state 7, with its value after
# their reset. The fused slices hold the non-adjacent qubits 0 and 2.
QUBIT_ARRAYS = {
    "register": (lambda qf: qf.reg, 0),
    "register tracer": (lambda qf: qf.reg.tracer, 0),
    "slice": (lambda qf: qf[0:2], 4),
    "fused slices": (lambda qf: qf[0:1] + qf[2:3], 2),
}


@pytest.mark.parametrize("simulator", SIMULATORS)
@pytest.mark.parametrize("name", QUBIT_ARRAYS)
def test_jasp_reset_qubit_array(name, simulator):
    """A qubit array, as a DynamicQubitArray or as its tracer, can be reset too."""
    make_argument, expected = QUBIT_ARRAYS[name]

    @SIMULATORS[simulator]
    def main():
        qf = QuantumFloat(3)
        x(qf)
        reset(make_argument(qf))
        return measure(qf)

    assert main() == expected


def test_jasp_reset_rejects_classical_values():
    """Traced classical values raise a TypeError."""

    def main(n):
        qf = QuantumFloat(2)
        reset(n)
        return measure(qf)

    with pytest.raises(TypeError, match="Tried to reset type"):
        make_jaspr(main)(1)


def test_jasp_reset_rejects_lists():
    """A list of qubits raises a TypeError, not an AttributeError."""

    def main():
        qf = QuantumFloat(2)
        reset([qf[0]])
        return measure(qf)

    with pytest.raises(TypeError, match="Tried to reset type <class 'list'>"):
        make_jaspr(main)()
