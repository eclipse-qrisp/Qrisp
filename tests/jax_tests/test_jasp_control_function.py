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

"""Tests for control in Jasp mode."""

from contextlib import nullcontext

import jax.numpy as jnp
import numpy as np
import pytest

from qrisp import (
    ClControlEnvironment,
    ControlEnvironment,
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    conjugate,
    control,
    cx,
    gidney_adder,
    h,
    invert,
    mcp,
    mcx,
    measure,
    rz,
    swap,
    x,
)
from qrisp.jasp import (
    TracingQuantumSession,
    boolean_simulation,
    make_jaspr,
    num_qubits,
    qache,
    terminal_sampling,
)
from qrisp.jasp.jasp_expression.centerclass import _control_condition

UNSUPPORTED_MESSAGE = "Don't know how to control from input type"


# Dispatch


@pytest.mark.parametrize(
    "make_ctrl, expected_type",
    [
        (lambda a, flag, m: a[0], ControlEnvironment),
        (lambda a, flag, m: [a[0], a[1]], ControlEnvironment),
        (lambda a, flag, m: (a[0], a[1]), ControlEnvironment),
        (lambda a, flag, m: flag, ControlEnvironment),
        (lambda a, flag, m: m, ClControlEnvironment),
        (lambda a, flag, m: measure(a) == 1, ClControlEnvironment),
        (lambda a, flag, m: [m, m], ClControlEnvironment),
        (lambda a, flag, m: True, ClControlEnvironment),
        (lambda a, flag, m: jnp.array(True), ClControlEnvironment),
    ],
)
def test_jasp_dispatch(make_ctrl, expected_type):
    """Traced qubits select ControlEnvironment, traced and Python booleans ClControlEnvironment."""
    environment_types = []

    def main():
        a = QuantumFloat(2)
        flag = QuantumBool()
        m = measure(flag)
        environment_types.append(type(control(make_ctrl(a, flag, m))))
        return m

    make_jaspr(main)()
    assert environment_types == [expected_type]


# Every kind of traced control the docstring of control lists, built from a QuantumFloat of
# two qubits, a QuantumBool holding its first qubit, and the measurement of that QuantumBool.
JASP_CONTROLS = {
    "traced qubit": lambda a, flag, m: a[0],
    "list of qubits": lambda a, flag, m: [a[0], a[1]],
    "tuple of qubits": lambda a, flag, m: (a[0], a[1]),
    "QuantumBool": lambda a, flag, m: flag,
    "traced boolean": lambda a, flag, m: m,
    "list of traced booleans": lambda a, flag, m: [m, m],
    "tuple of traced booleans": lambda a, flag, m: (m, m),
}


@pytest.mark.parametrize("kind", JASP_CONTROLS)
def test_jasp_control_kinds(kind):
    """Every kind of control takes effect exactly when its qubits or booleans are 1."""

    @boolean_simulation
    def main(n):
        a = QuantumFloat(2)
        a[:] = n
        flag = QuantumBool()
        cx(a[0], flag[0])
        m = measure(flag)
        target = QuantumBool()
        with control(JASP_CONTROLS[kind](a, flag, m)):
            x(target)
        return measure(target)

    assert [bool(main(n)) for n in (0, 3)] == [False, True]


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("make_flag", [bool, jnp.array], ids=["bool", "JAX array"])
def test_jasp_concrete_boolean_controls(make_flag, on):
    """A Python bool and a JAX array created in the traced function also control a block."""

    @boolean_simulation
    def main():
        target = QuantumBool()
        with control(make_flag(on)):
            x(target)
        return measure(target)

    assert bool(main()) == on


def test_jasp_quantum_control_accepts_ctrl_method():
    """In Jasp mode, ctrl_method is accepted by keyword for traced qubits."""

    @boolean_simulation
    def main(n):
        a = QuantumFloat(1)
        a[:] = n
        target = QuantumBool()
        with control(a[0], ctrl_method="gray"):
            x(target)
        return measure(target)

    assert [bool(main(n)) for n in (0, 1)] == [False, True]


@pytest.mark.parametrize(
    "make_ctrl",
    [
        lambda a, flag, m: 1,
        lambda a, flag, m: np.True_,
        lambda a, flag, m: [a[0], m],
        lambda a, flag, m: [flag, flag],
    ],
)
def test_jasp_unsupported_input_raises_type_error(make_ctrl):
    """In Jasp mode, unsupported types and mixed lists raise a TypeError."""

    def main():
        a = QuantumFloat(2)
        flag = QuantumBool()
        m = measure(flag)
        control(make_ctrl(a, flag, m))
        return m

    with pytest.raises(TypeError, match=UNSUPPORTED_MESSAGE):
        make_jaspr(main)()


# Compilation


def flip_if_one(value):
    """Flip qubit 1 of a two-qubit QuantumFloat if its qubit 0 is measured in 1."""
    a = QuantumFloat(2)
    a[:] = value
    with control(measure(a[0])):
        x(a[1])
    return measure(a)


def controlled_flip(value):
    """Flip a QuantumBool, controlled on qubit 0 of a QuantumFloat."""
    a = QuantumFloat(2)
    a[:] = value
    target = QuantumBool()
    with control(a[0]):
        x(target)
    return measure(target)


def test_jasp_classical_control_becomes_cond():
    """Classical control is recorded as q_env markers and flattened into a cond primitive."""
    unflattened = make_jaspr(flip_if_one, flatten_envs=False)(1)
    assert "jasp.q_env" in [eqn.primitive.name for eqn in unflattened.eqns]
    assert "cond" in [eqn.primitive.name for eqn in make_jaspr(flip_if_one)(1).eqns]


def test_jasp_quantum_control_becomes_controlled_call():
    """Quantum control is flattened into a call of the controlled body."""
    jaspr = make_jaspr(controlled_flip)(1)
    jit_names = [eqn.params["name"] for eqn in jaspr.eqns if eqn.primitive.name == "jit"]
    assert "ctrl_env" in jit_names


def test_jasp_quantum_control_of_a_conjugation():
    """A conjugation inside a quantum control is compiled into the controlled body."""

    @terminal_sampling
    def main(phi, i):
        qv = QuantumFloat(i)
        x(qv[: qv.size - 1])
        qbl = QuantumBool()
        h(qbl)
        with control(qbl[0]):
            with conjugate(h)(qv[qv.size - 1]):
                mcp(phi, qv)
        return qv

    # Only the branch with qbl in |1> flips the last qubit of qv. The expected
    # distribution comes first, since type checkers see main as returning qv.
    assert {15.0: 0.5, 31.0: 0.5} == main(np.pi, 5)


def test_jasp_quantum_control_of_a_qached_function_with_a_closed_over_array():
    """A qached function that closes over a JAX array can be called in a controlled block."""
    # The closed-over array becomes a constant of the qached body.
    angles = jnp.array([jnp.pi], dtype=jnp.float64)

    @qache
    def apply_const_angle(qv):
        rz(angles[0], qv[0])

    def main():
        ctrl = QuantumBool()
        qv = QuantumVariable(1)
        h(ctrl[0])
        h(qv[0])
        with control(ctrl[0]):
            apply_const_angle(qv)
        return measure(qv)

    jaspr = make_jaspr(main)()
    jaspr.to_qc()
    assert int(jaspr()) in {0, 1}


# Semantics


def test_jasp_nested_quantum_control():
    """Nested quantum controls combine their conditions and control states."""

    @boolean_simulation
    def main(value):
        b = QuantumFloat(4)
        b[:] = value
        target = QuantumBool()
        with control([b[0], b[1]], 3):
            with control([b[2], b[3]], ctrl_state="10"):
                x(target)
        return measure(target)

    # Qubits 0 and 1 in 1 (ctrl_state 3), qubit 2 in 1 and qubit 3 in 0 ("10").
    activating_value = 0b0111
    expected = [value == activating_value for value in range(16)]
    assert [bool(main(value)) for value in range(16)] == expected


def test_jasp_classical_control():
    """The block runs only if the measured qubit is 1."""
    simulate = boolean_simulation(flip_if_one)
    # Qubit 1 is flipped for the odd values.
    assert [int(simulate(value)) for value in range(4)] == [0, 3, 2, 1]


def test_jasp_classical_ctrl_state_and_invert():
    """A string ctrl_state is a binary number, and invert negates the condition."""

    @boolean_simulation
    def main(n):
        a = QuantumFloat(2)
        a[:] = n
        bits = [measure(a[0]), measure(a[1])]
        matched = QuantumBool()
        with control(bits, ctrl_state="10"):
            x(matched)
        not_matched = QuantumBool()
        with control(bits, ctrl_state="10", invert=True):
            x(not_matched)
        return measure(matched), measure(not_matched)

    # "10" is the binary number 2: bit 0 (qubit 0) is 0 and bit 1 (qubit 1) is 1.
    activating_value = int("10", 2)
    for value in range(4):
        matched, not_matched = main(value)
        expected = (value == activating_value, value != activating_value)
        assert (bool(matched), bool(not_matched)) == expected


@pytest.mark.parametrize("ctrl_state", [0, 1, 2, 3])
def test_jasp_classical_integer_ctrl_state(ctrl_state):
    """Bit i of an integer ctrl_state is the required value of control i, for every control."""

    @boolean_simulation
    def main(n):
        a = QuantumFloat(2)
        a[:] = n
        matched = QuantumBool()
        with control([measure(a[0]), measure(a[1])], ctrl_state=ctrl_state):
            x(matched)
        return measure(matched)

    assert [bool(main(value)) for value in range(4)] == [value == ctrl_state for value in range(4)]


def test_jasp_nested_classical_control():
    """Classical controls nest, and a block can allocate, measure and delete a variable."""
    trigger = 4

    @boolean_simulation
    def main(value, c_value):
        a = QuantumFloat(3)
        a[:] = value
        with control(measure(a) == trigger):
            c = QuantumFloat(2)
            c[:] = c_value
            with control(measure(c) == 1):
                x(a[0])
                x(c[0])
            c.delete()
        return measure(a)

    # Only value 4 enters the outer block, and only c_value 1 the inner one.
    cases = [(3, 0), (3, 1), (4, 0), (4, 1)]
    assert [int(main(value, c_value)) for value, c_value in cases] == [3, 3, 4, 5]


def test_jasp_nested_classical_control_on_a_random_outcome():
    """The default simulator runs nested classical controls on a random measurement."""
    trigger = 4

    def main(value):
        a = QuantumFloat(3)
        a[:] = value
        with control(measure(a) == trigger):
            c = QuantumFloat(2)
            h(c[0])
            # If c is measured in 1, flip the first qubit of a and set c back to 0.
            with control(measure(c) == 1):
                x(a[0])
                x(c[0])
            c.delete()
        return measure(a)

    jaspr = make_jaspr(main)(1)
    # Only the trigger value enters the outer block, where the outcome of c decides
    # whether the first qubit of a is flipped.
    assert {int(jaspr(trigger)) for _ in range(10)} <= {trigger, trigger + 1}
    other_value = trigger - 1
    assert int(jaspr(other_value)) == other_value


def test_jasp_classical_control_carry_value_raises():
    """A variable created in a classically controlled block cannot be used after it."""

    def main(value):
        a = QuantumFloat(3)
        a[:] = value
        created = None
        with control(measure(a) == 0):
            created = QuantumFloat(2)
        return measure(created)

    with pytest.raises(Exception, match="Found ClControlEnvironment with carry value"):
        make_jaspr(main)(1)


def test_jasp_inverted_classical_control():
    """Inverting a classically controlled block inverts its body."""

    def cyclic_shift(qf):
        swap(qf[0], qf[1])
        swap(qf[1], qf[2])

    @boolean_simulation
    def main(flag_value):
        flag = QuantumBool()
        flag[:] = flag_value
        flag_result = measure(flag)
        forward, backward = QuantumFloat(3), QuantumFloat(3)
        x(forward[0])
        x(backward[0])
        with control(flag_result):
            cyclic_shift(forward)
        with invert(), control(flag_result):
            cyclic_shift(backward)
        return measure(forward), measure(backward)

    results = [[int(result) for result in main(flag_value)] for flag_value in (False, True)]
    # The shift moves qubit 0 to qubit 2, and its inverse moves it to qubit 1.
    assert results == [[0b001, 0b001], [0b100, 0b010]]


def test_jasp_inverted_classical_quantum_adder():
    """Inverting an adder with a classical summand, which uses classical control, subtracts."""

    @boolean_simulation
    def main():
        qf = QuantumFloat(5)
        with invert():
            gidney_adder(3, qf)
        return measure(qf)

    # 0 - 3 modulo 2**5
    assert int(main()) == 2**5 - 3


@pytest.mark.parametrize(
    "flag, kwargs, applies",
    [
        (True, {}, True),
        (False, {}, False),
        (True, {"invert": True}, False),
        (False, {"invert": True}, True),
        (True, {"ctrl_state": 0}, False),
        (False, {"ctrl_state": 0}, True),
    ],
)
def test_jasp_python_bool_control(flag, kwargs, applies):
    """A Python bool also controls a block in Jasp mode, also with invert or ctrl_state."""

    @boolean_simulation
    def main():
        target = QuantumBool()
        with control(flag, **kwargs):
            x(target)
        return measure(target)

    assert bool(main()) == applies


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({}, [False, True, True]),
        ({"invert": True}, [True, False, False]),
        ({"ctrl_state": 0}, [True, False, False]),
    ],
    ids=["plain", "invert", "ctrl_state-0"],
)
def test_jasp_integer_control(kwargs, expected):
    """A traced integer holds if it is not 0, also when invert or ctrl_state negate it."""

    @boolean_simulation
    def main(value):
        target = QuantumBool()
        with control(value, **kwargs):
            x(target)
        return measure(target)

    assert [bool(main(value)) for value in (0, 1, 2)] == expected


def test_jasp_several_integer_controls():
    """Several integer controls hold if none of them is 0, even if they share no bit."""

    @boolean_simulation
    def main(a, b):
        target = QuantumBool()
        with control([a, b]):
            x(target)
        return measure(target)

    cases = [(0, 0), (1, 0), (0, 2), (1, 2)]
    assert [bool(main(a, b)) for a, b in cases] == [False, False, False, True]


@pytest.mark.parametrize("ctrl_state", [1, 0])
def test_jasp_quantum_invert_single_control(ctrl_state):
    """invert=True with a single control qubit activates the block for its other state."""

    @boolean_simulation
    def main(n):
        a = QuantumFloat(2)
        a[:] = n
        target = QuantumBool()
        with control(a[0], ctrl_state=ctrl_state, invert=True):
            x(target)
        return measure(target)

    expected = [(value & 1) != ctrl_state for value in range(4)]
    assert [bool(main(value)) for value in range(4)] == expected


@pytest.mark.parametrize("ctrl_state", ["10", 3])
def test_jasp_quantum_invert_several_controls(ctrl_state):
    """invert=True with several controls negates the whole condition and restores the controls."""

    @boolean_simulation
    def main(n):
        a = QuantumFloat(2)
        a[:] = n
        target = QuantumBool()
        with control([a[0], a[1]], ctrl_state=ctrl_state, invert=True):
            x(target)
        return measure(target), measure(a)

    # "10" means qubit 0 in 1 and qubit 1 in 0 (a == 1), the integer 3 means a == 3.
    activating_value = 1 if ctrl_state == "10" else ctrl_state
    for value in range(4):
        fired, controls = main(value)
        assert bool(fired) == (value != activating_value)
        assert int(controls) == value


def test_jasp_quantum_invert_helper_qubits_are_released():
    """Nested inverted blocks release their helper qubits.

    Only the variables of the program stay registered and allocated.
    """
    registered = {}

    def main():
        a, b = QuantumFloat(2), QuantumFloat(2)
        # A helper of the inverted blocks with the same name must not take its place.
        user = QuantumBool(name="condition")
        with control([a[0], a[1]], invert=True), control([b[0], b[1]], invert=True):
            x(user)
        registered["created"] = [a, b, user]
        registered["after"] = list(TracingQuantumSession.get_instance().qv_list)
        return measure(user)

    make_jaspr(main)()
    assert [id(qv) for qv in registered["after"]] == [id(qv) for qv in registered["created"]]

    # The helpers are allocated when the Jaspr is flattened, so only the qubits of a, b
    # and user stay allocated at the end.
    program_qubits = 2 + 2 + 1
    qubit_counts = num_qubits(meas_behavior="0")(main)()
    assert qubit_counts["total_allocated"] > program_qubits
    assert qubit_counts["finally_allocated"] == program_qubits


@pytest.mark.parametrize("ctrl_state", ["10", 3, 0])
def test_jasp_quantum_invert_several_controls_in_superposition(ctrl_state):
    """Inverted control on several qubits keeps a superposition of the controls coherent."""

    @terminal_sampling
    def main():
        a = QuantumFloat(2)
        target = QuantumBool()
        h(a)
        with control([a[0], a[1]], ctrl_state=ctrl_state, invert=True):
            x(target)
        # Flip the target where the inverted block did not, then everywhere: on every
        # branch the target is flipped twice.
        with control([a[0], a[1]], ctrl_state=ctrl_state):
            x(target)
        x(target)
        h(a)
        return a, target

    # A helper qubit left entangled with the controls, or a relative phase between
    # the branches, would spread the result over several outcomes.
    assert main() == pytest.approx({(0, False): 1.0})


@pytest.mark.parametrize(
    ("outer_invert", "inner_invert"),
    [(False, True), (True, False), (True, True)],
)
def test_jasp_nested_inverted_quantum_control(outer_invert, inner_invert):
    """Nested controls combine their conditions when either of them is inverted."""

    @boolean_simulation
    def main(value):
        b = QuantumFloat(4)
        b[:] = value
        target = QuantumBool()
        with control([b[0], b[1]], 3, invert=outer_invert):
            with control([b[2], b[3]], ctrl_state="10", invert=inner_invert):
                x(target)
        return measure(target), measure(b)

    for value in range(16):
        # Qubits 0 and 1 in 1 (ctrl_state 3), qubit 2 in 1 and qubit 3 in 0 ("10").
        outer = (value & 0b0011 == 0b0011) != outer_invert
        inner = (value & 0b1100 == 0b0100) != inner_invert
        fired, controls = main(value)
        assert bool(fired) == (outer and inner)
        assert int(controls) == value


@pytest.mark.parametrize("outer_control", [False, True])
def test_jasp_inverted_quantum_control_is_synthesized_with_the_enclosing_controls(outer_control):
    """An inverted block costs as many CNOTs as computing its condition by hand.

    Its condition is computed when the Jaspr is flattened, together with any enclosing
    control.
    """

    def inverted_block():
        ctrl, target = QuantumVariable(3), QuantumBool()
        with control(ctrl[0]) if outer_control else nullcontext():
            with control([ctrl[1], ctrl[2]], invert=True):
                x(target)
        return target

    def by_hand():
        ctrl, target, helper = QuantumVariable(3), QuantumBool(), QuantumBool()
        mcx([ctrl[1], ctrl[2]], helper)
        x(helper)
        with control(ctrl[0]) if outer_control else nullcontext():
            with control(helper):
                x(target)
        x(helper)
        mcx([ctrl[1], ctrl[2]], helper)
        helper.delete()
        return target

    def cnot_count(function):
        return make_jaspr(function)().to_qc()[-1].transpile().count_ops()["cx"]

    assert cnot_count(inverted_block) == cnot_count(by_hand)


def test_jasp_inverted_quantum_control_in_an_inversion():
    """Inverting an inverted block applies the inverse of its body under the same condition."""

    def cyclic_shift(qf):
        swap(qf[0], qf[1])
        swap(qf[1], qf[2])

    @boolean_simulation
    def main(value):
        a = QuantumFloat(2)
        a[:] = value
        qf = QuantumFloat(3)
        x(qf[0])
        with invert(), control([a[0], a[1]], invert=True):
            cyclic_shift(qf)
        return measure(qf)

    # The inverse shift moves qubit 0 to qubit 1, unless a is 3.
    assert [int(main(value)) for value in range(4)] == [0b010, 0b010, 0b010, 0b001]


def test_controlled_jaspr_condition():
    """Jaspr.control and ControlledJaspr.control take the state as an integer or a string.

    Negated states are kept as ranges, which move back when controls are added in front.
    """

    def body():
        target = QuantumBool()
        x(target)
        return target

    jaspr = make_jaspr(body)()
    inner = jaspr.control(2, ctrl_state=1, invert=True)
    assert (inner.ctrl_state, inner.inverted_ranges) == ("01", ((0, 2),))

    outer = inner.control(1, ctrl_state="0")
    assert (outer.ctrl_state, outer.inverted_ranges) == ("001", ((1, 3),))

    negated_outer = inner.control(2, ctrl_state=-1, invert=True)
    assert (negated_outer.ctrl_state, negated_outer.inverted_ranges) == ("1101", ((0, 2), (2, 4)))

    assert jaspr.control(1, ctrl_state="1", invert=True).inverted_ranges == ()


@pytest.mark.parametrize(
    ("num_ctrl", "ctrl_state", "negated", "expected"),
    [
        (2, -1, False, ("11", False)),
        (3, 1, False, ("001", False)),
        (2, "10", True, ("10", True)),
        (1, "1", True, ("0", False)),
        (1, 0, True, ("1", False)),
    ],
)
def test_control_condition(num_ctrl, ctrl_state, negated, expected):
    """The state becomes a bitstring, and inverting a single control flips its state."""
    assert _control_condition(num_ctrl, ctrl_state, negated) == expected
