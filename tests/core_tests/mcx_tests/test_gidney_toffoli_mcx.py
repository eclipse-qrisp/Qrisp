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

"""Tests for the mcx function using the 'gidney_toffoli' synthesis method."""

import pytest

from qrisp import (
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    control,
    h,
    invert,
    mcx,
    s,
    s_dg,
    x,
)
from qrisp.jasp import count_ops, terminal_sampling

# Control states as strings (character i belongs to control i) and as integers (bit i belongs to control i).
CTRL_STATES = ["11", "01", "10", "00", -1, 2]

# Jasp cases: (control state, whether it is passed as a traced runtime value). Strings cannot be traced.
JASP_CTRL_STATE_CASES = [(cs, False) for cs in CTRL_STATES] + [(cs, True) for cs in CTRL_STATES if isinstance(cs, int)]

# T gates in one Gidney Toffoli.
T_COUNT = 4


def _ctrl_state_string(ctrl_state):
    """Return ``ctrl_state`` as a string where character ``i`` belongs to control ``i``."""
    if isinstance(ctrl_state, str):
        return ctrl_state
    if ctrl_state == -1:
        return "11"
    return "".join(str((ctrl_state >> i) & 1) for i in range(2))


def _ctrl_state_int(ctrl_state):
    """Return ``ctrl_state`` as an integer where bit ``i`` belongs to control ``i``."""
    return int(_ctrl_state_string(ctrl_state)[::-1], 2)


def _prepare_phases(qubits):
    """Put every qubit into (|0> + i|1>)/sqrt(2), so that a wrong relative phase on any basis state is visible."""
    for qb in qubits:
        h(qb)
        s(qb)


def _unprepare_phases(qubits):
    """Invert :func:`_prepare_phases`."""
    for qb in qubits:
        s_dg(qb)
        h(qb)


def _distribution(qs, qubits, compile_mcm):
    """Measure ``qubits`` and return their outcome distribution, marginalised over mid-circuit measurement results."""
    qc = qs.compile(compile_mcm=compile_mcm)
    n_mid_circuit = len(qc.clbits)
    for qb in qubits:
        qc.measure(qb)
    distribution = {}
    # Result keys put clbit 0 rightmost; keep only the clbits measured here.
    for key, prob in qc.run(shots=None).items():
        bits = key[::-1][n_mid_circuit:]
        distribution[bits] = distribution.get(bits, 0) + prob
    return distribution


# ---------------------------------------------------------------------------
# Static mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compile_mcm", [False, True])
@pytest.mark.parametrize("ctrl_state", CTRL_STATES)
def test_gidney_toffoli_basis_states(ctrl_state, compile_mcm):
    """The target flips exactly for the control state, for a target starting in |0> as well as in |1>."""
    active = _ctrl_state_string(ctrl_state)
    for controls in range(4):
        for target_start in "01":
            ctrl = QuantumFloat(2)
            ctrl[:] = controls
            target = QuantumBool()
            if target_start == "1":
                x(target)

            mcx(ctrl, target, method="gidney_toffoli", ctrl_state=ctrl_state)

            control_bits = "".join(str((controls >> i) & 1) for i in range(2))
            flip = control_bits == active
            expected_target = str(int(target_start) ^ flip)
            assert _distribution(ctrl.qs, [ctrl[0], ctrl[1], target[0]], compile_mcm) == pytest.approx(
                {control_bits + expected_target: 1.0}
            )


@pytest.mark.parametrize("use_invert", [False, True])
@pytest.mark.parametrize("compile_mcm", [False, True])
@pytest.mark.parametrize("ctrl_state", CTRL_STATES)
def test_gidney_toffoli_superposition(ctrl_state, compile_mcm, use_invert):
    """With controls and target in superposition, the gate equals an exact Toffoli, including all relative phases."""
    ctrl = QuantumVariable(2)
    target = QuantumBool()
    qubits = [ctrl[0], ctrl[1], target[0]]
    _prepare_phases(qubits)

    if use_invert:
        with invert():
            mcx(ctrl, target, method="gidney_toffoli", ctrl_state=ctrl_state)
    else:
        mcx(ctrl, target, method="gidney_toffoli", ctrl_state=ctrl_state)

    # Undo with the exact reference and return to the computational basis.
    mcx(ctrl, target, method="gray", ctrl_state=_ctrl_state_string(ctrl_state))
    _unprepare_phases(qubits)

    assert _distribution(ctrl.qs, qubits, compile_mcm).get("000", 0) == pytest.approx(1.0)


@pytest.mark.parametrize("compile_mcm", [False, True])
@pytest.mark.parametrize("ctrl_state", ["11", "01"])
def test_gidney_toffoli_superposition_under_quantum_control(ctrl_state, compile_mcm):
    """Inside a quantum control environment, the gate equals an exact X controlled on all three qubits."""
    ctrl = QuantumVariable(2)
    target = QuantumBool()
    outer = QuantumBool()
    qubits = [ctrl[0], ctrl[1], target[0], outer[0]]
    _prepare_phases(qubits)

    with control(outer):
        mcx(ctrl, target, method="gidney_toffoli", ctrl_state=ctrl_state)

    mcx([outer[0], ctrl[0], ctrl[1]], target, method="gray", ctrl_state="1" + ctrl_state)
    _unprepare_phases(qubits)

    assert _distribution(ctrl.qs, qubits, compile_mcm).get("0000", 0) == pytest.approx(1.0)


@pytest.mark.parametrize("compile_mcm", [False, True])
def test_gidney_toffoli_uncompute(compile_mcm):
    """A target computed with the Gidney Toffoli can be uncomputed automatically."""
    for controls in range(4):
        ctrl = QuantumFloat(2)
        ctrl[:] = controls
        h(ctrl)
        target = QuantumBool()

        mcx(ctrl, target, method="gidney_toffoli")
        target.uncompute()
        h(ctrl)

        assert _distribution(ctrl.qs, [ctrl[0], ctrl[1]], compile_mcm) == pytest.approx(
            {"".join(str((controls >> i) & 1) for i in range(2)): 1.0}
        )


def test_gidney_toffoli_compilation():
    """With ``compile_mcm=True`` the uncompute of the AND becomes a measurement and the gate costs four T gates."""
    ctrl = QuantumVariable(2)
    target = QuantumBool()
    mcx(ctrl, target, method="gidney_toffoli")

    qc = ctrl.qs.compile(compile_mcm=True)
    assert "compiled_gidney_mcx_inv" in {instr.op.name for instr in qc.data}
    assert len(qc.clbits) == 1
    assert qc.num_qubits() == 4

    counts = qc.transpile().count_ops()
    assert counts.get("t", 0) + counts.get("t_dg", 0) == T_COUNT


# ---------------------------------------------------------------------------
# Jasp mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("ctrl_state", "traced"), JASP_CTRL_STATE_CASES)
def test_gidney_toffoli_jasp_basis_states(ctrl_state, traced):
    """In Jasp the target flips exactly for the control state, also for a control state only known at runtime."""
    for controls in range(4):

        @terminal_sampling
        def main(ctrl_state_arg):
            ctrl = QuantumFloat(2)
            ctrl[:] = controls
            target = QuantumBool()
            mcx(
                [ctrl[0], ctrl[1]],
                target[0],
                method="gidney_toffoli",
                ctrl_state=ctrl_state_arg if traced else ctrl_state,
            )
            return target

        flip = controls == _ctrl_state_int(ctrl_state)
        assert main(_ctrl_state_int(ctrl_state)) == pytest.approx({flip: 1.0})


@pytest.mark.parametrize("use_invert", [False, True])
@pytest.mark.parametrize(("ctrl_state", "traced"), JASP_CTRL_STATE_CASES)
def test_gidney_toffoli_jasp_superposition(ctrl_state, traced, use_invert):
    """In Jasp, with controls and target in superposition, the gate equals an exact Toffoli, including all phases."""

    @terminal_sampling
    def main(ctrl_state_arg):
        ctrl = QuantumFloat(2)
        target = QuantumBool()
        qubits = [ctrl[0], ctrl[1], target[0]]
        _prepare_phases(qubits)

        gate_ctrl_state = ctrl_state_arg if traced else ctrl_state
        if use_invert:
            with invert():
                mcx([ctrl[0], ctrl[1]], target[0], method="gidney_toffoli", ctrl_state=gate_ctrl_state)
        else:
            mcx([ctrl[0], ctrl[1]], target[0], method="gidney_toffoli", ctrl_state=gate_ctrl_state)

        mcx([ctrl[0], ctrl[1]], target[0], method="gray", ctrl_state=_ctrl_state_string(ctrl_state))
        _unprepare_phases(qubits)
        return ctrl, target

    assert main(_ctrl_state_int(ctrl_state)).get((0, False), 0) == pytest.approx(1.0)


@pytest.mark.parametrize("nesting", ["single", "nested", "control_then_invert"])
@pytest.mark.parametrize("ctrl_state", ["11", "01"])
def test_gidney_toffoli_jasp_superposition_under_quantum_control(ctrl_state, nesting):
    """In Jasp, inside quantum control environments, the gate equals an exact multi-controlled X.

    Controlling the gate naively would also control its measurement-based uncomputation, whose measurement outcome
    would then reveal the control qubit and collapse its superposition.
    """
    n_outer = 2 if nesting == "nested" else 1

    @terminal_sampling
    def main():
        ctrl = QuantumFloat(2)
        target = QuantumBool()
        outer = QuantumFloat(n_outer)
        outer_qubits = [outer[i] for i in range(n_outer)]
        qubits = [ctrl[0], ctrl[1], target[0], *outer_qubits]
        _prepare_phases(qubits)

        def gate():
            mcx([ctrl[0], ctrl[1]], target[0], method="gidney_toffoli", ctrl_state=ctrl_state)

        if nesting == "single":
            with control(outer_qubits[0]):
                gate()
        elif nesting == "nested":
            with control(outer_qubits[0]):
                with control(outer_qubits[1]):
                    gate()
        else:
            with control(outer_qubits[0]):
                with invert():
                    gate()

        mcx([*outer_qubits, ctrl[0], ctrl[1]], target[0], method="gray", ctrl_state=n_outer * "1" + ctrl_state)
        _unprepare_phases(qubits)
        return ctrl, target, outer

    assert main().get((0, False, 0), 0) == pytest.approx(1.0)


def test_gidney_toffoli_jasp_resources():
    """In Jasp the gate costs four T gates and one mid-circuit measurement."""

    def main():
        ctrl = QuantumFloat(2)
        target = QuantumBool()
        mcx([ctrl[0], ctrl[1]], target[0], method="gidney_toffoli")
        return target

    counts = count_ops(meas_behavior="0")(main)()
    assert counts.get("t", 0) + counts.get("t_dg", 0) == T_COUNT
    assert counts.get("measure", 0) == 1
