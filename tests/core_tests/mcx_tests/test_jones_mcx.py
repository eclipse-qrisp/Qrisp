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

"""Tests for the mcx function using the 'jones' synthesis method."""

import numpy as np
import pytest

from qrisp import *
from qrisp.alg_primitives.mcx_algs.circuit_library import selinger_toffoli_qc


def test_jones_mcx():
    compilation_kwargs = {"compile_mcm": True}
    for i in range(4):
        ctrl = QuantumFloat(2)
        target = QuantumBool()

        ctrl[:] = i
        mcx(ctrl, target, method="jones")
        with invert():
            mcx(ctrl, target, method="jones")

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

        ctrl = QuantumFloat(2)
        target = QuantumBool()
        ctrl[:] = i

        h(ctrl)
        mcx(ctrl, target, method="jones")
        with invert():
            mcx(ctrl, target, method="jones")
        h(ctrl)

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

        ctrl = QuantumFloat(2)
        target = QuantumBool()

        ctrl[:] = i
        mcx(ctrl, target, method="jones")
        target.uncompute()

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

        ctrl = QuantumFloat(2)
        target = QuantumBool()
        ctrl[:] = i

        h(ctrl)
        mcx(ctrl, target, method="jones")
        target.uncompute()
        h(ctrl)

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

    print(target.qs.compile(**compilation_kwargs).transpile())


# ---------------------------------------------------------------------------
# Exactness against a reference Toffoli (issue #1022)
# ---------------------------------------------------------------------------
# The tests above pair a Jones Toffoli with another Jones Toffoli, so a wrong
# phase on the controls cancels. The tests below compare a single one against
# an exact reference instead.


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


def test_selinger_quasi_toffoli_phase():
    """The quasi-Toffoli is Selinger's doubly-controlled (-iX): |a b 0 0> -> (-i)^(ab) |a b ab 0>."""
    unitary = selinger_toffoli_qc.get_unitary()
    for a in range(2):
        for b in range(2):
            # Qubit 0 is the most significant bit of the unitary's basis index.
            column = unitary[:, 8 * a + 4 * b]
            expected = np.zeros(16, dtype=complex)
            expected[8 * a + 4 * b + 2 * (a & b)] = (-1j) ** (a & b)
            assert np.allclose(column, expected)


@pytest.mark.parametrize("compile_mcm", [False, True])
def test_jones_mcx_issue_1022(compile_mcm):
    """A Jones Toffoli followed by an exact Toffoli is the identity."""
    ctrl = QuantumVariable(2)
    target = QuantumBool()
    h(ctrl)
    mcx(ctrl, target, method="jones")
    mcx(ctrl, target)
    h(ctrl)

    assert _distribution(ctrl.qs, [ctrl[0], ctrl[1]], compile_mcm) == pytest.approx({"00": 1.0})


@pytest.mark.parametrize("use_invert", [False, True])
@pytest.mark.parametrize("compile_mcm", [False, True])
@pytest.mark.parametrize("ctrl_state", ["11", "01", "10", "00"])
def test_jones_mcx_superposition(ctrl_state, compile_mcm, use_invert):
    """With controls and target in superposition, the gate equals an exact Toffoli, including all relative phases."""
    ctrl = QuantumVariable(2)
    target = QuantumBool()
    qubits = [ctrl[0], ctrl[1], target[0]]
    _prepare_phases(qubits)

    if use_invert:
        with invert():
            mcx(ctrl, target, method="jones", ctrl_state=ctrl_state)
    else:
        mcx(ctrl, target, method="jones", ctrl_state=ctrl_state)

    # Undo with the exact reference and return to the computational basis.
    mcx(ctrl, target, method="gray", ctrl_state=ctrl_state)
    _unprepare_phases(qubits)

    assert _distribution(ctrl.qs, qubits, compile_mcm).get("000", 0) == pytest.approx(1.0)


@pytest.mark.parametrize("compile_mcm", [False, True])
def test_controlled_ft_swap(compile_mcm):
    """The controlled ``ft_swap``, built on a single Jones Toffoli, equals an exact controlled swap."""
    ctrl = QuantumBool()
    a = QuantumBool()
    b = QuantumBool()
    qubits = [ctrl[0], a[0], b[0]]
    _prepare_phases(qubits)
    # Make the swap act non-trivially on the prepared product state.
    t(a)

    with control(ctrl):
        ft_swap(a, b)
    with invert():
        with control(ctrl):
            swap(a, b)

    t_dg(a)
    _unprepare_phases(qubits)

    assert _distribution(ctrl.qs, qubits, compile_mcm).get("000", 0) == pytest.approx(1.0)
