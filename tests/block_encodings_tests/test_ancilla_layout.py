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

"""Tests for the ancilla layout helpers in qrisp.block_encodings."""

import numpy as np

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, h, jaspify, measure, x
from qrisp.block_encodings.ancilla_layout import _AncillaLayout, _make_workspace_branch, _maximum_layout_size
from qrisp.jasp import q_switch


def test_ancilla_layout_constructs_typed_views():
    """Test that _AncillaLayout constructs typed views correctly."""
    layout = _AncillaLayout.from_templates([QuantumFloat(2).template(), QuantumBool().template()])
    shared_ancilla = QuantumVariable(layout.total_size)

    views = layout.construct_views(shared_ancilla)

    assert [view.size for view in views] == [2, 1]
    assert all(view_qubit is shared_qubit for view_qubit, shared_qubit in zip(views[0].reg, shared_ancilla.reg[:2]))
    assert views[1].reg[0] is shared_ancilla.reg[2]


def test_ancilla_layout_uses_maximum_total_size():
    """Test that _maximum_layout_size returns the correct maximum size."""
    layouts = [
        _AncillaLayout.from_templates([QuantumFloat(2).template(), QuantumBool().template()]),
        _AncillaLayout.from_templates([QuantumFloat(1).template()]),
    ]

    assert _maximum_layout_size(layouts) == 3


def test_ancilla_layout_constructs_jasp_views():
    """Test that _AncillaLayout constructs typed views correctly in Jasp execution."""

    @jaspify
    def main():
        layout = _AncillaLayout.from_templates([QuantumFloat(2).template(), QuantumBool().template()])
        shared_ancilla = QuantumVariable(_maximum_layout_size([layout]))
        views = layout.construct_views(shared_ancilla)
        x(views[0])
        x(views[1])
        return measure(shared_ancilla)

    assert main() == 7


def test_make_workspace_branch_without_workspace():
    """Without a workspace and without phase, _make_workspace_branch returns child_unitary directly."""
    layout = _AncillaLayout.from_templates([])

    def child(operand):
        x(operand)

    assert _make_workspace_branch(child, layout, has_workspace=False) is child


def test_make_workspace_branch_with_workspace_and_phase():
    """_make_workspace_branch unpacks shared workspace views and applies optional branch phase."""

    def flip_anc(anc, operand):
        x(anc)

    def noop(operand):
        pass

    @jaspify
    def main():
        sel = QuantumFloat(1)
        h(sel[0])
        layout0 = _AncillaLayout.from_templates([QuantumBool().template()])
        layout1 = _AncillaLayout.from_templates([])
        shared_ws = QuantumVariable(_maximum_layout_size([layout0, layout1]))
        operand = QuantumVariable(1)

        branches = [
            _make_workspace_branch(flip_anc, layout0, has_workspace=True),
            _make_workspace_branch(noop, layout1, has_workspace=True, phase=np.pi),
        ]
        q_switch(sel, branches, shared_ws, operand)
        # Undo ancilla flip on branch 0 so selector interference reflects only the pi phase on branch 1.
        q_switch(
            sel,
            [_make_workspace_branch(flip_anc, layout0, has_workspace=True), lambda ws, op: None],
            shared_ws,
            operand,
        )
        h(sel[0])
        return measure(sel)

    assert main() == 1
