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

"""Tests for the mcx function using the 'gidney' synthesis method."""

# Created by ann81984 at 04.05.2022

from qrisp import *


# Check by printing circuit
def test_gidney_mcx():
    compilation_kwargs = {"compile_mcm": True}
    for i in range(4):
        ctrl = QuantumFloat(2)
        target = QuantumBool()

        ctrl[:] = i
        mcx(ctrl, target, method="gidney")
        mcx(ctrl, target, method="gidney_inv")

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

        ctrl = QuantumFloat(2)
        target = QuantumBool()
        ctrl[:] = i

        h(ctrl)
        mcx(ctrl, target, method="gidney")
        mcx(ctrl, target, method="gidney_inv")
        h(ctrl)

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

        ctrl = QuantumFloat(2)
        target = QuantumBool()

        ctrl[:] = i
        mcx(ctrl, target, method="gidney")
        target.uncompute()

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

        ctrl = QuantumFloat(2)
        target = QuantumBool()
        ctrl[:] = i

        h(ctrl)
        mcx(ctrl, target, method="gidney")
        target.uncompute()
        h(ctrl)

        assert ctrl.get_measurement(compilation_kwargs=compilation_kwargs) == {i: 1}

    print(target.qs.compile(**compilation_kwargs).transpile())


# Jasp tests for the Gidney logical AND under quantum control (issue #1079)

from qrisp.jasp import terminal_sampling


def test_gidney_mcx_jasp_uncompute_under_quantum_control():
    """Computing and uncomputing the logical AND inside a quantum control environment is the identity."""

    @terminal_sampling
    def main():
        c = QuantumBool()
        x_var = QuantumFloat(2)
        h(c)
        h(x_var)
        with control(c):
            anc = QuantumBool()
            mcx([x_var[0], x_var[1]], anc[0], method="gidney")
            with invert():
                mcx([x_var[0], x_var[1]], anc[0], method="gidney")
            anc.delete()
        h(x_var)
        h(c)
        return c, x_var

    assert main() == {(False, 0): 1.0}


def test_gidney_mcx_jasp_compute_under_quantum_control():
    """Under a quantum control the logical AND computes ``c AND a AND b``."""
    for c_val in [0, 1]:
        for x_val in range(4):

            @terminal_sampling
            def main():
                c = QuantumBool()
                x_var = QuantumFloat(2)
                anc = QuantumBool()
                if c_val:
                    c.flip()
                x_var[:] = x_val
                with control(c):
                    mcx([x_var[0], x_var[1]], anc[0], method="gidney")
                return anc

            assert main() == {bool(c_val and x_val == 3): 1.0}
