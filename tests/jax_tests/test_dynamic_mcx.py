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

"""Tests dynamic multi-controlled gates (mcx, mcp, mcz) under Jasp tracing."""

from qrisp import *
from qrisp.jasp import *


def test_dynamic_mcx():

    @terminal_sampling
    def main(i, j):
        qf = QuantumFloat(i)
        h(qf)
        qbl = QuantumBool()
        mcx(qf.reg, qbl[0], method="balauca", ctrl_state=j)
        return qf, qbl

    for i in range(1, 5):
        for j in range(2**i):
            res_dict = main(i, j)

            for k in res_dict.keys():
                if k[0] == j:
                    assert k[1]
                else:
                    assert not k[1]

    # Test static list behavior
    @terminal_sampling
    def main(j):
        qf = QuantumFloat(5)
        h(qf)
        qbl = QuantumBool()
        qb_list = [qf[i] for i in range(5)]
        mcx(qf.reg, qbl[0], method="balauca", ctrl_state=j)
        return qf, qbl

    for j in range(2**5):
        res_dict = main(j)

        for k in res_dict.keys():
            if k[0] == j:
                assert k[1]
            else:
                assert not k[1]

    # Test no additional phase on output
    @terminal_sampling
    def main(i):

        qf = QuantumFloat(i)
        qbl = QuantumBool()
        with conjugate(h)(qf[qf.size - 1]):
            h(qbl[0])
            mcx(qf.reg, qbl[0], method="balauca")
        return qf

    for i in range(1, 8):
        assert (main(i)) == {0.0: 1.0}


def test_dynamic_mcp():

    @terminal_sampling
    def main(phi, i):

        qv = QuantumFloat(i)

        x(qv[: qv.size - 1])

        with conjugate(h)(qv[qv.size - 1]):
            mcp(phi, qv, method="khattar")

        return qv

    assert main(np.pi, 5) == {31: 1.0}

    @terminal_sampling
    def main(phi, i, j):

        qv = QuantumFloat(i)

        with conjugate(h)(qv[qv.size - 1]):
            mcp(phi, qv, method="khattar", ctrl_state=j)

        return qv

    for i in range(2, 8):
        for j in range(2**i):
            if j == 0 or j == 2 ** (i - 1):
                assert main(np.pi, i, j) == {2 ** (i - 1): 1.0}
            else:
                assert main(np.pi, i, j) == {0: 1.0}

    @terminal_sampling
    def main(phi, i, j):

        qv = QuantumFloat(i)

        with conjugate(h)(qv[qv.size - 1]):
            mcp(phi, [qv[i] for i in range(5)], method="khattar", ctrl_state=j)

        return qv

    for j in range(2**5):
        if j == 0 or j == 2 ** (4):
            assert main(np.pi, 5, j) == {2 ** (4): 1.0}
        else:
            assert main(np.pi, 5, j) == {0: 1.0}


def test_dynamic_mcz():

    @terminal_sampling
    def main(i):

        qv = QuantumFloat(i)

        x(qv[: qv.size - 1])

        with conjugate(h)(qv[qv.size - 1]):
            mcz(qv, method="khattar")

        return qv

    assert main(5) == {31: 1.0}

    @terminal_sampling
    def main(i, j):

        qv = QuantumFloat(i)

        with conjugate(h)(qv[qv.size - 1]):
            mcz(qv, method="khattar", ctrl_state=j)

        return qv

    for i in range(2, 8):
        for j in range(2**i):
            if j == 0 or j == 2 ** (i - 1):
                assert main(i, j) == {2 ** (i - 1): 1.0}
            else:
                assert main(i, j) == {0: 1.0}

    @terminal_sampling
    def main(i, j):

        qv = QuantumFloat(i)

        with conjugate(h)(qv[qv.size - 1]):
            mcz([qv[i] for i in range(5)], method="khattar", ctrl_state=j)

        return qv

    for j in range(2**5):
        if j == 0 or j == 2 ** (4):
            assert main(5, j) == {2 ** (4): 1.0}
        else:
            assert main(5, j) == {0: 1.0}


def test_jasp_string_ctrl_state_for_mcx():
    from qrisp import QuantumBool, QuantumVariable, mcx, x
    from qrisp.jasp import terminal_sampling

    # controls as a QuantumVariable: Jasp uses the balauca path
    @terminal_sampling
    def main():
        c = QuantumVariable(4)
        x(c[2])
        t = QuantumBool()
        mcx(c, t[0], ctrl_state="0010")
        return t

    assert main() == {True: 1.0}

    # controls as a list
    @terminal_sampling
    def main_list():
        c = QuantumVariable(3)
        x(c[0])
        t = QuantumBool()
        mcx([c[2], c[1], c[0]], t[0], method="balauca", ctrl_state="001")
        return t

    assert main_list() == {True: 1.0}

    # controls as a list, yong method (indexes ctrl_state as a string)
    @terminal_sampling
    def main_yong():
        c = QuantumVariable(3)
        x(c[0])
        t = QuantumBool()
        mcx([c[0], c[1], c[2]], t[0], method="yong", ctrl_state="100")
        return t

    assert main_yong() == {True: 1.0}


def test_jasp_string_ctrl_state_for_mcz():
    from qrisp import QuantumVariable, h, mcz, x
    from qrisp.jasp import terminal_sampling

    @terminal_sampling
    def main():
        qv = QuantumVariable(3)
        h(qv)
        mcz(qv, ctrl_state="011")
        x(qv[0])
        mcz(qv)
        x(qv[0])
        h(qv)
        return qv

    assert main() == {0: 1.0}


def test_jasp_string_ctrl_state_for_mcp():
    import numpy as np

    from qrisp import QuantumVariable, h, mcp, x
    from qrisp.jasp import terminal_sampling

    @terminal_sampling
    def main():
        qv = QuantumVariable(3)
        x(qv[1])
        x(qv[2])
        h(qv[0])
        mcp(np.pi, qv, ctrl_state="011")
        h(qv[0])
        return qv

    assert main() == {7: 1.0}
