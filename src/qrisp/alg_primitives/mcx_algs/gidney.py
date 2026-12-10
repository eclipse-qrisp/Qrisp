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

"""Implements Gidney's logical AND gate, its measurement-based uncomputation and an exact Toffoli built from it."""

import jax.numpy as jnp

from qrisp.alg_primitives.mcx_algs.circuit_library import (
    ctrl_state_wrap,
    gidney_qc,
    gidney_qc_inv,
    margolus_qc,
)
from qrisp.alg_primitives.mcx_algs.khattar import gidney_CCCX
from qrisp.circuit import Operation, QuantumCircuit
from qrisp.jasp import qache


class GidneyLogicalAND(Operation):
    def __init__(self, inv=False, ctrl_state="11"):

        definition = QuantumCircuit(3)

        if ctrl_state[0] == "0":
            definition.x(definition.qubits[0])
        if ctrl_state[1] == "0":
            definition.x(definition.qubits[1])

        definition.append(margolus_qc.to_gate("margolus"), definition.qubits)

        if ctrl_state[0] == "0":
            definition.x(definition.qubits[0])
        if ctrl_state[1] == "0":
            definition.x(definition.qubits[1])

        name = "uncompiled_gidney_mcx"
        if inv:
            name = name + "_inv"
        Operation.__init__(self, name=name, num_qubits=3, definition=definition)

        self.permeability = {0: True, 1: True, 2: False}
        self.inv = inv
        self.is_qfree = True
        self.ctrl_state = ctrl_state

    def inverse(self):
        return GidneyLogicalAND(inv=not self.inv, ctrl_state=self.ctrl_state)
        # Implementation from https://arxiv.org/abs/2101.04764

    def recompile(self, computation_strategy="gidney"):
        if self.inv:
            compiled_qc = gidney_qc_inv
        elif computation_strategy == "gidney":
            compiled_qc = gidney_qc
        elif computation_strategy == "margolus":
            compiled_qc = margolus_qc
        else:
            raise Exception(f"Don't know measurement based uncomputation strategy {computation_strategy}")

        name = "compiled_gidney_mcx"
        if self.inv:
            name = name + "_inv"

        res = ctrl_state_wrap(compiled_qc, self.ctrl_state).to_op(name)
        res.is_qfree = True
        res.permeability = {0: True, 1: True, 2: False}
        res.ctrl_state = self.ctrl_state
        return res


from qrisp import custom_inversion
from qrisp.core import cx, cz, h, mcx, measure, s, t, t_dg, x
from qrisp.environments import conjugate, control, custom_control
from qrisp.qtypes import QuantumBool


@qache
def gidney_mcx_impl(a, b, c):
    h(c)
    t(c)
    cx(a, c)
    cx(b, c)
    cx(c, a)
    cx(c, b)
    t_dg(a)
    t_dg(b)
    t(c)
    cx(c, a)
    cx(c, b)
    h(c)
    s(c)


@qache
def gidney_mcx_inv_impl(a, b, c):
    h(c)
    bl = measure(c)
    with control(bl):
        cz(a, b)
        x(c)


@qache
def controlled_gidney_mcx_inv_impl(ctrl, a, b, c):
    """Uncompute ``c = ctrl AND a AND b`` by measurement, the inverse of the controlled Gidney logical AND.

    The basis change, the measurement and the reset stay uncontrolled. Only the phase correction depends on
    ``ctrl``: the CZ of the uncontrolled uncompute becomes a CCZ, built from a Gidney logical AND (T-count 4).
    """
    h(c)
    bl = measure(c)
    with control(bl):
        ccz_anc = QuantumBool(name="gidney_ccz_anc*")
        gidney_mcx_impl(ctrl, a, ccz_anc[0])
        cz(ccz_anc[0], b)
        gidney_mcx_inv_impl(ctrl, a, ccz_anc[0])
        ccz_anc.delete()
        x(c)


# custom_control has to be the inner decorator: it treats inv as a static argument, so the inverse traced by
# custom_inversion carries its own controlled version (the measurement-based one above).
@custom_inversion
@custom_control
def jasp_gidney_mcx(a, b, c, inv=False, ctrl=None):
    """Jasp version of the Gidney logical AND of ``a`` and ``b`` into the clean qubit ``c``.

    ``inv=True`` uncomputes it by measurement. Under a quantum control ``ctrl``, a generic control would also
    control the measurement, so the controlled versions are given explicitly: the AND gets ``ctrl`` as a third
    input via :func:`gidney_CCCX` (T-count 6), and the uncompute is :func:`controlled_gidney_mcx_inv_impl`.
    """
    if ctrl is None:
        if not inv:
            gidney_mcx_impl(a, b, c)
        else:
            gidney_mcx_inv_impl(a, b, c)
    else:
        if not inv:
            gidney_CCCX([ctrl, a, b], [c])
        else:
            controlled_gidney_mcx_inv_impl(ctrl, a, b, c)


@custom_control
def gidney_toffoli_impl(a, b, target, ctrl=None):
    r"""Exact Toffoli with controls ``a``, ``b`` onto an arbitrary ``target``, using one ancilla and T-count 4.

    Follows the construction of `Jones <https://arxiv.org/abs/1212.5069>`_, but computes the AND into the ancilla
    with the logical AND of `Gidney <https://arxiv.org/abs/1709.06648>`_ instead of a T-depth-1 quasi-Toffoli. This
    saves one ancilla at the price of T-depth 2. Works in static and in Jasp mode: in static mode, the
    measurement-based uncompute of the AND is inserted when compiling with ``compile_mcm=True``.

    Under a quantum control ``ctrl`` the gate is simply an X with the controls ``ctrl``, ``a`` and ``b``, so it is
    delegated to ``balauca``.
    """
    if ctrl is not None:
        mcx([ctrl, a, b], target, method="balauca")
        return

    anc = QuantumBool(name="gidney_toffoli_anc*")
    mcx([a, b], anc[0], method="gidney")
    cx(anc[0], target)
    mcx([a, b], anc[0], method="gidney_inv")
    anc.delete()


def _flip_inactive_controls(ctrls, ctrl_state):
    """Apply X to every control whose bit in the integer ``ctrl_state`` is 0 (bit ``i`` belongs to ``ctrls[i]``)."""
    for i, qb in enumerate(ctrls):
        if isinstance(ctrl_state, int):
            if not (ctrl_state >> i) & 1:
                x(qb)
        else:
            with control(~jnp.bool((ctrl_state >> i) & 1)):
                x(qb)


def gidney_toffoli(a, b, target, ctrl_state=-1):
    """Apply an exact Toffoli with controls ``a``, ``b`` onto ``target`` via :func:`gidney_toffoli_impl`.

    ``ctrl_state`` can be a string such as ``"01"`` (character ``i`` belongs to control ``i``), an integer (bit ``i``
    belongs to control ``i``, ``-1`` means all ones) or, in Jasp mode, a traced integer.
    """
    if isinstance(ctrl_state, str):
        ctrl_state = int(ctrl_state[::-1], 2)
    with conjugate(_flip_inactive_controls)([a, b], ctrl_state):
        gidney_toffoli_impl(a, b, target)
