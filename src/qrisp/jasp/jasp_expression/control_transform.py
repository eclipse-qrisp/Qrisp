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

"""Implements ControlledJaspr and the transformations that add quantum control to Jaspr equations."""

from collections.abc import Callable

import numpy as np
from jax.extend.core import JaxprEqn, Var

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.jasp import TracingQuantumSession
from qrisp.jasp.jasp_expression.centerclass import Jaspr
from qrisp.jasp.jasp_expression.jaxpr_utils import VariantBindingError, rebuild_closed_jaxpr
from qrisp.jasp.primitives import AbstractQubit


class ControlledJaspr(Jaspr):
    """This class enables the representation of controlled quantum functions.

    The advantage of treating controlled functions in a separate manner is
    that controlled function have an efficient control themselves:
    Performing an MCX gate into a newly allocated Qubit and controlling
    the function on that qubit.

    In addition to the Jaspr for representing itself, this class therefore
    also carries a Jaxpr for the base function.
    """

    __slots__ = ("base_jaspr", "ctrl_state")

    def __init__(self, base_jaspr: Jaspr, ctrl_state: str, stop_recursion: bool = False) -> None:
        """Initialize a controlled Jaspr for *base_jaspr* with control state *ctrl_state*."""
        if base_jaspr._ctrl_error is not None:
            raise VariantBindingError(*base_jaspr._ctrl_error)

        self.base_jaspr = base_jaspr
        self.ctrl_state = str(ctrl_state)

        if ctrl_state == "1" and base_jaspr.ctrl_jaspr is not None:
            controlled_jaspr = base_jaspr.ctrl_jaspr
        else:
            controlled_jaspr = multi_control_jaspr(base_jaspr, len(ctrl_state), ctrl_state)

        Jaspr.__init__(self, controlled_jaspr)
        self.envs_flattened = True
        self._inv_error = base_jaspr._inv_error

        # Controlling preserves permeability and qfree-ness; the leading control qubits are permeable.
        self.inherit_permeability(base_jaspr)
        for ctrl_var in self.invars[: len(self.ctrl_state)]:
            self.permeability[ctrl_var] = True

        if self.base_jaspr.inv_jaspr and not stop_recursion:
            try:
                self.inv_jaspr = ControlledJaspr(base_jaspr.inv_jaspr, ctrl_state, stop_recursion=True)
            except VariantBindingError as exc:
                self._inv_error = exc.args

    def control(self, num_ctrl: int, ctrl_state: int | str = -1) -> "ControlledJaspr":
        """Return a ControlledJaspr with *num_ctrl* additional controls in state *ctrl_state*."""
        if isinstance(ctrl_state, int):
            if ctrl_state < 0:
                ctrl_state += 2**num_ctrl

            ctrl_state = bin(ctrl_state)[2:].zfill(num_ctrl)
        else:
            ctrl_state = str(ctrl_state)

        return ControlledJaspr.from_cache(self.base_jaspr, ctrl_state + self.ctrl_state)

    def inverse(self) -> "ControlledJaspr":
        """Return the inverted ControlledJaspr."""
        if self._inv_error is not None:
            raise VariantBindingError(*self._inv_error)
        return ControlledJaspr.from_cache(self.base_jaspr.inverse(), self.ctrl_state)

    # LRU cache controlled by QRISP_COMPILATION_CACHE_SIZE env var
    @classmethod
    @qrisp_lru_compilation_cache
    def from_cache(cls, base_jaspr: Jaspr, ctrl_state: str) -> "ControlledJaspr":
        """Return a cached ControlledJaspr for *base_jaspr* and *ctrl_state*."""
        return ControlledJaspr(base_jaspr, ctrl_state)


control_var_count = np.zeros(1)


def control_eqn(eqn: JaxprEqn, ctrl_qubit_var: Var) -> JaxprEqn:
    """Return a controlled version of a quantum gate or sub-jaxpr equation.

    Parameters
    ----------
    eqn : jax.extend.core.JaxprEqn
        The equation to control.
    ctrl_qubit_var : jax.extend.core.Var
        The control qubit variable to prepend.

    Returns
    -------
    jax.extend.core.JaxprEqn
        The controlled equation.

    """
    from qrisp.jasp import AbstractQuantumState, Jaspr

    if eqn.primitive.name == "jit":
        new_params = dict(eqn.params)

        invars = list(eqn.invars)
        if isinstance(eqn.params["jaxpr"], Jaspr):
            # The controlled version takes [ctrl_qubit] + the arguments of the
            # equation it replaces: a cached ctrl_jaspr was bound to pjit's
            # calling convention when custom_control registered it (see
            # bind_variant_to_jit_call), and a derived one is built by
            # multi_control_jaspr from this Jaspr's own signature. Not
            # rewrapping here is what lets a ControlledJaspr stay one, keeping
            # its efficient nested control and its custom inverse.
            new_params["jaxpr"] = eqn.params["jaxpr"].control(1)
            new_params["name"] = "c" + new_params["name"]

            invars = [ctrl_qubit_var] + eqn.invars

            new_params["in_shardings"] = (new_params["in_shardings"][-1],) + new_params["in_shardings"]
            new_params["in_layouts"] = (new_params["in_layouts"][-1],) + new_params["in_layouts"]
            new_params["donated_invars"] = (False,) + new_params["donated_invars"]

        return JaxprEqn(
            primitive=eqn.primitive,
            invars=invars,
            outvars=list(eqn.outvars),
            params=new_params,
            source_info=eqn.source_info,
            effects=eqn.effects,
            ctx=eqn.ctx,
        )

    elif eqn.primitive.name == "while":
        new_params = dict(eqn.params)

        body_jaxpr = eqn.params["body_jaxpr"].jaxpr
        cond_jaxpr = eqn.params["cond_jaxpr"].jaxpr
        new_invars = list(eqn.invars)

        if isinstance(body_jaxpr.invars[-1].aval, AbstractQuantumState) and isinstance(
            body_jaxpr.outvars[-1].aval, AbstractQuantumState
        ):
            # Generate controlled body jaxpr (reusing a precomputed ctrl_jaspr if present,
            # e.g. control-skipping uncomputation bodies from jaspr_unqomp).
            raw_body = eqn.params["body_jaxpr"]
            body_jaspr = raw_body if isinstance(raw_body, Jaspr) else Jaspr(raw_body)
            new_params["body_jaxpr"] = (
                body_jaspr.ctrl_jaspr if body_jaspr.ctrl_jaspr is not None else control_jaspr(body_jaspr)
            )
            new_invars.insert(eqn.params["cond_nconsts"], ctrl_qubit_var)
            new_params["body_nconsts"] += 1

        else:
            new_params["body_jaxpr"] = rebuild_closed_jaxpr(new_params["body_jaxpr"])

        if isinstance(cond_jaxpr.invars[-1].aval, AbstractQuantumState) and isinstance(
            cond_jaxpr.outvars[-1].aval, AbstractQuantumState
        ):
            raw_cond = eqn.params["cond_jaxpr"]
            cond_jaspr = raw_cond if isinstance(raw_cond, Jaspr) else Jaspr(raw_cond)
            new_params["cond_jaxpr"] = (
                cond_jaspr.ctrl_jaspr if cond_jaspr.ctrl_jaspr is not None else control_jaspr(cond_jaspr)
            )

        else:
            new_params["cond_jaxpr"] = rebuild_closed_jaxpr(new_params["cond_jaxpr"])

        control_var_count[0] += 1
        temp = JaxprEqn(
            primitive=eqn.primitive,
            invars=new_invars,
            outvars=eqn.outvars,
            params=new_params,
            source_info=eqn.source_info,
            effects=eqn.effects,
            ctx=eqn.ctx,
        )

        return temp
    elif eqn.primitive.name == "cond":
        new_params = dict(eqn.params)

        if isinstance(eqn.invars[-1].aval, AbstractQuantumState) and isinstance(
            eqn.outvars[-1].aval, AbstractQuantumState
        ):
            branch_list = []
            for i in range(len(new_params["branches"])):
                raw_branch = new_params["branches"][i]
                branch_jaspr = raw_branch if isinstance(raw_branch, Jaspr) else Jaspr(raw_branch)
                controlled_branch_jaxpr = (
                    branch_jaspr.ctrl_jaspr if branch_jaspr.ctrl_jaspr is not None else control_jaspr(branch_jaspr)
                )
                branch_list.append(controlled_branch_jaxpr)
        else:
            return eqn

        new_params["branches"] = tuple(branch_list)

        temp = JaxprEqn(
            primitive=eqn.primitive,
            invars=[eqn.invars[0], ctrl_qubit_var] + eqn.invars[1:],
            outvars=eqn.outvars,
            params=new_params,
            source_info=eqn.source_info,
            effects=eqn.effects,
            ctx=eqn.ctx,
        )
        return temp

    else:
        num_qubits = eqn.params["gate"].num_qubits
        new_params = dict(eqn.params)
        new_params["gate"] = new_params["gate"].control()

        return JaxprEqn(
            primitive=eqn.primitive,
            invars=[ctrl_qubit_var] + eqn.invars[:-num_qubits] + eqn.invars[-num_qubits:],
            outvars=eqn.outvars,
            params=new_params,
            source_info=eqn.source_info,
            effects=eqn.effects,
            ctx=eqn.ctx,
        )


# LRU cache controlled by QRISP_COMPILATION_CACHE_SIZE env var
@qrisp_lru_compilation_cache
def control_jaspr(jaspr: Jaspr) -> Jaspr:
    """Return a Jaspr controlled on an additional leading Qubit argument.

    Parameters
    ----------
    jaspr : qrisp.jasp.Jaspr
        The Jaspr to control.

    Returns
    -------
    controlled_jaspr : qrisp.jasp.Jaspr
        The controlled Jaspr.

    """
    from qrisp.jasp import AbstractQubit, Jaspr

    if jaspr._ctrl_error is not None:
        raise VariantBindingError(*jaspr._ctrl_error)

    ctrl_qubit_var = Var(aval=AbstractQubit())
    control_var_count[0] += 1

    new_eqns = []
    for eqn in jaspr.eqns:
        if eqn.primitive.name == "jasp.quantum_gate" or eqn.primitive.name in [
            "jit",
            "while",
            "cond",
        ]:
            new_eqns.append(control_eqn(eqn, ctrl_qubit_var))
        elif eqn.primitive.name == "measure":
            raise Exception("Tried to applied quantum control to a measurement")
        else:
            new_eqns.append(eqn)

    permeability = dict(jaspr.permeability)
    permeability[ctrl_qubit_var] = True

    return Jaspr(
        permeability=permeability,
        isqfree=jaspr.isqfree,
        constvars=jaspr.constvars,
        invars=[ctrl_qubit_var] + jaspr.invars,
        outvars=jaspr.outvars,
        eqns=new_eqns,
        consts=jaspr.consts,
        debug_info=jaspr.debug_info,
    )


def multi_control_jaspr(jaspr: Jaspr, num_ctrl: int, ctrl_state: str) -> Jaspr:
    """Similar to control_jaspr but allows specification of more than
    one control and a control state

    Parameters
    ----------
    jaspr : qrisp.jasp.Jaspr
        The Jaspr to control.
    num_ctrl : int
        The amount of controls to add.
    ctrl_state : str
        The bitstring describing the control state.

    Returns
    -------
    qrisp.jasp.Jaspr
        The controlled Jaspr.

    """
    from qrisp.jasp import make_jaspr

    ctrl_vars = [Var(aval=AbstractQubit()) for _ in range(num_ctrl)]
    control_var_count[0] += num_ctrl
    ctrl_avals = [x.aval for x in ctrl_vars]

    # control_jaspr() already preserves the original constvars and consts
    # internally (see the Jaspr constructor call around line 283).  Therefore
    # the multi-control wrapper must only add control qubits to the public
    # signature — the captured constants must NOT be re-exposed as runtime
    # arguments, or the resulting Jaspr will have a wrong arity.
    return make_jaspr(exec_multi_controlled_jaspr(jaspr, num_ctrl, ctrl_state))(
        *(ctrl_avals + [var.aval for var in jaspr.invars[:-1]])
    )


def exec_multi_controlled_jaspr(jaspr: Jaspr, num_ctrls: int, ctrl_state: str) -> Callable:
    """Return an executor callable that applies *jaspr* controlled on *num_ctrls* qubits."""

    def multi_controlled_jaspr_executor(*args):

        qs = TracingQuantumSession.get_instance()
        ctrls = list(args)[:num_ctrls]
        invalues = list(args)[num_ctrls:]
        controlled_jaspr = jaspr.ctrl_jaspr if jaspr.ctrl_jaspr is not None else control_jaspr(jaspr)

        from qrisp.circuit import XGate

        if num_ctrls == 1:
            if ctrl_state == "0":
                qs.append(XGate(), ctrls)
            temp = controlled_jaspr.embedd(*args, inline=True)
            if ctrl_state == "0":
                qs.append(XGate(), ctrls)
            return temp

        else:
            from qrisp import QuantumBool

            mcx_operation = XGate().control(num_ctrls, ctrl_state=ctrl_state)

            ctrl_qbl = QuantumBool(name="ctrl_qbl*")
            ctrl_qb = ctrl_qbl[0]

            qs.append(mcx_operation, ctrls + [ctrl_qb])
            res = controlled_jaspr.embedd(*([ctrl_qb] + invalues), inline=True)
            qs.append(mcx_operation, ctrls + [ctrl_qb])

            ctrl_qbl.delete()

            return res

    return multi_controlled_jaspr_executor
