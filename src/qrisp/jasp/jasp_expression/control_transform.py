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
from typing import TYPE_CHECKING

import numpy as np
from jax.core import Tracer
from jax.extend.core import JaxprEqn, Var

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.circuit import Operation, XGate
from qrisp.jasp import TracingQuantumSession
from qrisp.jasp.jasp_expression.centerclass import Jaspr, _control_condition
from qrisp.jasp.jasp_expression.jaxpr_utils import rebuild_closed_jaxpr
from qrisp.jasp.primitives import AbstractQubit

if TYPE_CHECKING:
    from qrisp.qtypes.quantum_bool import QuantumBool

# Sorted and disjoint (start, stop) ranges of controls whose state is negated as a whole.
InvertedRanges = tuple[tuple[int, int], ...]
# A helper qubit of an inverted range, with the gate and qubits that compute it.
Helper = tuple["QuantumBool", Operation, list[Tracer]]


class ControlledJaspr(Jaspr):
    """This class enables the representation of controlled quantum functions.

    The advantage of treating controlled functions in a separate manner is
    that controlled function have an efficient control themselves:
    Performing an MCX gate into a newly allocated Qubit and controlling
    the function on that qubit.

    In addition to the Jaspr for representing itself, this class therefore
    also carries a Jaxpr for the base function.

    The condition is ``ctrl_state``, the state of each control, in the order of the
    controls in the signature. Each ``(start, stop)`` range in ``inverted_ranges``
    marks controls whose state is negated as a whole: the base function is applied
    when these controls are not all in their state. Ranges are sorted and disjoint.
    """

    __slots__ = ("base_jaspr", "ctrl_state", "inverted_ranges")

    def __init__(
        self,
        base_jaspr: Jaspr,
        ctrl_state: str,
        stop_recursion: bool = False,
        inverted_ranges: InvertedRanges = (),
    ) -> None:
        """Synthesize ``base_jaspr`` controlled on the condition.

        Parameters
        ----------
        base_jaspr : Jaspr
            The Jaspr to control.
        ctrl_state : str
            The state of each control.
        stop_recursion : bool, optional
            If True, the controlled inverse is not synthesized. The default is False.
        inverted_ranges : tuple[tuple[int, int], ...], optional
            The ranges of controls whose state is negated as a whole. The default is
            no range.

        """
        self.base_jaspr = base_jaspr
        self.ctrl_state = str(ctrl_state)
        self.inverted_ranges = tuple(inverted_ranges)

        if ctrl_state == "1" and not self.inverted_ranges and base_jaspr.ctrl_jaspr is not None:
            controlled_jaspr = base_jaspr.ctrl_jaspr
        else:
            controlled_jaspr = multi_control_jaspr(
                base_jaspr,
                len(ctrl_state),
                ctrl_state,
                self.inverted_ranges,
            )

        Jaspr.__init__(self, controlled_jaspr)
        self.envs_flattened = True

        if base_jaspr.inv_jaspr and not stop_recursion:
            self.inv_jaspr = ControlledJaspr(
                base_jaspr.inv_jaspr,
                ctrl_state,
                stop_recursion=True,
                inverted_ranges=self.inverted_ranges,
            )

    def control(
        self,
        num_ctrl: int,
        ctrl_state: int | str = -1,
        invert: bool = False,
    ) -> "ControlledJaspr":
        """Return the base Jaspr controlled on new controls and on this condition.

        The controls are combined into one condition, which is synthesized at once,
        instead of controlling the synthesized circuit.

        Parameters
        ----------
        num_ctrl : int
            The number of new controls, which come first in the signature.
        ctrl_state : int or str, optional
            The state of the new controls. The default is -1, all of them in 1.
        invert : bool, optional
            If True, the condition on the new controls is that they are not in
            ``ctrl_state``. The default is False.

        Returns
        -------
        ControlledJaspr
            The controlled base Jaspr.

        """
        ctrl_state, invert = _control_condition(num_ctrl, ctrl_state, invert)

        # The new controls come first, so the ranges of this Jaspr move back by num_ctrl.
        shifted = ((start + num_ctrl, stop + num_ctrl) for start, stop in self.inverted_ranges)
        inverted_ranges = ((0, num_ctrl), *shifted) if invert else tuple(shifted)

        ctrl_state += self.ctrl_state
        return ControlledJaspr.from_cache(self.base_jaspr, ctrl_state, inverted_ranges)

    def inverse(self) -> "ControlledJaspr":
        """Return the inverse of the base Jaspr, controlled on the same condition.

        Returns
        -------
        ControlledJaspr
            The controlled inverse.

        """
        base_jaspr = self.base_jaspr.inverse()
        return ControlledJaspr.from_cache(base_jaspr, self.ctrl_state, self.inverted_ranges)

    # LRU cache controlled by QRISP_COMPILATION_CACHE_SIZE env var
    @classmethod
    @qrisp_lru_compilation_cache
    def from_cache(
        cls,
        base_jaspr: Jaspr,
        ctrl_state: str,
        inverted_ranges: InvertedRanges = (),
    ) -> "ControlledJaspr":
        """Return the cached ControlledJaspr of ``base_jaspr`` on the condition.

        Parameters
        ----------
        base_jaspr : Jaspr
            The Jaspr to control.
        ctrl_state : str
            The state of each control.
        inverted_ranges : tuple[tuple[int, int], ...], optional
            The ranges of controls whose state is negated as a whole. The default is
            no range.

        Returns
        -------
        ControlledJaspr
            The controlled Jaspr.

        """
        return ControlledJaspr(base_jaspr, ctrl_state, inverted_ranges=inverted_ranges)


control_var_count = np.zeros(1)


def control_eqn(eqn, ctrl_qubit_var):
    """Receives and equation that describes either an operation or a pjit primitive
    and returns an equation that describes the inverse.

    Parameters
    ----------
    eqn : jax.core.JaxprEqn
        The equation to be inverted.

    Returns
    -------
    inverted_eqn
        The equation with inverted operation.

    """
    from qrisp.jasp import AbstractQuantumState, Jaspr

    if eqn.primitive.name == "jit":
        new_params = dict(eqn.params)

        invars = list(eqn.invars)
        if isinstance(eqn.params["jaxpr"], Jaspr):
            orig_jaxpr = eqn.params["jaxpr"]
            controlled_jaxpr = orig_jaxpr.control(1)

            # Jaspr.control() may retrieve a pre-cached ctrl_jaspr (populated
            # by the custom_control decorator's own retrace via make_jaspr),
            # or build one via multi_control_jaspr. Either way, values that
            # are only used inside nested jit/cond/while sub-equations (e.g.
            # arrays closed over by q_switch case functions) can end up
            # reclassified as unexpected constvars during that retrace. Fold
            # any such constvars back into genuine invars so the wrapping
            # equation's invars line up with the controlled callee's real
            # invars, see fold_extra_constvars_into_invars.
            from qrisp.jasp.jasp_expression.inv_transform import fold_extra_constvars_into_invars

            # controlled_jaxpr.invars starts with the newly added control
            # qubit (see custom_control_environment.ammended_func /
            # multi_control_jaspr), so any newly introduced constvars must be
            # folded back in right after it to line up with the wrapping
            # equation's [ctrl_qubit_var] + eqn.invars ordering.
            normalized = fold_extra_constvars_into_invars(controlled_jaxpr, len(orig_jaxpr.constvars), insert_at=1)
            if normalized is not controlled_jaxpr:
                controlled_jaxpr = Jaspr(normalized)

            new_params["jaxpr"] = controlled_jaxpr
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
            # Generate controlled body jaxpr
            new_params["body_jaxpr"] = control_jaspr(Jaspr(eqn.params["body_jaxpr"]))
            new_invars.insert(eqn.params["cond_nconsts"], ctrl_qubit_var)
            new_params["body_nconsts"] += 1

        else:
            new_params["body_jaxpr"] = rebuild_closed_jaxpr(new_params["body_jaxpr"])

        if isinstance(cond_jaxpr.invars[-1].aval, AbstractQuantumState) and isinstance(
            cond_jaxpr.outvars[-1].aval, AbstractQuantumState
        ):
            new_params["cond_jaxpr"] = control_jaspr(Jaspr(eqn.params["cond_jaxpr"]))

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
                controlled_branch_jaxpr = control_jaspr(Jaspr(new_params["branches"][i]))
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
def control_jaspr(jaspr):
    """Takes a Jaspr and returns a Jaspr that has an additional Qubit argument
    (located behind the QuantumState argument). The returned Jaspr is
    controlled on that Qubit argument.

    Parameters
    ----------
    Jaspr : qrisp.jasp.Jaspr
        The Jaspr to control.

    Returns
    -------
    controlled_jaspr : qrisp.jasp.Jaspr
        The controlled Jaspr.

    """
    from qrisp.jasp import AbstractQubit, Jaspr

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


def multi_control_jaspr(
    jaspr: Jaspr,
    num_ctrl: int,
    ctrl_state: str,
    inverted_ranges: InvertedRanges = (),
) -> Jaspr:
    """Control a Jaspr on several qubits in a given state.

    Similar to control_jaspr, but allows more than one control and a control state.

    Parameters
    ----------
    jaspr : qrisp.jasp.Jaspr
        The Jaspr to control.
    num_ctrl : int
        The amount of controls to add.
    ctrl_state : str
        The bitstring describing the control state.
    inverted_ranges : tuple[tuple[int, int], ...], optional
        Sorted and disjoint ``(start, stop)`` ranges of controls whose state is
        negated as a whole. The default is no range.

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
    executor = exec_multi_controlled_jaspr(jaspr, num_ctrl, ctrl_state, inverted_ranges)
    return make_jaspr(executor)(*(ctrl_avals + [var.aval for var in jaspr.invars[:-1]]))


def exec_multi_controlled_jaspr(
    jaspr: Jaspr, num_ctrls: int, ctrl_state: str, inverted_ranges: InvertedRanges = ()
) -> Callable[..., object]:
    """Return a function that applies ``jaspr`` controlled on its first arguments.

    Parameters
    ----------
    jaspr : Jaspr
        The Jaspr to control.
    num_ctrls : int
        The number of controls, which are the first arguments of the function.
    ctrl_state : str
        The state of each control.
    inverted_ranges : tuple[tuple[int, int], ...], optional
        The ranges of controls whose state is negated as a whole. The default is no
        range.

    Returns
    -------
    Callable
        The function to trace into the controlled Jaspr.

    """

    def multi_controlled_jaspr_executor(*args: Tracer) -> object:

        qs = TracingQuantumSession.get_instance()
        ctrls = list(args)[:num_ctrls]
        invalues = list(args)[num_ctrls:]
        controlled_jaspr = control_jaspr(jaspr)

        from qrisp import QuantumBool

        cond_ctrls, cond_state, helpers = _compute_helpers(qs, ctrls, ctrl_state, inverted_ranges)

        if len(cond_ctrls) == 1:
            if cond_state == "0":
                qs.append(XGate(), cond_ctrls)
            res = controlled_jaspr.embedd(*(cond_ctrls + invalues), inline=True)
            if cond_state == "0":
                qs.append(XGate(), cond_ctrls)

        else:
            mcx_operation = XGate().control(len(cond_ctrls), ctrl_state=cond_state)

            ctrl_qbl = QuantumBool(name="ctrl_qbl*")
            ctrl_qb = ctrl_qbl[0]

            qs.append(mcx_operation, cond_ctrls + [ctrl_qb])
            res = controlled_jaspr.embedd(*([ctrl_qb] + invalues), inline=True)
            qs.append(mcx_operation, cond_ctrls + [ctrl_qb])

            ctrl_qbl.delete()

        _uncompute_helpers(qs, helpers)

        return res

    return multi_controlled_jaspr_executor


def _compute_helpers(
    qs: TracingQuantumSession, ctrls: list[Tracer], ctrl_state: str, inverted_ranges: InvertedRanges
) -> tuple[list[Tracer], str, list[Helper]]:
    """Compute the condition of each inverted range of controls into a helper qubit.

    A helper is 1 exactly when the controls of its range are in their state, so the
    negated condition of the range is the helper being 0.

    Parameters
    ----------
    qs : TracingQuantumSession
        The session to append the gates to.
    ctrls : list[Tracer]
        The control qubits.
    ctrl_state : str
        The state of the controls.
    inverted_ranges : tuple[tuple[int, int], ...]
        Sorted and disjoint ``(start, stop)`` ranges of controls whose state is negated.

    Returns
    -------
    condition_ctrls : list[Tracer]
        The controls, with each inverted range replaced by its helper qubit.
    condition_state : str
        The state of ``condition_ctrls``, with 0 for each helper.
    helpers : list[tuple[QuantumBool, Operation, list[Tracer]]]
        Each helper, with the gate and qubits that compute it, to uncompute it.

    """
    from qrisp import QuantumBool

    condition_ctrls, condition_state = list(ctrls), ctrl_state
    helpers: list[Helper] = []
    # Going from the last range keeps the indices of the others valid.
    for start, stop in reversed(inverted_ranges):
        helper = QuantumBool(name=f"inv_ctrl_qbl_{start}*")
        helper_mcx = XGate().control(stop - start, ctrl_state=ctrl_state[start:stop])
        qubits = ctrls[start:stop] + [helper[0]]
        qs.append(helper_mcx, qubits)
        helpers.append((helper, helper_mcx, qubits))
        condition_ctrls[start:stop] = [helper[0]]
        condition_state = condition_state[:start] + "0" + condition_state[stop:]
    return condition_ctrls, condition_state, helpers


def _uncompute_helpers(qs: TracingQuantumSession, helpers: list[Helper]) -> None:
    """Uncompute and release the helpers of ``_compute_helpers``, in reverse order.

    Parameters
    ----------
    qs : TracingQuantumSession
        The session to append the gates to.
    helpers : list[tuple[QuantumBool, Operation, list[Tracer]]]
        The helpers, as returned by ``_compute_helpers``.

    """
    for helper, helper_mcx, qubits in reversed(helpers):
        qs.append(helper_mcx, qubits)
        helper.delete()
