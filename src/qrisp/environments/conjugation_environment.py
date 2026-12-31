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

"""Defines ConjugationEnvironment and ConjugatedOperation for performing efficient conjugated operations."""

from collections.abc import Sequence
from typing import Any

import jax

from qrisp.circuit import Operation
from qrisp.core.session_merging_tools import merge, recursive_qs_search
from qrisp.environments import QuantumEnvironment, control
from qrisp.environments.custom_control_environment import custom_control
from qrisp.jasp import (
    AbstractQuantumState,
    AbstractQubit,
    Jaspr,
    QuantumPrimitive,
    VariantBindingError,
    check_for_tracing_mode,
    control_jaspr,
    eval_jaxpr,
    extract_invalues,
    get_last_equation,
    insert_outvalues,
)
from qrisp.jasp.jasp_expression.environment_collection import VarTracker, dummy_debug_info
from qrisp.misc import get_depth_dic


class ConjugationEnvironment(QuantumEnvironment):
    r"""This :ref:`QuantumEnvironment<QuantumEnvironment>` can be used for perfoming conjugated operations.
    An arbitrary unitary :math:`U \in SU(2^n)` can be conjugated by another unitary
    :math:`V \in SU(2^n)`:

    .. math::

        \text{conj}(U,V) = V^\dagger U V


    This structure appears in many quantum algorithms such as `Grover <https://arxiv.org/abs/quant-ph/9605043>`_,
    `Quantum backtracking <https://arxiv.org/abs/1509.02374>`_ or
    `Fourier arithmetic <https://arxiv.org/abs/quant-ph/0008033>`_.

    Using the ``ConjugationEnvironment`` not only helps to structure the code,
    but can also grant performance advantages.

    This is because the controlled circuit of such a conjugation is can be
    realized by just controlling :math:`U` instead of all three operations.

    .. math::

        C\text{conj}(U,V) = V^\dagger CU V


    The ``ConjugationEnvironment`` can be called using the alias ``conjugate``.
    Conjugate takes the conjugation function (in our example :math:`V`) and returns
    a function that takes the arguments for the conjugation function and returns
    the corresponding ``ConjugationEnvironment``.
    For more information consult the examples section.

    .. note::

        Note that every QuantumVariable that is created by the conjugation
        function :math:`V` must be deleted/uncomputed before function conclusion.

    Parameters
    ----------
    conjugation_function : function
        The function performing the operation :math:`V`.
    args : iterable
        The arguments for the conjugation function.
    kwargs : dict
        The keyword arguments for the conjugation function.

    Examples
    --------
    We perform Fourier addition on a :ref:`QuantumFloat`

    ::

        from qrisp import conjugate, QuantumFloat, p, QFT

        def fourier_adder(qf, n):

            with conjugate(QFT)(qf):

                for i in range(qf.size):
                    p(n*np.pi*2**(i-qf.size+1), qf[i])

    >>> qf = QuantumFloat(5)
    >>> fourier_adder(qf, 3)
    >>> print(qf)
    {3: 1.0}
    >>> fourier_adder(qf, 2)
    {5: 1.0}

    Investigate the effects of a controlled addition:

    ::

        from qrisp import control

        ctrl = QuantumFloat(1)
        qf = QuantumFloat(5)

        with control(ctrl):
            fourier_adder(qf, 3)


    To see that indeed only the conjugand has been controlled we take a look
    at the circuit:

    >>> print(qf.qs.transpile(1))

    .. code-block:: none

        ctrl.0: ─────────■──────────■─────────■─────────■─────────■─────────────────
                ┌──────┐ │P(3π/16)  │         │         │         │      ┌─────────┐
          qf.0: ┤0     ├─■──────────┼─────────┼─────────┼─────────┼──────┤0        ├
                │      │            │P(3π/8)  │         │         │      │         │
          qf.1: ┤1     ├────────────■─────────┼─────────┼─────────┼──────┤1        ├
                │      │                      │P(3π/4)  │         │      │         │
          qf.2: ┤2 QFT ├──────────────────────■─────────┼─────────┼──────┤2 QFT_dg ├
                │      │                                │P(3π/2)  │      │         │
          qf.3: ┤3     ├────────────────────────────────■─────────┼──────┤3        ├
                │      │                                          │P(3π) │         │
          qf.4: ┤4     ├──────────────────────────────────────────■──────┤4        ├
                └──────┘                                                 └─────────┘


    """

    def __init__(self, conjugation_function, args, kwargs, allocation_management=True):

        self.conjugation_function = conjugation_function

        self.args = args

        self.kwargs = kwargs

        self.manual_allocation_management = allocation_management

        QuantumEnvironment.__init__(self)

    def _enter_tracing(self):
        """Trace the forward conjugator ``V`` once inside a marker environment."""
        # Wrap V in _ConjugatorEnvironment so collect_environments isolates V as
        # body_jaspr.eqns[0], separate from the center body U in body_jaspr.eqns[1:].
        try:
            with _ConjugatorEnvironment():
                return self.conjugation_function(*list(self.args), **self.kwargs)
        except Exception as e:
            # Close the outer ConjugationEnvironment already entered in __enter__
            # so a failed conjugator call does not leave an unclosed q_env on the trace.
            QuantumEnvironment.__exit__(self, type(e), e, None)
            raise

    def __enter__(self):

        QuantumEnvironment.__enter__(self)

        if check_for_tracing_mode():
            return self._enter_tracing()

        merge(recursive_qs_search(self.args) + [self.env_qs])

        try:
            res = self.conjugation_function(*self.args, **self.kwargs)
        except Exception as e:
            QuantumEnvironment.__exit__(self, type(e), e, "")
            raise e

        temp_data = list(self.env_qs.data)
        self.env_qs.data = []
        i = 0

        while temp_data:
            instr = temp_data.pop(i)
            if isinstance(instr, QuantumEnvironment):
                instr.compile()
            else:
                self.env_qs.append(instr)

        creation_dic = {}
        for i in range(len(self.env_qs.data)):
            instr = self.env_qs.data[i]
            if instr.op.name == "qb_alloc":
                creation_dic[instr.qubits[0]] = 1
            elif instr.op.name == "qb_dealloc":
                if instr.qubits[0] not in creation_dic:
                    raise Exception(f"Tried to destroy qubit {instr.qubits[0]} within a conjugator.")
                else:
                    creation_dic[instr.qubits[0]] -= 1

        for k, v in creation_dic.items():
            if v != 0:
                raise Exception(f"Tried to create qubit {k} within a conjugator.")

        self.conjugation_circ = self.env_qs.copy()

        self.env_qs.data = []

        return res

    def __exit__(self, exception_type, exception_value, traceback):

        if exception_value:
            QuantumEnvironment.__exit__(self, exception_type, exception_value, traceback)

        if not check_for_tracing_mode():
            conjugation_center_data = list(self.env_qs.data)
            self.env_qs.data = []
            self.perform_conjugation(conjugation_center_data)
        # In Jasp tracing mode nothing is emitted here: V^dagger is derived
        # structurally from V's Jaspr during jcompile instead of re-running Python.

        QuantumEnvironment.__exit__(self, exception_type, exception_value, traceback)

    @custom_control
    def perform_conjugation(self, conjugation_center_data, ctrl=None, ctrl_method=None):

        for instr in self.conjugation_circ.data:
            self.env_qs.append(instr)

        if ctrl is not None:
            with control(ctrl, ctrl_method=ctrl_method):
                self.env_qs.data.extend(conjugation_center_data)
        else:
            self.env_qs.data.extend(conjugation_center_data)

        for instr in self.conjugation_circ.inverse().data:
            self.env_qs.append(instr)

    def jcompile(self, eqn, context_dic):
        """Compile a collected ``ConjugationEnvironment`` equation into ``V ; U ; V^dagger``."""
        args = extract_invalues(eqn, context_dic)
        v_name, v_inv_name = _conjugator_names(self.conjugation_function)
        conjugated_jaspr = _compile_conjugation_jaspr(eqn.params["jaspr"], v_name, v_inv_name)
        res = _bind_jaspr_pjit(conjugated_jaspr, args, "conjugation_env")
        insert_outvalues(eqn, context_dic, res)

    def compile_(self, ctrl=None):

        temp = list(self.env_qs.data)
        self.env_qs.data = []

        for instr in self.conjugation_circ.data:
            if isinstance(instr, QuantumEnvironment):
                instr.compile()
            else:
                self.env_qs.append(instr)

        self.conjugation_circ = self.env_qs.copy()
        self.env_qs.data = []

        QuantumEnvironment.compile(self)

        content_circ = self.env_qs.copy()
        self.conjugation_circ.qubits = list(content_circ.qubits)

        conjugation_depth_dic = get_depth_dic(self.conjugation_circ)
        content_depth_dic = get_depth_dic(content_circ)

        added_depth_dic = {qb: conjugation_depth_dic[qb] + content_depth_dic[qb] for qb in content_circ.qubits}

        instruction_qubits = []

        i = 0
        while i < len(content_circ.qubits):
            qb = content_circ.qubits[i]

            if added_depth_dic[qb]:
                instruction_qubits.append(qb)
                i += 1
            else:
                content_circ.qubits.pop(i)
                self.conjugation_circ.qubits.pop(i)

        self.env_qs.data = temp

        conj_op = ConjugatedOperation(self.conjugation_circ, content_circ)

        alloc_instr = [instr for instr in self.conjugation_circ.data + content_circ.data if instr.op.name == "qb_alloc"]

        for instr in alloc_instr:
            self.env_qs.append(instr)

        self.env_qs.append(conj_op, content_circ.qubits)

        dealloc_instr = [
            instr for instr in self.conjugation_circ.data + content_circ.data if instr.op.name == "qb_dealloc"
        ]

        for instr in dealloc_instr:
            self.env_qs.append(instr)


class ConjugatedOperation(Operation):
    def __init__(self, conjugation_circ, content_circ):

        self.conjugation_gate = conjugation_circ.to_gate(name="conjugator")
        self.content_gate = content_circ.to_gate(name="conjugand")

        definition = conjugation_circ.clearcopy()

        definition.append(self.conjugation_gate, definition.qubits)
        definition.append(self.content_gate, definition.qubits)
        definition.append(self.conjugation_gate.inverse(), definition.qubits)

        Operation.__init__(
            self,
            name="conjugation_env",
            definition=definition,
            num_qubits=definition.num_qubits(),
        )

    def control(self, num_ctrl_qubits=1, ctrl_state=-1, method=None):

        controlled_conjugand = self.content_gate.control(
            num_ctrl_qubits=num_ctrl_qubits, ctrl_state=ctrl_state, method=None
        )

        res = type(controlled_conjugand)(self, num_ctrl_qubits=num_ctrl_qubits, ctrl_state=ctrl_state, method=method)

        res.definition.data = []

        res.definition.append(self.conjugation_gate, self.definition.qubits)
        res.definition.append(
            controlled_conjugand,
            res.definition.qubits[:num_ctrl_qubits] + self.definition.qubits,
        )
        res.definition.append(self.conjugation_gate.inverse(), self.definition.qubits)

        return res

    def inverse(self):
        return ConjugatedOperation(self.conjugation_gate.definition, self.content_gate.inverse().definition)


def conjugate(conjugation_function, allocation_management=True):

    def conjugation_env_creator(*args, **kwargs):

        return ConjugationEnvironment(
            conjugation_function,
            args,
            kwargs,
            allocation_management=allocation_management,
        )

    return conjugation_env_creator


class _ConjugatorEnvironment(QuantumEnvironment):
    """Internal marker environment capturing the forward conjugator ``V`` during Jasp tracing.

    After ``collect_environments``, this environment appears as ``body_jaspr.eqns[0]``
    of the enclosing ``ConjugationEnvironment``. It never runs its own ``jcompile``
    because ``ConjugationEnvironment.jcompile`` extracts ``eqn.params["jaspr"]`` directly.
    """


# Dummy primitive used by _bind_jaspr_pjit to record a pjit call with the right
# input/output abstract values in O(1) time without re-tracing sub_jaspr's equations.
_jaspr_call_stub_p = QuantumPrimitive("_jaspr_call_stub")
_jaspr_call_stub_p.multiple_results = True


@_jaspr_call_stub_p.def_abstract_eval
def _jaspr_call_stub_abstract_eval(*_, out_avals):
    return out_avals


def _bind_jaspr_pjit(sub_jaspr: Jaspr, operands: Sequence[Any], name: str) -> tuple[Any, ...]:
    """Emit a ``pjit`` equation calling ``sub_jaspr`` on ``operands`` without re-tracing its body."""
    if sub_jaspr.effects:
        # Rare fallback when sub_jaspr carries JAX effects (e.g. jax.debug.print),
        # so JAX propagates those effects onto the enclosing pjit equation.
        raw = jax.jit(sub_jaspr.eval)(*operands)
        res = raw if isinstance(raw, tuple) else (raw,)
    else:
        # Avoid re-interpreting sub_jaspr.eqns (which would cause O(2^d) work for
        # nested conjugations): trace a 1-equation stub with matching output avals,
        # then point the recorded pjit equation at sub_jaspr.
        out_avals = tuple(var.aval for var in sub_jaspr.outvars)
        res = tuple(jax.jit(lambda *a: _jaspr_call_stub_p.bind(*a, out_avals=out_avals))(*operands))
    jit_eqn = get_last_equation()
    jit_eqn.params["jaxpr"] = sub_jaspr
    jit_eqn.params["name"] = name
    return res


def _conjugator_names(conjugation_function: Any) -> tuple[str, str]:
    """Return ``(forward_name, inverse_name)`` for the conjugator's ``pjit`` equations."""
    v_name = getattr(conjugation_function, "__name__", None) or getattr(
        type(conjugation_function), "__name__", "conjugator"
    )
    v_inv_name = v_name[:-3] if v_name.endswith("_dg") else f"{v_name}_dg"
    return v_name, v_inv_name


def _compile_conjugation_jaspr(body_jaspr: Jaspr, v_name: str, v_inv_name: str) -> Jaspr:
    """Build ``V ; U ; V^dagger`` and its center-only controlled/inverted variants from ``body_jaspr``."""
    # 1. Extract the forward conjugator V from the leading _ConjugatorEnvironment equation.
    v_env_eqn = body_jaspr.eqns[0]
    if not isinstance(v_env_eqn.primitive, _ConjugatorEnvironment):
        raise RuntimeError("Malformed ConjugationEnvironment body: missing leading conjugator equation.")

    # In every Jaspr, the last invar/outvar is the threaded AbstractQuantumState;
    # all preceding entries are classical or qubit/QubitArray SSA variables.
    outer_invars = list(body_jaspr.invars[:-1])
    outer_outvars = list(body_jaspr.outvars[:-1])

    # Map V's non-state inputs to indices in outer_invars, and record any non-state
    # values produced inside V (e.g. `with conjugate(V)(...) as val:`) in v_carry_vars.
    v_in_positions = [next(i for i, ov in enumerate(outer_invars) if ov is var) for var in v_env_eqn.invars[:-1]]
    v_carry_vars = list(v_env_eqn.outvars[:-1])
    v_jaspr = v_env_eqn.params["jaspr"].flatten_environments()

    # 2. Derive V^dagger structurally from V. Drop v_carry_vars from outvars before
    # inverting: V^dagger only uncomputes V's quantum action on QuantumState and does
    # not re-emit `as`-bound values.
    v_for_inv = Jaspr(
        constvars=list(v_jaspr.constvars),
        invars=list(v_jaspr.invars),
        outvars=[v_jaspr.outvars[-1]],
        eqns=list(v_jaspr.eqns),
        consts=list(v_jaspr.consts),
        debug_info=v_jaspr.debug_info,
    )
    v_for_inv.envs_flattened = True
    v_inv_jaspr = v_for_inv.inverse()
    v_inv_jaspr.envs_flattened = True

    # 3. Isolate the center body U (everything after _ConjugatorEnvironment) as its
    # own standalone Jaspr so control and inversion can be applied to U alone.
    u_eqns = list(body_jaspr.eqns[1:])
    available_before_u = [*outer_invars, *v_carry_vars]
    # Escaping outputs of the `with` block that are computed by U (rather than V).
    u_only_outvars = [var for var in outer_outvars if not any(var is vc for vc in v_carry_vars)]
    # Subset of (outer_invars + v_carry_vars) actually read by equations in U.
    u_used_vars = VarTracker(u_eqns).find_invars()
    u_in_vars = [var for var in available_before_u if any(var is uv for uv in u_used_vars)]
    u_in_positions = [next(i for i, av in enumerate(available_before_u) if av is var) for var in u_in_vars]

    u_raw_jaspr = Jaspr(
        constvars=[],
        invars=[*u_in_vars, v_env_eqn.outvars[-1]],
        outvars=[*u_only_outvars, body_jaspr.outvars[-1]],
        eqns=u_eqns,
        debug_info=dummy_debug_info,
    )
    u_jaspr = u_raw_jaspr.flatten_environments()

    # 4. Assemble `V ; center_jaspr ; V^dagger` into a flattened Jaspr.
    # V and V^dagger are always bound as uncontrolled pjit calls; only center_jaspr
    # varies across base (U), controlled (CU), inverted (U^dagger), and ctrl-inv (CU^dagger).
    def assemble(center_jaspr: Jaspr, has_ctrl: bool = False) -> Jaspr:
        ctrl_avals = (AbstractQubit(),) if has_ctrl else ()
        in_avals = (*ctrl_avals, *(var.aval for var in outer_invars), AbstractQuantumState())

        def conjugated_eval(*fn_args):
            qst = fn_args[-1]
            if has_ctrl:
                ctrl_args, outer_args = fn_args[:1], fn_args[1:-1]
            else:
                ctrl_args, outer_args = (), fn_args[:-1]

            # Forward conjugator V (pjit call)
            v_operands = [*(outer_args[i] for i in v_in_positions), qst]
            v_outs = _bind_jaspr_pjit(v_jaspr, v_operands, v_name)
            v_carries, qst = v_outs[:-1], v_outs[-1]

            # Center body (inlined so simple gates do not incur an extra pjit wrapper)
            available = (*outer_args, *v_carries)
            u_operands = [*ctrl_args, *(available[i] for i in u_in_positions), qst]
            u_raw_outs = eval_jaxpr(center_jaspr)(*u_operands)
            u_outs = u_raw_outs if isinstance(u_raw_outs, tuple) else (u_raw_outs,)
            u_results, qst = u_outs[:-1], u_outs[-1]

            # Inverse conjugator V^dagger (pjit call)
            v_inv_operands = [*(outer_args[i] for i in v_in_positions), qst]
            (qst,) = _bind_jaspr_pjit(v_inv_jaspr, v_inv_operands, v_inv_name)

            # Reassemble escaping non-state outputs in body_jaspr's original outvar order.
            out_map = {id(var): val for var, val in zip(v_carry_vars, v_carries)}
            out_map.update({id(var): val for var, val in zip(u_only_outvars, u_results)})
            return (*(out_map[id(var)] for var in outer_outvars), qst)

        built = Jaspr(jax.make_jaxpr(conjugated_eval)(*in_avals))
        built.envs_flattened = True
        return built

    res = assemble(u_jaspr)
    _attach_conjugation_variants(res, u_jaspr, assemble)
    return res


def _attach_conjugation_variants(res: Jaspr, u_jaspr: Jaspr, assemble) -> None:
    """Attach center-only ``ctrl_jaspr`` and ``inv_jaspr`` variants (and deferred binding errors) to ``res``.

    Because ``C(V^dagger U V) = V^dagger (CU) V`` and ``(V^dagger U V)^dagger = V^dagger U^dagger V``,
    controlling or inverting a conjugation transforms only ``u_jaspr``. Pre-attaching these
    variants (and cross-linking ``ctrl_jaspr.inv_jaspr <-> inv_jaspr.ctrl_jaspr``) avoids ever
    controlling ``V``/``V^dagger`` or re-inverting ``V^dagger`` when ``control`` and ``invert``
    are composed in either order.

    ``VariantBindingError`` from ``@custom_control`` / ``@custom_inversion`` inside ``U`` is
    recorded on ``_ctrl_error`` / ``_inv_error`` so it only raises if that variant is requested;
    other exceptions (e.g. a measurement inside ``U``) simply leave the variant unset.
    """
    # Controlled variant: V ; ctrl(U) ; V^dagger
    try:
        u_ctrl_jaspr = control_jaspr(u_jaspr)
    except VariantBindingError as exc:
        res._ctrl_error = exc.args
    except Exception:
        pass
    else:
        res.ctrl_jaspr = assemble(u_ctrl_jaspr, has_ctrl=True)

    # Inverted variant: V ; U^dagger ; V^dagger
    try:
        u_inv_jaspr = u_jaspr.inverse()
    except VariantBindingError as exc:
        res._inv_error = exc.args
        if res.ctrl_jaspr is not None:
            res.ctrl_jaspr._inv_error = exc.args
    except Exception:
        pass
    else:
        inv_conj = assemble(u_inv_jaspr)
        inv_conj.inv_jaspr = res
        res.inv_jaspr = inv_conj

        # Controlled-and-inverted variant: V ; ctrl(U^dagger) ; V^dagger,
        # shared by both control(invert(res)) and invert(control(res)).
        try:
            u_inv_ctrl_jaspr = control_jaspr(u_inv_jaspr)
        except VariantBindingError as exc:
            inv_conj._ctrl_error = exc.args
            if res.ctrl_jaspr is not None:
                res.ctrl_jaspr._inv_error = exc.args
        except Exception:
            pass
        else:
            ctrl_inv_conj = assemble(u_inv_ctrl_jaspr, has_ctrl=True)
            inv_conj.ctrl_jaspr = ctrl_inv_conj
            if res.ctrl_jaspr is not None:
                res.ctrl_jaspr.inv_jaspr = ctrl_inv_conj
                ctrl_inv_conj.inv_jaspr = res.ctrl_jaspr


class PJITEnvironment(QuantumEnvironment):
    def jcompile(self, eqn, context_dic):

        from qrisp.jasp import Jaspr, extract_invalues, insert_outvalues

        args = extract_invalues(eqn, context_dic)
        body_jaspr = eqn.params["jaspr"]

        flattened_jaspr = body_jaspr.flatten_environments()

        res = jax.jit(flattened_jaspr.eval)(*args)

        jit_eqn = get_last_equation()

        jit_eqn.params["jaxpr"] = Jaspr.from_cache(jit_eqn.params["jaxpr"])

        if not isinstance(res, tuple):
            res = (res,)

        insert_outvalues(eqn, context_dic, res)
