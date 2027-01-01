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

"""Implements Jaspr/equation inversion (daggering), including while-loop inversion for jrange loops."""

from typing import TYPE_CHECKING

import numpy as np
from jax import make_jaxpr
from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Literal, Var
from jax.lax import add_p, sub_p
from sympy import lambdify

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.jasp.interpreter_tools import copy_jaxpr_eqn, extract_invalues, insert_outvalues, reinterpret
from qrisp.jasp.jasp_expression.jaxpr_utils import VariantBindingError
from qrisp.jasp.primitives import (
    AbstractQuantumState,
    AbstractQubitArray,
    create_qubits_p,
    greek_letters,
    quantum_gate_p,
)

if TYPE_CHECKING:
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

qc_var_count = np.zeros(1, dtype=np.int64)


def invert_eqn(eqn: JaxprEqn) -> JaxprEqn:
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
    if eqn.primitive.name == "jit":
        params = dict(eqn.params)

        # The inverse takes the same arguments as the equation it replaces: a
        # cached inv_jaspr was bound to pjit's calling convention when
        # custom_inversion registered it (see bind_variant_to_jit_call), and a
        # derived one is built from this Jaspr's own signature.
        params["jaxpr"] = eqn.params["jaxpr"].inverse()

        name = params["name"]
        if name[-3:] == "_dg":
            params["name"] = params["name"][:-3]
        elif name not in ["gidney_mcx_inv_impl", "gidney_mcx_impl"]:
            params["name"] += "_dg"
        elif name == "gidney_mcx_impl":
            params["name"] = "gidney_mcx_inv_impl"
        elif name == "gidney_mcx_inv_impl":
            params["name"] = "gidney_mcx_impl"

        primitive = eqn.primitive
    elif eqn.primitive.name == "while":
        return invert_loop_eqn(eqn)
    elif eqn.primitive.name == "cond":
        from qrisp.jasp.jasp_expression.centerclass import Jaspr

        params = dict(eqn.params)
        branches = params["branches"]
        new_branch_list = []

        for branch in branches:
            branch_jaspr = branch if isinstance(branch, Jaspr) else Jaspr(branch)
            new_branch_list.append(branch_jaspr.inverse())

        params["branches"] = tuple(new_branch_list)
        primitive = eqn.primitive

    else:
        params = dict(eqn.params)
        params["gate"] = params["gate"].inverse()
        primitive = eqn.primitive

    return JaxprEqn(
        primitive=primitive,
        invars=list(eqn.invars),
        outvars=list(eqn.outvars),
        params=params,
        source_info=eqn.source_info,
        effects=eqn.effects,
        ctx=eqn.ctx,
    )


# LRU cache controlled by QRISP_COMPILATION_CACHE_SIZE env var
@qrisp_lru_compilation_cache
def invert_jaspr(jaspr: "Jaspr") -> "Jaspr":  # noqa: PLR0915
    """Takes a Jaspr and returns a Jaspr, which performs the inverted quantum operation

    Parameters
    ----------
    jaspr : qrisp.jasp.Jaspr
        The Jaspr to be inverted.

    Returns
    -------
    inverted_jaspr : qrisp.jasp.Jaspr
        The inverted/daggered Jaspr.

    """
    if jaspr._inv_error is not None:
        raise VariantBindingError(*jaspr._inv_error)

    # Flatten all environments in the jaspr
    jaspr = jaspr.flatten_environments()
    # We separate the equations into classes where one executes Operations and
    # the one that doesn't execute Operations
    if jaspr.inv_jaspr is not None:
        return jaspr.inv_jaspr

    const_sink: tuple[list[Var], list] = ([], [])
    var_substitutions: dict[Var, Var | Literal] = {}
    non_op_eqs, op_eqs, deletions, current_abs_qst = _partition_and_invert_eqns(jaspr, var_substitutions, const_sink)

    # Finally, we need to make sure the Order of QuantumState I/O is also reversed.
    if not op_eqs:
        return jaspr

    op_eqs = op_eqs + deletions

    for op_eqn in op_eqs:
        op_eqn.invars[-1] = current_abs_qst
        current_abs_qst = Var(aval=AbstractQuantumState())
        qc_var_count[0] += 1
        op_eqn.outvars[-1] = current_abs_qst

    def eqn_evaluator(eqn, context_dic):

        if eqn.primitive == quantum_gate_p:
            invals = extract_invalues(eqn, context_dic)
            num_qubits = eqn.params["gate"].num_qubits

            params = eqn.params["gate"].params
            tracers = invals[num_qubits:-1]
            symbols = greek_letters[: len(params)]

            processed_tracers = []

            for expr in params:
                processed_tracers.append(lambdify(symbols, expr, modules="jax")(*tracers))

            new_gate = eqn.params["gate"].bind_parameters({symbols[i]: params[i] for i in range(len(params))})

            outvalues = quantum_gate_p.bind(*(invals[:num_qubits] + processed_tracers + [invals[-1]]), gate=new_gate)

            insert_outvalues(eqn, context_dic, outvalues)

        else:
            return True

    extra_constvars, extra_consts = const_sink
    resolved_outvars = [var_substitutions.get(ov, ov) if isinstance(ov, Var) else ov for ov in jaspr.outvars[:-1]] + [
        current_abs_qst
    ]
    temp_core = Jaxpr(
        constvars=[*jaspr.constvars, *extra_constvars],
        invars=list(jaspr.invars),
        outvars=resolved_outvars,
        eqns=non_op_eqs + op_eqs,
        effects=jaspr.effects,
        debug_info=jaspr.debug_info,
    )
    temp_jaxpr = ClosedJaxpr(temp_core, [*jaspr.consts, *extra_consts])

    processed_jaxpr = reinterpret(temp_jaxpr, eqn_evaluator)

    from qrisp.jasp import Jaspr

    res = Jaspr(processed_jaxpr).inherit_permeability(jaspr)
    res.envs_flattened = True

    res._ctrl_error = jaspr._ctrl_error
    if jaspr.ctrl_jaspr:
        try:
            res.ctrl_jaspr = jaspr.ctrl_jaspr.inverse()
        except VariantBindingError as exc:
            res._ctrl_error = exc.args

    return res


def _partition_and_invert_eqns(
    jaspr: "Jaspr",
    var_substitutions: dict[Var, Var | Literal],
    const_sink: tuple[list[Var], list],
) -> tuple[list[JaxprEqn], list[JaxprEqn], list[JaxprEqn], Var]:
    """Partition ``jaspr.eqns`` into ``(non_op_eqs, reversed_op_eqs, deletions, current_abs_qst)``."""
    op_eqs: list[JaxprEqn] = []
    non_op_eqs: list[JaxprEqn] = []
    deletions: list[JaxprEqn] = []
    current_abs_qst = jaspr.invars[-1]

    # Pull non-operation equations (classical math, get_qubit, slice, create_qubits) to the
    # front and reverse quantum operation equations into op_eqs.
    #
    # Sub-jit / cond equations that allocate and return new QubitArrays (e.g. `flag = qf < 3`
    # or `c = a + b` inside `@qache`) would otherwise land in `op_eqs` *after* downstream
    # `get_qubit`/`slice`/classical equations in `non_op_eqs` that consume their outputs,
    # violating SSA dominance. We factor each such allocating equation `F = W_F o alloc_|0>`
    # into its pure-classical size/metadata prelude + `create_qubits` in `non_op_eqs`, and
    # invert the in-place injected operation `W_F` (`injection_transform`) in `op_eqs`.
    for raw_eqn in jaspr.eqns:
        eqn = _apply_var_substitutions(raw_eqn, var_substitutions)
        has_trailing_qst = bool(eqn.invars) and isinstance(eqn.invars[-1].aval, AbstractQuantumState)

        if eqn.primitive == quantum_gate_p or (eqn.primitive.name in ("jit", "while", "cond") and has_trailing_qst):
            if eqn.primitive.name in ("jit", "cond") and _has_qubit_array_outvar(eqn):
                prelude_eqns, injected_eqn = _factor_allocating_eqn(eqn, current_abs_qst, var_substitutions, const_sink)
                non_op_eqs.extend(prelude_eqns)
                current_abs_qst = prelude_eqns[-1].outvars[-1]
                op_eqs.insert(0, invert_eqn(injected_eqn))
            else:
                op_eqs.insert(0, invert_eqn(eqn))
        elif eqn.primitive.name == "jasp.measure":
            raise Exception("Tried to invert a jaspr containing a measurement")
        elif eqn.primitive.name == "jasp.delete_qubits":
            deletions.append(copy_jaxpr_eqn(eqn))
        elif has_trailing_qst:
            copied = copy_jaxpr_eqn(eqn)
            copied.invars[-1] = current_abs_qst
            current_abs_qst = copied.outvars[-1]
            non_op_eqs.append(copied)
        else:
            non_op_eqs.append(copy_jaxpr_eqn(eqn))

    return non_op_eqs, op_eqs, deletions, current_abs_qst


def _has_qubit_array_outvar(eqn: JaxprEqn) -> bool:
    """Return True if ``eqn`` produces at least one ``AbstractQubitArray`` output."""
    return any(isinstance(ov, Var) and isinstance(ov.aval, AbstractQubitArray) for ov in eqn.outvars[:-1])


def _apply_var_substitutions(eqn: JaxprEqn, var_substitutions: dict[Var, Var | Literal]) -> JaxprEqn:
    """Return a copy of ``eqn`` with any aliased input variables replaced according to ``var_substitutions``."""
    if not var_substitutions or not any(isinstance(iv, Var) and iv in var_substitutions for iv in eqn.invars):
        return eqn
    eqn = copy_jaxpr_eqn(eqn)
    eqn.invars[:] = [var_substitutions.get(iv, iv) if isinstance(iv, Var) else iv for iv in eqn.invars]
    return eqn


def _factor_allocating_eqn(
    eqn: JaxprEqn,
    current_abs_qst: Var,
    var_substitutions: dict[Var, Var | Literal],
    const_sink: tuple[list[Var], list],
) -> tuple[list[JaxprEqn], JaxprEqn]:
    """Factor a ``jit`` or ``cond`` equation that allocates ``QubitArray`` outputs.

    Splits ``eqn`` into:
    1. ``prelude_eqns`` (for ``non_op_eqs``): pure-classical equations computing the dynamic
       allocation sizes and any non-``QubitArray`` classical outputs (such as ``QuantumFloat``
       exponents), followed by ``jasp.create_qubits`` equations defining the allocated
       ``QubitArray`` variables at the start of the inverted ``Jaspr``.
    2. ``injected_eqn`` (for ``op_eqs``): an in-place version of ``eqn`` built via
       ``injection_transform`` that receives those ``QubitArray`` variables as inputs.
    """
    from qrisp.jasp.jasp_expression.injection_transform import _inject_cond_eqn, _inject_pjit_eqn

    non_qst_outvars = list(eqn.outvars[:-1])
    qa_indices = [i for i, ov in enumerate(non_qst_outvars) if isinstance(ov.aval, AbstractQubitArray)]
    cl_indices = [i for i, ov in enumerate(non_qst_outvars) if not isinstance(ov.aval, AbstractQubitArray)]

    if eqn.primitive.name == "jit":
        classical_eqns, size_exprs, cl_exprs = _extract_jaspr_prelude(
            eqn.params["jaxpr"], eqn.invars[:-1], (qa_indices, cl_indices), const_sink
        )
    else:
        classical_eqns, size_exprs, cl_exprs = _extract_cond_prelude(eqn, (qa_indices, cl_indices), const_sink)

    # Bind classical outputs of `eqn` (e.g. QuantumFloat.exponent) in non_op_eqs so any
    # reversed quantum operation that reads them still has SSA dominance.
    used_outvars: set[Var] = set()
    for cl_idx, cl_expr in zip(cl_indices, cl_exprs):
        caller_cl_var = non_qst_outvars[cl_idx]
        renamed = False
        if isinstance(cl_expr, Var) and cl_expr not in used_outvars:
            for c_eqn in reversed(classical_eqns):
                if cl_expr in c_eqn.outvars:
                    pos = c_eqn.outvars.index(cl_expr)
                    c_eqn.outvars[pos] = caller_cl_var
                    used_outvars.add(caller_cl_var)
                    renamed = True
                    break
        if not renamed:
            # Pass-through invar, Literal, or duplicate output: substitute downstream directly.
            var_substitutions[caller_cl_var] = cl_expr

    alloc_eqns: list[JaxprEqn] = []
    qst = current_abs_qst
    for qa_idx, size_expr in zip(qa_indices, size_exprs):
        qa_var = non_qst_outvars[qa_idx]
        next_qst = Var(aval=AbstractQuantumState())
        qc_var_count[0] += 1
        alloc_eqns.append(
            JaxprEqn(
                primitive=create_qubits_p,
                invars=[size_expr, qst],
                outvars=[qa_var, next_qst],
                params={},
                effects=set(),
                source_info=eqn.source_info,
                ctx=eqn.ctx,
            )
        )
        qst = next_qst

    # Inject all allocated QubitArray outputs in reverse index order so multiple injected
    # arrays preserve their left-to-right order at the front of injected_eqn.invars.
    injected_eqn = copy_jaxpr_eqn(eqn)
    inject_fn = _inject_pjit_eqn if eqn.primitive.name == "jit" else _inject_cond_eqn
    for qa_idx in reversed(qa_indices):
        injected_eqn = inject_fn(injected_eqn, non_qst_outvars[qa_idx])

    # Replace any remaining classical outvars on injected_eqn with fresh unused Vars so
    # they do not collide in SSA with the classical Vars already defined in non_op_eqs.
    injected_eqn.outvars[:] = [Var(aval=ov.aval) for ov in injected_eqn.outvars[:-1]] + [injected_eqn.outvars[-1]]

    return [*classical_eqns, *alloc_eqns], injected_eqn


def _extract_jaspr_prelude(
    sub_jaxpr: "ClosedJaxpr | Jaspr",
    caller_invars: list[Var | Literal],
    out_indices: tuple[list[int], list[int]],
    const_sink: tuple[list[Var], list],
) -> tuple[list[JaxprEqn], list[Var | Literal], list[Var | Literal]]:
    """Extract pure-classical equations computing ``QubitArray`` sizes and classical outputs of ``sub_jaxpr``."""
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

    qa_indices, cl_indices = out_indices
    sub_jaspr = sub_jaxpr if isinstance(sub_jaxpr, Jaspr) else Jaspr(sub_jaxpr)
    sub_jaspr = sub_jaspr.flatten_environments()

    var_map: dict[Var, Var | Literal] = dict(zip(sub_jaspr.invars[:-1], caller_invars))
    const_pairs: dict[Var, object] = {}
    for cv, cval in zip(sub_jaspr.constvars, sub_jaspr.consts):
        fresh_cv = Var(aval=cv.aval)
        var_map[cv] = fresh_cv
        const_pairs[fresh_cv] = cval

    def remap(v: Var | Literal) -> Var | Literal:
        return v if isinstance(v, Literal) else var_map[v]

    local_qa_size: dict[Var, Var | Literal] = {}
    cand_eqns: list[JaxprEqn] = []

    for sub_eqn in sub_jaspr.eqns:
        _collect_prelude_step(sub_eqn, var_map, local_qa_size, cand_eqns, const_sink)

    size_exprs: list[Var | Literal] = []
    for i in qa_indices:
        qa_out = sub_jaspr.outvars[i]
        if not isinstance(qa_out, Var) or qa_out not in local_qa_size:
            raise Exception("Cannot determine static/classical allocation size for inverted QubitArray output.")
        size_exprs.append(local_qa_size[qa_out])

    cl_exprs: list[Var | Literal] = []
    for i in cl_indices:
        cl_out = sub_jaspr.outvars[i]
        if not isinstance(cl_out, Literal) and cl_out not in var_map:
            raise Exception("Cannot invert classical output that depends on a quantum measurement or loop.")
        cl_exprs.append(remap(cl_out))

    sliced_eqns, used_vars = _slice_classical_eqns(cand_eqns, [*size_exprs, *cl_exprs])
    extra_constvars, extra_consts = const_sink
    for fresh_cv, cval in const_pairs.items():
        if fresh_cv in used_vars:
            extra_constvars.append(fresh_cv)
            extra_consts.append(cval)

    return sliced_eqns, size_exprs, cl_exprs


def _collect_prelude_step(
    sub_eqn: JaxprEqn,
    var_map: dict[Var, Var | Literal],
    local_qa_size: dict[Var, Var | Literal],
    cand_eqns: list[JaxprEqn],
    const_sink: tuple[list[Var], list],
) -> None:
    """Process one equation of ``sub_jaspr`` while extracting pure-classical size/metadata dependencies."""
    pname = sub_eqn.primitive.name
    has_qst = any(isinstance(v.aval, AbstractQuantumState) for v in (*sub_eqn.invars, *sub_eqn.outvars))

    def remap(v: Var | Literal) -> Var | Literal:
        return v if isinstance(v, Literal) else var_map[v]

    if pname == "jasp.create_qubits":
        if not isinstance(sub_eqn.invars[0], Literal) and sub_eqn.invars[0] not in var_map:
            raise Exception("Cannot invert allocation whose size depends on a measurement or quantum loop.")
        local_qa_size[sub_eqn.outvars[0]] = remap(sub_eqn.invars[0])
        return

    if pname == "jasp.get_size":
        qa_in = sub_eqn.invars[0]
        if isinstance(qa_in, Var) and qa_in in local_qa_size:
            var_map[sub_eqn.outvars[0]] = local_qa_size[qa_in]
        elif isinstance(qa_in, Var) and qa_in in var_map:
            cloned = copy_jaxpr_eqn(sub_eqn)
            cloned.invars[:] = [remap(qa_in)]
            fresh_out = Var(aval=sub_eqn.outvars[0].aval)
            cloned.outvars[:] = [fresh_out]
            var_map[sub_eqn.outvars[0]] = fresh_out
            cand_eqns.append(cloned)
        return

    if has_qst and pname in ("jit", "cond") and len(sub_eqn.outvars) > 1:
        if all(isinstance(iv, Literal) or iv in var_map for iv in sub_eqn.invars[:-1]):
            _collect_subcall_prelude(sub_eqn, var_map, local_qa_size, cand_eqns, const_sink)
        return

    if not has_qst and all(isinstance(iv, Literal) or iv in var_map for iv in sub_eqn.invars):
        cloned = copy_jaxpr_eqn(sub_eqn)
        cloned.invars[:] = [remap(iv) for iv in sub_eqn.invars]
        fresh_outs = [Var(aval=ov.aval) for ov in sub_eqn.outvars]
        cloned.outvars[:] = fresh_outs
        for orig_ov, fresh_ov in zip(sub_eqn.outvars, fresh_outs):
            var_map[orig_ov] = fresh_ov
        cand_eqns.append(cloned)


def _collect_subcall_prelude(
    sub_eqn: JaxprEqn,
    var_map: dict[Var, Var | Literal],
    local_qa_size: dict[Var, Var | Literal],
    cand_eqns: list[JaxprEqn],
    const_sink: tuple[list[Var], list],
) -> None:
    """Recursively extract pure-classical size/metadata dependencies from a nested ``jit`` or ``cond``."""
    sub_non_qst = list(sub_eqn.outvars[:-1])
    sub_qa_idx = [i for i, ov in enumerate(sub_non_qst) if isinstance(ov.aval, AbstractQubitArray)]
    sub_cl_idx = [i for i, ov in enumerate(sub_non_qst) if not isinstance(ov.aval, AbstractQubitArray)]
    mapped_ins = [iv if isinstance(iv, Literal) else var_map[iv] for iv in sub_eqn.invars[:-1]]
    if sub_eqn.primitive.name == "jit":
        n_eqns, n_sizes, n_cls = _extract_jaspr_prelude(
            sub_eqn.params["jaxpr"], mapped_ins, (sub_qa_idx, sub_cl_idx), const_sink
        )
    else:
        remapped_cond = copy_jaxpr_eqn(sub_eqn)
        remapped_cond.invars[:] = [*mapped_ins, sub_eqn.invars[-1]]
        n_eqns, n_sizes, n_cls = _extract_cond_prelude(remapped_cond, (sub_qa_idx, sub_cl_idx), const_sink)
    cand_eqns.extend(n_eqns)
    for idx_q, s_expr in zip(sub_qa_idx, n_sizes):
        local_qa_size[sub_non_qst[idx_q]] = s_expr
    for idx_c, c_expr in zip(sub_cl_idx, n_cls):
        var_map[sub_non_qst[idx_c]] = c_expr


def _extract_cond_prelude(
    cond_eqn: JaxprEqn,
    out_indices: tuple[list[int], list[int]],
    const_sink: tuple[list[Var], list],
) -> tuple[list[JaxprEqn], list[Var | Literal], list[Var | Literal]]:
    """Build a pure-classical ``cond`` equation computing branch-dependent sizes and classical outputs."""
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

    _ = const_sink
    classical_branches: list[ClosedJaxpr] = []
    sample_sizes: list[Var | Literal] = []
    sample_cls: list[Var | Literal] = []

    for branch in cond_eqn.params["branches"]:
        b_jaspr = branch if isinstance(branch, Jaspr) else Jaspr(branch)
        b_jaspr = b_jaspr.flatten_environments()
        b_invars = [Var(aval=iv.aval) for iv in b_jaspr.invars[:-1]]
        b_const_sink: tuple[list[Var], list] = ([], [])
        b_eqns, b_sizes, b_cls = _extract_jaspr_prelude(b_jaspr, b_invars, out_indices, b_const_sink)
        sample_sizes, sample_cls = b_sizes, b_cls
        b_core = Jaxpr(
            constvars=b_const_sink[0],
            invars=b_invars,
            outvars=[*b_sizes, *b_cls],
            eqns=b_eqns,
            debug_info=b_jaspr.debug_info,
        )
        classical_branches.append(ClosedJaxpr(b_core, b_const_sink[1]))

    size_outvars = [Var(aval=s.aval) for s in sample_sizes]
    cl_outvars = [Var(aval=c.aval) for c in sample_cls]
    cl_cond_eqn = JaxprEqn(
        primitive=cond_eqn.primitive,
        invars=list(cond_eqn.invars[:-1]),
        outvars=[*size_outvars, *cl_outvars],
        params={**cond_eqn.params, "branches": tuple(classical_branches)},
        effects=set(),
        source_info=cond_eqn.source_info,
        ctx=cond_eqn.ctx,
    )
    return [cl_cond_eqn], list(size_outvars), list(cl_outvars)


def _slice_classical_eqns(
    cand_eqns: list[JaxprEqn],
    targets: list[Var | Literal],
) -> tuple[list[JaxprEqn], set[Var]]:
    """Backward-slice ``cand_eqns`` to retain only equations needed to compute ``targets``."""
    needed: set[Var] = {t for t in targets if isinstance(t, Var)}
    kept_reversed: list[JaxprEqn] = []
    for eqn in reversed(cand_eqns):
        if any(ov in needed for ov in eqn.outvars):
            kept_reversed.append(eqn)
            for iv in eqn.invars:
                if isinstance(iv, Var):
                    needed.add(iv)
    kept_reversed.reverse()
    return kept_reversed, needed


# The following two functions manage the logic behind inverting a loop.
# For this we have to consider two aspects.

# 1. The loop body contains the loop index incrementation. This incrementation
#    needs to be reversed to a decrementation. Furthermore the quantum part of
#    the loop body needs to be inverted.

# 2. The loop index initialization and the threshold need to be switched and
#    the comparison to determine the break condition needs to be adjusted.


def invert_loop_body(jaxpr: ClosedJaxpr) -> "Jaspr":
    """Invert a jrange while-loop body by reversing its index update and quantum gates."""
    # This list will contain the equations with the loop index decrementation
    new_eqn_list = list(jaxpr.eqns)

    # Find the incrementation equation via the named marker jit equation
    # inserted by jrange right before __exit__.  Only jrange-based loops
    # carry this marker, so loops created by other means cannot be
    # automatically inverted.
    from qrisp.jasp.program_control.jrange_iterator import JRANGE_MARKER_NAME

    marker_eqn = None
    # The marker is the last equation in the body, so scan backward.
    for eqn in reversed(new_eqn_list):
        if eqn.primitive.name == "jit":
            if eqn.params.get("name") == JRANGE_MARKER_NAME:
                marker_eqn = eqn
                break

    if marker_eqn is None:
        raise Exception(
            "Automatic loop inversion is only supported for jrange-based "
            "loops. The current loop body does not contain a jrange marker "
            f"('{JRANGE_MARKER_NAME}')."
        )

    # marker(updated_loop_index, threshold)
    # Find the add/sub whose outvar is the marker's invars[0].
    updated_var = marker_eqn.invars[0]
    increment_eqn_index = None
    for i in range(len(new_eqn_list))[::-1]:
        if new_eqn_list[i].outvars[0] is updated_var:
            if new_eqn_list[i].primitive in (add_p, sub_p):
                increment_eqn_index = i
                break

    if increment_eqn_index is None:
        raise Exception(
            "Could not find the increment equation feeding the jrange marker. The loop body may be malformed."
        )

    increment_eqn = new_eqn_list[increment_eqn_index]

    # Change the primitive
    if increment_eqn.primitive is add_p:
        new_primitive = sub_p
    else:
        new_primitive = add_p

    # Create the decrement equation
    decrement_eqn = JaxprEqn(
        primitive=new_primitive,
        invars=list(increment_eqn.invars),
        outvars=list(increment_eqn.outvars),
        params=increment_eqn.params,
        source_info=increment_eqn.source_info,
        effects=increment_eqn.effects,
        ctx=increment_eqn.ctx,
    )
    new_eqn_list[increment_eqn_index] = decrement_eqn

    # Create the new Jaspr
    from qrisp.jasp import Jaspr

    new_jaspr = Jaspr(jaxpr).update_eqns(new_eqn_list)

    # Quantum inversion
    res_jaspr = new_jaspr.inverse()

    return res_jaspr


# This function performs the above mentioned step 2 to treat the loop primitive.
def invert_loop_eqn(eqn: JaxprEqn) -> JaxprEqn:
    """Invert a jrange while-loop equation by reversing its bounds, condition, and body."""
    # Process the loop body
    body_jaxpr = eqn.params["body_jaxpr"]
    inv_loop_body = invert_loop_body(body_jaxpr)

    # Extract the compared carry positions from the original cond.
    # Access everything via .jaxpr to ensure consistent Var objects.
    cond_jaxpr = eqn.params["cond_jaxpr"]
    cond_core = cond_jaxpr.jaxpr
    for eq in cond_core.eqns:
        if id(eq.outvars[0]) == id(cond_jaxpr.jaxpr.outvars[0]):
            cond_eq = eq
            break

    cond_ins = cond_core.invars

    # Helper: backtrace a Var through convert_element_type chains
    # to find the original invar it ultimately derives from.
    def backtrace(var):
        for _ in range(10):  # safety limit
            found = False
            for eq in cond_core.eqns:
                if eq.primitive.name == "convert_element_type" and eq.outvars[0] is var:
                    var = eq.invars[0]
                    found = True
                    break
            if not found:
                break
        return var

    # Find positions, backtracing through any type conversions
    pos_a = next(i for i, v in enumerate(cond_ins) if v is backtrace(cond_eq.invars[0]))
    pos_b = next(i for i, v in enumerate(cond_ins) if v is backtrace(cond_eq.invars[1]))

    # Trace a cond with swapped operands. Swapping the operands of
    # le/ge inverts the comparison. Combined with the invar swap
    # below, this gives the correct inverted loop condition.
    carries_count = len(eqn.outvars)
    carry_avals = [v.aval for v in eqn.invars[-carries_count:]]

    if cond_eq.primitive.name == "ge":

        def swapped_cond(*carries):
            return carries[pos_b] >= carries[pos_a]

    else:

        def swapped_cond(*carries):
            return carries[pos_b] <= carries[pos_a]

    inv_cond_jaxpr = make_jaxpr(swapped_cond)(*carry_avals)

    # Swap the equation invars at positions corresponding to the
    # compared carries (init ↔ threshold).
    invars = eqn.invars
    new_invars = list(invars)
    eqn_pos_a = eqn.params["cond_nconsts"] + eqn.params["body_nconsts"] + pos_a
    eqn_pos_b = eqn.params["cond_nconsts"] + eqn.params["body_nconsts"] + pos_b
    new_invars[eqn_pos_a], new_invars[eqn_pos_b] = new_invars[eqn_pos_b], new_invars[eqn_pos_a]

    # Assemble the inverted while equation directly — no while_loop
    # re-trace, avoiding JAX's non-deterministic body_nconsts.
    res = JaxprEqn(
        primitive=eqn.primitive,
        invars=new_invars,
        outvars=list(eqn.outvars),
        params={
            "body_jaxpr": inv_loop_body,
            "cond_jaxpr": inv_cond_jaxpr,
            "body_nconsts": eqn.params["body_nconsts"],
            "cond_nconsts": eqn.params["cond_nconsts"],
        },
        source_info=eqn.source_info,
        effects=eqn.effects,
        ctx=eqn.ctx,
    )

    return res
