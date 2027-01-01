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

"""Transforms a Jaspr that creates and returns a QubitArray into one that receives it as an input."""

from typing import TYPE_CHECKING

from jax.extend.core import JaxprEqn, Var

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.jasp.interpreter_tools import copy_jaxpr_eqn
from qrisp.jasp.primitives import AbstractQubitArray

if TYPE_CHECKING:
    from qrisp.jasp.jasp_expression.centerclass import Jaspr


# LRU cache controlled by QRISP_COMPILATION_CACHE_SIZE env var
@qrisp_lru_compilation_cache
def injection_transform(jaspr: "Jaspr", qubit_array_outvar: Var) -> "Jaspr":
    """Transform an out-of-place Jaspr returning a newly allocated QubitArray into an in-place Jaspr.

    Given ``jaspr`` with signature ``(*args, qst) -> (*outs_before, qubit_array_outvar, *outs_after, qst')``,
    returns a new Jaspr with signature ``(qubit_array_outvar, *args, qst) -> (*outs_before, *outs_after, qst')``
    that skips creating ``qubit_array_outvar`` and instead operates on the passed-in register.
    Used by ``redirect_qfunction`` / ``<<`` and by ``invert_jaspr`` when inverting sub-``jit`` allocations.

    Parameters
    ----------
    jaspr : Jaspr
        The Jaspr to transform.
    qubit_array_outvar : jax.extend.core.Var
        The output ``QubitArray`` variable to inject as the leading input parameter.

    Raises
    ------
    ValueError
        If ``qubit_array_outvar`` is not in ``jaspr.outvars``, is already an input parameter,
        or has no injectable allocation origin.
    Exception
        If ``qubit_array_outvar`` is produced by ``jasp.slice``, ``jasp.fuse``, or a ``while`` loop.

    Returns
    -------
    injected_jaspr : Jaspr
        The transformed in-place Jaspr, with injected ``ctrl_jaspr`` and ``inv_jaspr`` variants preserved.

    """
    return _injection_transform_impl(jaspr, qubit_array_outvar, _transform_variants=True)


def _injection_transform_impl(
    jaspr: "Jaspr",
    qubit_array_outvar: Var,
    *,
    _transform_variants: bool = True,
) -> "Jaspr":
    """Core implementation of ``injection_transform`` with cycle-safe variant propagation."""
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

    if qubit_array_outvar not in jaspr.outvars:
        raise ValueError("Specified qubit_array_outvar is not an output variable of the Jaspr.")

    # Resolve the positional index before flattening environments, since flatten_environments()
    # creates fresh output Vars when unflattened q_env equations are present.
    out_idx = next(i for i, ov in enumerate(jaspr.outvars) if ov is qubit_array_outvar)
    orig_ctrl_jaspr = jaspr.ctrl_jaspr
    orig_inv_jaspr = jaspr.inv_jaspr

    jaspr = jaspr.flatten_environments()
    target_var = jaspr.outvars[out_idx]
    if not isinstance(target_var, Var) or not isinstance(target_var.aval, AbstractQubitArray):
        raise TypeError(f"Expected an AbstractQubitArray output Var to inject, got {target_var}.")
    if any(iv is target_var for iv in jaspr.invars):
        raise ValueError("Cannot inject a QubitArray that is already an input parameter of the Jaspr.")

    new_eqns, replaced_qst_pair = _rewrite_jaspr_eqns(jaspr.eqns, target_var)

    new_outvars = [ov for i, ov in enumerate(jaspr.outvars) if i != out_idx]
    if replaced_qst_pair is not None and new_outvars[-1] is replaced_qst_pair[0]:
        new_outvars[-1] = replaced_qst_pair[1]

    kwargs = {
        "permeability": dict(jaspr.permeability),
        "isqfree": jaspr.isqfree,
        "_ctrl_error": jaspr._ctrl_error,
        "_inv_error": jaspr._inv_error,
        "constvars": list(jaspr.constvars),
        "invars": [target_var, *jaspr.invars],
        "outvars": new_outvars,
        "eqns": new_eqns,
        "effects": jaspr.effects,
        "debug_info": jaspr.debug_info,
    }
    if jaspr.consts:
        kwargs["consts"] = list(jaspr.consts)

    new_jaspr = Jaspr(**kwargs)
    new_jaspr.envs_flattened = True

    if _transform_variants:
        _propagate_injected_variants(new_jaspr, orig_ctrl_jaspr, orig_inv_jaspr, out_idx)

    return new_jaspr


def _rewrite_jaspr_eqns(
    eqns: list[JaxprEqn],
    target_var: Var,
) -> tuple[list[JaxprEqn], tuple[Var, Var] | None]:
    """Locate and rewrite/remove the unique producer of ``target_var``, rewiring ``QuantumState`` if deleted."""
    new_eqns: list[JaxprEqn] = []
    # When a jasp.create_qubits equation is removed, tracks (deleted_out_qst, replacement_in_qst)
    # until the downstream consumer of deleted_out_qst (or the final outvar) is rewired.
    replaced_qst_pair: tuple[Var, Var] | None = None
    found_producer = False

    for raw_eqn in eqns:
        eqn = raw_eqn
        if not found_producer and any(ov is target_var for ov in eqn.outvars):
            rewritten, replaced_qst_pair = _rewrite_producer_eqn(eqn, target_var)
            found_producer = True
            if rewritten is None:
                # jasp.create_qubits was deleted; rewire its output QuantumState below.
                continue
            eqn = rewritten

        if replaced_qst_pair is not None:
            old_qst, replacement_qst = replaced_qst_pair
            if any(iv is old_qst for iv in eqn.invars):
                eqn = copy_jaxpr_eqn(eqn)
                eqn.invars[:] = [replacement_qst if iv is old_qst else iv for iv in eqn.invars]
                replaced_qst_pair = None

        new_eqns.append(eqn)

    if not found_producer:
        raise ValueError("Could not locate an injectable producer equation for qubit_array_outvar.")

    return new_eqns, replaced_qst_pair


def _rewrite_producer_eqn(
    eqn: JaxprEqn,
    target_var: Var,
) -> tuple[JaxprEqn | None, tuple[Var, Var] | None]:
    """Rewrite or delete the equation that produces ``target_var``."""
    pname = eqn.primitive.name

    if pname == "jasp.create_qubits":
        return None, (eqn.outvars[-1], eqn.invars[-1])

    if pname == "jit":
        return _inject_pjit_eqn(eqn, target_var), None

    if pname == "cond":
        return _inject_cond_eqn(eqn, target_var), None

    if pname == "jasp.slice":
        raise Exception("Tried to redirect quantum function returning a sliced qubit array")

    if pname == "jasp.fuse":
        raise Exception("Tried to redirect quantum function returning a fused qubit array")

    if pname == "while":
        raise Exception("Tried to redirect quantum function returning a loop-carried qubit array")

    raise ValueError(f"Unsupported producer primitive '{pname}' for injection_transform.")


def _inject_pjit_eqn(eqn: JaxprEqn, target_var: Var) -> JaxprEqn:
    """Recursively inject ``target_var`` into a ``pjit`` equation and update its sharding/layout metadata."""
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

    sub_out_idx = next(i for i, ov in enumerate(eqn.outvars) if ov is target_var)
    sub_jaspr = eqn.params["jaxpr"]
    if not isinstance(sub_jaspr, Jaspr):
        sub_jaspr = Jaspr(sub_jaspr)

    eqn = copy_jaxpr_eqn(eqn)
    eqn.params["jaxpr"] = injection_transform(sub_jaspr, sub_jaspr.outvars[sub_out_idx])
    eqn.invars.insert(0, target_var)
    eqn.outvars.pop(sub_out_idx)

    # Keep pjit's per-argument / per-result metadata tuples aligned with invars and outvars
    # so JAX / StableHLO lowering does not fail with arity mismatches.
    if eqn.params.get("in_shardings"):
        eqn.params["in_shardings"] = (eqn.params["in_shardings"][-1],) + eqn.params["in_shardings"]
    if eqn.params.get("in_layouts"):
        eqn.params["in_layouts"] = (eqn.params["in_layouts"][-1],) + eqn.params["in_layouts"]
    if "donated_invars" in eqn.params:
        eqn.params["donated_invars"] = (False,) + eqn.params["donated_invars"]
    if "out_shardings" in eqn.params and len(eqn.params["out_shardings"]) > sub_out_idx:
        out_s = eqn.params["out_shardings"]
        eqn.params["out_shardings"] = out_s[:sub_out_idx] + out_s[sub_out_idx + 1 :]
    if "out_layouts" in eqn.params and len(eqn.params["out_layouts"]) > sub_out_idx:
        out_l = eqn.params["out_layouts"]
        eqn.params["out_layouts"] = out_l[:sub_out_idx] + out_l[sub_out_idx + 1 :]

    return eqn


def _inject_cond_eqn(eqn: JaxprEqn, target_var: Var) -> JaxprEqn:
    """Recursively inject ``target_var`` into every branch of a ``cond`` equation."""
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

    sub_out_idx = next(i for i, ov in enumerate(eqn.outvars) if ov is target_var)
    injected_branches = []
    for branch in eqn.params["branches"]:
        branch_jaspr = branch if isinstance(branch, Jaspr) else Jaspr(branch)
        injected_branches.append(injection_transform(branch_jaspr, branch_jaspr.outvars[sub_out_idx]))

    eqn = copy_jaxpr_eqn(eqn)
    eqn.params["branches"] = tuple(injected_branches)
    # In lax.cond / lax.switch, invars[0] is the integer branch index and invars[1:]
    # correspond 1-to-1 with each branch's invars.
    eqn.invars.insert(1, target_var)
    eqn.outvars.pop(sub_out_idx)
    return eqn


def _inject_ctrl_variant(ctrl_jaspr: "Jaspr", out_idx: int) -> "Jaspr | None":
    """Inject ``ctrl_jaspr.outvars[out_idx]`` while keeping the control qubit at ``invars[0]``."""
    if out_idx >= len(ctrl_jaspr.outvars) - 1:
        return None
    ctrl_outvar = ctrl_jaspr.outvars[out_idx]
    if not isinstance(ctrl_outvar, Var) or not isinstance(ctrl_outvar.aval, AbstractQubitArray):
        return None
    try:
        inj_ctrl = _injection_transform_impl(ctrl_jaspr, ctrl_outvar, _transform_variants=False)
    except Exception:
        return None
    # _injection_transform_impl places the injected QubitArray at invars[0], ahead of ctrl_qb
    # at invars[1]. Swap them so control_eqn's [ctrl_qb, *callee_invars] convention holds.
    inj_ctrl.invars[0], inj_ctrl.invars[1] = inj_ctrl.invars[1], inj_ctrl.invars[0]
    return inj_ctrl


def _propagate_injected_variants(
    new_jaspr: "Jaspr",
    orig_ctrl_jaspr: "Jaspr | None",
    orig_inv_jaspr: "Jaspr | None",
    out_idx: int,
) -> None:
    """Transform and cross-link cached ``ctrl_jaspr`` and ``inv_jaspr`` variants onto ``new_jaspr``."""
    if orig_ctrl_jaspr is not None:
        new_jaspr.ctrl_jaspr = _inject_ctrl_variant(orig_ctrl_jaspr, out_idx)

    if orig_inv_jaspr is not None and out_idx < len(orig_inv_jaspr.outvars) - 1:
        inv_outvar = orig_inv_jaspr.outvars[out_idx]
        if isinstance(inv_outvar, Var) and isinstance(inv_outvar.aval, AbstractQubitArray):
            try:
                inj_inv = _injection_transform_impl(orig_inv_jaspr, inv_outvar, _transform_variants=False)
            except Exception:
                inj_inv = None
            if inj_inv is not None:
                new_jaspr.inv_jaspr = inj_inv
                inj_inv.inv_jaspr = new_jaspr

                ctrl_inv_src = orig_inv_jaspr.ctrl_jaspr or (
                    orig_ctrl_jaspr.inv_jaspr if orig_ctrl_jaspr is not None else None
                )
                if ctrl_inv_src is not None:
                    inj_ctrl_inv = _inject_ctrl_variant(ctrl_inv_src, out_idx)
                    if inj_ctrl_inv is not None:
                        inj_inv.ctrl_jaspr = inj_ctrl_inv
                        if new_jaspr.ctrl_jaspr is not None:
                            new_jaspr.ctrl_jaspr.inv_jaspr = inj_ctrl_inv
                            inj_ctrl_inv.inv_jaspr = new_jaspr.ctrl_jaspr
