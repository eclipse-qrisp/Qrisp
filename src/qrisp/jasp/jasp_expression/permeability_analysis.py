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

"""Compositional permeability, strict-qfree, and register-root aliasing analysis for Jaspr."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jax.extend.core import ClosedJaxpr, Jaxpr, JaxprEqn, Literal, Var

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.jasp.primitives import AbstractQuantumState, AbstractQubit, AbstractQubitArray

if TYPE_CHECKING:
    from qrisp.circuit import Operation
    from qrisp.jasp.jasp_expression.centerclass import Jaspr


class _FreshRoot:
    """Sentinel representing a newly allocated QubitArray originating inside a sub-Jaspr."""

    def __repr__(self) -> str:
        return "FRESH_ROOT"


FRESH_ROOT = _FreshRoot()

# Effect severity ranking on a quantum root register:
# - "Z":      Z-permeable (commutes with computational-basis Z; controls & diagonal phase gates)
# - "TARGET": Non-permeable unitary/qfree modification (e.g. X, CX target, H, RX, adder target)
# - "OPAQUE": Non-unitary or destructive action (measurement, reset, deallocation, unknown primitive)
_EFFECT_RANK: dict[str, int] = {"Z": 0, "TARGET": 1, "OPAQUE": 2}


@dataclass(frozen=True)
class JasprEffectSummary:
    r"""Compositional quantum effect summary of a :class:`~qrisp.jasp.Jaspr` (or sub-Jaxpr).

    Attributes
    ----------
    invar_effects : dict[jax.extend.core.Var, str]
        Maps each touched quantum input ``Var`` (``AbstractQubit`` or ``AbstractQubitArray``)
        to ``"Z"``, ``"TARGET"``, or ``"OPAQUE"``. Untouched quantum inputs implicitly have ``"Z"``.
    outvar_roots : tuple[frozenset[jax.extend.core.Var | _FreshRoot], ...]
        For each entry in ``jaspr.outvars``, the set of input quantum ``Var`` roots (and/or
        ``FRESH_ROOT`` for internal allocations) that the output may alias via views/slices/fuses.
    is_qfree : bool
        ``True`` if the block is monomial/up-to-phase ``qfree`` on computational basis states
        ($U\\lvert x\\rangle = e^{i\\phi(x)}\\lvert \\pi(x)\\rangle$), suitable e.g. as the conjugator
        $V$ in Qfree Conjugation ($V^\\dagger U V$).
    has_diagonal_phase : bool
        ``True`` if the block applies un-canceled diagonal or relative phases without an explicit
        ``@gate_wrap(is_qfree=True)`` contract.
    deleted_in_roots : frozenset[jax.extend.core.Var]
        Subset of input quantum ``Var`` roots deleted inside this block via ``jasp.delete_qubits``.

    """

    invar_effects: dict[Var, str]
    outvar_roots: tuple[frozenset[Var | _FreshRoot], ...]
    is_qfree: bool
    has_diagonal_phase: bool
    deleted_in_roots: frozenset[Var]

    @property
    def strict_qfree(self) -> bool:
        """Return ``True`` if safe to invert as a temporary computation (no un-contracted phases)."""
        return self.is_qfree and not self.has_diagonal_phase


def is_quantum_var(var: object) -> bool:
    """Return ``True`` if ``var`` is an SSA ``Var`` carrying ``AbstractQubit`` or ``AbstractQubitArray``."""
    return isinstance(var, Var) and isinstance(var.aval, (AbstractQubit, AbstractQubitArray))


def has_quantum_state(eqn: JaxprEqn) -> bool:
    """Return ``True`` if ``eqn`` consumes or produces an ``AbstractQuantumState``."""
    return (bool(eqn.invars) and isinstance(eqn.invars[-1].aval, AbstractQuantumState)) or (
        bool(eqn.outvars) and isinstance(eqn.outvars[-1].aval, AbstractQuantumState)
    )


def analyze_jaspr_effects(
    jaxpr_or_jaspr: "Jaspr | ClosedJaxpr | Jaxpr",
    name: str | None = None,
    caller_in_roots: Sequence[frozenset] | None = None,
) -> JasprEffectSummary:
    r"""Compositionally infer permeability, ``qfree``-ness, and root aliasing of a Jaspr.

    Combines bottom-up equation classification with two structural rules:
    1. **Explicit ``@gate_wrap`` contracts:** Non-``None`` entries on ``jaspr.permeability`` and
       ``jaspr.isqfree`` override structural inference for subroutines whose internal synthesis
       uses non-``qfree`` gates to realize a ``qfree`` permutation (e.g. ``jasp_gidney_mcx``,
       ``jasp_fourier_adder``).
    2. **Qfree Conjugation ($K = V^\\dagger U V$):** For a ``conjugation_env`` block where the
       conjugator $V$ is ``qfree`` on register set $D_V$ and the center body $U$ acts
       ``"Z"``-permeably on every caller root aliased by $D_V$, $K$ is inferred ``"Z"``-permeable
       on $D_V$ and inherits $U$'s ``qfree`` and phase properties (since $V$'s phases cancel).

    Parameters
    ----------
    jaxpr_or_jaspr : Jaspr | ClosedJaxpr | Jaxpr
        The expression to analyze.
    name : str | None, optional
        Call-site ``pjit`` name (used to recognize ``conjugation_env`` blocks).
    caller_in_roots : Sequence[frozenset] | None, optional
        Optional caller-scope root sets for ``invars``, ensuring alias soundness when two
        distinct ``invars`` of a ``conjugation_env`` share an underlying caller register
        (e.g. ``fused = a.reg + anc.reg`` passed alongside ``anc.reg``).

    Returns
    -------
    JasprEffectSummary
        The inferred effect summary.

    """
    from qrisp.jasp.jasp_expression.centerclass import Jaspr

    if isinstance(jaxpr_or_jaspr, Jaspr) and not jaxpr_or_jaspr.envs_flattened:
        jaxpr_or_jaspr = jaxpr_or_jaspr.flatten_environments()

    core = jaxpr_or_jaspr.jaxpr if isinstance(jaxpr_or_jaspr, ClosedJaxpr) else jaxpr_or_jaspr
    is_conj = isinstance(name, str) and ("conjugation_env" in name)

    # Snapshot explicit @gate_wrap overrides in the cache key so mutations to
    # jaspr.permeability / jaspr.isqfree after Jaspr construction never hit stale entries.
    if isinstance(jaxpr_or_jaspr, Jaspr):
        perm_key = tuple(jaxpr_or_jaspr.permeability.get(v) for v in core.invars)
        qfree_key = jaxpr_or_jaspr.isqfree
    else:
        perm_key = ()
        qfree_key = None

    roots_key = tuple(caller_in_roots) if caller_in_roots is not None else None
    return _analyze_cached(jaxpr_or_jaspr, is_conj, roots_key, qfree_key, perm_key)


@qrisp_lru_compilation_cache
def _analyze_cached(
    jaxpr_or_jaspr: "Jaspr | ClosedJaxpr | Jaxpr",
    is_conj: bool,
    caller_in_roots: tuple[frozenset, ...] | None,
    qfree_override: bool | None,
    perm_overrides: tuple[bool | None, ...],
) -> JasprEffectSummary:
    """LRU-cached worker for :func:`analyze_jaspr_effects`."""
    core = jaxpr_or_jaspr.jaxpr if isinstance(jaxpr_or_jaspr, ClosedJaxpr) else jaxpr_or_jaspr

    if is_conj:
        conj_summary = _try_analyze_qfree_conjugation(core, caller_in_roots)
        if conj_summary is not None:
            return conj_summary

    roots_map: dict[Var, frozenset] = {v: frozenset([v]) for v in core.invars if is_quantum_var(v)}
    outer_roots = frozenset(roots_map.keys())
    effects, deleted, is_qfree, has_diag_phase = _walk_eqn_effects(core.eqns, roots_map)

    # Apply explicit @gate_wrap overrides stored on the Jaspr.
    if perm_overrides:
        for invar, p_override in zip(core.invars, perm_overrides):
            if is_quantum_var(invar) and p_override is not None:
                effects[invar] = "Z" if p_override else "TARGET"

    if qfree_override is not None:
        is_qfree = bool(qfree_override)
        if is_qfree:
            # An explicit @gate_wrap(is_qfree=True) contract declares that any internal
            # phases are synthesis artifacts (or that all inputs are Z-permeable).
            has_diag_phase = False

    in_eff = {r: effects[r] for r in outer_roots if r in effects}
    out_roots = tuple(
        frozenset(r if r in outer_roots else FRESH_ROOT for r in roots_map.get(ov, frozenset()))
        if isinstance(ov, Var)
        else frozenset()
        for ov in core.outvars
    )
    return JasprEffectSummary(
        invar_effects=in_eff,
        outvar_roots=out_roots,
        is_qfree=is_qfree,
        has_diagonal_phase=has_diag_phase,
        deleted_in_roots=frozenset(deleted & outer_roots),
    )


def _walk_eqn_effects(
    eqns: Sequence[JaxprEqn],
    roots_map: dict[Var, frozenset],
) -> tuple[dict[Var, str], set[Var], bool, bool]:
    """Accumulate ``(effects, deleted_roots, is_qfree, has_diagonal_phase)`` across ``eqns``."""
    effects: dict[Var, str] = {}
    deleted: set[Var] = set()
    block_qfree = True
    block_diag_phase = False

    def get_roots(v: Var | Literal) -> frozenset:
        if isinstance(v, Literal):
            return frozenset()
        return roots_map.get(v, frozenset())

    for eqn in eqns:
        ekind, e_out_roots, eq_qfree, eq_diag_phase, eq_del = classify_jaspr_eqn(eqn, get_roots)
        for r, eff in ekind.items():
            if _EFFECT_RANK[eff] > _EFFECT_RANK.get(effects.get(r, ""), -1):
                effects[r] = eff
        if not eq_qfree:
            # Non-qfree operations even on internal ancillas break overall qfree-ness unless
            # already encapsulated inside a @gate_wrap(is_qfree=True) or Qfree Conjugation block.
            block_qfree = False
        if eq_diag_phase:
            block_diag_phase = True
        deleted |= eq_del

        for ov, oroots in zip(eqn.outvars, e_out_roots):
            resolved = frozenset(ov if x is FRESH_ROOT else x for x in oroots)
            if resolved:
                roots_map[ov] = resolved

    return effects, deleted, block_qfree, block_diag_phase


def _same_operand(a: Var | Literal, b: Var | Literal) -> bool:
    """Return ``True`` if ``a`` and ``b`` are the exact same SSA ``Var`` or equal typed ``Literal``s."""
    if a is b:
        return True
    if isinstance(a, Literal) and isinstance(b, Literal):
        return a.val == b.val and type(a.val) is type(b.val)
    return False


_MIN_CONJUGATION_Q_EQNS = 2


def _extract_conjugation_pair(core: Jaxpr) -> tuple[JaxprEqn, JaxprEqn] | None:
    """Return ``(v_eqn, v_inv_eqn)`` if ``core`` begins and ends with matching ``jit`` calls."""
    q_eqns = [e for e in core.eqns if has_quantum_state(e)]
    if len(q_eqns) < _MIN_CONJUGATION_Q_EQNS or q_eqns[0].primitive.name != "jit" or q_eqns[-1].primitive.name != "jit":
        return None
    v_eqn, v_inv_eqn = q_eqns[0], q_eqns[-1]
    if len(v_eqn.invars) != len(v_inv_eqn.invars) or not all(
        _same_operand(a, b) for a, b in zip(v_eqn.invars[:-1], v_inv_eqn.invars[:-1])
    ):
        return None
    return v_eqn, v_inv_eqn


def _seed_conjugation_center_roots(
    core: Jaxpr,
    v_eqn: JaxprEqn,
    v_summary: JasprEffectSummary,
) -> dict[Var, frozenset]:
    """Build the local root map for the center body ``U``, including ``as``-bound views returned by ``V``."""
    roots_map: dict[Var, frozenset] = {v: frozenset([v]) for v in core.invars if is_quantum_var(v)}
    v_jaxpr = v_eqn.params["jaxpr"]
    v_sub_core = v_jaxpr.jaxpr if isinstance(v_jaxpr, ClosedJaxpr) else v_jaxpr
    v_sub_to_local = {
        sv: (frozenset([iv]) if isinstance(iv, Var) and is_quantum_var(iv) else frozenset())
        for sv, iv in zip(v_sub_core.invars, v_eqn.invars)
    }
    for carry_ov, sub_oroots in zip(v_eqn.outvars[:-1], v_summary.outvar_roots[:-1]):
        mapped_local = frozenset().union(*(v_sub_to_local.get(sr, frozenset()) for sr in sub_oroots))
        if mapped_local:
            roots_map[carry_ov] = mapped_local
    return roots_map


def _try_analyze_qfree_conjugation(
    core: Jaxpr,
    caller_in_roots: tuple[frozenset, ...] | None,
) -> JasprEffectSummary | None:
    """Apply the Qfree Conjugation rule to ``[pjit(V), ...center U..., pjit(V_dg)]`` if sound."""
    pair = _extract_conjugation_pair(core)
    if pair is None:
        return None
    v_eqn, v_inv_eqn = pair

    # Map each invar of `core` to its caller-scope root set (or singleton {invar} if top-level)
    # so aliasing across distinct `core.invars` (e.g. `a + anc` alongside `anc`) is respected.
    if caller_in_roots is not None and len(caller_in_roots) == len(core.invars):
        invar_to_caller = dict(zip(core.invars, caller_in_roots))
    else:
        invar_to_caller = {v: (frozenset([v]) if is_quantum_var(v) else frozenset()) for v in core.invars}

    v_in_caller = [invar_to_caller.get(iv, frozenset()) if isinstance(iv, Var) else frozenset() for iv in v_eqn.invars]
    v_summary = analyze_jaspr_effects(v_eqn.params["jaxpr"], v_eqn.params.get("name"), v_in_caller)
    if (
        not v_summary.is_qfree
        or v_summary.deleted_in_roots
        or any(FRESH_ROOT in oroots for oroots in v_summary.outvar_roots)
    ):
        return None

    roots_map = _seed_conjugation_center_roots(core, v_eqn, v_summary)
    center_eqns = [e for e in core.eqns if e is not v_eqn and e is not v_inv_eqn]
    u_effects, u_deleted, u_qfree, u_diag_phase = _walk_eqn_effects(center_eqns, roots_map)

    # Check Z-permeability of U across all caller roots touched by V!
    u_caller_effects: dict[object, str] = {}
    for local_r, eff in u_effects.items():
        for cr in invar_to_caller.get(local_r, (local_r,)):
            if _EFFECT_RANK[eff] > _EFFECT_RANK.get(u_caller_effects.get(cr, ""), -1):
                u_caller_effects[cr] = eff
    u_caller_deleted = frozenset().union(*(invar_to_caller.get(r, frozenset([r])) for r in u_deleted))

    v_local_roots = {iv for iv in v_eqn.invars[:-1] if isinstance(iv, Var) and is_quantum_var(iv)}
    v_caller_roots = frozenset().union(*(invar_to_caller.get(r, frozenset([r])) for r in v_local_roots))

    if any(u_caller_effects.get(cr, "Z") != "Z" for cr in v_caller_roots) or (u_caller_deleted & v_caller_roots):
        return None

    # Theorem 2 holds: V^dagger U V is Z-permeable on every root of V, and V's phases cancel!
    outer_roots = frozenset(v for v in core.invars if is_quantum_var(v))
    merged_eff = {r: eff for r, eff in u_effects.items() if r in outer_roots}
    for r in v_local_roots:
        merged_eff.setdefault(r, "Z")

    out_roots = tuple(
        frozenset(r if r in outer_roots else FRESH_ROOT for r in roots_map.get(ov, frozenset()))
        if isinstance(ov, Var)
        else frozenset()
        for ov in core.outvars
    )
    return JasprEffectSummary(
        invar_effects=merged_eff,
        outvar_roots=out_roots,
        is_qfree=u_qfree,
        has_diagonal_phase=u_diag_phase,
        deleted_in_roots=frozenset(u_deleted & outer_roots),
    )


def _is_phase_free_permutation_gate(gate: "Operation") -> bool:
    """Return ``True`` if primitive ``gate`` is a strict zero-phase basis permutation (X/CX/MCX/SWAP)."""
    base = gate
    while hasattr(base, "base_operation"):
        base = base.base_operation
    return base.name in ("x", "cx", "swap", "id")


def _classify_create_qubits(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    del eqn, in_roots
    return {}, [frozenset([FRESH_ROOT]), frozenset()], True, False, set()


def _classify_delete_qubits(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    del eqn
    return {r: "OPAQUE" for r in in_roots[0]}, [frozenset()], True, False, set(in_roots[0])


def _classify_non_unitary_eqn(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    eff = {r: "OPAQUE" for roots in in_roots for r in roots}
    return eff, [frozenset() for _ in eqn.outvars], False, False, set()


def classify_jaspr_eqn(
    eqn: JaxprEqn,
    get_roots: Callable[[Var | Literal], frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    """Classify a single ``JaxprEqn`` into ``(root_effects, outvar_roots, is_qfree, has_diag_phase, deleted_roots)``."""
    in_roots = [get_roots(v) for v in eqn.invars]
    handler = _PRIMITIVE_CLASSIFIERS.get(eqn.primitive.name)
    if handler is not None:
        return handler(eqn, in_roots)

    # Pure register/qubit view operations (`jasp.get_qubit`, `jasp.slice`, `jasp.fuse`)
    # and pure classical JAX equations do not touch `AbstractQuantumState`: propagate root unions.
    q_union = frozenset().union(*(roots for v, roots in zip(eqn.invars, in_roots) if is_quantum_var(v)))
    if has_quantum_state(eqn):
        return {r: "OPAQUE" for r in q_union}, [frozenset() for _ in eqn.outvars], False, False, set()
    out_r = [q_union if is_quantum_var(ov) else frozenset() for ov in eqn.outvars]
    return {}, out_r, True, False, set()


def _classify_gate_eqn(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    """Classify a ``jasp.quantum_gate`` equation from its ``Operation`` metadata."""
    gate = eqn.params["gate"]
    eff: dict[Var, str] = {}
    for i in range(gate.num_qubits):
        p_i = gate.permeability.get(i)
        kind = "Z" if p_i is True else ("TARGET" if p_i is False else "OPAQUE")
        for r in in_roots[i]:
            if _EFFECT_RANK[kind] > _EFFECT_RANK.get(eff.get(r, ""), -1):
                eff[r] = kind

    is_qfree = bool(gate.is_qfree)
    has_diag_phase = is_qfree and not _is_phase_free_permutation_gate(gate)
    return eff, [frozenset() for _ in eqn.outvars], is_qfree, has_diag_phase, set()


def _map_summary_to_caller(
    summary: JasprEffectSummary,
    callee_invars: Sequence[Var],
    caller_in_roots: Sequence[frozenset],
) -> tuple[dict[Var, str], list[frozenset], set[Var]]:
    """Project a callee ``JasprEffectSummary`` back onto the caller's root variables."""
    var_to_roots = dict(zip(callee_invars, caller_in_roots))
    eff: dict[Var, str] = {}
    for sv, se in summary.invar_effects.items():
        for r in var_to_roots.get(sv, ()):
            if _EFFECT_RANK[se] > _EFFECT_RANK.get(eff.get(r, ""), -1):
                eff[r] = se

    out_r: list[frozenset] = []
    for oroots in summary.outvar_roots:
        mapped: set[Var | _FreshRoot] = set()
        for x in oroots:
            if x is FRESH_ROOT:
                mapped.add(FRESH_ROOT)
            else:
                mapped |= set(var_to_roots.get(x, ()))
        out_r.append(frozenset(mapped))

    del_r: set[Var] = set().union(*(var_to_roots.get(sv, frozenset()) for sv in summary.deleted_in_roots))
    return eff, out_r, del_r


def _classify_pjit_eqn(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    """Classify a ``jit`` (``pjit``) equation by analyzing its callee ``Jaspr``."""
    if not has_quantum_state(eqn):
        return {}, [frozenset() for _ in eqn.outvars], True, False, set()

    sub = eqn.params["jaxpr"]
    sub_core = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
    summary = analyze_jaspr_effects(sub, eqn.params.get("name"), in_roots)
    eff, out_r, del_r = _map_summary_to_caller(summary, sub_core.invars, in_roots)
    return eff, out_r, summary.is_qfree, summary.has_diagonal_phase, del_r


def _classify_cond_eqn(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    """Classify a ``cond`` equation by joining effects across all branches."""
    if not has_quantum_state(eqn):
        return {}, [frozenset() for _ in eqn.outvars], True, False, set()

    eff: dict[Var, str] = {}
    out_acc: list[set] = [set() for _ in eqn.outvars]
    all_qfree = True
    any_diag_phase = False
    del_r: set[Var] = set()
    branch_in_roots = in_roots[1:]

    for branch in eqn.params["branches"]:
        b_core = branch.jaxpr if isinstance(branch, ClosedJaxpr) else branch
        b_sum = analyze_jaspr_effects(branch, None, branch_in_roots)
        all_qfree = all_qfree and b_sum.is_qfree
        any_diag_phase = any_diag_phase or b_sum.has_diagonal_phase
        b_eff, b_out, b_del = _map_summary_to_caller(b_sum, b_core.invars, branch_in_roots)
        for r, se in b_eff.items():
            if _EFFECT_RANK[se] > _EFFECT_RANK.get(eff.get(r, ""), -1):
                eff[r] = se
        for idx, oroots in enumerate(b_out):
            out_acc[idx] |= set(oroots)
        del_r |= b_del

    return eff, [frozenset(s) for s in out_acc], all_qfree, any_diag_phase, del_r


def _classify_while_eqn(
    eqn: JaxprEqn,
    in_roots: list[frozenset],
) -> tuple[dict[Var, str], list[frozenset], bool, bool, set[Var]]:
    """Classify a ``while`` equation from its ``body_jaxpr``."""
    if not has_quantum_state(eqn):
        return {}, [frozenset() for _ in eqn.outvars], True, False, set()

    cond_nconsts = eqn.params["cond_nconsts"]
    body_in_roots = in_roots[cond_nconsts:]
    body = eqn.params["body_jaxpr"]
    b_core = body.jaxpr if isinstance(body, ClosedJaxpr) else body
    b_sum = analyze_jaspr_effects(body, None, body_in_roots)
    eff, out_r, del_r = _map_summary_to_caller(b_sum, b_core.invars, body_in_roots)
    return eff, out_r, b_sum.is_qfree, b_sum.has_diagonal_phase, del_r


_PRIMITIVE_CLASSIFIERS = {
    "jasp.create_qubits": _classify_create_qubits,
    "jasp.delete_qubits": _classify_delete_qubits,
    "jasp.measure": _classify_non_unitary_eqn,
    "jasp.reset": _classify_non_unitary_eqn,
    "jasp.quantum_gate": _classify_gate_eqn,
    "jit": _classify_pjit_eqn,
    "cond": _classify_cond_eqn,
    "while": _classify_while_eqn,
}
