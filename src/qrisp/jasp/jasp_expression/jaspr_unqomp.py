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

"""Symbolic SSA Permeability-DAG uncomputation (jaspr_unqomp) for @auto_uncompute in Jasp."""

from collections.abc import Sequence
from dataclasses import dataclass

import networkx as nx
from jax.extend.core import ClosedJaxpr, JaxprEqn, Literal, Var

from qrisp._cache_config import qrisp_lru_compilation_cache
from qrisp.jasp.interpreter_tools import copy_jaxpr_eqn
from qrisp.jasp.jasp_expression.centerclass import Jaspr
from qrisp.jasp.jasp_expression.control_transform import control_eqn, control_var_count
from qrisp.jasp.jasp_expression.environment_collection import collect_environments
from qrisp.jasp.jasp_expression.injection_transform import _inject_cond_eqn, _inject_pjit_eqn
from qrisp.jasp.jasp_expression.inv_transform import invert_eqn
from qrisp.jasp.jasp_expression.permeability_analysis import (
    FRESH_ROOT,
    analyze_jaspr_effects,
    classify_jaspr_eqn,
    has_quantum_state,
    is_quantum_var,
)
from qrisp.jasp.primitives import AbstractQuantumState, AbstractQubit, delete_qubits_p

_NODE_ORDER_STRIDE = 10
_UNCOMP_ORDER_BASE = 1_000_000


class UncomputationError(Exception):
    """Raised when automatic uncomputation of a Jasp function fails compile-time soundness checks."""


@dataclass
class _BlockScopeAnalysis:
    """Register-root aliasing, allocation, deletion, and effect summary for one flattened Jaspr block.

    Because Jasp register sizes (``QuantumFloat(n)``) and qubit indices (``qv[i]``) are symbolic
    runtime tracers rather than concrete static wires, two indexed qubits ``qv[i]`` and ``qv[j]``
    on the same register may alias at runtime. Dependency tracking is therefore **register-grained**:
    every slice, fused array, or extracted qubit is resolved back to its underlying allocated or
    input register ("root ``Var``") before building the Permeability DAG.

    Attributes
    ----------
    roots_map : dict[jax.extend.core.Var, frozenset[jax.extend.core.Var]]
        Maps every quantum SSA ``Var`` in the block—inputs, fresh allocations, and derived views
        from ``jasp.get_qubit`` (``qv[i]``), ``jasp.slice`` (``qv[:k]``), or ``jasp.fuse``
        (``a + b``)—to the ``frozenset`` of root register ``Var``s it may alias. An input or
        fresh allocation maps to ``frozenset({r})``; a fused view ``a + b`` maps to
        ``frozenset({a, b})``.
    alloc_origin : dict[jax.extend.core.Var, int]
        Maps each freshly allocated ``QubitArray`` root ``Var`` created in this block (via
        ``jasp.create_qubits`` or an allocating ``jit`` / ``cond`` equation) to the index ``idx``
        in ``eqns`` of the equation that allocated it. Input ``invars`` are excluded.
    deleted : set[jax.extend.core.Var]
        Root register ``Var``s already explicitly deallocated inside this block via
        ``jasp.delete_qubits`` (e.g. manual ``qv.delete()``), which must not be uncomputed or
        deleted a second time.
    eqn_effects : dict[int, dict[jax.extend.core.Var, str]]
        For each stateful quantum equation index ``idx``, maps each touched **root register**
        ``Var`` (resolved through ``roots_map``, so acting on ``qv[i]`` records an effect on
        root ``qv``) to ``"Z"`` (read-only / Z-permeable), ``"TARGET"`` (reversible basis/unitary
        modification), or ``"OPAQUE"`` (measurement, reset, deletion, or unknown primitive).
    eqn_strict_qfree : dict[int, bool]
        For each stateful quantum equation index ``idx``, ``True`` iff the equation is strictly
        ``qfree`` (``is_qfree and not has_diagonal_phase``) and therefore safe to invert when
        uncomputing a temporary register.
    temporaries : list[jax.extend.core.Var]
        Ordered list of local temporary root register ``Var``s to uncompute and delete in this
        scope: every root in ``alloc_origin`` that is neither already in ``deleted`` nor
        aliased by any block output in ``outvars``.

    """

    roots_map: dict[Var, frozenset]
    alloc_origin: dict[Var, int]
    deleted: set[Var]
    eqn_effects: dict[int, dict[Var, str]]
    eqn_strict_qfree: dict[int, bool]
    temporaries: list[Var]


@qrisp_lru_compilation_cache
def jaspr_unqomp(jaspr: Jaspr) -> Jaspr:
    """Recursively uncompute and delete all unreturned local temporary registers in ``jaspr``.

    Operates symbolically at the register-root SSA level using a Permeability DAG (adapting
    Unqomp, Paradis et al. PLDI 2021, to Jasp's dynamic register/control-flow IR):

    1. Pre-uncomputes block-local temporaries inside collected ``ControlEnvironment`` and
       ``ConjugationEnvironment`` center bodies before flattening so their ``ctrl_jaspr``
       variants inherit control-skipping prior to quantum control compilation.
    2. Flattens remaining environments and recurses bottom-up into ``while`` (``jrange``)
       and ``cond`` (``q_cond`` / ``ClControlEnvironment``) sub-blocks so iteration- and
       branch-local temporaries are recycled in $O(1)$ space per iteration/branch.
    3. Identifies local temporary ``QubitArray`` roots (allocated via ``jasp.create_qubits``
       or allocating ``jit`` / ``cond`` calls) that neither escape via ``outvars`` nor are
       already deleted via ``jasp.delete_qubits``.
    4. Builds a register-level Permeability DAG augmented with classical/view SSA edges,
       verifies Target Purity and ``strict_qfree`` reversibility, inserts uncomputation
       and deallocation nodes with anti-dependency edges, rejects dependency cycles with
       :class:`UncomputationError`, and re-threads ``AbstractQuantumState`` in topological order.
    5. Attaches a control-skipping ``ctrl_jaspr`` that leaves temporary allocations,
       computations, uncomputations, and deletions uncontrolled under ``with control(...):``.
    """
    if not jaspr.envs_flattened:
        jaspr = _pre_uncompute_nested_envs(collect_environments(jaspr))
    jaspr = jaspr.flatten_environments()
    core = jaspr.jaxpr

    # Step 1: Bottom-up recursion into structured `while` and `cond` sub-blocks.
    rec_eqns = [_recurse_structured_control_eqn(eqn) for eqn in core.eqns]

    # Step 2: Identify register roots, temporary allocations, and per-equation effects.
    scope = _analyze_block_scope(core.invars, core.outvars, rec_eqns)
    if not scope.temporaries:
        res = jaspr.update_eqns(rec_eqns).inherit_permeability(jaspr)
        res.envs_flattened = True
        return res

    temp_set = set(scope.temporaries)
    _validate_injectable_allocations(rec_eqns, scope.alloc_origin, scope.temporaries)

    # Step 3 & 4: Build Permeability DAG, insert uncomputation nodes, and topologically sort.
    pdag, node_order, node_eqns = _build_scheduled_pdag(core.invars, rec_eqns, scope, temp_set)
    if not nx.is_directed_acyclic_graph(pdag):
        raise UncomputationError(
            "Cyclic dependency detected during Jasp automatic uncomputation: an input or shared "
            "register was modified before the last use of a temporary computed from it (or a "
            "dynamically indexed read/write on the same register may alias)."
        )

    sorted_nodes = list(nx.lexicographical_topological_sort(pdag, key=lambda n: node_order.get(n, 0)))

    # Step 5: Emit ready classical/view equations lazily and thread AbstractQuantumState linearly.
    final_eqns, final_qst = _linearize_scheduled_eqns(core, rec_eqns, sorted_nodes, node_eqns)
    res = Jaspr(
        constvars=list(core.constvars),
        invars=list(core.invars),
        outvars=[*core.outvars[:-1], final_qst],
        eqns=final_eqns,
        consts=list(jaspr.consts),
        effects=core.effects,
        debug_info=core.debug_info,
    ).inherit_permeability(jaspr)
    res.envs_flattened = True

    # Attach inferred permeability/isqfree (respecting any explicit @gate_wrap overrides)
    # and build the Universal Control-Skipping `ctrl_jaspr` variant.
    summary = analyze_jaspr_effects(res)
    for invar in res.invars[:-1]:
        if is_quantum_var(invar) and res.permeability.get(invar) is None:
            res.permeability[invar] = summary.invar_effects.get(invar, "Z") == "Z"
    if res.isqfree is None:
        res.isqfree = summary.strict_qfree

    res.ctrl_jaspr = _build_control_skipping_jaspr(res, temp_set)
    return res


def _pre_uncompute_nested_envs(closed_jaxpr: "ClosedJaxpr | Jaspr") -> "ClosedJaxpr | Jaspr":
    """Pre-uncompute collected ``ControlEnvironment`` and ``ConjugationEnvironment`` bodies."""
    from qrisp.environments.conjugation_environment import ConjugationEnvironment
    from qrisp.environments.control_environment import ControlEnvironment

    core = closed_jaxpr.jaxpr if isinstance(closed_jaxpr, ClosedJaxpr) else closed_jaxpr
    changed = False
    new_eqns: list[JaxprEqn] = []

    for eqn in core.eqns:
        if eqn.primitive.name == "jasp.q_env" and isinstance(
            eqn.primitive, (ControlEnvironment, ConjugationEnvironment)
        ):
            sub_body = eqn.params["jaspr"]
            uncomp_body = jaspr_unqomp(sub_body)
            if uncomp_body is not sub_body:
                updated = copy_jaxpr_eqn(eqn)
                updated.params = dict(eqn.params)
                updated.params["jaspr"] = uncomp_body
                new_eqns.append(updated)
                changed = True
                continue
        new_eqns.append(eqn)

    if not changed:
        return closed_jaxpr
    if isinstance(closed_jaxpr, Jaspr):
        return closed_jaxpr.update_eqns(new_eqns).inherit_permeability(closed_jaxpr)
    return ClosedJaxpr(core.replace(eqns=new_eqns), closed_jaxpr.consts)


def _recurse_structured_control_eqn(eqn: JaxprEqn) -> JaxprEqn:
    """Recursively run ``jaspr_unqomp`` on quantum ``while`` bodies and ``cond`` branches."""
    if not has_quantum_state(eqn):
        return eqn

    if eqn.primitive.name == "while":
        body_j = eqn.params["body_jaxpr"]
        body_jaspr = body_j if isinstance(body_j, Jaspr) else Jaspr(body_j)
        new_eqn = copy_jaxpr_eqn(eqn)
        new_eqn.params = dict(eqn.params)
        new_eqn.params["body_jaxpr"] = jaspr_unqomp(body_jaspr)
        return new_eqn

    if eqn.primitive.name == "cond":
        new_eqn = copy_jaxpr_eqn(eqn)
        new_eqn.params = dict(eqn.params)
        new_eqn.params["branches"] = tuple(
            jaspr_unqomp(b if isinstance(b, Jaspr) else Jaspr(b)) for b in eqn.params["branches"]
        )
        return new_eqn

    return eqn


def _analyze_block_scope(
    invars: Sequence[Var],
    outvars: Sequence[Var | Literal],
    eqns: Sequence[JaxprEqn],
) -> _BlockScopeAnalysis:
    """Collect root provenance, fresh allocations, deletions, and strict-qfree flags across ``eqns``."""
    roots_map: dict[Var, frozenset] = {v: frozenset([v]) for v in invars if is_quantum_var(v)}
    alloc_origin: dict[Var, int] = {}
    deleted: set[Var] = set()
    eqn_effects: dict[int, dict[Var, str]] = {}
    eqn_strict_qfree: dict[int, bool] = {}

    def get_roots(v: Var | Literal) -> frozenset:
        if isinstance(v, Literal):
            return frozenset()
        return roots_map.get(v, frozenset())

    for idx, eqn in enumerate(eqns):
        eff, out_r, is_qfree, has_diag_phase, del_r = classify_jaspr_eqn(eqn, get_roots)
        deleted |= del_r
        for ov, oroots in zip(eqn.outvars, out_r):
            resolved = frozenset(ov if x is FRESH_ROOT else x for x in oroots)
            if FRESH_ROOT in oroots:
                alloc_origin[ov] = idx
            if resolved:
                roots_map[ov] = resolved
        if has_quantum_state(eqn):
            eqn_effects[idx] = eff
            eqn_strict_qfree[idx] = is_qfree and not has_diag_phase

    escaped_roots: set[Var] = set()
    for ov in outvars:
        escaped_roots |= get_roots(ov)

    temporaries = [r for r in alloc_origin if r not in deleted and r not in escaped_roots]
    return _BlockScopeAnalysis(
        roots_map=roots_map,
        alloc_origin=alloc_origin,
        deleted=deleted,
        eqn_effects=eqn_effects,
        eqn_strict_qfree=eqn_strict_qfree,
        temporaries=temporaries,
    )


def _validate_injectable_allocations(
    eqns: Sequence[JaxprEqn],
    alloc_origin: dict[Var, int],
    temporaries: Sequence[Var],
) -> None:
    """Verify that every unreturned temporary originates from an injectable allocation primitive."""
    for temp_root in temporaries:
        orig_eqn = eqns[alloc_origin[temp_root]]
        if orig_eqn.primitive.name not in ("jasp.create_qubits", "jit", "cond"):
            raise UncomputationError(
                f"Cannot automatically uncompute temporary register allocated by '{orig_eqn.primitive.name}' "
                "(e.g. loop-carried dynamic allocations escaping a while loop). Keep loop temporaries "
                "local to the loop body or return the register explicitly."
            )


def _add_pdag_edge(pdag: nx.DiGraph, u, v, etype: str, roots: Sequence[Var] = ()) -> None:
    """Insert or upgrade a directed dependency edge ``u -> v`` in the Permeability DAG."""
    if u == v:
        return
    if pdag.has_edge(u, v):
        pdag.edges[u, v]["roots"] |= set(roots)
        if etype != "Z":
            pdag.edges[u, v]["etype"] = etype
    else:
        pdag.add_edge(u, v, etype=etype, roots=set(roots))


def _get_streak_children(pdag: nx.DiGraph, node_id, root: Var) -> list:
    """Return immediate PDAG successors of ``node_id`` carrying ``root`` on their edge."""
    return [s for s in pdag.successors(node_id) if root in pdag.edges[node_id, s].get("roots", set())]


def _append_target_after_streak(
    pdag: nx.DiGraph,
    node_order: dict,
    recent_node: dict[Var, object],
    term_counter: list[int],
    target_info: tuple[Var, object, str],
) -> None:
    """Connect ``dest_node`` after the current ``Z``-streak (or ``TARGET`` node) on ``root``."""
    root, dest_node, etype = target_info
    prev = recent_node[root]
    children = _get_streak_children(pdag, prev, root)
    if len(children) > 1:
        # Multiple commuting Z-readers share `prev`; join them into a synthetic terminator
        # node so `dest_node` executes strictly after all readers finish.
        tid = ("term", term_counter[0])
        term_counter[0] += 1
        pdag.add_node(tid)
        node_order[tid] = node_order[dest_node] - 1
        for child in children:
            _add_pdag_edge(pdag, child, tid, "ANTI", (root,))
        recent_node[root] = tid
    elif len(children) == 1:
        recent_node[root] = children[0]

    _add_pdag_edge(pdag, recent_node[root], dest_node, etype, (root,))


def _add_ssa_dataflow_edges(pdag: nx.DiGraph, eqns: Sequence[JaxprEqn], q_indices: Sequence[int]) -> None:
    """Add ``SSA`` edges between quantum equations connected through classical or view equations."""
    var_producer_q: dict[Var, set[tuple[str, int]]] = {}
    for idx, eqn in enumerate(eqns):
        if has_quantum_state(eqn):
            q_out_vars = [ov for ov in eqn.outvars[:-1] if isinstance(ov, Var)]
            for ov in q_out_vars:
                var_producer_q[ov] = {("q", idx)}
        else:
            deps = set().union(
                *(var_producer_q[iv] for iv in eqn.invars if isinstance(iv, Var) and iv in var_producer_q)
            )
            if deps:
                for ov in (o for o in eqn.outvars if isinstance(o, Var)):
                    var_producer_q[ov] = deps

    for idx in q_indices:
        in_deps = set().union(
            *(var_producer_q[iv] for iv in eqns[idx].invars[:-1] if isinstance(iv, Var) and iv in var_producer_q)
        )
        for src_nid in in_deps:
            _add_pdag_edge(pdag, src_nid, ("q", idx), "SSA")


def _build_scheduled_pdag(
    invars: Sequence[Var],
    eqns: Sequence[JaxprEqn],
    scope: _BlockScopeAnalysis,
    temp_set: set[Var],
) -> tuple[nx.DiGraph, dict, dict]:
    """Construct the forward Permeability DAG and schedule all temporary uncomputation nodes.

    **Register-grained dependency model:** Unlike static-mode Unqomp—which tracks individual
    concrete ``Qubit`` wires on an unrolled ``QuantumCircuit`` (where ``qv[0]`` and ``qv[1]``
    are distinct wires)—Jasp tracks dependencies **per root QuantumVariable register**
    (``QubitArray`` / input ``Qubit`` ``Var``). Because Jasp register sizes (``QuantumFloat(n)``)
    and indices (``qv[i]``) are symbolic runtime tracers, ``qv[0]`` and ``qv[i]`` cannot in
    general be proven disjoint at compile time and therefore resolve to the same root register
    ``r`` in ``scope.eqn_effects``.

    Rather than chaining every operation on a root register ``r`` sequentially, the Permeability
    DAG groups consecutive ``"Z"``-permeable uses of ``r`` (such as controls, comparisons, and
    phase tags) into a parallel fan-out ("``Z``-streak") rooted at the most recent operation that
    modified ``r``'s computational-basis value. Commuting readers can therefore be reordered
    freely so temporaries are uncomputed as early as possible (even ahead of independent updates
    on disjoint registers).
    """
    pdag = nx.DiGraph()
    # Register-grained cursor tracking (keyed by root register `Var` `r`, NOT by individual
    # dynamically indexed `jasp.get_qubit` tracers):
    # - `recent_node[r]`: anchor node that produced register `r`'s current basis value (always
    #   an `"init"`, `"term"`, or `"TARGET"` quantum node; never a `"Z"` reader).
    # - `streak_type[r]`: `"TARGET"` if no `"Z"` reader has touched register `r` since
    #   `recent_node[r]`, or `"Z"` while one or more commuting `"Z"` readers fan out from it.
    recent_node: dict[Var, object] = {}
    streak_type: dict[Var, str] = {}
    # Tie-breaking priority for `lexicographical_topological_sort`. Strided by 10 so synthetic
    # `"term"` join nodes can be placed at `dest_order - 1`, keeping original program order
    # whenever the DAG leaves two commuting nodes incomparable.
    node_order: dict[object, int] = {}
    # Concrete `JaxprEqn`(s) emitted for each node; `"init"` and `"term"` sentinels have none.
    node_eqns: dict[object, list[JaxprEqn]] = {}

    # Seed each quantum input parameter with a virtual `"init"` anchor so multiple initial
    # `"Z"` reads on an untouched input (e.g. `f1 = qf < 3` and `f2 = qf == 7`) fan out in
    # parallel from `("init", qf)` instead of forming a false serial dependency.
    for invar in invars:
        if is_quantum_var(invar):
            init_id = ("init", invar)
            pdag.add_node(init_id)
            recent_node[invar] = init_id
            streak_type[invar] = "TARGET"
            node_order[init_id] = -1

    q_indices = [idx for idx, eqn in enumerate(eqns) if has_quantum_state(eqn)]
    term_counter = [0]

    # Phase 1: Add forward quantum nodes and register-level permeability edges.
    for idx in q_indices:
        eqn = eqns[idx]
        nid = ("q", idx)
        pdag.add_node(nid)
        node_order[nid] = idx * _NODE_ORDER_STRIDE
        node_eqns[nid] = [eqn]

        # Freshly allocated QubitArrays begin their lifetime at their allocating equation.
        alloc_here = [r for r, o_idx in scope.alloc_origin.items() if o_idx == idx]
        for r in alloc_here:
            recent_node[r] = nid
            streak_type[r] = "TARGET"

        # `scope.eqn_effects[idx]` is projected onto root registers `r`: both statically
        # (`qv[0]`, `qv[1]`) and dynamically (`qv[i]`) indexed accesses report against root `qv`.
        for r, kind in scope.eqn_effects[idx].items():
            if r in alloc_here:
                continue
            etype = "Z" if kind == "Z" else "TARGET"
            if streak_type[r] == "Z" and etype == "Z":
                # `r` is already in a Z-streak and `nid` is also Z-permeable on `r`:
                # attach `nid` in parallel to the same anchor `recent_node[r]`.
                _add_pdag_edge(pdag, recent_node[r], nid, "Z", (r,))
            else:
                # Either starting a new Z-streak from a TARGET anchor (keep `recent_node[r]`
                # at that anchor so later Z-reads can join it), or applying a non-permeable
                # TARGET/OPAQUE update (close any open Z-streak and advance `recent_node[r]`).
                _append_target_after_streak(pdag, node_order, recent_node, term_counter, (r, nid, etype))
                if etype != "Z":
                    recent_node[r] = nid
                streak_type[r] = etype

    # Phase 2: Add SSA dataflow edges across intermediate classical/view equations
    # (e.g. `jasp.get_qubit`, `jasp.slice`, `QuantumFloat.exponent`) so topological
    # sorting never schedules a quantum consumer ahead of its SSA value producers.
    _add_ssa_dataflow_edges(pdag, eqns, q_indices)

    # Phase 3: Walk forward nodes in reverse topological order to insert uncomputation nodes.
    # Reverse topological order is essential for chained temporaries (e.g. `t1 = qf + 1;
    # t2 = t1 < 5`): uncomputing `t2` first adds a new `"Z"` edge onto `t1`'s producer streak,
    # so when `t1` is visited next, `uncompute(t1)` automatically waits for `uncompute(t2)`.
    reverse_topo = list(nx.lexicographical_topological_sort(pdag, key=lambda n: node_order.get(n, 0)))[::-1]
    uncomp_counter = [0]

    for nid in reverse_topo:
        if not (isinstance(nid, tuple) and nid[0] == "q"):
            continue
        _schedule_node_uncomputation(
            nid,
            eqns,
            scope,
            temp_set,
            (pdag, recent_node, streak_type, node_order, node_eqns, term_counter, uncomp_counter),
        )

    return pdag, node_order, node_eqns


def _schedule_node_uncomputation(
    nid: tuple[str, int],
    eqns: Sequence[JaxprEqn],
    scope: _BlockScopeAnalysis,
    temp_set: set[Var],
    dag_state: tuple,
) -> None:
    """Validate and insert the uncomputation node ``unid`` for forward node ``nid`` if it targets ``temp_set``."""
    pdag, recent_node, streak_type, node_order, node_eqns, term_counter, uncomp_counter = dag_state
    idx = nid[1]
    eqn = eqns[idx]
    alloc_here = [r for r, o_idx in scope.alloc_origin.items() if o_idx == idx]
    eff = scope.eqn_effects[idx]
    target_roots = {r for r, kind in eff.items() if kind != "Z"} | set(alloc_here)

    if not (target_roots & temp_set):
        return

    # Target Purity check: an indivisible equation cannot simultaneously modify a temporary
    # register and a kept/input register (otherwise inverting it would corrupt the kept state).
    off_targets = target_roots - temp_set
    if off_targets:
        raise UncomputationError(
            f"Operation '{eqn.primitive.name}' simultaneously modifies temporary and non-temporary "
            "quantum registers, so it cannot be inverted cleanly for automatic uncomputation."
        )

    # Strict-qfree reversibility check: reject measurements, resets, Hadamards, RX/RY, or
    # un-contracted diagonal phases on temporary registers.
    if any(eff.get(r) == "OPAQUE" for r in target_roots) or not scope.eqn_strict_qfree[idx]:
        detail = eqn.params.get("name") or (eqn.params["gate"].name if "gate" in eqn.params else eqn.primitive.name)
        raise UncomputationError(
            f"Cannot automatically uncompute non-qfree or non-unitary operation '{detail}' acting on a "
            "temporary QuantumVariable. Return the variable if it is part of the output state, wrap "
            "temporary basis changes in 'with conjugate(...):', or annotate custom qfree primitives "
            "with '@gate_wrap(permeability=..., is_qfree=True)'."
        )

    inv_eqns = _make_inverse_quantum_eqns(eqn, set(alloc_here) & temp_set)
    unid = ("uncomp", idx, uncomp_counter[0])
    uncomp_counter[0] += 1
    pdag.add_node(unid)
    node_order[unid] = _UNCOMP_ORDER_BASE + uncomp_counter[0] * _NODE_ORDER_STRIDE
    node_eqns[unid] = inv_eqns

    # Connect `unid` to the exact same Z-streaks on control inputs as `nid`, and add
    # anti-dependency edges ordering `unid` strictly *before* any later operation that
    # overwrites one of those control registers.
    ctrl_in_edges = [
        (u, tuple(data["roots"])) for u, _, data in pdag.in_edges(nid, data=True) if data.get("etype") == "Z"
    ]
    for c_node, c_roots in ctrl_in_edges:
        for r in c_roots:
            for streak_child in _get_streak_children(pdag, c_node, r):
                for cancel_node in _get_streak_children(pdag, streak_child, r):
                    _add_pdag_edge(pdag, unid, cancel_node, "ANTI", (r,))
        _add_pdag_edge(pdag, c_node, unid, "Z", c_roots)

    # Order `unid` strictly *after* all current readers/modifiers of its target temporaries.
    for r in target_roots:
        _append_target_after_streak(pdag, node_order, recent_node, term_counter, (r, unid, "TARGET"))
        recent_node[r] = unid
        streak_type[r] = "TARGET"


def _make_delete_qubits_eqn(qarr_var: Var, template_eqn: JaxprEqn) -> JaxprEqn:
    """Create a ``jasp.delete_qubits`` equation deallocating ``qarr_var``."""
    return JaxprEqn(
        primitive=delete_qubits_p,
        invars=[qarr_var, Var(aval=AbstractQuantumState())],
        outvars=[Var(aval=AbstractQuantumState())],
        params={},
        effects=set(),
        source_info=template_eqn.source_info,
        ctx=template_eqn.ctx,
    )


def _make_inverse_quantum_eqns(eqn: JaxprEqn, alloc_roots_of_eqn: set[Var]) -> list[JaxprEqn]:
    """Build the inverse quantum equation(s) (and deallocations) for a ``strict_qfree`` forward equation."""
    pname = eqn.primitive.name
    if pname == "jasp.create_qubits":
        return [_make_delete_qubits_eqn(eqn.outvars[0], eqn)]

    if pname in ("jit", "cond") and alloc_roots_of_eqn:
        # Redirect the allocating call to operate in-place on the existing temporary QubitArray(s),
        # invert the injected operation, and deallocate the uncomputed |0> QubitArray(s).
        inject_fn = _inject_pjit_eqn if pname == "jit" else _inject_cond_eqn
        injected_eqn = copy_jaxpr_eqn(eqn)
        ordered_allocs = [ov for ov in eqn.outvars[:-1] if ov in alloc_roots_of_eqn]
        for ov in reversed(ordered_allocs):
            injected_eqn = inject_fn(injected_eqn, ov)

        inv_e = copy_jaxpr_eqn(invert_eqn(injected_eqn))
        inv_e.outvars = [Var(aval=ov.aval) for ov in inv_e.outvars]
        del_eqns = [_make_delete_qubits_eqn(v, eqn) for v in ordered_allocs]
        return [inv_e, *del_eqns]

    inv_e = copy_jaxpr_eqn(invert_eqn(eqn))
    inv_e.outvars = [Var(aval=ov.aval) for ov in inv_e.outvars]
    return [inv_e]


def _linearize_scheduled_eqns(
    core,
    rec_eqns: Sequence[JaxprEqn],
    sorted_nodes: Sequence[object],
    node_eqns: dict[object, list[JaxprEqn]],
) -> tuple[list[JaxprEqn], Var]:
    """Interleave ready classical/view equations with scheduled quantum nodes and re-thread ``QuantumState``."""
    non_q_eqns = [eqn for eqn in rec_eqns if not has_quantum_state(eqn)]
    available_vars: set[Var] = set(core.constvars) | set(core.invars)
    emitted_non_q = [False] * len(non_q_eqns)
    final_eqns: list[JaxprEqn] = []
    cur_qst = core.invars[-1]

    def flush_ready_classical() -> None:
        progressed = True
        while progressed:
            progressed = False
            for i, c_eqn in enumerate(non_q_eqns):
                if not emitted_non_q[i] and all(isinstance(v, Literal) or v in available_vars for v in c_eqn.invars):
                    final_eqns.append(c_eqn)
                    available_vars.update(v for v in c_eqn.outvars if isinstance(v, Var))
                    emitted_non_q[i] = True
                    progressed = True

    flush_ready_classical()
    for nid in sorted_nodes:
        if nid not in node_eqns:
            continue
        for q_eqn in node_eqns[nid]:
            flush_ready_classical()
            q_copy = copy_jaxpr_eqn(q_eqn)
            q_copy.invars = [*q_copy.invars[:-1], cur_qst]
            next_qst = Var(aval=AbstractQuantumState())
            q_copy.outvars = [*q_copy.outvars[:-1], next_qst]
            cur_qst = next_qst
            final_eqns.append(q_copy)
            available_vars.update(v for v in q_copy.outvars if isinstance(v, Var))
    flush_ready_classical()
    return final_eqns, cur_qst


def _build_control_skipping_jaspr(res: Jaspr, temp_set: set[Var]) -> Jaspr | None:
    """Build ``res.ctrl_jaspr`` leaving temporary compute/uncompute equations uncontrolled (Theorem 3).

    Every quantum equation in ``res`` whose modified/allocated/deleted roots are non-empty and
    lie strictly inside ``temp_set`` is a ``strict_qfree`` forward/inverse pair on local ancillas.
    When ``ctrl = |0>``, all controlled main-effect equations become the identity $I$, so the
    uncontrolled temporary pairs cancel to $I$ directly—avoiding unnecessary multi-controlled
    gates and keeping Gidney's measurement-based uncomputation valid under quantum control.
    """
    ctrl_qubit_var = Var(aval=AbstractQubit())
    control_var_count[0] += 1

    roots_map: dict[Var, frozenset] = {v: frozenset([v]) for v in res.invars if is_quantum_var(v)}

    def get_roots(v: Var | Literal) -> frozenset:
        if isinstance(v, Literal):
            return frozenset()
        return roots_map.get(v, frozenset())

    controlled_eqns: list[JaxprEqn] = []
    try:
        for eqn in res.eqns:
            eff, out_r, _, _, del_r = classify_jaspr_eqn(eqn, get_roots)
            alloc_here: set[Var] = set()
            for ov, oroots in zip(eqn.outvars, out_r):
                resolved = frozenset(ov if x is FRESH_ROOT else x for x in oroots)
                if FRESH_ROOT in oroots:
                    alloc_here.add(ov)
                if resolved:
                    roots_map[ov] = resolved

            if not has_quantum_state(eqn) or eqn.primitive.name in (
                "jasp.create_qubits",
                "jasp.delete_qubits",
            ):
                controlled_eqns.append(eqn)
                continue

            targets = {r for r, kind in eff.items() if kind != "Z"} | alloc_here | del_r
            if targets and targets <= temp_set:
                # Pure temporary compute/uncompute equation: skip quantum control!
                controlled_eqns.append(eqn)
            elif eqn.primitive.name in ("jasp.quantum_gate", "jit", "while", "cond"):
                controlled_eqns.append(control_eqn(eqn, ctrl_qubit_var))
            elif eqn.primitive.name in ("measure", "jasp.measure"):
                return None
            else:
                controlled_eqns.append(eqn)
    except Exception:
        return None

    permeability = dict(res.permeability)
    permeability[ctrl_qubit_var] = True
    ctrl_res = Jaspr(
        permeability=permeability,
        isqfree=res.isqfree,
        constvars=list(res.constvars),
        invars=[ctrl_qubit_var, *res.invars],
        outvars=list(res.outvars),
        eqns=controlled_eqns,
        consts=list(res.consts),
        effects=res.effects,
        debug_info=res.debug_info,
    )
    ctrl_res.envs_flattened = True
    return ctrl_res


def _make_auto_uncompute_environment(fn_name: str = "auto_uncompute"):
    """Construct a ``QuantumEnvironment`` that runs :func:`jaspr_unqomp` upon Jasp flattening.

    Defined lazily so importing ``qrisp.jasp`` during package initialization does not trigger
    a circular import through ``qrisp.environments``.
    """
    from qrisp.environments.gate_wrap_environment import _bind_gate_wrap_pjit
    from qrisp.environments.quantum_environments import QuantumEnvironment

    class JaspAutoUncomputeEnvironment(QuantumEnvironment):
        """QuantumEnvironment that runs :func:`jaspr_unqomp` on its collected body upon Jasp flattening."""

        def __init__(self, name: str):
            super().__init__()
            self.fn_name = name
            self.return_tracers: list = []

        def set_return_value(self, result) -> None:
            from qrisp.jasp.tracing_logic.qaching import _qubit_leaves

            self.return_tracers = _qubit_leaves(result)

        def __exit__(self, exception_type, exception_value, traceback):
            from qrisp.jasp import TracingQuantumSession, check_for_tracing_mode

            if check_for_tracing_mode():
                if exception_value:
                    raise exception_value
                tr_qs = TracingQuantumSession.get_instance()
                tr_qs.qubit_cache = self.temp_qubit_cache
                tr_qs.abs_qst = self.bind(
                    *(self.return_tracers + [tr_qs.abs_qst]),
                    stage="exit",
                    type=str(type(self)).split(".")[-1][:-2],
                )[0]
                return
            super().__exit__(exception_type, exception_value, traceback)

        def jcompile(self, eqn: JaxprEqn, context_dic: dict) -> None:
            from qrisp.jasp import extract_invalues, insert_outvalues

            args = extract_invalues(eqn, context_dic)
            uncomp = jaspr_unqomp(eqn.params["jaspr"])
            res = _bind_gate_wrap_pjit(uncomp, args, self.fn_name)
            insert_outvalues(eqn, context_dic, res)

    return JaspAutoUncomputeEnvironment(fn_name)


def jasp_auto_uncompute(function, args, kwargs, recompute: bool = False):
    """Execute ``@auto_uncompute``-decorated ``function(*args, **kwargs)`` during Jasp tracing."""
    if recompute:
        raise NotImplementedError("auto_uncompute(recompute=True) is not supported in Jasp tracing mode.")

    if getattr(function, "_is_qached", False):
        from qrisp.jasp import get_last_equation

        res = function(*args, **kwargs)
        eqn = get_last_equation()
        eqn.params["jaxpr"] = jaspr_unqomp(eqn.params["jaxpr"])
        return res

    env = _make_auto_uncompute_environment(function.__name__)
    with env:
        res = function(*args, **kwargs)
        env.set_return_value(res)
    return res
