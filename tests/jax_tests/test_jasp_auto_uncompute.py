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

"""Comprehensive unit and integration tests for @auto_uncompute in Jasp (T-005 through T-012)."""

import jax.numpy as jnp
import pytest
from qrisp.grover import grovers_alg

from qrisp import (
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    UncomputationError,
    auto_uncompute,
    conjugate,
    control,
    cx,
    cz,
    gate_wrap,
    h,
    invert,
    mcx,
    measure,
    p,
    rx,
    z,
)
from qrisp.jasp import (
    TracingModeError,
    boolean_simulation,
    jaspify,
    jrange,
    make_jaspr,
    q_cond,
    q_while_loop,
    qache,
    terminal_sampling,
)

PROB_TOL = 1e-3
QUARTER_PROB = 0.25
HALF_PROB = 0.5
THRESH_2 = 2
THRESH_3 = 3
THRESH_4 = 4
THRESH_5 = 5
THRESH_6 = 6
THRESH_7 = 7
EXPECTED_FINAL_QUBITS_4BIT = 4
EXPECTED_STEP_VAL_2 = 5
EXPECTED_STEP_VAL_3 = 6
KNAPSACK_WINNER_1 = 12
KNAPSACK_WINNER_2 = 9
PEAK_QUBITS_CLEAN_MAX = 30


def test_compound_predicates_and_kept_return_values():
    """T-005: Verify compound expressions and functions returning kept QuantumVariables."""

    @auto_uncompute
    def multi_clause_oracle(qf):
        flag = (qf < THRESH_3) | (qf == THRESH_7)
        z(flag)

    @terminal_sampling
    def grover_one_step(n):
        qf = QuantumFloat(n)
        grovers_alg(qf, multi_clause_oracle, iterations=1)
        return qf

    res = grover_one_step(4)
    for target_state in (0.0, 1.0, 2.0, 7.0):
        assert abs(res.get(target_state, 0.0) - QUARTER_PROB) < PROB_TOL

    @auto_uncompute
    def in_shifted_window(qf):
        shifted = qf + 1
        low_ok = shifted >= THRESH_2
        high_ok = shifted < THRESH_5
        return low_ok & high_ok

    @boolean_simulation
    def eval_window(val):
        qf = QuantumFloat(4)
        qf[:] = val
        out = in_shifted_window(qf)
        return measure(qf), measure(out)

    for v in range(8):
        got_qf, got_in = eval_window(v)
        assert int(got_qf) == v
        assert bool(got_in) == (THRESH_2 <= (v + 1) < THRESH_5)


def test_pre_update_and_post_use_inplace_mutation():
    """T-006: Preserve in-place updates before temporary creation and uncompute before post-use updates."""

    @auto_uncompute
    def conditional_step(qf, was_small):
        qf += 1
        flag = qf < THRESH_4
        cx(flag, was_small)
        qf += 2

    @boolean_simulation
    def run_step(val):
        qf = QuantumFloat(4)
        qf[:] = val
        out_flag = QuantumBool()
        conditional_step(qf, out_flag)
        return measure(qf), measure(out_flag)

    got_qf_2, got_flag_2 = run_step(2)
    assert (int(got_qf_2), bool(got_flag_2)) == (EXPECTED_STEP_VAL_2, True)

    got_qf_3, got_flag_3 = run_step(3)
    assert (int(got_qf_3), bool(got_flag_3)) == (EXPECTED_STEP_VAL_3, False)

    @auto_uncompute
    def phase_after_increment(qf):
        qf += 1
        flag = qf == EXPECTED_STEP_VAL_2
        z(flag)

    @terminal_sampling
    def jasp_superposition():
        qf = QuantumFloat(3)
        qf[:] = 4
        h(qf[0])
        phase_after_increment(qf)
        qf -= 1
        h(qf[0])
        return qf

    qf_static = QuantumFloat(3)
    qf_static[:] = 4
    h(qf_static[0])
    phase_after_increment(qf_static)
    qf_static -= 1
    h(qf_static[0])
    static_meas = qf_static.get_measurement()

    jasp_meas = jasp_superposition()
    for k, prob in static_meas.items():
        assert abs(jasp_meas.get(float(k), 0.0) - prob) < PROB_TOL


def test_interleaved_temporaries_nested_calls_and_qache_orders():
    """T-007: Interleaved temporary computations, nested @auto_uncompute, @qache, invert, and conjugate."""

    @auto_uncompute
    def interleaved_tags(qf):
        f1 = qf < THRESH_2
        z(f1)
        f2 = qf == THRESH_3
        z(f2)

    @auto_uncompute
    @qache
    def inner_window_qached(qf):
        return (qf > 1) & (qf < THRESH_6)

    @qache
    @auto_uncompute
    def outer_qached_auto(qf, out):
        interleaved_tags(qf)
        cand = inner_window_qached(qf)
        cx(cand, out)

    @terminal_sampling
    def run_composed():
        qf = QuantumFloat(3)
        out = QuantumBool()
        h(qf)
        outer_qached_auto(qf, out)
        with invert():
            outer_qached_auto(qf, out)
        h(qf)
        return qf, out

    res = run_composed()
    assert abs(res.get((0.0, False), 0.0) - 1.0) < PROB_TOL

    @auto_uncompute
    def flip_if_in_window(qf, out):
        cand = inner_window_qached(qf)
        cx(cand, out)

    @jaspify
    def run_conjugated(val):
        qf = QuantumFloat(3)
        out = QuantumBool()
        tag = QuantumBool()
        qf[:] = val
        with conjugate(flip_if_in_window)(qf, out):
            cx(out, tag)
        return measure(qf), measure(out), measure(tag)

    assert run_conjugated(3) == (3, False, True)
    assert run_conjugated(7) == (7, False, False)


def test_jrange_q_cond_and_dynamic_register_sizes():
    """T-008: Verify iteration-local jrange temporaries, q_cond temporaries, and dynamic QuantumFloat(n)."""

    @auto_uncompute
    def harmonic_and_branch_oracle(qf, k, use_upper):
        for i in jrange(1, k):
            match = qf == i
            with control(match):
                p(0.5, qf[0])

        def upper_branch(reg):
            hi = reg >= THRESH_4
            z(hi)

        def lower_branch(reg):
            lo = reg < THRESH_2
            z(lo)

        q_cond(use_upper, upper_branch, lower_branch, qf)

    def kernel(n, k, use_upper):
        qf = QuantumFloat(n)
        h(qf)
        harmonic_and_branch_oracle(qf, k, use_upper)
        with invert():
            harmonic_and_branch_oracle(qf, k, use_upper)
        h(qf)
        return measure(qf)

    jaspr = make_jaspr(kernel)(4, 5, True)
    qb_profile = jaspr.num_qubits(4, 5, True, meas_behavior="0")
    assert qb_profile["finally_allocated"] == EXPECTED_FINAL_QUBITS_4BIT
    assert int(jaspify(kernel)(4, 5, True)) == 0
    assert int(jaspify(kernel)(5, 6, False)) == 0


def test_control_skipping_with_gidney_uncomputation_in_superposition():
    """T-009: Verify quantum control over @auto_uncompute skips Gidney temporary uncomputation coherently."""

    @auto_uncompute
    def is_valid_candidate(qf):
        return (qf > 1) & (qf < THRESH_6)

    @auto_uncompute
    def tag_if_small(qf, target):
        flag = qf < THRESH_3
        cx(flag, target)

    @auto_uncompute
    def internal_controlled_tag(qf, ctrl, target):
        with control(ctrl):
            cand = is_valid_candidate(qf)
            cx(cand, target)

    @terminal_sampling
    def test_superposition_ctrl():
        ctrl = QuantumBool()
        qf = QuantumFloat(3)
        target = QuantumBool()
        h(ctrl)
        qf[:] = 2
        with control(ctrl):
            tag_if_small(qf, target)
        cx(ctrl, target)
        h(ctrl)
        return ctrl, qf, target

    res = test_superposition_ctrl()
    assert abs(res.get((False, 2.0, False), 0.0) - 1.0) < PROB_TOL

    @terminal_sampling
    def test_internal_ctrl_superposition():
        ctrl = QuantumBool()
        qf = QuantumFloat(3)
        target = QuantumBool()
        h(ctrl)
        qf[:] = 4
        internal_controlled_tag(qf, ctrl, target)
        return ctrl, target

    res_int = test_internal_ctrl_superposition()
    assert abs(res_int.get((False, False), 0.0) - HALF_PROB) < PROB_TOL
    assert abs(res_int.get((True, True), 0.0) - HALF_PROB) < PROB_TOL


def test_negative_non_qfree_and_unannotated_subroutine_rejected():
    """T-010: Reject non-qfree operations on unreturned temporaries; accept returned or @gate_wrap-annotated."""

    @auto_uncompute
    def broken_bell(target):
        anc = QuantumBool()
        h(anc)
        cx(anc, target)

    def bad_main_1():
        t = QuantumBool()
        broken_bell(t)
        return measure(t)

    with pytest.raises(UncomputationError, match="non-qfree"):
        make_jaspr(bad_main_1)().flatten_environments()

    @auto_uncompute
    def returned_bell(target):
        anc = QuantumBool()
        h(anc)
        cx(anc, target)
        return anc

    @terminal_sampling
    def good_returned_bell():
        t = QuantumBool()
        _ = returned_bell(t)
        return t

    bell_res = good_returned_bell()
    assert abs(bell_res.get(False, 0.0) - HALF_PROB) < PROB_TOL
    assert abs(bell_res.get(True, 0.0) - HALF_PROB) < PROB_TOL

    @qache
    def unmarked_cz_via_h(a, target):
        h(target)
        cz(a, target)
        h(target)

    @auto_uncompute
    def bad_caller(a, out):
        tmp = QuantumBool()
        unmarked_cz_via_h(a, tmp)
        cx(tmp, out)

    def bad_main_2():
        a = QuantumBool()
        out = QuantumBool()
        bad_caller(a, out)
        return measure(out)

    with pytest.raises(UncomputationError, match="non-qfree"):
        make_jaspr(bad_main_2)().flatten_environments()

    @gate_wrap(permeability=[0], is_qfree=True)
    @qache
    def annotated_cz_via_h(a, target):
        h(target)
        cz(a, target)
        h(target)

    @auto_uncompute
    def good_caller(a, out):
        tmp = QuantumBool()
        annotated_cz_via_h(a, tmp)
        cx(tmp, out)

    @jaspify
    def good_main_2(val):
        a = QuantumBool()
        out = QuantumBool()
        a[:] = val
        good_caller(a, out)
        return measure(a), measure(out)

    assert good_main_2(True) == (True, True)
    assert good_main_2(False) == (False, False)


def test_negative_cyclic_dependency_rejected():
    """T-011: Commute independent disjoint updates, and reject true cyclic dependencies on modified inputs."""

    # Disjoint update `qf += 1` before `cx(flag, target)` commutes cleanly in the Permeability DAG:
    @auto_uncompute
    def commuted_disjoint_update(qf, target):
        flag = qf < THRESH_3
        qf += 1
        cx(flag, target)

    @boolean_simulation
    def run_commuted(val):
        qf = QuantumFloat(3)
        target = QuantumBool()
        qf[:] = val
        commuted_disjoint_update(qf, target)
        return measure(qf), measure(target)

    assert run_commuted(2) == (3, True)
    assert run_commuted(3) == (4, False)

    # True physical cycle: downstream gate uses BOTH `flag` (old `qf`) and `qf[0]` (new `qf += 1`):
    @auto_uncompute
    def broken_order(qf, target):
        flag = qf < THRESH_3
        qf += 1
        mcx([flag[0], qf[0]], target[0])

    def bad_cycle_main():
        qf = QuantumFloat(3)
        t = QuantumBool()
        broken_order(qf, t)
        return measure(t)

    with pytest.raises(UncomputationError, match="Cyclic dependency"):
        make_jaspr(bad_cycle_main)().flatten_environments()


def test_negative_dynamic_same_register_and_imperative_boundaries():
    """T-012: Reject dynamic same-register read/write aliasing, escaping loop allocs, and imperative calls."""

    @auto_uncompute
    def dynamic_same_register(qv, idx, beta):
        flag = QuantumBool()
        cx(qv[0], flag[0])
        with control(flag):
            rx(beta, qv[idx])

    def bad_alias_main(idx):
        qv = QuantumVariable(3)
        dynamic_same_register(qv, idx, 0.5)
        return measure(qv)

    with pytest.raises(UncomputationError, match="Cyclic dependency"):
        make_jaspr(bad_alias_main)(1).flatten_environments()

    @auto_uncompute
    def escaping_while_temp(qf):
        init_tmp = QuantumBool()

        def cond_fn(state):
            i, _ = state
            return i < THRESH_2

        def body_fn(state):
            i, prev_qbl = state
            prev_qbl.delete()
            next_qbl = qf < THRESH_3
            return i + 1, next_qbl

        _, leaked = q_while_loop(cond_fn, body_fn, (0, init_tmp))
        z(leaked)

    def bad_while_main():
        qf = QuantumFloat(3)
        escaping_while_temp(qf)
        return measure(qf)

    with pytest.raises(UncomputationError):
        make_jaspr(bad_while_main)().flatten_environments()

    def imperative_uncomp():
        qf = QuantumFloat(3)
        flag = qf < THRESH_3
        flag.uncompute()
        return measure(qf)

    with pytest.raises(TracingModeError):
        make_jaspr(imperative_uncomp)()

    @auto_uncompute(recompute=True)
    def recompute_fn(qf):
        flag = qf < THRESH_3
        z(flag)

    def call_recompute():
        qf = QuantumFloat(3)
        recompute_fn(qf)
        return measure(qf)

    with pytest.raises(NotImplementedError, match="recompute=True"):
        make_jaspr(call_recompute)()


def test_knapsack_exact_grover_showcase_and_qubit_recycling():
    """End-to-end showcase: compile-once JAX-parameterized 0-1 Knapsack solver with Exact Grover."""

    def weighted_sum(selection, coeffs, acc_bits=5):
        total = QuantumFloat(acc_bits)
        for i in jrange(selection.size):
            with control(selection[i]):
                total += coeffs[i]
        return total

    def has_conflict(selection, idx_a, idx_b):
        both = QuantumBool()
        mcx([selection[idx_a], selection[idx_b]], both[0])
        return both

    @auto_uncompute
    def knapsack_oracle(selection, problem_data, conflict_pair, phase=jnp.pi):
        weights, values, max_weight, min_value = problem_data
        total_weight = weighted_sum(selection, weights)
        total_value = weighted_sum(selection, values)
        within_budget = total_weight <= max_weight
        meets_target = total_value >= min_value
        no_conflict = ~has_conflict(selection, conflict_pair[0], conflict_pair[1])
        feasible = within_budget & meets_target & no_conflict
        p(phase, feasible)

    @terminal_sampling
    def solve_knapsack(weights, values, max_weight, min_value, conflict_pair):
        selection = QuantumVariable(4)
        grovers_alg(
            selection,
            knapsack_oracle,
            kwargs={
                "problem_data": (weights, values, max_weight, min_value),
                "conflict_pair": conflict_pair,
            },
            winner_state_amount=1,
            exact=True,
        )
        return selection

    w1 = jnp.array([3, 4, 5, 2])
    v1 = jnp.array([4, 5, 8, 4])
    c1 = jnp.array([0, 2])
    res_1 = solve_knapsack(w1, v1, 7, 10, c1)
    assert abs(res_1.get(KNAPSACK_WINNER_1, 0.0) - 1.0) < PROB_TOL

    w2 = jnp.array([2, 6, 3, 4])
    v2 = jnp.array([5, 9, 6, 7])
    c2 = jnp.array([2, 3])
    res_2 = solve_knapsack(w2, v2, 6, 12, c2)
    assert abs(res_2.get(KNAPSACK_WINNER_2, 0.0) - 1.0) < PROB_TOL

    def grover_3iter_kernel(weights, values, max_weight, min_value, conflict_pair):
        selection = QuantumVariable(4)
        grovers_alg(
            selection,
            knapsack_oracle,
            kwargs={
                "problem_data": (weights, values, max_weight, min_value),
                "conflict_pair": conflict_pair,
            },
            iterations=3,
        )
        return measure(selection)

    jaspr = make_jaspr(grover_3iter_kernel)(w2, v2, 6, 12, c2)
    profile = jaspr.num_qubits(w2, v2, 6, 12, c2, meas_behavior="0")
    assert profile["finally_allocated"] == EXPECTED_FINAL_QUBITS_4BIT
    assert profile["peak_allocations"] <= PEAK_QUBITS_CLEAN_MAX
