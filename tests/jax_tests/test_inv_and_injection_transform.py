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

"""Tests invert_jaspr on sub-jit/cond allocations and injection_transform variant/branch handling."""

import pytest
from jax.extend.core import Var

from qrisp import (
    QuantumBool,
    QuantumFloat,
    control,
    cx,
    h,
    invert,
    measure,
    p,
    q_cond,
    q_while_loop,
    rx,
    x,
)
from qrisp.jasp import (
    AbstractQubitArray,
    DynamicQubitArray,
    boolean_simulation,
    injection_transform,
    jaspify,
    jrange,
    make_jaspr,
    qache,
    terminal_sampling,
)


def test_invert_sub_jit_alloc_and_delete():
    """Inverting a Jaspr that allocates an ancilla via a @qache call and deletes it must succeed."""
    threshold = 3

    @qache
    def tagged_phase_step(qf, theta):
        flag = qf < threshold
        p(theta, flag[0])
        with invert():
            (flag << (lambda v: v < threshold))(qf)
        flag.delete()

    @terminal_sampling
    def cancel_in_superposition(theta):
        qf = QuantumFloat(3)
        h(qf)
        tagged_phase_step(qf, theta)
        with invert():
            tagged_phase_step(qf, theta)
        h(qf)
        return qf

    assert cancel_in_superposition(0.8) == {0.0: pytest.approx(1.0, abs=1e-6)}

    @boolean_simulation
    def bool_invert_flip(val):
        qf = QuantumFloat(3)
        out = QuantumBool()
        qf[:] = val

        @qache
        def conditional_flip(reg, target):
            flag = reg < threshold
            cx(flag[0], target[0])
            with invert():
                (flag << (lambda v: v < threshold))(reg)
            flag.delete()

        with invert():
            conditional_flip(qf, out)
        return measure(qf), measure(out)

    for val in range(8):
        assert bool_invert_flip(val) == (val, val < threshold)


def test_invert_chained_dynamic_quantum_float_allocations():
    """Chained @qache allocations with dynamic sizes and QuantumFloat exponents invert cleanly."""
    upper_bound = 5

    @qache
    def make_shifted(qf):
        return qf + 2

    @qache
    def phase_window(qf, theta):
        shifted = make_shifted(qf)
        in_range = shifted < upper_bound
        p(theta, in_range[0])
        with invert():
            (in_range << (lambda s: s < upper_bound))(shifted)
        in_range.delete()
        with invert():
            (shifted << make_shifted)(qf)
        shifted.delete()

    @terminal_sampling
    def run_controlled_cancel(n, theta):
        ctrl = QuantumBool()
        ctrl.flip()
        qf = QuantumFloat(n)
        h(qf)
        phase_window(qf, theta)
        with control(ctrl[0]):
            with invert():
                phase_window(qf, theta)
        h(qf)
        return qf

    assert run_controlled_cancel(3, 1.1) == {0.0: pytest.approx(1.0, abs=1e-6)}
    assert run_controlled_cancel(4, 0.7) == {0.0: pytest.approx(1.0, abs=1e-6)}


def test_invert_returned_sub_jit_allocation_and_injection_commutation():
    """Inverting an out-of-place Jaspr with a @qache allocation commutes with injection_transform."""

    @qache
    def alloc_and_flip(n):
        qv = QuantumFloat(n)
        x(qv[0])
        return qv

    def out_of_place_prep(n):
        qv = alloc_and_flip(n)
        rx(0.6, qv[0])
        return qv

    fwd_jaspr = make_jaspr(out_of_place_prep)(3)
    inv_then_inj = injection_transform(fwd_jaspr.inverse(), fwd_jaspr.inverse().outvars[0])
    inj_then_inv = injection_transform(fwd_jaspr, fwd_jaspr.outvars[0]).inverse()

    def check_roundtrip(uncomp_jaspr):
        @terminal_sampling
        def prog():
            qv = QuantumFloat(3)
            (qv << out_of_place_prep)(3)
            uncomp_jaspr.embedd(qv.reg.tracer, 3, inline=True)
            return qv

        return prog()

    assert check_roundtrip(inv_then_inj) == {0.0: pytest.approx(1.0, abs=1e-6)}
    assert check_roundtrip(inj_then_inv) == {0.0: pytest.approx(1.0, abs=1e-6)}


def test_invert_jrange_loop_with_sub_jit_allocation():
    """Inverting a jrange loop whose body allocates and deletes a @qache QuantumBool must succeed."""

    def apply_loop_phases(qf, k, phi):
        for i in jrange(1, k):
            flag = qf == i
            p(phi * i, flag[0])
            with invert():
                (flag << (lambda v, idx: v == idx))(qf, i)
            flag.delete()

    @terminal_sampling
    def cancel_loop():
        qf = QuantumFloat(3)
        h(qf)
        apply_loop_phases(qf, 5, 0.35)
        with invert():
            apply_loop_phases(qf, 5, 0.35)
        h(qf)
        return qf

    assert cancel_loop() == {0.0: pytest.approx(1.0, abs=1e-6)}


def test_injection_transform_nested_qache_and_mlir():
    """Injecting through nested @qache calls keeps pjit sharding/layout metadata valid for jaspify and MLIR."""

    @qache
    def inner_alloc(a):
        res = QuantumFloat(a.size)
        cx(a[0], res[0])
        return res

    @qache
    def outer_alloc(a):
        res = inner_alloc(a)
        x(res[1])
        return res

    def main():
        a = QuantumFloat(3)
        x(a[0])
        target = QuantumFloat(3)
        (target << outer_alloc)(a)
        return measure(target)

    jaspr = make_jaspr(main)()
    mlir_module = jaspr.to_mlir()
    assert mlir_module is not None
    expected_target = 3
    assert int(jaspify(main)()) == expected_target


def test_injection_transform_and_inversion_across_q_cond():
    """injection_transform and invert_jaspr must handle QubitArrays allocated across q_cond branches."""

    def branch_add_one(qf):
        return qf + 1

    def branch_add_three(qf):
        return qf + 3

    def cond_alloc(pred, qf):
        return q_cond(pred, branch_add_one, branch_add_three, qf)

    @boolean_simulation
    def redirect_and_invert_cond(pred, val):
        qf = QuantumFloat(4)
        qf[:] = val
        out = QuantumBool()

        def body(p_flag, reg, target):
            tmp = cond_alloc(p_flag, reg)
            cx(tmp[0], target[0])
            with invert():
                (tmp << cond_alloc)(p_flag, reg)
            tmp.delete()

        with invert():
            body(pred, qf, out)
        return measure(qf), measure(out)

    # Even val (2): True branch -> 2 + 1 = 3 (LSB 1); False branch -> 2 + 3 = 5 (LSB 1)
    # Odd val (1): True branch -> 1 + 1 = 2 (LSB 0)
    assert redirect_and_invert_cond(True, 2) == (2, True)
    assert redirect_and_invert_cond(True, 1) == (1, False)
    assert redirect_and_invert_cond(False, 2) == (2, True)


def test_jaspr_copy_and_injection_preserve_variants():
    """Jaspr.copy and injection_transform must preserve mutual inv_jaspr and ctrl_jaspr variants."""

    def make_bit(a):
        b = QuantumBool()
        cx(a[0], b[0])
        return b

    base_jaspr = make_jaspr(lambda: make_bit(QuantumBool()))()

    # Build an explicitly out-of-place Jaspr taking `a_qa` and returning `b_qa`.
    def raw_make_bit(a_qa):
        a_dqa = DynamicQubitArray(a_qa)
        b = QuantumBool()
        cx(a_dqa[0], b[0])
        return b.reg.tracer

    _ = base_jaspr
    oop_jaspr = make_jaspr(raw_make_bit)(AbstractQubitArray())
    oop_inv = oop_jaspr.inverse()
    oop_ctrl = oop_jaspr.control(1)
    oop_jaspr.inv_jaspr = oop_inv
    oop_inv.inv_jaspr = oop_jaspr
    oop_jaspr.ctrl_jaspr = oop_ctrl

    # 1. Jaspr.copy must preserve mutual inv_jaspr cycle and ctrl_jaspr without RecursionError.
    copied = oop_jaspr.copy()
    assert copied.inv_jaspr is not None
    assert copied.inv_jaspr is not oop_inv
    assert copied.inv_jaspr.inv_jaspr is copied
    assert copied.ctrl_jaspr is not None

    # 2. injection_transform must transform both ctrl_jaspr (keeping ctrl_qb at invars[0]) and inv_jaspr.
    injected = injection_transform(oop_jaspr, oop_jaspr.outvars[0])
    assert injected.inv_jaspr is not None
    assert injected.inv_jaspr.inv_jaspr is injected
    assert injected.ctrl_jaspr is not None
    assert len(injected.ctrl_jaspr.invars) == len(injected.invars) + 1
    assert len(injected.ctrl_jaspr.outvars) == len(injected.outvars)

    def run_injected_variants(ctrl_on):
        @jaspify
        def prog():
            c = QuantumBool()
            if ctrl_on:
                c.flip()
            a = QuantumBool()
            a.flip()
            target = QuantumBool()
            injected.ctrl_jaspr.embedd(c[0], target.reg.tracer, a.reg.tracer, inline=True)
            val_after_ctrl = measure(target)
            if ctrl_on:
                injected.inv_jaspr.embedd(target.reg.tracer, a.reg.tracer, inline=True)
            return val_after_ctrl, measure(target)

        return prog()

    assert run_injected_variants(False) == (False, False)
    assert run_injected_variants(True) == (True, False)


def test_injection_transform_rejects_invalid_origins():
    """injection_transform must raise descriptive errors for non-output, pass-through, slice, fuse, and while."""
    # 1. Unknown Var not in outvars & pass-through input QubitArray
    passthrough_jaspr = make_jaspr(lambda qa: qa)(AbstractQubitArray())
    with pytest.raises(ValueError, match="not an output variable"):
        injection_transform(passthrough_jaspr, Var(aval=AbstractQubitArray()))
    with pytest.raises(ValueError, match="already an input parameter"):
        injection_transform(passthrough_jaspr, passthrough_jaspr.outvars[0])

    # 2. Sliced QubitArray
    def sliced_out():
        qv = QuantumFloat(4)
        return qv.reg[:2].tracer

    sliced_jaspr = make_jaspr(sliced_out)()
    with pytest.raises(Exception, match="sliced qubit array"):
        injection_transform(sliced_jaspr, sliced_jaspr.outvars[0])

    # 3. Fused QubitArray
    def fused_out():
        a = QuantumBool()
        b = QuantumBool()
        return (a.reg + b.reg).tracer

    fused_jaspr = make_jaspr(fused_out)()
    with pytest.raises(Exception, match="fused qubit array"):
        injection_transform(fused_jaspr, fused_jaspr.outvars[0])

    # 4. Loop-carried QubitArray
    max_iters = 2

    def while_out():
        init_qa = QuantumBool().reg

        def cond_fn(state):
            idx, _ = state
            return idx < max_iters

        def body_fn(state):
            idx, acc = state
            extra = QuantumBool().reg
            return idx + 1, acc + extra

        _, final_reg = q_while_loop(cond_fn, body_fn, (0, init_qa))
        return final_reg.tracer

    while_jaspr = make_jaspr(while_out)()
    with pytest.raises(Exception, match="loop-carried qubit array"):
        injection_transform(while_jaspr, while_jaspr.outvars[0])
