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

"""Tests for compositional Jaspr permeability/qfree analysis and @gate_wrap in Jasp (T-004)."""

from qrisp import (
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    conjugate,
    control,
    cp,
    custom_control,
    custom_inversion,
    cx,
    cz,
    gate_wrap,
    h,
    invert,
    lifted,
    mcp,
    mcx,
    measure,
    p,
    reset,
    rx,
    rz,
    swap,
    tag_state,
    x,
    z,
)
from qrisp.alg_primitives.arithmetic.jasp_arithmetic.jasp_fourier_adder import jasp_fourier_adder
from qrisp.alg_primitives.mcx_algs.gidney import jasp_gidney_mcx
from qrisp.jasp import (
    FRESH_ROOT,
    analyze_jaspr_effects,
    is_quantum_var,
    jaspify,
    make_jaspr,
    q_cond,
    qache,
)

EXPECTED_EQ_VAL = 3
EXPECTED_SAMPLE_VAL = 5


def _trace_sub_jaspr(fn, *arg_factories, scalar_args=()):
    """Trace ``fn`` on quantum arguments constructed inside tracing mode and return its flattened ``Jaspr``."""
    qached_fn = qache(fn)

    def outer(*s_args):
        q_args = [factory() for factory in arg_factories]
        qached_fn(*q_args, *s_args)

    outer_jaspr = make_jaspr(outer)(*scalar_args).flatten_environments()
    jit_eqns = [e for e in outer_jaspr.eqns if e.primitive.name == "jit" and e.params.get("name") == fn.__name__]
    return jit_eqns[0].params["jaxpr"].flatten_environments()


def _quantum_invar_effects(jaspr):
    """Return ``([effect_for_each_quantum_invar], summary)`` for a flattened ``Jaspr``."""
    flat = jaspr.flatten_environments()
    summary = analyze_jaspr_effects(flat)
    q_invars = [v for v in flat.invars if is_quantum_var(v)]
    return [summary.invar_effects.get(v, "Z") for v in q_invars], summary


def test_primitive_gate_effect_classification():
    """Verify effect classification of basis-permutation, diagonal-phase, non-qfree, and opaque primitives."""

    def perm_circuit(c, t1, t2):
        x(t1[0])
        cx(c[0], t1[0])
        swap(t1[0], t2[0])

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(perm_circuit, QuantumBool, QuantumBool, QuantumBool))
    assert effs == ["Z", "TARGET", "TARGET"]
    assert summary.is_qfree is True
    assert summary.has_diagonal_phase is False
    assert summary.strict_qfree is True

    def phase_circuit(a, b):
        z(a[0])
        p(0.5, a[0])
        rz(0.25, b[0])
        cz(a[0], b[0])
        cp(0.125, a[0], b[0])

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(phase_circuit, QuantumBool, QuantumBool))
    assert effs == ["Z", "Z"]
    assert summary.is_qfree is True
    assert summary.has_diagonal_phase is True
    assert summary.strict_qfree is False

    def non_qfree_circuit(a, b):
        h(a[0])
        rx(0.3, b[0])

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(non_qfree_circuit, QuantumBool, QuantumBool))
    assert effs == ["TARGET", "TARGET"]
    assert summary.is_qfree is False
    assert summary.strict_qfree is False

    def opaque_circuit(a, b):
        reset(a[0])
        return measure(b[0])

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(opaque_circuit, QuantumBool, QuantumBool))
    assert effs == ["OPAQUE", "OPAQUE"]
    assert summary.is_qfree is False
    assert summary.strict_qfree is False


def test_annotated_gidney_mcx_and_fourier_adder():
    """Verify @gate_wrap contracts on jasp_gidney_mcx (forward + inverse) and jasp_fourier_adder."""

    def run_gidney_pair(a, b, t1, t2):
        jasp_gidney_mcx(a[0], b[0], t1[0])
        with invert():
            jasp_gidney_mcx(a[0], b[0], t2[0])

    effs, summary = _quantum_invar_effects(
        _trace_sub_jaspr(run_gidney_pair, QuantumBool, QuantumBool, QuantumBool, QuantumBool)
    )
    assert effs == ["Z", "Z", "TARGET", "TARGET"]
    assert summary.strict_qfree is True

    def run_fourier_qq_and_cq(src, dst):
        jasp_fourier_adder(src, dst)
        jasp_fourier_adder(3, dst)

    effs, summary = _quantum_invar_effects(
        _trace_sub_jaspr(run_fourier_qq_and_cq, lambda: QuantumFloat(3), lambda: QuantumFloat(3))
    )
    assert effs == ["Z", "TARGET"]
    assert summary.strict_qfree is True


def test_gate_wrap_qache_closures_static_args_and_transforms():
    """Verify @gate_wrap on @qache functions with static args, closures, allocations, invert, and control."""

    @gate_wrap(permeability=[0], is_qfree=True, name="masked_synth_xor")
    @qache(static_argnums=(2,))
    def synth_xor_with_closure(src, dst, width):
        # Use H + CZ + H internally so structural analysis without @gate_wrap
        # would report is_qfree=False.
        for i in range(width):
            h(dst[i])
            cz(src[i], dst[i])
            h(dst[i])

    @lifted
    @qache
    def lifted_copy(src):
        out = QuantumFloat(src.size)
        for i in range(2):
            h(out[i])
            cz(src[i], out[i])
            h(out[i])
        return out

    @gate_wrap(permeability="full", is_qfree=True)
    @qache
    def full_perm_alloc(src):
        out = QuantumBool()
        cz(src[0], out[0])
        return out

    def main(ctrl_qb, src, dst, shift):
        @gate_wrap(permeability=[0], is_qfree=True)
        @qache
        def closed_over_helper(s, d):
            # Captures `shift` as a JAX closure invar ahead of explicit parameters `s`, `d`.
            p(shift * 0.0, d[0])
            h(d[0])
            cz(s[0], d[0])
            h(d[0])

        synth_xor_with_closure(src, dst, 2)
        with invert():
            synth_xor_with_closure(src, dst, 2)
        with control(ctrl_qb[0]):
            closed_over_helper(src, dst)
        copied = lifted_copy(src)
        diag_out = full_perm_alloc(src)
        return copied, diag_out

    jaspr = _trace_sub_jaspr(
        main,
        QuantumBool,
        lambda: QuantumFloat(2),
        lambda: QuantumFloat(2),
        scalar_args=(1,),
    )
    jit_names = [e.params.get("name") for e in jaspr.eqns if e.primitive.name == "jit"]
    assert "masked_synth_xor" in jit_names

    effs, summary = _quantum_invar_effects(jaspr)
    # ctrl_qb is Z-permeable, src is Z-permeable across all calls, dst is TARGET.
    assert effs == ["Z", "Z", "TARGET"]
    assert summary.strict_qfree is True
    assert summary.outvar_roots[0] == frozenset([FRESH_ROOT])
    assert summary.outvar_roots[-2] == frozenset([FRESH_ROOT])

    # Check output permeability recorded directly on the sub-Jasprs of lifted_copy vs full_perm_alloc.
    sub_by_name = {e.params["name"]: e.params["jaxpr"] for e in jaspr.eqns if e.primitive.name == "jit"}
    lifted_jaspr = sub_by_name["lifted_copy"]
    full_jaspr = sub_by_name["full_perm_alloc"]
    lifted_q_outs = [v for v in lifted_jaspr.outvars[:-1] if is_quantum_var(v)]
    full_q_outs = [v for v in full_jaspr.outvars[:-1] if is_quantum_var(v)]
    assert all(lifted_jaspr.permeability[v] is False for v in lifted_q_outs)
    assert all(full_jaspr.permeability[v] is True for v in full_q_outs)


def test_gate_wrap_non_qache_and_dict_key_safety():
    """Verify GateWrapEnvironment compilation for non-@qache functions, aliased args, and dict keys."""

    @gate_wrap(permeability=[0], is_qfree=True, name="plain_wrapped_op")
    def plain_op(a, b):
        h(b[0])
        cz(a[0], b[0])
        h(b[0])

    def normal_call(a, b):
        plain_op(a, b)

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(normal_call, QuantumBool, QuantumBool))
    assert effs == ["Z", "TARGET"]
    assert summary.strict_qfree is True

    # Passing the same register in both permeable slot 0 and non-permeable slot 1
    # must conservatively classify it as TARGET (not Z).
    def aliased_call(a):
        plain_op(a, a)

    aliased_effs, _ = _quantum_invar_effects(_trace_sub_jaspr(aliased_call, QuantumBool))
    assert aliased_effs == ["TARGET"]

    # tag_state is decorated with @gate_wrap and takes `{QuantumFloat: val}` as a dict;
    # tracing and running it must not sort QuantumFloat keys via `<`.
    @jaspify
    def run_tag_state():
        a = QuantumFloat(3)
        b = QuantumFloat(2)
        a[:] = EXPECTED_SAMPLE_VAL
        b[:] = 1
        tag_state({a: EXPECTED_SAMPLE_VAL, b: 1})
        return measure(a)

    assert int(run_tag_state()) == EXPECTED_SAMPLE_VAL


def test_gate_wrap_with_custom_inversion_and_custom_control():
    """Verify @gate_wrap propagates contracts onto @custom_inversion and @custom_control variants."""

    @gate_wrap(permeability=[0], is_qfree=True)
    @custom_inversion
    def custom_inv_xor(src, dst, inv=False):
        h(dst[0])
        cz(src[0], dst[0])
        h(dst[0])

    @gate_wrap(permeability=[0], is_qfree=True)
    @custom_control
    def custom_ctrl_xor(src, dst, ctrl=None):
        h(dst[0])
        if ctrl is None:
            cz(src[0], dst[0])
        else:
            mcp(3.141592653589793, [ctrl, src[0], dst[0]])
        h(dst[0])

    def main(c, src, dst):
        with invert():
            custom_inv_xor(src, dst)
        with control(c[0]):
            custom_ctrl_xor(src, dst)

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(main, QuantumBool, QuantumBool, QuantumBool))
    assert effs == ["Z", "Z", "TARGET"]
    assert summary.strict_qfree is True


def test_qfree_conjugation_inference_on_comparisons_and_balauca():
    """Verify automatic Qfree Conjugation inference on comparisons, Balauca MCX/MCP, and phase conjugators."""

    def cmp_lt_qq(a, b):
        return a < b

    effs, summary = _quantum_invar_effects(
        _trace_sub_jaspr(cmp_lt_qq, lambda: QuantumFloat(3), lambda: QuantumFloat(3))
    )
    assert effs == ["Z", "Z"]
    assert summary.strict_qfree is True
    assert summary.outvar_roots[0] == frozenset([FRESH_ROOT])

    def cmp_eq_cq(a):
        return a == EXPECTED_EQ_VAL

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(cmp_eq_cq, lambda: QuantumFloat(3)))
    assert effs == ["Z"]
    assert summary.strict_qfree is True

    def dynamic_balauca_mcx(ctrls, target):
        mcx(ctrls, target[0])

    effs, summary = _quantum_invar_effects(
        _trace_sub_jaspr(dynamic_balauca_mcx, lambda: QuantumVariable(4), QuantumBool)
    )
    assert effs == ["Z", "TARGET"]
    assert summary.strict_qfree is True

    def balauca_mcp_circuit(q):
        mcp(0.7, q)

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(balauca_mcp_circuit, lambda: QuantumVariable(4)))
    assert effs == ["Z"]
    assert summary.is_qfree is True
    assert summary.has_diagonal_phase is True
    assert summary.strict_qfree is False

    # A diagonal-phase conjugator V (`cp`) has its phases canceled in V^dagger U V,
    # so `with conjugate(V)(a): cx(a[0], b[0])` is strict_qfree!
    def phase_conjugator(a):
        z(a[0])
        cp(0.4, a[0], a[1])

    def phase_conjugated_cx(a, b):
        with conjugate(phase_conjugator)(a):
            cx(a[0], b[0])

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(phase_conjugated_cx, lambda: QuantumFloat(2), QuantumBool))
    assert effs == ["Z", "TARGET"]
    assert summary.strict_qfree is True


def test_root_aliasing_and_conjugation_alias_soundness():
    """Verify outvar_roots across views/cond and reject unsound aliased Qfree Conjugation."""

    def view_and_cond_circuit(a, b, flag):
        sliced = a[:1]
        fused = sliced + b.reg
        q_cond(flag, lambda x: z(x[0]), lambda x: None, fused)
        return sliced, fused

    jaspr = _trace_sub_jaspr(
        view_and_cond_circuit,
        lambda: QuantumFloat(2),
        QuantumBool,
        scalar_args=(True,),
    )
    summary = analyze_jaspr_effects(jaspr)
    q_invars = [v for v in jaspr.invars if is_quantum_var(v)]
    a_var, b_var = q_invars[0], q_invars[1]
    assert summary.outvar_roots[0] == frozenset([a_var])
    assert summary.outvar_roots[1] == frozenset([a_var, b_var])

    # Soundness negative test:
    # Let fused = a.reg + b.reg and V(reg) = cx(reg[0], reg[1]).
    # Conjugating U = x(a[0]) by V(fused) realizes X_{a[0]} X_{b_0} (since U is NOT
    # Z-permeable on the underlying caller root `a` touched by `fused`).
    # Therefore `b` MUST be classified as "TARGET", NOT "Z"!
    def cx_pair(reg):
        cx(reg[0], reg[1])

    def unsound_aliased_conjugation(a, b):
        fused = a.reg + b.reg
        with conjugate(cx_pair)(fused):
            x(a[0])

    effs, summary = _quantum_invar_effects(_trace_sub_jaspr(unsound_aliased_conjugation, QuantumBool, QuantumBool))
    assert effs == ["TARGET", "TARGET"]
    assert summary.strict_qfree is True
