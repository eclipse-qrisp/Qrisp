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

"""Tests the conjugate() environment for base, controlled, and inverted conjugation in Jasp."""

import jax.numpy as jnp
import numpy as np
import pytest

from qrisp import (
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    conjugate,
    control,
    count_ops,
    custom_inversion,
    cx,
    depth,
    gidney_adder,
    h,
    invert,
    measure,
    num_qubits,
    p,
    rx,
    x,
    y,
    z,
)
from qrisp.jasp import VariantBindingError, boolean_simulation, jaspify, make_jaspr, terminal_sampling


def test_conjugation_env():
    """Verify basic nested conjugation and multi-controlled conjugation CNOT count."""

    def conj_test_0():
        qv = QuantumFloat(3)

        with conjugate(h)(qv[0]):
            with conjugate(h)(qv[1]):
                with conjugate(h)(qv[2]):
                    z(qv[0])
                    z(qv[1])
                    z(qv[2])

        return measure(qv)

    jaspr = make_jaspr(conj_test_0)()
    assert jaspr() == 7

    def conj_test_1():
        qv = QuantumFloat(2)
        a = QuantumVariable(3)

        def conjugator(qv):
            h(qv[0])
            y(qv[1])

        with control([a[0], a[1], a[2]]):
            with conjugate(conjugator)(qv):
                z(qv[0])

    jaspr = make_jaspr(conj_test_1)()
    assert jaspr.to_qc().cnot_count() == 29


def test_conjugator_traced_once():
    """A conjugator Python function must only be traced once per level (O(1), not 2^d)."""
    calls = {"leaf": 0, "mid": 0, "outer": 0}

    def leaf_conj(qv):
        calls["leaf"] += 1
        h(qv[0])

    def mid_conj(qv):
        calls["mid"] += 1
        with conjugate(leaf_conj)(qv):
            p(0.25, qv[0])

    def outer_conj(qv):
        calls["outer"] += 1
        with conjugate(mid_conj)(qv):
            cx(qv[0], qv[1])

    def main():
        qv = QuantumFloat(2)
        with conjugate(outer_conj)(qv):
            z(qv[1])
        return measure(qv)

    _ = make_jaspr(main)()
    assert calls == {"outer": 1, "mid": 1, "leaf": 1}


@pytest.mark.parametrize("ctrl_outer", [True, False])
@pytest.mark.parametrize("ctrl_active", [False, True])
def test_inverted_and_controlled_conjugation(ctrl_outer, ctrl_active):
    """Inverting and/or controlling a conjugation must invert/control only the center body."""

    def conj_v(qv):
        rx(0.7, qv[0])
        cx(qv[0], qv[1])

    @terminal_sampling
    def run_conjugated(theta):
        ctrl_qb = QuantumBool()
        if ctrl_active:
            ctrl_qb.flip()
        qv = QuantumFloat(2)
        h(qv[0])

        if ctrl_outer:
            with control(ctrl_qb[0]):
                with invert():
                    with conjugate(conj_v)(qv):
                        p(theta, qv[1])
        else:
            with invert():
                with control(ctrl_qb[0]):
                    with conjugate(conj_v)(qv):
                        p(theta, qv[1])
        h(qv[0])
        return qv

    @terminal_sampling
    def run_reference(theta):
        qv = QuantumFloat(2)
        h(qv[0])
        if ctrl_active:
            conj_v(qv)
            p(-theta, qv[1])
            with invert():
                conj_v(qv)
        h(qv[0])
        return qv

    got = run_conjugated(0.9)
    expected = run_reference(0.9)
    for state in set(got) | set(expected):
        assert got.get(state, 0.0) == pytest.approx(expected.get(state, 0.0), abs=1e-6)


def test_conjugation_with_gidney_adder_under_control_and_invert():
    """Conjugating by gidney_adder (measurement-based inverse) works under both control and invert."""

    def inv_adder(a, b):
        with invert():
            gidney_adder(a, b)

    threshold = 3

    @jaspify
    def controlled_lt_like(c_val, val):
        ctrl_qb = QuantumBool()
        if_val = QuantumFloat(3)
        anc = QuantumBool()
        out = QuantumBool()
        ctrl_qb[:] = c_val
        if_val[:] = val

        with control(ctrl_qb[0]):
            with invert():
                with conjugate(inv_adder, allocation_management=False)(threshold, if_val.reg + anc.reg):
                    cx(anc[0], out[0])

        anc.delete()
        return measure(if_val), measure(out)

    for val in range(8):
        assert controlled_lt_like(0, val) == (val, False)
        assert controlled_lt_like(1, val) == (val, val < threshold)


def test_as_binding_and_escaping_outputs():
    """Values returned by the conjugator (`as`) and computed in the body must route cleanly."""

    def permute_and_index(qv):
        x(qv[0])
        last_idx = qv.size - 1
        return [qv[1], qv[0]], last_idx

    @jaspify
    def main(k):
        qv = QuantumFloat(2)
        with conjugate(permute_and_index)(qv) as (swapped_qbs, last_idx):
            cx(swapped_qbs[1], swapped_qbs[0])
            computed_in_body = last_idx + k
        # `qv[0]` was flipped to 1 by V, copied into `qv[1]` by U, then `qv[0]` flipped back to 0 -> qv == 2
        return measure(qv), last_idx, computed_in_body

    qv_val, idx_val, sum_val = main(10)
    assert (int(qv_val), int(idx_val), int(sum_val)) == (2, 1, 11)


def test_noop_conjugator_empty_center_and_trailing_classical_ops():
    """Edge shapes: no-op conjugator, empty center (`pass`), and trailing classical ops under control."""

    def noop_conj(_qv):
        pass

    @jaspify
    def run_shapes(ctrl_val, k):
        c = QuantumBool()
        c[:] = ctrl_val
        qv = QuantumFloat(2)

        # 1. No-op conjugator
        with control(c[0]):
            with conjugate(noop_conj)(qv):
                x(qv[0])

        # 2. Empty center body
        with control(c[0]):
            with invert():
                with conjugate(h)(qv[1]):
                    pass

        # 3. Trailing classical equation after quantum gate in center body
        with control(c[0]):
            with conjugate(h)(qv[1]):
                z(qv[1])
                shifted = k + 5

        return measure(qv), shifted

    assert run_shapes(0, 3) == (0, 8)
    assert run_shapes(1, 3) == (3, 8)


def test_reused_conjugation_environment_instance():
    """Entering the same ConjugationEnvironment instance twice in one trace must compile both cleanly."""

    @jaspify
    def main():
        qv = QuantumFloat(2)
        env0 = conjugate(h)(qv[0])
        with env0:
            z(qv[0])
        with env0:
            p(np.pi, qv[0])
        return measure(qv)

    # H Z H * H Z H = X * X = I -> 0
    assert int(main()) == 0


def test_deferred_custom_inversion_binding_error_in_center():
    """A custom_inversion binding error inside the center body must be deferred until inverted."""

    def run_mode(mode):
        @terminal_sampling
        def main(phi):
            ctrl_qb = QuantumBool()
            ctrl_qb.flip()
            qv = QuantumFloat(1)

            @custom_inversion
            def bad_inv_op(qv, inv=False):
                if not inv:
                    z(qv[0])
                else:
                    p(phi, qv[0])

            if mode == "plain":
                with conjugate(h)(qv[0]):
                    bad_inv_op(qv)
            elif mode == "controlled":
                with control(ctrl_qb[0]):
                    with conjugate(h)(qv[0]):
                        bad_inv_op(qv)
            elif mode == "inverted":
                with invert():
                    with conjugate(h)(qv[0]):
                        bad_inv_op(qv)
            elif mode == "controlled_inverted":
                with control(ctrl_qb[0]):
                    with invert():
                        with conjugate(h)(qv[0]):
                            bad_inv_op(qv)
            elif mode == "inverted_controlled":
                with invert():
                    with control(ctrl_qb[0]):
                        with conjugate(h)(qv[0]):
                            bad_inv_op(qv)
            return qv

        return main(0.4)

    assert run_mode("plain") == {1.0: pytest.approx(1.0)}
    assert run_mode("controlled") == {1.0: pytest.approx(1.0)}

    for failing_mode in ("inverted", "controlled_inverted", "inverted_controlled"):
        with pytest.raises(VariantBindingError, match="custom inverse of bad_inv_op .* does not capture it"):
            run_mode(failing_mode)


def test_conjugation_across_interpreters_and_closed_constants():
    """Verify closed-over array constants and Jasp profiling/boolean interpreters."""
    angles = jnp.array([0.25, 0.75])

    def array_conj(qv):
        p(angles[0], qv[0])
        p(angles[1], qv[1])

    @jaspify
    def cancel_test():
        qv = QuantumFloat(2)
        h(qv[0])
        h(qv[1])
        with conjugate(array_conj)(qv):
            pass
        h(qv[0])
        h(qv[1])
        return measure(qv)

    assert int(cancel_test()) == 0

    def cnot_conj_prog(n):
        c = QuantumBool()
        c.flip()
        qv = QuantumFloat(n)
        x(qv[0])
        with control(c[0]):
            with invert():
                with conjugate(lambda q: cx(q[0], q[1]))(qv):
                    cx(q_src := qv[1], qv[2])
        _ = q_src
        return measure(qv)

    n_qubits = 4
    expected_val = 5
    expected_x_gates = 2
    expected_peak_qubits = n_qubits + 1

    # V: q1 ^= q0 (q0=1 -> q1=1); U^dagger: q2 ^= q1 (q2=1); V^dagger: q1 ^= q0 (q1=0) -> q0=1, q2=1 => 5
    assert int(boolean_simulation(cnot_conj_prog)(n_qubits)) == expected_val
    ops = count_ops(meas_behavior="0")(cnot_conj_prog)(n_qubits)
    assert ops["x"] == expected_x_gates
    assert ops["measure"] == n_qubits
    assert depth(meas_behavior="0")(cnot_conj_prog)(n_qubits) > 0
    nq = num_qubits(meas_behavior="0")(cnot_conj_prog)(n_qubits)
    assert nq["peak_allocations"] == expected_peak_qubits


def test_once_iterable_argument_to_conjugator():
    """A generator/iterator argument consumed by the conjugator must still be inverted on exit."""

    def apply_h(qubits):
        for qb in qubits:
            h(qb)

    @jaspify
    def main():
        qv = QuantumFloat(2)
        with conjugate(apply_h)(qv[i] for i in range(2)):
            z(qv[0])
            z(qv[1])
        return measure(qv)

    expected_all_ones = 3
    assert int(main()) == expected_all_ones
