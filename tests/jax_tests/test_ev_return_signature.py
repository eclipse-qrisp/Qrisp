# ********************************************************************************
# * Copyright (c) 2026 Contributors to the Eclipse Foundation
# *
# * See the NOTICE file(s) distributed with this work for additional
# * information regarding copyright ownership.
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

r"""Comprehensive tests for the pytree-aware return signature of
:func:`~qrisp.jasp.expectation_value`.

.. note::

    :class:`~qrisp.QuantumVariable` and :class:`~qrisp.QuantumArray`
    instances are decoded wherever they sit inside the returned
    ``tuple`` / ``list`` / ``dict`` structure.

    Because ``expectation_value`` *accumulates* (sums) values, ``bool``
    leaves promote to ``int64`` or ``float64`` in the result.
"""

import jax.numpy as jnp
import pytest

from qrisp import (
    QuantumArray,
    QuantumBool,
    QuantumFloat,
    control,
    cx,
    h,
    measure,
    x,
)
from qrisp.jasp import expectation_value, jaspify

SHOTS = 500


def _double(*args):
    if len(args) == 1:
        return 2 * args[0]
    return tuple(2 * x for x in args)


def _sum(*args):
    return sum(args)


def _to_tuple(x):
    return (x, x * 2)


# =============================================================================
# 1. Scalar returns
# =============================================================================


class TestScalarReturns:
    def test_scalar_quantum_jit(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return qf

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert abs(float(main()) - 0.5) < 0.2

    def test_scalar_quantum_terminal(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return qf

        @jaspify(terminal_sampling=True)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert abs(float(main()) - 0.5) < 0.1

    def test_scalar_classical_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            h(qf[1])
            return measure(qf)

        @jaspify(terminal_sampling=False)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert abs(float(main()) - 1.5) < 0.3

    def test_scalar_classical_terminal_rejected(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            h(qf[1])
            return measure(qf)

        @jaspify(terminal_sampling=True)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        with pytest.raises(Exception):
            main()


# =============================================================================
# 2. Flat tuple returns
# =============================================================================


class TestFlatTupleReturns:
    def test_two_elements_jit(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            x(b[0])
            return a, b

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert abs(float(res[0]) - 0.5) < 0.2
        assert abs(float(res[1]) - 1.0) < 0.2

    def test_three_elements_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            c = QuantumFloat(3)
            h(a[0])
            x(b[0])
            return a, b, c

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 3

    def test_two_elements_terminal(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify(terminal_sampling=True)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2

    def test_classical_tuple_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            cx(a[0], b[0])
            return measure(a), measure(b)

        @jaspify(terminal_sampling=False)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert isinstance(main(), tuple) and len(main()) == 2


# =============================================================================
# 3. Nested / container returns (classical leaves only)
# =============================================================================


class TestNestedReturns:
    def test_tuple_of_measured_leaves_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            x(b[0])
            return a, (measure(b),)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert isinstance(res[1], tuple) and len(res[1]) == 1

    def test_nested_qv_jit(self):
        """A QuantumVariable nested in a tuple is decoded in place."""

        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            x(b[1])
            return a, (b,)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert isinstance(res[1], tuple) and len(res[1]) == 1
        assert jnp.allclose(res[1][0], 2.0)

    def test_list_of_qv_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            x(b[1])
            return [a, b]

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, list) and len(res) == 2
        assert jnp.allclose(res[1], 2.0)

    def test_dict_of_qv_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            x(b[1])
            return {"val": a, "aux": b}

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, dict) and set(res) == {"val", "aux"}
        assert jnp.allclose(res["aux"], 2.0)

    def test_mixed_qv_classical_nested_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            h(b[1])
            return a, (measure(b),)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert isinstance(res[1], tuple) and len(res[1]) == 1


# =============================================================================
# 4. Result dtype (expectation values are always floating point)
# =============================================================================


class TestResultDtype:
    def test_bool_in_flat_tuple_jit(self):
        def kernel():
            qf = QuantumFloat(4)
            qb = QuantumBool()
            h(qf[0])
            h(qb)
            return qf, qb

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        # An expectation value is a mean, so both leaves are floating point.
        assert res[0].dtype == jnp.float64
        assert res[1].dtype == jnp.float64
        assert abs(float(res[0]) - 0.5) < 0.2
        assert abs(float(res[1]) - 0.5) < 0.2


# =============================================================================
# 5. Array-valued leaves
# =============================================================================


class TestArrayValuedLeaves:
    def test_array_and_scalar_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return jnp.array([1.0, 2.0, 3.0]), qf

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert res[0].shape == (3,)
        assert jnp.all(res[0] == jnp.array([1.0, 2.0, 3.0]))

    def test_array_inside_tuple_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return (jnp.ones(4), qf)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (4,)
        assert jnp.allclose(res[0], jnp.ones(4))

    def test_single_non_scalar_array_jit(self):
        """Kernel returns a single non-scalar JAX array.  The mean should
        preserve the array shape (not broadcast into a scalar)."""

        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return jnp.array([[1.0, 2.0], [3.0, 4.0]])

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (2, 2)
        assert jnp.allclose(res, jnp.array([[1.0, 2.0], [3.0, 4.0]]))


# =============================================================================
# 6. Post-processor
# =============================================================================


class TestPostProcessor:
    def test_python_literal_leaf_jit(self):
        """A post_processor may return a raw Python literal as a leaf.

        The mean of a real literal is floating point like any other
        expectation value, but a complex literal has to keep its imaginary
        part rather than be summed into a float accumulator.
        """

        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return measure(qf)

        @jaspify
        def bare_int():
            return expectation_value(kernel, shots=SHOTS, post_processor=lambda x: 7)()

        @jaspify
        def bare_complex():
            return expectation_value(kernel, shots=SHOTS, post_processor=lambda x: 1 + 2j)()

        @jaspify
        def in_tuple_complex():
            return expectation_value(kernel, shots=SHOTS, post_processor=lambda x: (x, 1 + 2j))()

        res = bare_int()
        assert res.dtype == jnp.float64
        assert abs(float(res) - 7) < 1e-6

        res = bare_complex()
        assert jnp.issubdtype(res.dtype, jnp.complexfloating)
        assert abs(complex(res) - (1 + 2j)) < 1e-6

        res = in_tuple_complex()
        assert res[0].dtype == jnp.float64
        assert jnp.issubdtype(res[1].dtype, jnp.complexfloating)
        assert abs(complex(res[1]) - (1 + 2j)) < 1e-6

    def test_structure_preserving_jit(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS, post_processor=_double)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2

    def test_structure_preserving_terminal(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify(terminal_sampling=True)
        def main():
            return expectation_value(kernel, shots=SHOTS, post_processor=_double)()

        assert isinstance(main(), tuple) and len(main()) == 2

    def test_tuple_to_scalar_jit(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            x(b[0])
            return a, b

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS, post_processor=_sum)()

        assert not isinstance(main(), tuple)

    def test_scalar_to_tuple_jit(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return qf

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS, post_processor=_to_tuple)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2

    def test_tuple_to_scalar_terminal(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify(terminal_sampling=True)
        def main():
            return expectation_value(kernel, shots=SHOTS, post_processor=_sum)()

        assert not isinstance(main(), tuple)


# =============================================================================
# 7. Edge cases
# =============================================================================


class TestEdgeCases:
    def test_user_defined_pytree_raises(self):
        from dataclasses import dataclass
        import jax.tree_util as jtu

        @dataclass
        class MyPytree:
            x: object
            y: object

        jtu.register_pytree_node(MyPytree, lambda obj: ((obj.x, obj.y), None), lambda _, c: MyPytree(*c))

        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return MyPytree(a, b)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        with pytest.raises(TypeError, match="Unsupported return type"):
            main()

    def test_single_element_tuple_becomes_scalar(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return (qf,)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert not isinstance(main(), tuple)

    def test_pure_classical_multiple_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            h(b[1])
            return measure(a), measure(b), measure(a)

        @jaspify(terminal_sampling=False)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert isinstance(main(), tuple) and len(main()) == 3

    def test_mixed_quantum_classical_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            mes = measure(qf[1])
            return qf, mes

        @jaspify(terminal_sampling=False)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert isinstance(main(), tuple) and len(main()) == 2

    def test_dynamic_kernel_arg_jit(self):
        def kernel(k):
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            with control(a[0]):
                x(b[k])
                return a, b

        @jaspify
        def main(k):
            return expectation_value(kernel, shots=SHOTS)(k)

        assert isinstance(main(2), tuple) and len(main(2)) == 2

    def test_terminal_sampling_large_int_no_overflow(self):
        """Terminal sampling promotes integer leaves before weighting so
        large integer products do not wrap in int64, while keeping complex
        leaves complex."""

        def kernel():
            qb = QuantumBool()
            x(qb)
            return qb

        @jaspify(terminal_sampling=True)
        def main():
            return expectation_value(
                kernel,
                shots=4,
                post_processor=lambda b: (jnp.int64(2**62), jnp.complex64(1 + 2j)),
            )()

        res_int, res_complex = main()
        assert res_int.dtype == jnp.float64
        assert jnp.isclose(res_int, float(2**62))
        assert jnp.issubdtype(res_complex.dtype, jnp.complexfloating)
        assert jnp.isclose(res_complex, 1 + 2j)


# =============================================================================
# 8. Stress
# =============================================================================


class TestStress:
    def test_many_return_values_jit(self):
        N = 6

        def kernel():
            qvs = QuantumArray(qtype=QuantumFloat(3), shape=(N,))
            for qv in qvs:
                h(qv[0])
            return tuple(qv for qv in qvs)

        @jaspify
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        assert isinstance(main(), tuple) and len(main()) == N


# =============================================================================
# 9. QuantumArray and nested quantum returns
# =============================================================================


class TestQuantumArrayReturns:
    """A returned QuantumArray gives element-wise means with its own shape."""

    @pytest.mark.parametrize("terminal", [False, True])
    def test_element_wise_means(self, terminal):
        def kernel():
            qa = QuantumArray(QuantumFloat(3), shape=(2, 3))
            for i in range(2):
                for j in range(3):
                    qa[i, j][:] = 3 * i + j
            return qa

        @jaspify(terminal_sampling=terminal)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (2, 3)
        assert jnp.allclose(res, jnp.arange(6).reshape(2, 3))

    @pytest.mark.parametrize("terminal", [False, True])
    def test_next_to_quantum_variable(self, terminal):
        """Leaves of different shapes each get their own mean."""

        def kernel():
            qf = QuantumFloat(2)
            qf[:] = 3
            qa = QuantumArray(QuantumFloat(2), shape=(2,))
            qa[0][:] = 1
            qa[1][:] = 2
            return qa, qf

        @jaspify(terminal_sampling=terminal)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res_qa, res_qf = main()
        assert res_qa.shape == (2,)
        assert jnp.allclose(res_qa, jnp.array([1.0, 2.0]))
        assert res_qf.shape == ()
        assert jnp.allclose(res_qf, 3.0)

    @pytest.mark.parametrize("terminal", [False, True])
    def test_nested_quantum_values(self, terminal):
        def kernel():
            qf = QuantumFloat(2)
            qf[:] = 3
            qa = QuantumArray(QuantumFloat(2), shape=(2,))
            qa[0][:] = 1
            qa[1][:] = 2
            return {"qf": qf, "rest": [qa]}

        @jaspify(terminal_sampling=terminal)
        def main():
            return expectation_value(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, dict) and isinstance(res["rest"], list)
        assert jnp.allclose(res["qf"], 3.0)
        assert jnp.allclose(res["rest"][0], jnp.array([1.0, 2.0]))
