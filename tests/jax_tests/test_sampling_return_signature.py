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

r"""Comprehensive tests for the new pytree-aware return signature of
:func:`~qrisp.jasp.sample`.

Coverage matrix
---------------

============================ ======= ========= ============ ======
Case                         JIT     Terminal  Non-JIT     Backend
============================ ======= ========= ============ ======
scalar (quantum)               ✓        ✓          ✓          ✓
scalar (classical)             ✓        ✗¹         —          ✓
scalar bool/int dtype          ✓        ✓          —          —
python literal leaf            ✓        —          —          —
flat tuple                     ✓        ✓          ✓          ✓
nested tuple                   ✓        —          —          —
flat list                      ✓        —          —          ✓
nested list                    ✓        —          —          —
dict                           ✓        —          —          —
mixed bool/float dtype         ✓        ✓          —          —
array-valued leaf              ✓        ✓          —          —
QuantumArray                   ✓        ✓          ✓          ✓
nested quantum values          ✓        ✓          —          —
post_processor (struct-pres)   ✓        ✓          —          ✓
post_processor (struct-change) ✓        ✓          ✓          —
zero shots                     ✓        —          —          ✓
dynamic kernel args            ✓        —          —          ✓
user-defined pytree (error)    ✓        —          —          —
single-element tuple²          ✓        —          —          —
============================ ======= ========= ============ ======

¹ terminal sampling rejects classical returns by design
² single-element tuples are unwrapped by the post-processor calling
  convention and reach the accumulator as scalars

The ``Non-JIT`` column refers to ``@sample`` used as a standalone
decorator (without ``@jaspify``), which returns a ``dict``.
The ``Backend`` column requires a simulator backend (StimBackend or
QrispSimulatorBackend).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from qrisp import (
    QuantumArray,
    QuantumBool,
    QuantumFloat,
    QuantumVariable,
    control,
    cx,
    h,
    measure,
    t,
    x,
)
from qrisp.jasp import jaspify, sample

# =============================================================================
# Helpers
# =============================================================================

SHOTS = 25


def _identity(*args):
    if len(args) == 1:
        return args[0]
    return args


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
    """Single-value returns — shape and dtype unchanged from old behaviour."""

    # -- quantum ----------------------------------------------------------

    def test_scalar_quantum_jit(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return qf

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS,)
        assert res.dtype == jnp.float64

    def test_scalar_quantum_bool_dtype_jit(self):
        """A bare QuantumBool keeps its dtype, just as it does inside a tuple."""

        def kernel():
            qb = QuantumBool()
            h(qb)
            return qb

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS,)
        assert res.dtype == bool

    def test_scalar_quantum_bool_dtype_terminal(self):
        """Terminal sampling agrees with the JIT path on a bare QuantumBool."""

        def kernel():
            qb = QuantumBool()
            h(qb)
            return qb

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS,)
        assert res.dtype == bool

    def test_scalar_quantum_terminal(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return qf

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS,)

    def test_scalar_quantum_non_jit(self):
        @sample(SHOTS)
        def main():
            qf = QuantumFloat(3)
            h(qf[0])
            return qf

        res = main()
        assert isinstance(res, dict)
        assert sum(res.values()) == SHOTS

    # -- classical --------------------------------------------------------

    def test_scalar_classical_jit(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            h(qf[1])
            return measure(qf)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS,)
        assert len(jnp.unique(res)) >= 2  # superposition → variation

    def test_scalar_classical_int_dtype_jit(self):
        """A bare integer measurement stays integral (see the bool case)."""

        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return measure(qf.reg)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS,)
        assert jnp.issubdtype(res.dtype, jnp.integer)

    def test_scalar_classical_terminal_rejected(self):
        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return measure(qf)

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        with pytest.raises(Exception):
            main()


# =============================================================================
# 2. Flat tuple returns
# =============================================================================


class TestFlatTupleReturns:
    """``return a, b, c`` → ``(array_a, array_b, array_c)``."""

    def test_two_elements_jit(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS,) and res[1].shape == (SHOTS,)
        assert res[0].dtype == jnp.float64 and res[1].dtype == jnp.float64

    def test_three_elements_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            c = QuantumFloat(3)
            h(a[0])
            return a, b, c

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 3
        assert all(r.shape == (SHOTS,) for r in res)

    def test_two_elements_terminal(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert all(r.shape == (SHOTS,) for r in res)

    def test_two_elements_non_jit(self):
        @sample(SHOTS)
        def main():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return a, b

        res = main()
        assert isinstance(res, dict)
        assert sum(res.values()) == SHOTS
        for k in res:
            assert isinstance(k, tuple) and len(k) == 2

    def test_classical_tuple_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            cx(a[0], b[0])
            return measure(a), measure(b)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert all(r.shape == (SHOTS,) for r in res)

    def test_classical_tuple_terminal_rejected(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return measure(a), measure(b)

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        with pytest.raises(Exception):
            main()


# =============================================================================
# 3. Nested tuple returns
# =============================================================================


class TestNestedTupleReturns:
    """``return a, (b, c)`` → ``(array_a, (array_b, array_c))``.

    The inner elements here are classical (already measured).  Quantum
    values nested inside containers are covered in section 11.
    """

    def test_tuple_of_tuple_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            h(b[1])
            # Inner values must be measured to be treated as classical
            return measure(a), (measure(b),)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS,)
        assert isinstance(res[1], tuple) and len(res[1]) == 1
        assert res[1][0].shape == (SHOTS,)

    def test_deeply_nested_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            c = QuantumFloat(3)
            h(a[0])
            h(b[0])
            h(c[0])
            return (measure(a), (measure(b), (measure(c),)))

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS,)
        assert isinstance(res[1], tuple) and len(res[1]) == 2
        assert res[1][0].shape == (SHOTS,)
        assert isinstance(res[1][1], tuple) and len(res[1][1]) == 1
        assert res[1][1][0].shape == (SHOTS,)

    def test_mixed_quantum_classical_nested(self):
        """Top-level QuantumVariable is decoded; nested classical tuple
        passes through the post-processor unchanged."""

        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            h(b[1])
            return a, (measure(b),)  # top-level QV + nested classical

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS,)
        # (measure(b),) is a classical leaf → 1D array of 1-tuples
        assert isinstance(res[1], tuple) and len(res[1]) == 1
        assert res[1][0].shape == (SHOTS,)


# =============================================================================
# 4. List returns
# =============================================================================


class TestListReturns:
    """``return [a, b]`` → ``[array_a, array_b]``."""

    def test_flat_list_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return [measure(a), measure(b)]

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, list) and len(res) == 2
        assert res[0].shape == (SHOTS,) and res[1].shape == (SHOTS,)

    def test_nested_list_of_tuple_jit(self):
        """``return [ (a, b), c ]`` → ``[ (array_a, array_b), array_c ]``."""

        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            c = QuantumFloat(3)
            h(a[0])
            h(b[0])
            return [(measure(a), measure(b)), measure(c)]

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, list) and len(res) == 2
        assert isinstance(res[0], tuple) and len(res[0]) == 2
        assert res[0][0].shape == (SHOTS,)
        assert res[0][1].shape == (SHOTS,)
        assert res[1].shape == (SHOTS,)

    def test_deeply_nested_list_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            c = QuantumFloat(3)
            h(a[0])
            return [[measure(a)], [measure(b), measure(c)]]

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, list) and len(res) == 2
        assert isinstance(res[0], list) and len(res[0]) == 1
        assert res[0][0].shape == (SHOTS,)
        assert isinstance(res[1], list) and len(res[1]) == 2
        assert res[1][0].shape == (SHOTS,)
        assert res[1][1].shape == (SHOTS,)


# =============================================================================
# 5. Dict returns
# =============================================================================


class TestDictReturns:
    """``return {'x': a, 'y': b}`` → ``{'x': array_a, 'y': array_b}``."""

    def test_flat_dict_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return {"val": measure(a), "aux": measure(b)}

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, dict) and set(res.keys()) == {"val", "aux"}
        assert res["val"].shape == (SHOTS,)
        assert res["aux"].shape == (SHOTS,)

    def test_nested_dict_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            c = QuantumBool()
            h(a[0])
            h(c)
            return {"a": measure(a), "nested": {"b": measure(b), "c": measure(c)}}

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, dict)
        assert res["a"].shape == (SHOTS,)
        assert isinstance(res["nested"], dict)
        assert res["nested"]["b"].shape == (SHOTS,)
        assert res["nested"]["c"].shape == (SHOTS,)


# =============================================================================
# 6. Dtype preservation
# =============================================================================


class TestDtypePreservation:
    """Heterogeneous return types keep their native dtypes."""

    def test_bool_float_mixed_jit(self):
        def kernel():
            qf = QuantumFloat(4)
            qb = QuantumBool()
            h(qf[0])
            h(qb)
            return measure(qf), measure(qb)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res[0].dtype == jnp.float64
        assert res[1].dtype == bool

    def test_bool_float_mixed_terminal(self):
        """Terminal sampling gives one dtype per output, like the JIT path.

        The values of a shot belong together, so the correlation between the
        two outputs is asserted alongside the dtypes.
        """

        def kernel():
            qf = QuantumFloat(4)
            qb = QuantumBool()
            h(qf[0])
            cx(qf[0], qb[0])  # qb is True exactly when qf is odd
            return qf, qb

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res[0].dtype == jnp.float64
        assert res[1].dtype == bool
        assert res[0].shape == (SHOTS,)
        assert res[1].shape == (SHOTS,)
        assert np.all((np.asarray(res[0]).astype(int) % 2 == 1) == np.asarray(res[1]))

    def test_mixed_in_dict_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            qb = QuantumBool()
            h(qf[0])
            h(qb)
            return {"f": measure(qf), "b": measure(qb)}

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res["f"].dtype == jnp.float64
        assert res["b"].dtype == bool

    def test_mixed_in_nested_structure_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            qb = QuantumBool()
            h(qf[0])
            h(qb)
            return [(measure(qf),), {"flag": measure(qb)}]

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, list) and len(res) == 2
        assert isinstance(res[0], tuple)
        assert res[0][0].dtype == jnp.float64
        assert isinstance(res[1], dict)
        assert res[1]["flag"].dtype == bool


# =============================================================================
# 7. Array-valued leaves
# =============================================================================


class TestArrayValuedLeaves:
    """Leaves that are themselves arrays preserve their inner dimensions."""

    def test_array_and_scalar_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return jnp.array([1.0, 2.0, 3.0]), measure(qf)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res[0].shape == (SHOTS, 3)
        assert res[1].shape == (SHOTS,)

    def test_array_inside_tuple_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return (jnp.ones(4), measure(qf))

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS, 4)
        assert res[1].shape == (SHOTS,)
        assert jnp.all(res[0] == 1.0)

    def test_multiple_arrays_different_shapes_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return jnp.zeros(2), jnp.ones(5), measure(qf)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res[0].shape == (SHOTS, 2)
        assert res[1].shape == (SHOTS, 5)
        assert res[2].shape == (SHOTS,)

    def test_single_non_scalar_array_jit(self):
        """Kernel returns a single non-scalar JAX array (not inside a
        tuple).  The result should stack along the leading dimension."""

        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            # single 2D array return — no tuple wrapper
            return jnp.array([[1, 2], [3, 4]])

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS, 2, 2)
        assert jnp.all(res[0] == jnp.array([[1, 2], [3, 4]]))

    def test_array_from_post_processor_terminal(self):
        """Terminal sampling stacks an array-valued post-processor result
        along the leading dimension, next to a scalar leaf."""

        def kernel():
            qf = QuantumFloat(2)
            h(qf)
            return qf

        def post_processor(v):
            return jnp.array([v, v + 1]), v

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS, post_processor=post_processor)()

        res_array, res_scalar = main()
        assert res_array.shape == (SHOTS, 2)
        assert res_scalar.shape == (SHOTS,)
        assert jnp.all(res_array[:, 0] == res_scalar)
        assert jnp.all(res_array[:, 1] == res_scalar + 1)


# =============================================================================
# 8. Post-processor
# =============================================================================


class TestPostProcessor:
    """Post-processor transforms values per-shot."""

    def test_python_literal_leaf_keeps_dtype_jit(self):
        """A post_processor may return a raw Python literal as a leaf.

        Such a leaf has no dtype of its own, so the dtype has to be derived
        from the value: an int literal stays integral and a complex one
        keeps its imaginary part.
        """

        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return measure(qf)

        @jaspify
        def bare_int():
            return sample(kernel, shots=SHOTS, post_processor=lambda x: 7)()

        @jaspify
        def in_tuple():
            return sample(kernel, shots=SHOTS, post_processor=lambda x: (x, 7))()

        @jaspify
        def bare_complex():
            return sample(kernel, shots=SHOTS, post_processor=lambda x: 1 + 2j)()

        res = bare_int()
        assert jnp.issubdtype(res.dtype, jnp.integer)
        assert jnp.all(res == 7)

        res = in_tuple()
        assert res[0].dtype == jnp.float64
        assert jnp.issubdtype(res[1].dtype, jnp.integer)
        assert jnp.all(res[1] == 7)

        res = bare_complex()
        assert jnp.issubdtype(res.dtype, jnp.complexfloating)
        assert jnp.all(res == 1 + 2j)

    def test_structure_preserving_jit(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS, post_processor=_double)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS,) and res[1].shape == (SHOTS,)
        # All values should be even (doubled)
        assert jnp.all(res[0] % 2 == 0)
        assert jnp.all(res[1] % 2 == 0)

    def test_structure_preserving_terminal(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS, post_processor=_double)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert all(r.shape == (SHOTS,) for r in res)

    def test_tuple_to_scalar_jit(self):
        """Post-processor combines two values into one."""

        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS, post_processor=_sum)()

        res = main()
        assert res.shape == (SHOTS,)

    def test_scalar_to_tuple_jit(self):
        """Post-processor expands a single value into a tuple."""

        def kernel():
            qf = QuantumFloat(4)
            h(qf[0])
            return qf

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS, post_processor=_to_tuple)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].shape == (SHOTS,) and res[1].shape == (SHOTS,)
        # second is double the first
        assert jnp.all(res[1] == 2 * res[0])

    def test_tuple_to_scalar_terminal(self):
        def kernel():
            a = QuantumFloat(4)
            b = QuantumFloat(4)
            h(a[0])
            return a, b

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS, post_processor=_sum)()

        res = main()
        assert res.shape == (SHOTS,)

    def test_non_injective_post_processor_terminal(self):
        """Distinct measurement results decoding to the same value must not
        lose shots under terminal sampling."""

        def kernel():
            qf = QuantumFloat(2)
            h(qf)
            return qf

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=100, post_processor=lambda v: v % 2)()

        res = main()
        assert res.shape == (100,)
        assert set(np.asarray(res).tolist()) <= {0.0, 1.0}

    def test_post_processor_non_jit(self):
        """Outside of Jasp the post_processor is applied as well."""

        def kernel():
            qf = QuantumFloat(2)
            h(qf)
            return qf

        res = sample(kernel, shots=100, post_processor=lambda v: v % 2)()
        assert set(res) <= {0.0, 1.0}
        assert sum(res.values()) == 100


# =============================================================================
# 9. Edge cases
# =============================================================================


class TestEdgeCases:
    """Boundary conditions and error cases."""

    def test_zero_shots_jit(self):
        """shots=0 is rejected while tracing, before the loop is built.

        Outside tracing mode shots=0 is legitimate -- it selects the exact
        probabilities via terminal_sampling -- so only the traced path raises.
        """

        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return qf

        @jaspify
        def main():
            return sample(kernel, shots=0)()

        with pytest.raises(ValueError, match="at least one shot is required"):
            main()

    def test_zero_shots_tuple_jit(self):
        """shots=0 is rejected for a multi-value return too.

        The guard sits in sample() ahead of any accumulator, so the return
        signature makes no difference to it.
        """

        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return a, b

        @jaspify
        def main():
            return sample(kernel, shots=0)()

        with pytest.raises(ValueError, match="at least one shot is required"):
            main()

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
            return sample(kernel, shots=SHOTS)(k)

        res = main(2)
        assert isinstance(res, tuple) and len(res) == 2

    def test_single_element_tuple_becomes_scalar(self):
        """A 1-tuple return is unwrapped by the post-processor calling
        convention, so it reaches the accumulator as a scalar."""

        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return (measure(qf),)  # 1-tuple

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        # Reaches accumulator as scalar, not as a tuple
        assert res.shape == (SHOTS,)

    def test_mixed_quantum_classical_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            mes = measure(qf[1])  # classical
            return qf, mes

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert all(r.shape == (SHOTS,) for r in res)

    def test_mixed_quantum_classical_terminal_rejected(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            mes = measure(qf[1])
            return qf, mes

        @jaspify(terminal_sampling=True)
        def main():
            return sample(kernel, shots=SHOTS)()

        with pytest.raises(Exception):
            main()

    def test_pure_classical_multiple_jit(self):
        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            h(b[1])
            return measure(a), measure(b), measure(a)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 3
        assert all(r.shape == (SHOTS,) for r in res)

    def test_user_defined_pytree_raises(self):
        """A user-defined JAX pytree (e.g. a dataclass) should raise
        TypeError — not silently treat it as a scalar."""
        from dataclasses import dataclass

        import jax.tree_util as jtu

        @dataclass
        class MyPytree:
            x: object
            y: object

        jtu.register_pytree_node(
            MyPytree,
            lambda obj: ((obj.x, obj.y), None),
            lambda _, children: MyPytree(*children),
        )

        def kernel():
            a = QuantumFloat(3)
            b = QuantumFloat(3)
            h(a[0])
            return MyPytree(measure(a), measure(b))

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        with pytest.raises(TypeError, match="Unsupported return type"):
            main()

    def test_non_jit_decorator_returns_dict(self):
        @sample(SHOTS)
        def main():
            qf = QuantumFloat(3)
            h(qf[0])
            return qf

        res = main()
        assert isinstance(res, dict)
        assert sum(res.values()) == SHOTS

    def test_non_jit_decorator_multi_return_returns_dict(self):
        @sample(SHOTS)
        def main():
            a = QuantumFloat(3)
            b = QuantumBool()
            h(a[0])
            h(b)
            return a, b

        res = main()
        assert isinstance(res, dict)
        assert sum(res.values()) == SHOTS
        # Keys are tuples of decoded values
        for k in res:
            assert isinstance(k, tuple) and len(k) == 2

    def test_identity_post_processor_preserves_structure(self):
        """Default (identity) post-processor preserves the interleaved
        order of quantum and classical returns."""

        def kernel():
            qf = QuantumFloat(4)
            qb = QuantumBool()
            h(qf[0])
            h(qb)
            return measure(qf), measure(qb)

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == 2
        assert res[0].dtype == jnp.float64
        assert res[1].dtype == bool


# =============================================================================
# 10. Large / stress tests
# =============================================================================


class TestStress:
    """Larger shot counts and many return values."""

    def test_many_return_values_jit(self):
        N = 8

        def kernel():
            qvs = QuantumArray(qtype=QuantumFloat(3), shape=(N,))
            for qv in qvs:
                h(qv[0])
            return tuple(measure(qv) for qv in qvs)

        @jaspify
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, tuple) and len(res) == N
        assert all(r.shape == (SHOTS,) for r in res)

    def test_high_shot_count_jit(self):
        def kernel():
            qf = QuantumFloat(3)
            h(qf[0])
            return qf

        @jaspify
        def main():
            return sample(kernel, shots=1000)()

        res = main()
        assert res.shape == (1000,)

    def test_nested_structure_many_leaves_jit(self):
        """Deeply nested structure with many leaves."""

        def kernel():
            qf1 = QuantumFloat(2)
            qf2 = QuantumFloat(2)
            qf3 = QuantumFloat(2)
            qf4 = QuantumFloat(2)
            h(qf1[0])
            h(qf3[1])
            return {"a": (measure(qf1), [measure(qf2)]), "b": {"c": measure(qf3), "d": measure(qf4)}}

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, dict)
        assert isinstance(res["a"], tuple)
        assert isinstance(res["a"][1], list)
        assert res["a"][0].shape == (SHOTS,)
        assert res["a"][1][0].shape == (SHOTS,)
        assert isinstance(res["b"], dict)
        assert res["b"]["c"].shape == (SHOTS,)
        assert res["b"]["d"].shape == (SHOTS,)


# =============================================================================
# 11. QuantumArray and nested quantum returns
# =============================================================================

_ENCODED = np.arange(6).reshape(2, 3)


def _encoded_qa():
    """Return a (2, 3) QuantumArray holding the values 0..5 in C order."""
    qa = QuantumArray(QuantumFloat(3), shape=(2, 3))
    for i in range(2):
        for j in range(3):
            qa[i, j][:] = 3 * i + j
    return qa


def _correlated_kernel():
    """Return a random QuantumBool ``b`` and a QuantumArray holding ``[b, not b]``."""
    b = QuantumBool()
    h(b)
    qa = QuantumArray(QuantumBool(), shape=(2,))
    cx(b, qa[0])
    cx(b, qa[1])
    x(qa[1])
    return b, qa


class TestQuantumArrayReturns:
    """A returned QuantumArray is measured element-wise and decoded into an
    array of its own shape."""

    @pytest.mark.parametrize("terminal", [False, True])
    @pytest.mark.parametrize(
        ("view", "expected"),
        [
            (lambda qa: qa, _ENCODED),
            (lambda qa: qa.transpose(), _ENCODED.T),
            (lambda qa: qa[:, 1], _ENCODED[:, 1]),
        ],
        ids=["full", "transpose", "column"],
    )
    def test_element_order(self, terminal, view, expected):
        def kernel():
            return view(_encoded_qa())

        @jaspify(terminal_sampling=terminal)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert res.shape == (SHOTS, *expected.shape)
        assert np.all(np.asarray(res) == expected)

    @pytest.mark.parametrize("terminal", [False, True])
    def test_correlated_with_quantum_variable(self, terminal):
        @jaspify(terminal_sampling=terminal)
        def main():
            return sample(_correlated_kernel, shots=SHOTS)()

        res_b, res_qa = main()
        res_b, res_qa = np.asarray(res_b), np.asarray(res_qa)
        assert res_qa.dtype == np.bool_
        assert res_qa.shape == (SHOTS, 2)
        assert np.all(res_qa[:, 0] == res_b)
        assert np.all(res_qa[:, 1] == ~res_b)

    @pytest.mark.parametrize("terminal", [False, True])
    def test_post_processor_receives_array(self, terminal):
        def post_processor(a):
            return a.shape[0] * 100 + jnp.sum(a)

        @jaspify(terminal_sampling=terminal)
        def main():
            return sample(_encoded_qa, shots=SHOTS, post_processor=post_processor)()

        res = main()
        assert res.shape == (SHOTS,)
        assert jnp.all(res == 215)

    def test_mixed_with_classical_jit(self):
        def kernel():
            qa = _encoded_qa()
            return qa, measure(qa[0, 1])

        @jaspify(terminal_sampling=False)
        def main():
            return sample(kernel, shots=SHOTS)()

        res_qa, res_classical = main()
        assert res_qa.shape == (SHOTS, 2, 3)
        assert np.all(np.asarray(res_qa) == _ENCODED)
        assert jnp.all(res_classical == 1)

    def test_non_jit_dict(self):
        res = sample(_correlated_kernel, shots=SHOTS)()
        assert sum(res.values()) == SHOTS
        for b, qa in res:
            assert np.array_equal(qa, [b, not b])

    def test_non_jit_probabilities(self):
        res = sample(_encoded_qa, shots=0)()
        ((outcome, probability),) = res.items()
        assert np.array_equal(outcome, _ENCODED)
        assert type(probability) is float
        assert probability == pytest.approx(1)

    @pytest.mark.parametrize("terminal", [False, True])
    def test_nested_quantum_values(self, terminal):
        """QuantumVariables and QuantumArrays inside nested containers are
        measured in place and the structure is preserved."""

        def kernel():
            qf = QuantumFloat(2)
            qf[:] = 3
            b = QuantumBool()
            x(b)
            return {"qf": qf, "rest": [_encoded_qa(), b]}

        @jaspify(terminal_sampling=terminal)
        def main():
            return sample(kernel, shots=SHOTS)()

        res = main()
        assert isinstance(res, dict) and isinstance(res["rest"], list)
        assert jnp.all(res["qf"] == 3)
        assert res["rest"][0].shape == (SHOTS, 2, 3)
        assert np.all(np.asarray(res["rest"][0]) == _ENCODED)
        assert res["rest"][1].dtype == jnp.bool_
        assert jnp.all(res["rest"][1])
