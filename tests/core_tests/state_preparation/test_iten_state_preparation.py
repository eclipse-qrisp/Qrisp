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

"""Iten-specific tests: concrete AOT Jasp bounds.

Shared exact numerical tests live in ``test_state_preparation_common.py`` and
generic validation/dispatch tests live in ``test_state_preparation.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest
from _state_preparation_helpers import (
    FORBIDDEN_RUNTIME_MATH,
    make_jasp_prep,
    max_cx_for,
    random_state,
)

from qrisp.jasp import count_ops, make_jaspr, num_qubits

METHOD = "iten"


# ---------------------------------------------------------------------------
# Jasp tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("as_jax", [False, True])
def test_jasp_concrete_is_aot(is_complex: bool, as_jax: bool) -> None:
    """Concrete NumPy and captured JAX arrays synthesize AOT via Iten with zero runtime math in Jaspr."""
    n = 4
    vec_np = random_state(n, is_complex, seed=20 + int(is_complex))
    vec = jnp.asarray(vec_np) if as_jax else vec_np
    fn = make_jasp_prep(n, METHOD, const_vec=vec)

    prim_names = {eqn.primitive.name for eqn in make_jaspr(fn)().eqns}
    assert prim_names.isdisjoint(FORBIDDEN_RUNTIME_MATH), f"Unexpected runtime math ops: {prim_names}"
    assert num_qubits(meas_behavior="0")(fn)()["peak_allocations"] == n
    assert count_ops(meas_behavior="0")(fn)().get("cx", 0) <= max_cx_for(n, is_complex, METHOD)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_jasp_custom_control_bounds(n: int) -> None:
    """Verify controlled concrete complex Iten uses O(n) T-gates and expected CNOT count."""
    vec = random_state(n, is_complex=True, seed=700 * n + 1)
    ops = count_ops(meas_behavior="0")(make_jasp_prep(n, METHOD, const_vec=vec, controlled=True))()
    assert ops.get("t", 0) + ops.get("t_dg", 0) <= 7 * (n - 1)
    assert ops.get("cx", 0) <= 3 * ((1 << n) - 2) + 6 * (n - 1) + 2
