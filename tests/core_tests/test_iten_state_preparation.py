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

"""Iten-specific tests: UCG primitive, validation/dispatch, and concrete AOT Jasp bounds.

Shared exact numerical tests live in ``test_state_preparation_common.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from _state_preparation_helpers import (
    FORBIDDEN_RUNTIME_MATH,
    SV_ATOL,
    logical_statevector,
    make_jasp_prep,
    max_cx_for,
    random_state,
)

from qrisp import QuantumFloat, QuantumVariable, prepare
from qrisp.alg_primitives.state_preparation import prepare_func
from qrisp.alg_primitives.state_preparation.ucg_synthesis import u2_to_u3
from qrisp.jasp import count_ops, make_jaspr, num_qubits
from qrisp.simulator.unitary_management import u3matrix

METHOD = "iten"


# ---------------------------------------------------------------------------
# Numerical tests (Iten-specific)
# ---------------------------------------------------------------------------


def test_u2_to_u3_roundtrip() -> None:
    """Verify U(2) -> U3 + global phase round-trips on edge cases and random unitaries."""
    rng = np.random.default_rng(0)
    mats = [
        np.eye(2, dtype=np.complex128),
        -np.eye(2, dtype=np.complex128),
        1j * np.eye(2, dtype=np.complex128),
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
        np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0),
        np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128),
    ]
    for _ in range(20):
        q, _ = np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        mats.append(q)

    for mat in mats:
        u3_params, gp = u2_to_u3(mat[None, ...])
        rec = u3matrix(float(u3_params[0, 0]), float(u3_params[0, 1]), float(u3_params[0, 2]), gp)
        np.testing.assert_allclose(rec, mat, atol=1e-12)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_vec", "match"),
    [
        (np.array([1.0, 0.0]), "Statevector length must be 4"),
        (np.zeros(4), "zero norm"),
        (np.array([1.0, np.nan, 0.0, 0.0]), "non-finite"),
        (np.array([1.0, np.inf, 0.0, 0.0]), "non-finite"),
    ],
)
def test_validation_errors(bad_vec: np.ndarray, match: str) -> None:
    """Verify descriptive ValueErrors are raised on malformed inputs."""
    with pytest.raises(ValueError, match=match):
        prepare(QuantumVariable(2), bad_vec, method=METHOD)


def test_prepare_validation_method_and_traced_length() -> None:
    """Verify invalid method names and non-power-of-two traced lengths raise ValueError."""
    with pytest.raises(ValueError, match="method must be"):
        prepare(QuantumVariable(2), [1.0, 0.0, 0.0, 0.0], method="unknown")

    def traced_bad_len(v):
        qv = QuantumFloat(2)
        prepare(qv, v)
        return qv

    with pytest.raises(ValueError, match="power of two"):
        make_jaspr(traced_bad_len)(jnp.ones(3))


def test_auto_does_not_call_qiskit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify method='auto' has zero Qiskit dependency for both arrays and dicts."""
    monkeypatch.setattr(prepare_func, "prepare_qiskit", lambda *a, **kw: pytest.fail("prepare_qiskit called"))

    vec = random_state(3, is_complex=True, seed=5)
    qv = QuantumVariable(3)
    qv.init_state(vec)
    np.testing.assert_allclose(logical_statevector(qv), vec, atol=SV_ATOL)

    qf = QuantumFloat(3)
    qf.init_state({1: 0.6, 5: 0.8j})
    sv_fn = qf.qs.statevector("function")
    assert abs(sv_fn({qf: 1}) - 0.6) < SV_ATOL
    assert abs(sv_fn({qf: 5}) - 0.8j) < SV_ATOL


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
