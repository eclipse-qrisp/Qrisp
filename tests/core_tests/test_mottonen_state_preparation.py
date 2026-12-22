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

"""Möttönen-specific tests: FWHT, uniform-phase routing, thresholding, and traced JAX mode.

Shared exact numerical tests live in ``test_state_preparation_common.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from _state_preparation_helpers import (
    FORBIDDEN_RUNTIME_MATH,
    SV_ATOL,
    assert_controlled_unitary,
    assert_static_prep,
    gaussian_state,
    logical_statevector,
    make_jasp_prep,
    max_cx_for,
    random_state,
)
from scipy.linalg import hadamard

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, control, h, invert, prepare, ry
from qrisp.alg_primitives.state_preparation.ucg_synthesis import apply_ucr, fwht
from qrisp.jasp import count_ops, make_jaspr, num_qubits, terminal_sampling

METHOD = "mottonen"


# ---------------------------------------------------------------------------
# Numerical tests (Möttönen-specific)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_fwht_matches_hadamard(k: int) -> None:
    """Verify NumPy and JAX 1-D FWHT match explicit Hadamard multiplication."""
    x = np.random.default_rng(k).normal(size=1 << k)
    expected = hadamard(1 << k, dtype=float) @ x
    np.testing.assert_allclose(fwht(x), expected, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fwht(jnp.asarray(x))), expected, atol=1e-12)


@pytest.mark.parametrize("phase", [1.0 + 0.0j, 1j, np.exp(0.4j)])
def test_static_uniform_phase_uses_real_path(phase: complex) -> None:
    """Verify real and uniform-phase complex arrays dispatch to pure UCR_y (no u3 gates)."""
    n = 4
    vec = (phase * random_state(n, is_complex=False, seed=9)).astype(np.complex128)
    qc = assert_static_prep(vec, "auto", max_cx=max_cx_for(n, False, METHOD))
    assert qc.count_ops().get("u3", 0) == 0


@pytest.mark.parametrize("threshold", [0.0, 1e-2])
def test_mottonen_phase_branch_cuts(threshold: float) -> None:
    """Verify complex states with phases crossing +/-pi prepare accurately."""
    n = 5
    xs = np.linspace(0.0, 4.0 * np.pi, 1 << n)
    amp = np.exp(-0.5 * np.linspace(-3.0, 3.0, 1 << n) ** 2)
    vec = amp * np.exp(1j * xs)
    vec /= np.linalg.norm(vec)

    qv = QuantumVariable(n)
    prepare(qv, vec, method=METHOD, threshold=threshold)
    got = logical_statevector(qv)
    if threshold == 0.0:
        np.testing.assert_allclose(got, vec, atol=SV_ATOL)
    else:
        assert abs(np.vdot(vec, got)) > 0.999


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_gaussian_compression_and_fidelity(is_complex: bool) -> None:
    """Verify Walsh thresholding cuts CNOTs substantially on smooth states."""
    n = 6
    vec = gaussian_state(n, is_complex=is_complex)

    qv_approx = QuantumVariable(n)
    prepare(qv_approx, vec, method=METHOD, threshold=1e-2)
    got = logical_statevector(qv_approx)
    cx_approx = qv_approx.qs.compile().count_ops().get("cx", 0)

    assert abs(np.vdot(vec, got)) > 0.999
    assert cx_approx < max_cx_for(n, is_complex, METHOD) // 2


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_custom_control_exact_unitary(is_complex: bool) -> None:
    """Verify controlled compressed UCR matches block_diag(I, U) on all 2**(n+1) basis states."""
    assert_controlled_unitary(gaussian_state(4, is_complex=is_complex), METHOD, threshold=2e-2)


@pytest.mark.parametrize(
    ("angles", "threshold", "expected_cx", "expected_angle"),
    [
        pytest.param(np.full(8, 0.01), 0.1, 0, 0.0, id="all_dropped"),
        pytest.param(np.full(8, 0.3), 1e-3, 0, 0.3, id="dc_only_merges"),
        pytest.param(0.4 * (-1.0) ** np.arange(8), 1e-3, 2, 0.4, id="single_non_dc"),
    ],
)
def test_apply_ucr_threshold_edge_cases(
    angles: np.ndarray,
    threshold: float,
    expected_cx: int,
    expected_angle: float,
) -> None:
    """Verify apply_ucr handles all-dropped, DC-only (0 CX), and single non-DC surviving rotations."""
    qv = QuantumVariable(4)
    apply_ucr(qv, angles, [0, 1, 2], 3, ry, threshold=threshold)
    qc = qv.qs.compile()
    assert qc.count_ops().get("cx", 0) == expected_cx

    # On |0000>, target rotates by expected_angle: [cos(a/2), sin(a/2)].
    sv = logical_statevector(qv)
    np.testing.assert_allclose([sv[0], sv[8]], [np.cos(expected_angle / 2), np.sin(expected_angle / 2)], atol=SV_ATOL)


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_reversed_via_auto(is_complex: bool) -> None:
    """Verify method='auto' with threshold > 0 and reversed=True routes to Möttönen accurately."""
    n = 5
    vec = gaussian_state(n, is_complex=is_complex)
    qv = QuantumVariable(n)
    prepare(qv, vec, reversed=True, method="auto", threshold=1e-2)
    assert abs(np.vdot(vec, logical_statevector(qv, reversed=True))) > 0.999


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


def test_approx_threshold_validation_errors() -> None:
    """Verify invalid threshold usage raises descriptive ValueErrors."""
    vec = gaussian_state(3)
    with pytest.raises(ValueError, match="non-negative"):
        prepare(QuantumVariable(3), vec, threshold=-1e-3)
    with pytest.raises(ValueError, match="method='auto' or 'mottonen'"):
        prepare(QuantumVariable(3), vec, method="qiskit", threshold=1e-2)
    with pytest.raises(ValueError, match="method='auto' or 'mottonen'"):
        prepare(QuantumVariable(3), vec, method="iten", threshold=1e-2)

    def traced_fn(v):
        qv = QuantumFloat(3)
        prepare(qv, v, threshold=1e-2)
        return qv

    with pytest.raises(ValueError, match="concrete statevectors"):
        make_jaspr(traced_fn)(jnp.asarray(vec))

    def traced_iten_fn(v):
        qv = QuantumFloat(3)
        prepare(qv, v, method="iten")
        return qv

    with pytest.raises(ValueError, match="concrete statevectors"):
        make_jaspr(traced_iten_fn)(jnp.asarray(vec))


# ---------------------------------------------------------------------------
# Jasp tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("as_jax", [False, True])
def test_jasp_concrete_is_aot(is_complex: bool, as_jax: bool) -> None:
    """Concrete NumPy and captured JAX arrays synthesize AOT via Möttönen with zero runtime math in Jaspr."""
    n = 4
    vec_np = random_state(n, is_complex, seed=20 + int(is_complex))
    vec = jnp.asarray(vec_np) if as_jax else vec_np
    fn = make_jasp_prep(n, METHOD, const_vec=vec)

    prim_names = {eqn.primitive.name for eqn in make_jaspr(fn)().eqns}
    assert prim_names.isdisjoint(FORBIDDEN_RUNTIME_MATH), f"Unexpected runtime math ops: {prim_names}"
    assert num_qubits(meas_behavior="0")(fn)()["peak_allocations"] == n
    assert count_ops(meas_behavior="0")(fn)().get("cx", 0) <= max_cx_for(n, is_complex, METHOD)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jasp_custom_control_bounds(n: int, is_complex: bool) -> None:
    """Verify controlled Möttönen uses 0 T-gates for both traced and concrete (real & complex) inputs."""
    vec = random_state(n, is_complex, seed=700 * n + int(is_complex))
    max_cx = (4 * ((1 << n) - 2) + 4) if is_complex else (2 * ((1 << n) - 2) + 2)

    traced_ops = count_ops(meas_behavior="0")(make_jasp_prep(n, METHOD, controlled=True))(jnp.asarray(vec))
    assert traced_ops.get("t", 0) + traced_ops.get("t_dg", 0) == 0
    assert traced_ops.get("cx", 0) <= max_cx

    concrete_ops = count_ops(meas_behavior="0")(make_jasp_prep(n, METHOD, const_vec=vec, controlled=True))()
    assert concrete_ops.get("t", 0) + concrete_ops.get("t_dg", 0) == 0
    assert concrete_ops.get("cx", 0) <= max_cx


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jasp_traced_exact_and_resources(n: int, is_complex: bool) -> None:
    """Traced real & complex arrays match concrete reference (incl. global phase) with expected resources."""
    vec_np = random_state(n, is_complex, seed=300 * n + int(is_complex))
    vec_jax = jnp.asarray(vec_np)

    @terminal_sampling(shots=100)
    def check_interference(vec):
        ctrl = QuantumBool()
        qv = QuantumFloat(n)
        h(ctrl)
        with control(ctrl):
            prepare(qv, vec, method=METHOD)
            with invert():
                prepare(qv, vec_np, method="iten")
        h(ctrl)
        return ctrl, qv

    assert list(check_interference(vec_jax).keys()) == [(False, 0.0)]

    traced_fn = make_jasp_prep(n, METHOD)
    assert count_ops(meas_behavior="0")(traced_fn)(vec_jax).get("cx", 0) <= max_cx_for(n, is_complex, METHOD)
    assert num_qubits(meas_behavior="0")(traced_fn)(vec_jax)["peak_allocations"] == n


def test_jasp_traced_complex_jaspr_size_is_polynomial() -> None:
    """Verify flat Möttönen keeps traced complex Jaspr size O(n^2) instead of O(2^n)."""
    n, max_poly_eqns = 6, 800
    jaspr = make_jaspr(make_jasp_prep(n, METHOD))(jnp.ones(1 << n, dtype=jnp.complex128) / (2 ** (n / 2)))
    assert len(jaspr.eqns) < max_poly_eqns


@pytest.mark.parametrize("reversed", [False, True])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jasp_traced_reversed_endianness(reversed: bool, is_complex: bool) -> None:
    """Verify reversed=True/False in traced Jasp mode."""
    n = 3
    vec_np = random_state(n, is_complex, seed=55 + int(reversed) + 2 * int(is_complex))

    @terminal_sampling(shots=50)
    def check(vec):
        qv = QuantumFloat(n)
        prepare(qv, vec, reversed=reversed, method=METHOD)
        with invert():
            prepare(qv, vec_np, reversed=reversed, method="iten")
        return qv

    assert list(check(jnp.asarray(vec_np)).keys()) == [0.0]


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_jasp_traced_basis_states_zero_norm_branches(n: int, dtype) -> None:
    """Ensure zero-norm subvector branches produce exact basis states without NaNs."""

    @terminal_sampling(shots=10)
    def main(idx):
        qv = QuantumFloat(n)
        qv.init_state(jnp.zeros(1 << n, dtype=dtype).at[idx].set(1.0), method=METHOD)
        return qv

    for idx in range(1 << n):
        assert list(main(idx).keys()) == [float(idx)]


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_jasp_concrete_aot_and_zero_t_gates(is_complex: bool) -> None:
    """Verify compressed UCR works in Jasp concrete AOT mode with 0 controlled T-gates."""
    n = 5
    vec = gaussian_state(n, is_complex=is_complex)

    def fn_ctrl():
        c = QuantumBool()
        qv = QuantumFloat(n)
        with control(c):
            prepare(qv, vec, method=METHOD, threshold=2e-2)
        return c, qv

    prim_names = {eqn.primitive.name for eqn in make_jaspr(fn_ctrl)().eqns}
    assert prim_names.isdisjoint(FORBIDDEN_RUNTIME_MATH)

    ops = count_ops(meas_behavior="0")(fn_ctrl)()
    assert ops.get("t", 0) + ops.get("t_dg", 0) == 0
    uncompressed_ctrl_cx = (4 * ((1 << n) - 2) + 4) if is_complex else (2 * ((1 << n) - 2) + 2)
    assert ops.get("cx", 0) < uncompressed_ctrl_cx
