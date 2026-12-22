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

"""Tests for Möttönen state preparation, FWHT, traced JAX mode, and Walsh thresholding."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import hadamard

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, control, h, invert, prepare
from qrisp.alg_primitives.state_preparation.ucg_synthesis import fwht
from qrisp.jasp import count_ops, make_jaspr, num_qubits, terminal_sampling

_SV_ATOL: float = 1e-5
_FORBIDDEN_RUNTIME_MATH = {"sin", "cos", "atan2", "sqrt", "exp", "complex", "div", "abs"}


# ---------------------------------------------------------------------------
# Local test helpers
# ---------------------------------------------------------------------------


def _random_state(n: int, is_complex: bool, seed: int) -> np.ndarray:
    """Return a reproducible normalized random n-qubit statevector."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=1 << n)
    if is_complex:
        vec = vec + 1j * rng.normal(size=1 << n)
    return vec / np.linalg.norm(vec)


def _gaussian_state(n: int, is_complex: bool = False) -> np.ndarray:
    """Return a smooth normalized n-qubit Gaussian (optionally with linear phase)."""
    xs = np.linspace(-3.0, 3.0, 1 << n)
    amp = np.exp(-0.5 * xs**2)
    vec = amp * np.exp(1j * 0.7 * xs) if is_complex else amp
    return vec / np.linalg.norm(vec)


def _logical_statevector(qv: QuantumVariable, reversed: bool = False) -> np.ndarray:
    """Extract the logical statevector of ``qv`` in little-endian (or reversed) order."""
    qc = qv.qs.compile()
    sv = qc.statevector_array()
    qubits = qc.qubits
    n = qv.size
    positions = [qubits.index(qv[i]) for i in range(n)]

    out = np.zeros(1 << n, dtype=np.complex128)
    for idx in range(1 << n):
        bits = ["0"] * len(qubits)
        for b in range(n):
            bits[positions[b]] = str((idx >> ((n - 1 - b) if reversed else b)) & 1)
        out[idx] = sv[int("".join(bits), 2)]
    return out


def _make_jasp_prep(
    n: int,
    const_vec: np.ndarray | jax.Array | None = None,
    controlled: bool = False,
    method: str = "mottonen",
):
    """Build a Jasp-traceable function preparing either a concrete or traced statevector."""

    def _body(vec):
        qv = QuantumFloat(n)
        if controlled:
            c = QuantumBool()
            with control(c):
                prepare(qv, vec, method=method)
            return c, qv
        prepare(qv, vec, method=method)
        return qv

    if const_vec is None:
        return _body
    return lambda: _body(const_vec)


# ---------------------------------------------------------------------------
# Unit tests for UCR primitive
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_fwht_matches_hadamard(k: int) -> None:
    """Verify NumPy and JAX 1-D FWHT match explicit Hadamard multiplication."""
    x = np.random.default_rng(k).normal(size=1 << k)
    expected = hadamard(1 << k, dtype=float) @ x
    np.testing.assert_allclose(fwht(x), expected, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fwht(jnp.asarray(x))), expected, atol=1e-12)


# ---------------------------------------------------------------------------
# Concrete real / uniform-phase routing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phase", [1.0 + 0.0j, 1j, np.exp(0.4j)])
def test_static_uniform_phase_uses_real_path(phase: complex) -> None:
    """Verify real and uniform-phase complex arrays dispatch to pure UCR_y (no u3 gates)."""
    n = 4
    vec = (phase * _random_state(n, is_complex=False, seed=9)).astype(np.complex128)
    qv = QuantumVariable(n)
    prepare(qv, vec, method="auto")
    np.testing.assert_allclose(_logical_statevector(qv), vec, atol=_SV_ATOL)

    qc = qv.qs.compile()
    assert len(qc.qubits) == n
    assert qc.count_ops().get("cx", 0) <= (1 << n) - 2
    assert qc.count_ops().get("u3", 0) == 0


# ---------------------------------------------------------------------------
# Traced JAX mode tests (flat Möttönen)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jasp_traced_exact_and_resources(n: int, is_complex: bool) -> None:
    """Traced real & complex arrays match concrete reference (incl. global phase) with expected resources."""
    vec_np = _random_state(n, is_complex, seed=300 * n + int(is_complex))
    vec_jax = jnp.asarray(vec_np)

    @terminal_sampling(shots=100)
    def check_interference(vec):
        ctrl = QuantumBool()
        qv = QuantumFloat(n)
        h(ctrl)
        with control(ctrl):
            prepare(qv, vec, method="mottonen")
            with invert():
                prepare(qv, vec_np, method="iten")
        h(ctrl)
        return ctrl, qv

    assert list(check_interference(vec_jax).keys()) == [(False, 0.0)]

    traced_fn = _make_jasp_prep(n)
    expected_max = max(0, 2 * ((1 << n) - 2)) if is_complex else max(0, (1 << n) - 2)
    assert count_ops(meas_behavior="0")(traced_fn)(vec_jax).get("cx", 0) <= expected_max
    assert num_qubits(meas_behavior="0")(traced_fn)(vec_jax)["peak_allocations"] == n


def test_jasp_traced_complex_jaspr_size_is_polynomial() -> None:
    """Verify flat Möttönen keeps traced complex Jaspr size O(n^2) instead of O(2^n)."""
    n, max_poly_eqns = 6, 800
    jaspr = make_jaspr(_make_jasp_prep(n))(jnp.ones(1 << n, dtype=jnp.complex128) / (2 ** (n / 2)))
    assert len(jaspr.eqns) < max_poly_eqns


@pytest.mark.parametrize("reversed", [False, True])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jasp_traced_reversed_endianness(reversed: bool, is_complex: bool) -> None:
    """Verify reversed=True/False in traced Jasp mode."""
    n = 3
    vec_np = _random_state(n, is_complex, seed=55 + int(reversed) + 2 * int(is_complex))

    @terminal_sampling(shots=50)
    def check(vec):
        qv = QuantumFloat(n)
        prepare(qv, vec, reversed=reversed, method="mottonen")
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
        qv.init_state(jnp.zeros(1 << n, dtype=dtype).at[idx].set(1.0), method="mottonen")
        return qv

    for idx in range(1 << n):
        assert list(main(idx).keys()) == [float(idx)]


# ---------------------------------------------------------------------------
# Approximate compression tests (threshold > 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_gaussian_compression_and_fidelity(is_complex: bool) -> None:
    """Verify Walsh thresholding cuts CNOTs substantially on smooth states."""
    n = 6
    vec = _gaussian_state(n, is_complex=is_complex)

    qv_approx = QuantumVariable(n)
    prepare(qv_approx, vec, method="mottonen", threshold=1e-2)
    got = _logical_statevector(qv_approx)
    cx_approx = qv_approx.qs.compile().count_ops().get("cx", 0)

    uncompressed_max = 2 * ((1 << n) - 2) if is_complex else ((1 << n) - 2)
    min_fidelity = 0.999
    assert abs(np.vdot(vec, got)) > min_fidelity
    assert cx_approx < uncompressed_max // 2


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_custom_control_exact_unitary(is_complex: bool) -> None:
    """Verify controlled compressed UCR matches block_diag(I, U) on all 2**(n+1) basis states."""
    n = 4
    vec = _gaussian_state(n, is_complex=is_complex)

    qv_unc = QuantumVariable(n)
    prepare(qv_unc, vec, method="mottonen", threshold=2e-2)
    u_unc = qv_unc.qs.compile().get_unitary()

    ctrl = QuantumBool()
    qv_ctrl = QuantumVariable(n)
    with control(ctrl):
        prepare(qv_ctrl, vec, method="mottonen", threshold=2e-2)
    u_ctrl = qv_ctrl.qs.compile().get_unitary()

    dim = 1 << n
    expected = np.block([[np.eye(dim), np.zeros((dim, dim))], [np.zeros((dim, dim)), u_unc]])
    np.testing.assert_allclose(u_ctrl, expected, atol=1e-6)


@pytest.mark.parametrize("is_complex", [False, True])
def test_approx_jasp_concrete_aot_and_zero_t_gates(is_complex: bool) -> None:
    """Verify compressed UCR works in Jasp concrete AOT mode with 0 controlled T-gates."""
    n = 5
    vec = _gaussian_state(n, is_complex=is_complex)

    def fn_ctrl():
        c = QuantumBool()
        qv = QuantumFloat(n)
        with control(c):
            prepare(qv, vec, method="mottonen", threshold=2e-2)
        return c, qv

    prim_names = {eqn.primitive.name for eqn in make_jaspr(fn_ctrl)().eqns}
    assert prim_names.isdisjoint(_FORBIDDEN_RUNTIME_MATH)

    ops = count_ops(meas_behavior="0")(fn_ctrl)()
    assert ops.get("t", 0) + ops.get("t_dg", 0) == 0
    uncompressed_ctrl_cx = (4 * ((1 << n) - 2) + 4) if is_complex else (2 * ((1 << n) - 2) + 2)
    assert ops.get("cx", 0) < uncompressed_ctrl_cx


def test_approx_threshold_validation_errors() -> None:
    """Verify invalid threshold usage raises descriptive ValueErrors."""
    vec = _gaussian_state(3)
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
