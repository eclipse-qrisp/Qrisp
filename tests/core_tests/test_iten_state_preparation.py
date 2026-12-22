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

"""Tests for native Iten/Möttönen state preparation and UCG synthesis."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import hadamard

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, control, h, invert, prepare
from qrisp.alg_primitives.state_preparation import prepare_func
from qrisp.alg_primitives.state_preparation.ucg_synthesis import fwht, u2_to_u3
from qrisp.jasp import count_ops, make_jaspr, num_qubits, terminal_sampling
from qrisp.misc.utility import EPSILON
from qrisp.simulator.unitary_management import u3matrix

_SV_ATOL: float = 1e-5
_FORBIDDEN_RUNTIME_MATH = {"sin", "cos", "atan2", "sqrt", "exp", "complex", "div", "abs"}


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _random_state(n: int, is_complex: bool, seed: int) -> np.ndarray:
    """Return a reproducible normalized random n-qubit statevector."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=1 << n)
    if is_complex:
        vec = vec + 1j * rng.normal(size=1 << n)
    return vec / np.linalg.norm(vec)


def _random_product_state(n: int) -> np.ndarray:
    """Return a reproducible normalized random n-qubit complex product state."""
    vec = np.array([1.0 + 0.0j])
    for q in range(n):
        vec = np.kron(vec, _random_state(1, is_complex=True, seed=77 * n + q))
    return vec


def _sparse_real_state(n: int) -> np.ndarray:
    """Return a reproducible sparse real n-qubit state."""
    rng = np.random.default_rng(500 + n)
    return np.array([rng.normal() if i % 3 == 0 else 0.0 for i in range(1 << n)])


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


def _assert_static_prep(
    vec: np.ndarray | list,
    max_cx: int | None = None,
    reversed: bool = False,
    method: str = "auto",
):
    """Prepare ``vec`` in static mode, assert exact statevector + 0 ancillas + optional CX bound."""
    arr = np.asarray(vec)
    expected = arr / np.linalg.norm(arr)
    n = int(arr.size).bit_length() - 1

    qv = QuantumVariable(n)
    prepare(qv, vec, reversed=reversed, method=method)
    np.testing.assert_allclose(_logical_statevector(qv, reversed=reversed), expected, atol=_SV_ATOL)

    qc = qv.qs.compile()
    assert len(qc.qubits) == n
    if max_cx is not None:
        assert qc.count_ops().get("cx", 0) <= max_cx
    return qc


def _make_jasp_prep(
    n: int,
    const_vec: np.ndarray | jax.Array | None = None,
    controlled: bool = False,
    method: str = "auto",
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
# Unit tests for ucg_synthesis primitives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_fwht_matches_hadamard(k: int) -> None:
    """Verify NumPy and JAX 1-D FWHT match explicit Hadamard multiplication."""
    x = np.random.default_rng(k).normal(size=1 << k)
    expected = hadamard(1 << k, dtype=float) @ x
    np.testing.assert_allclose(fwht(x), expected, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fwht(jnp.asarray(x))), expected, atol=1e-12)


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
# Concrete static mode tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("reversed", [False, True])
def test_static_random_dense(n: int, is_complex: bool, reversed: bool) -> None:
    """Verify exact statevector (including global phase), 0 ancillas, and CNOT upper bounds."""
    vec = _random_state(n, is_complex, seed=100 * n + 10 * int(is_complex) + int(reversed))
    max_cx = max(0, (1 << n) - n - 1) if is_complex else max(0, (1 << n) - 2)
    _assert_static_prep(vec, max_cx=max_cx, reversed=reversed)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "make_vec",
    [
        pytest.param(lambda n: np.eye(1 << n)[0], id="basis_0"),
        pytest.param(lambda n: -np.eye(1 << n)[0], id="basis_neg"),
        pytest.param(lambda n: 1j * np.eye(1 << n, dtype=np.complex128)[-1], id="basis_last_i"),
        pytest.param(lambda n: np.ones(1 << n) / np.sqrt(1 << n), id="uniform"),
        pytest.param(_random_product_state, id="complex_product"),
    ],
)
def test_static_pruning_zero_cnots(n: int, make_vec) -> None:
    """Verify basis, uniform, and complex product states prune down to 0 CNOTs."""
    _assert_static_prep(make_vec(n), max_cx=0)


def test_static_ghz_prunes_cnots() -> None:
    """Verify don't-care propagation reduces a 5-qubit complex GHZ state to <= n-1 CNOTs."""
    n = 5
    ghz = np.zeros(1 << n, dtype=np.complex128)
    ghz[0], ghz[-1] = 1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0)
    _assert_static_prep(ghz, max_cx=n - 1)


@pytest.mark.parametrize("phase", [1.0 + 0.0j, 1j, np.exp(0.4j)])
def test_static_uniform_phase_uses_real_path(phase: complex) -> None:
    """Verify real and uniform-phase complex arrays dispatch to pure UCR_y (no u3 gates)."""
    n = 4
    vec = (phase * _random_state(n, is_complex=False, seed=9)).astype(np.complex128)
    qc = _assert_static_prep(vec, max_cx=(1 << n) - 2)
    assert qc.count_ops().get("u3", 0) == 0


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "make_vec",
    [
        pytest.param(lambda n: _random_state(n, False, 500 + n), id="real"),
        pytest.param(lambda n: 1j * _random_state(n, False, 500 + n), id="imag"),
        pytest.param(lambda n: _random_state(n, True, 500 + n), id="complex"),
        pytest.param(_sparse_real_state, id="sparse_real"),
    ],
)
def test_static_custom_control_exact_unitary(n: int, make_vec) -> None:
    """Verify controlled prepare_iten matches block_diag(I, U) on all 2**(n+1) basis states."""
    vec = make_vec(n)

    qv_unc = QuantumVariable(n)
    prepare(qv_unc, vec, method="auto")
    u_unc = qv_unc.qs.compile().get_unitary()

    ctrl = QuantumBool()
    qv_ctrl = QuantumVariable(n)
    with control(ctrl):
        prepare(qv_ctrl, vec, method="auto")
    u_ctrl = qv_ctrl.qs.compile().get_unitary()

    dim = 1 << n
    expected = np.block([[np.eye(dim), np.zeros((dim, dim))], [np.zeros((dim, dim)), u_unc]])
    np.testing.assert_allclose(u_ctrl, expected, atol=1e-6)


def test_static_near_zero_amplitudes_and_list_input() -> None:
    """Verify Python list input and near-zero amplitudes prepare accurately."""
    _assert_static_prep([1.0, EPSILON, 0.0, 0.0, 0.0, EPSILON * 1j, -EPSILON, 0.0])


def test_issue_1116_qiskit_near_zero_regression() -> None:
    """Regression test for issue #1116 where Qiskit's StatePreparation fails on near-zero entries."""
    vec = np.array([-0.5, 1e-8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    vec /= np.linalg.norm(vec)
    qv = QuantumVariable(3)
    prepare(qv, vec, method="auto")
    np.testing.assert_allclose(_logical_statevector(qv), vec, atol=_SV_ATOL)


def test_static_control_and_invert() -> None:
    """Verify prepare_iten works inside control() and invert() environments."""
    vec = _random_state(3, is_complex=True, seed=123)
    ctrl = QuantumBool()
    qv = QuantumVariable(3)
    h(ctrl)
    with control(ctrl):
        prepare(qv, vec, method="auto")
        with invert():
            prepare(qv, vec, method="auto")
    h(ctrl)
    assert ctrl.get_measurement() == {False: 1.0}
    assert qv.get_measurement() == {"000": 1.0}


@pytest.mark.parametrize(
    ("bad_vec", "match"),
    [
        (np.array([1.0, 0.0]), "Statevector length must be 4"),
        (np.zeros(4), "zero norm"),
        (np.array([1.0, np.nan, 0.0, 0.0]), "non-finite"),
    ],
)
def test_validation_errors(bad_vec: np.ndarray, match: str) -> None:
    """Verify descriptive ValueErrors are raised on malformed inputs."""
    with pytest.raises(ValueError, match=match):
        prepare(QuantumVariable(2), bad_vec, method="iten")


def test_explicit_mottonen_and_iten_methods() -> None:
    """Verify explicit method='mottonen' and method='iten' work on concrete states."""
    n = 4
    complex_vec = _random_state(n, is_complex=True, seed=314)
    _assert_static_prep(complex_vec, max_cx=2 * ((1 << n) - 2), method="mottonen")
    _assert_static_prep(complex_vec, max_cx=(1 << n) - n - 1, method="iten")

    real_vec = _random_state(n, is_complex=False, seed=315)
    _assert_static_prep(real_vec, max_cx=(1 << n) - 2, method="mottonen")
    _assert_static_prep(real_vec, max_cx=(1 << n) - n - 1, method="iten")

    # Explicit mottonen on an exact complex state uses 0 controlled T-gates.
    ops = count_ops(meas_behavior="0")(_make_jasp_prep(n, const_vec=complex_vec, controlled=True, method="mottonen"))()
    assert ops.get("t", 0) + ops.get("t_dg", 0) == 0


def test_auto_does_not_call_qiskit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify method='auto' has zero Qiskit dependency for both arrays and dicts."""
    monkeypatch.setattr(prepare_func, "prepare_qiskit", lambda *a, **kw: pytest.fail("prepare_qiskit called"))

    vec = _random_state(3, is_complex=True, seed=5)
    qv = QuantumVariable(3)
    qv.init_state(vec)
    np.testing.assert_allclose(_logical_statevector(qv), vec, atol=_SV_ATOL)

    qf = QuantumFloat(3)
    qf.init_state({1: 0.6, 5: 0.8j})
    sv_fn = qf.qs.statevector("function")
    assert abs(sv_fn({qf: 1}) - 0.6) < _SV_ATOL
    assert abs(sv_fn({qf: 5}) - 0.8j) < _SV_ATOL


# ---------------------------------------------------------------------------
# Jasp mode tests: concrete AOT vs. traced JAX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("as_jax", [False, True])
def test_jasp_concrete_is_aot(is_complex: bool, as_jax: bool) -> None:
    """Concrete NumPy and captured JAX arrays synthesize AOT with zero runtime math in Jaspr."""
    n = 4
    vec_np = _random_state(n, is_complex, seed=20 + int(is_complex))
    vec = jnp.asarray(vec_np) if as_jax else vec_np
    fn = _make_jasp_prep(n, const_vec=vec)

    prim_names = {eqn.primitive.name for eqn in make_jaspr(fn)().eqns}
    assert prim_names.isdisjoint(_FORBIDDEN_RUNTIME_MATH), f"Unexpected runtime math ops: {prim_names}"
    assert num_qubits(meas_behavior="0")(fn)()["peak_allocations"] == n

    expected_max = ((1 << n) - n - 1) if is_complex else ((1 << n) - 2)
    assert count_ops(meas_behavior="0")(fn)().get("cx", 0) <= expected_max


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


@pytest.mark.parametrize("n", [2, 3, 4, 5])
@pytest.mark.parametrize("is_complex", [False, True])
def test_jasp_custom_control_bounds(n: int, is_complex: bool) -> None:
    """Verify controlled Jasp bounds: 0 T-gates for real/traced-complex, O(n) T-gates for concrete complex."""
    vec = _random_state(n, is_complex, seed=700 * n + int(is_complex))

    traced_ops = count_ops(meas_behavior="0")(_make_jasp_prep(n, controlled=True))(jnp.asarray(vec))
    assert traced_ops.get("t", 0) + traced_ops.get("t_dg", 0) == 0
    assert traced_ops.get("cx", 0) <= ((4 * ((1 << n) - 2) + 4) if is_complex else (2 * ((1 << n) - 2) + 2))

    concrete_ops = count_ops(meas_behavior="0")(_make_jasp_prep(n, const_vec=vec, controlled=True))()
    t_count = concrete_ops.get("t", 0) + concrete_ops.get("t_dg", 0)
    if is_complex:
        assert t_count <= 7 * (n - 1)
        assert concrete_ops.get("cx", 0) <= 3 * ((1 << n) - 2) + 6 * (n - 1) + 2
    else:
        assert t_count == 0
        assert concrete_ops.get("cx", 0) <= 2 * ((1 << n) - 2) + 2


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


def _gaussian_state(n: int, is_complex: bool = False) -> np.ndarray:
    """Return a smooth normalized n-qubit Gaussian (optionally with linear phase)."""
    xs = np.linspace(-3.0, 3.0, 1 << n)
    amp = np.exp(-0.5 * xs**2)
    vec = amp * np.exp(1j * 0.7 * xs) if is_complex else amp
    return vec / np.linalg.norm(vec)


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
