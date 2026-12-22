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

"""Tests for native Iten et al. (2016) state preparation, UCG synthesis, and prepare() dispatch."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, control, h, invert, prepare
from qrisp.alg_primitives.state_preparation import prepare_func
from qrisp.alg_primitives.state_preparation.ucg_synthesis import u2_to_u3
from qrisp.jasp import count_ops, make_jaspr, num_qubits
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
    method: str = "iten",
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
    method: str = "iten",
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


def _assert_controlled_unitary(
    vec: np.ndarray,
    method: str = "iten",
) -> None:
    """Verify controlled prepare() matches block_diag(I, U) on all 2**(n+1) basis states."""
    n = int(vec.size).bit_length() - 1
    qv_unc = QuantumVariable(n)
    prepare(qv_unc, vec, method=method)
    u_unc = qv_unc.qs.compile().get_unitary()

    ctrl = QuantumBool()
    qv_ctrl = QuantumVariable(n)
    with control(ctrl):
        prepare(qv_ctrl, vec, method=method)
    u_ctrl = qv_ctrl.qs.compile().get_unitary()

    dim = 1 << n
    expected = np.block([[np.eye(dim), np.zeros((dim, dim))], [np.zeros((dim, dim)), u_unc]])
    np.testing.assert_allclose(u_ctrl, expected, atol=1e-6)


# ---------------------------------------------------------------------------
# Numerical tests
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
    _assert_controlled_unitary(make_vec(n), method="iten")


def test_static_near_zero_amplitudes_and_list_input() -> None:
    """Verify Python list input and near-zero amplitudes prepare accurately."""
    _assert_static_prep([1.0, EPSILON, 0.0, 0.0, 0.0, EPSILON * 1j, -EPSILON, 0.0])


def test_issue_1116_qiskit_near_zero_regression() -> None:
    """Regression test for issue #1116 where Qiskit's StatePreparation fails on near-zero entries."""
    _assert_static_prep([-0.5, 1e-8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], method="iten")


def test_static_control_and_invert() -> None:
    """Verify prepare_iten works inside control() and invert() environments."""
    vec = _random_state(3, is_complex=True, seed=123)
    ctrl = QuantumBool()
    qv = QuantumVariable(3)
    h(ctrl)
    with control(ctrl):
        prepare(qv, vec, method="iten")
        with invert():
            prepare(qv, vec, method="iten")
    h(ctrl)
    assert ctrl.get_measurement() == {False: 1.0}
    assert qv.get_measurement() == {"000": 1.0}


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.complex64])
def test_prepare_input_dtypes(dtype) -> None:
    """Verify integer, float32, and complex64 statevectors are coerced and prepared accurately."""
    vec = np.array([1, 2, 0, 2], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        vec = vec + np.array([0, 1j, 0, -1j], dtype=dtype)
    _assert_static_prep(vec, method="iten")


@pytest.mark.parametrize(
    "vec",
    [
        pytest.param(np.array([0.0, 1.0, 0.0, 1j]), id="zero_leading_pairs"),
        pytest.param(np.array([0.0, 1.0, 1j, 0.0]), id="mixed_zero_leading"),
        pytest.param(np.array([1.0, 0.0, 0.0, 1j]), id="orthogonal_pair"),
        pytest.param(np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1j, 1.0, 0.0]), id="orthogonal_3q"),
        pytest.param(np.array([1.0, 0.0]), id="n1_real_basis"),
        pytest.param(np.array([0.0, 1j]), id="n1_imag_basis"),
        pytest.param(np.ones(8) / np.sqrt(8), id="uniform_real_3q"),
        pytest.param(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1j]), id="ghz_3q"),
    ],
)
@pytest.mark.parametrize("reversed", [False, True])
def test_iten_explicit_edge_case_states(vec: np.ndarray, reversed: bool) -> None:
    """Verify explicit method='iten' handles zero-leading/orthogonal pairs, basis, uniform, and GHZ states."""
    n = int(vec.size).bit_length() - 1
    _assert_static_prep(vec, max_cx=max(0, (1 << n) - n - 1), reversed=reversed, method="iten")


@pytest.mark.parametrize("method", ["iten", "mottonen"])
@pytest.mark.parametrize("reversed", [False, True])
def test_prepare_with_preallocated_qubits(method: str, reversed: bool) -> None:
    """Verify prepare() works when target qubits do not start at circuit index 0."""
    n = 3
    vec = _random_state(n, is_complex=True, seed=404)
    offset = QuantumVariable(2)
    h(offset[0])
    qv = QuantumVariable(n, qs=offset.qs)
    prepare(qv, vec, reversed=reversed, method=method)

    # _logical_statevector conditions on all non-target qubits = 0 (amplitude 1/sqrt(2) from h(offset[0])).
    np.testing.assert_allclose(_logical_statevector(qv, reversed=reversed) * np.sqrt(2.0), vec, atol=_SV_ATOL)


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("method", ["mottonen", "iten"])
def test_explicit_mottonen_and_iten_methods(is_complex: bool, method: str) -> None:
    """Verify explicit method='mottonen' and method='iten' work on concrete real and complex states."""
    n = 4
    vec = _random_state(n, is_complex=is_complex, seed=314 + int(is_complex))
    if method == "iten":
        max_cx = (1 << n) - n - 1
    else:
        max_cx = (2 * ((1 << n) - 2)) if is_complex else ((1 << n) - 2)
    _assert_static_prep(vec, max_cx=max_cx, method=method)


# ---------------------------------------------------------------------------
# Validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_vec,match", [
    (np.array([1.0, 0.0]), "Statevector length must be 4"),
    (np.zeros(4), "zero norm"),
    (np.array([1.0, np.nan, 0.0, 0.0]), "non-finite"),
    (np.array([1.0, np.inf, 0.0, 0.0]), "non-finite"),
])
def test_validation_errors(bad_vec: np.ndarray, match: str) -> None:
    """Verify descriptive ValueErrors are raised on malformed inputs."""
    with pytest.raises(ValueError, match=match):
        prepare(QuantumVariable(2), bad_vec, method="iten")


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
# Jasp tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("as_jax", [False, True])
def test_jasp_concrete_is_aot(is_complex: bool, as_jax: bool) -> None:
    """Concrete NumPy and captured JAX arrays synthesize AOT via Iten with zero runtime math in Jaspr."""
    n = 4
    vec_np = _random_state(n, is_complex, seed=20 + int(is_complex))
    vec = jnp.asarray(vec_np) if as_jax else vec_np
    fn = _make_jasp_prep(n, const_vec=vec, method="iten")

    prim_names = {eqn.primitive.name for eqn in make_jaspr(fn)().eqns}
    assert prim_names.isdisjoint(_FORBIDDEN_RUNTIME_MATH), f"Unexpected runtime math ops: {prim_names}"
    assert num_qubits(meas_behavior="0")(fn)()["peak_allocations"] == n
    assert count_ops(meas_behavior="0")(fn)().get("cx", 0) <= (1 << n) - n - 1


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_jasp_custom_control_bounds(n: int) -> None:
    """Verify controlled concrete complex Iten uses O(n) T-gates and expected CNOT count."""
    vec = _random_state(n, is_complex=True, seed=700 * n + 1)
    ops = count_ops(meas_behavior="0")(_make_jasp_prep(n, const_vec=vec, controlled=True, method="iten"))()
    assert ops.get("t", 0) + ops.get("t_dg", 0) <= 7 * (n - 1)
    assert ops.get("cx", 0) <= 3 * ((1 << n) - 2) + 6 * (n - 1) + 2
