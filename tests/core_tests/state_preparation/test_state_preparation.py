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

"""Generic tests for :func:`qrisp.prepare`: validation, dtype coercion, and method dispatch."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from _state_preparation_helpers import (
    SV_ATOL,
    assert_static_prep,
    gaussian_state,
    logical_statevector,
    random_state,
)

from qrisp import QuantumFloat, QuantumVariable, prepare
from qrisp.alg_primitives.state_preparation import prepare_func
from qrisp.jasp import make_jaspr, terminal_sampling


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_vec", "match"),
    [
        (np.array([1.0, 0.0]), "Statevector length must be 4 for 2 qubits, got 2"),
        (np.zeros(4), "zero norm"),
        (np.array([1.0, np.nan, 0.0, 0.0]), "non-finite"),
        (np.array([1.0, np.inf, 0.0, 0.0]), "non-finite"),
    ],
)
def test_validation_errors(bad_vec: np.ndarray, match: str) -> None:
    """Verify descriptive ValueErrors are raised on malformed statevectors."""
    with pytest.raises(ValueError, match=match):
        prepare(QuantumVariable(2), bad_vec)


def test_error_unrecognized_method() -> None:
    """Verify an unrecognized method name raises a descriptive ValueError."""
    with pytest.raises(
        ValueError,
        match="method must be 'auto', 'iten', 'mottonen', 'qiskit', or 'qswitch'",
    ):
        prepare(QuantumVariable(2), np.array([1j, 0, 0, 0]), method="unknown_method")


def test_traced_length_must_be_power_of_two() -> None:
    """Verify non-power-of-two lengths raise ValueError under Jasp tracing."""

    def traced_bad_len(v):
        qv = QuantumFloat(2)
        prepare(qv, v)
        return qv

    with pytest.raises(ValueError, match="power of two"):
        make_jaspr(traced_bad_len)(jnp.ones(3))


@pytest.mark.parametrize("method", ["qiskit", "iten", "qswitch"])
def test_threshold_rejected_for_unsupported_methods(method: str) -> None:
    """Verify threshold > 0 is rejected for methods other than 'auto' and 'mottonen'."""
    with pytest.raises(ValueError, match="method='auto' or 'mottonen'"):
        prepare(QuantumVariable(3), gaussian_state(3), method=method, threshold=1e-2)


def test_threshold_negative_and_traced_errors() -> None:
    """Verify negative threshold and traced-array threshold/iten raise ValueErrors."""
    vec = gaussian_state(3)
    with pytest.raises(ValueError, match="non-negative"):
        prepare(QuantumVariable(3), vec, threshold=-1e-3)

    def traced_thresh(v):
        qv = QuantumFloat(3)
        prepare(qv, v, threshold=1e-2)
        return qv

    with pytest.raises(ValueError, match="concrete statevectors"):
        make_jaspr(traced_thresh)(jnp.asarray(vec))

    def traced_iten(v):
        qv = QuantumFloat(3)
        prepare(qv, v, method="iten")
        return qv

    with pytest.raises(ValueError, match="concrete statevectors"):
        make_jaspr(traced_iten)(jnp.asarray(vec))


# ---------------------------------------------------------------------------
# Dtype coercion & method selection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.complex64])
def test_prepare_input_dtypes(dtype) -> None:
    """Verify integer, float32, and complex64 statevectors are coerced and prepared accurately."""
    vec = np.array([1, 2, 0, 2], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        vec = vec + np.array([0, 1j, 0, -1j], dtype=dtype)
    assert_static_prep(vec, "auto")


@pytest.mark.parametrize(
    ("vec", "threshold", "expected"),
    [
        pytest.param(random_state(3, is_complex=False, seed=1), 0.0, "mottonen", id="real_exact"),
        pytest.param(1j * random_state(3, is_complex=False, seed=2), 0.0, "mottonen", id="uniform_phase"),
        pytest.param(random_state(3, is_complex=True, seed=3), 0.0, "iten", id="complex_exact"),
        pytest.param(gaussian_state(3, is_complex=True), 1e-2, "mottonen", id="complex_approx"),
    ],
)
def test_method_auto_dispatch_concrete(
    monkeypatch: pytest.MonkeyPatch,
    vec: np.ndarray,
    threshold: float,
    expected: str,
) -> None:
    """Verify method='auto' selects the expected native backend for concrete inputs."""
    called: list[str] = []
    monkeypatch.setattr(prepare_func, "prepare_iten", lambda *a, **kw: called.append("iten"))
    monkeypatch.setattr(prepare_func, "prepare_mottonen", lambda *a, **kw: called.append("mottonen"))
    monkeypatch.setattr(prepare_func, "prepare_qiskit", lambda *a, **kw: pytest.fail("prepare_qiskit called"))

    prepare(QuantumVariable(3), vec, method="auto", threshold=threshold)
    assert called == [expected]


@pytest.mark.parametrize("is_complex", [False, True])
def test_method_auto_dispatch_traced(monkeypatch: pytest.MonkeyPatch, is_complex: bool) -> None:
    """Verify method='auto' always selects Möttönen for traced JAX inputs."""
    called: list[str] = []
    monkeypatch.setattr(prepare_func, "prepare_iten", lambda *a, **kw: called.append("iten"))
    monkeypatch.setattr(prepare_func, "prepare_mottonen", lambda *a, **kw: called.append("mottonen"))

    vec = jnp.asarray(random_state(3, is_complex=is_complex, seed=10 + int(is_complex)))

    def traced_fn(v):
        qv = QuantumFloat(3)
        prepare(qv, v, method="auto")
        return qv

    make_jaspr(traced_fn)(vec)
    assert called == ["mottonen"]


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


def test_init_state_dict_quantum_float() -> None:
    """Test state preparation for QuantumFloat with a dictionary."""
    qf = QuantumFloat(4, -2, signed=True)

    state_dic = {
        2.75: 1 / 4**0.5,
        -1.5: -1 / 4**0.5,
        2: 1 / 4**0.5,
        3: 1j / 4**0.5,
    }

    qf.init_state(state_dic)

    debugger = qf.qs.statevector("function")

    assert np.abs(debugger({qf: 2.75}) - 0.5) < 1e-5
    assert np.abs(debugger({qf: -1.5}) + 0.5) < 1e-5
    assert np.abs(debugger({qf: 3}) - 0.5j) < 1e-5


def test_float16_norm_overflow_regression() -> None:
    """Verify float16 vectors whose unpromoted norm overflows still normalize and prepare accurately."""
    vec = np.array([200.0, 200.0, 0.0, 0.0], dtype=np.float16)
    expected = np.array([1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), 0.0, 0.0])
    qv = QuantumVariable(2)
    prepare(qv, vec, method="auto")
    np.testing.assert_allclose(logical_statevector(qv), expected, atol=SV_ATOL)


@pytest.mark.parametrize("method", ["auto", "qswitch"])
def test_small_nonzero_captured_vector_regression(method: str) -> None:
    """Verify small nonzero captured vectors like [1e-9, 1e-9] are normalized instead of rejected as zero."""
    vec = np.array([1e-9, 1e-9])

    @terminal_sampling(shots=200)
    def main():
        qv = QuantumVariable(1)
        prepare(qv, vec, method=method)
        return qv

    probs = main()
    assert set(probs.keys()) == {0, 1}


def test_small_nonzero_traced_vector_regression() -> None:
    """Verify small nonzero traced vectors like [1e-13, 1e-13] normalize to |+> instead of staying in |0>."""

    @terminal_sampling(shots=200)
    def main(vec):
        qv = QuantumVariable(1)
        prepare(qv, vec, method="auto")
        return qv

    probs = main(jnp.array([1e-13, 1e-13]))
    assert set(probs.keys()) == {0, 1}
