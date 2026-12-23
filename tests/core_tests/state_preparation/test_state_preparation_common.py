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

"""Shared exact numerical tests run against both Iten and Möttönen state preparation.

Every test is parametrized over ``method in {"iten", "mottonen"}`` and covers:
- Dense random real/complex statevectors (``n = 1..6``, little- and big-endian)
  with 0 ancillas, exact global phase, and theoretical CNOT upper bounds.
- Control pruning on basis, uniform, complex product, and 5-qubit GHZ states.
- Controlled preparation unitaries matching ``block_diag(I, U)`` (``n = 1..4``).
- Control/invert composition and non-zero qubit offset in a shared session.
- Input edge cases: Python lists, near-zero amplitudes (incl. issue #1116),
  ``int64``/``float32``/``complex64`` dtypes, zero-leading pairs, and orthogonal pairs.
"""

from __future__ import annotations

import numpy as np
import pytest
from _state_preparation_helpers import (
    SV_ATOL,
    assert_controlled_unitary,
    assert_static_prep,
    logical_statevector,
    max_cx_for,
    random_product_state,
    random_state,
    sparse_real_state,
)

from qrisp import QuantumBool, QuantumVariable, control, h, invert, prepare
from qrisp.misc.utility import EPSILON

_EDGE_CASE_STATES = [
    pytest.param(np.array([0.0, 1.0, 0.0, 1j]), id="zero_leading_pairs"),
    pytest.param(np.array([0.0, 1.0, 1j, 0.0]), id="mixed_zero_leading"),
    pytest.param(np.array([1.0, 0.0, 0.0, 1j]), id="orthogonal_pair"),
    pytest.param(np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1j, 1.0, 0.0]), id="orthogonal_3q"),
    pytest.param(np.array([1.0, 0.0]), id="n1_real_basis"),
    pytest.param(np.array([0.0, 1j]), id="n1_imag_basis"),
    pytest.param(np.ones(8) / np.sqrt(8), id="uniform_real_3q"),
    pytest.param(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1j]), id="ghz_3q"),
]


@pytest.fixture(params=["iten", "mottonen"])
def method(request: pytest.FixtureRequest) -> str:
    """Parametrize every test in this module over both native exact backends."""
    return str(request.param)


# ---------------------------------------------------------------------------
# Numerical tests (run identically for method="iten" and method="mottonen")
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("reversed", [False, True])
def test_static_random_dense(method: str, n: int, is_complex: bool, reversed: bool) -> None:
    """Verify exact statevector (including global phase), 0 ancillas, and CNOT upper bounds."""
    vec = random_state(n, is_complex, seed=100 * n + 10 * int(is_complex) + int(reversed))
    assert_static_prep(vec, method, max_cx=max_cx_for(n, is_complex, method), reversed=reversed)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "make_vec",
    [
        pytest.param(lambda n: np.eye(1 << n)[0], id="basis_0"),
        pytest.param(lambda n: -np.eye(1 << n)[0], id="basis_neg"),
        pytest.param(lambda n: 1j * np.eye(1 << n, dtype=np.complex128)[-1], id="basis_last_i"),
        pytest.param(lambda n: np.ones(1 << n) / np.sqrt(1 << n), id="uniform"),
        pytest.param(random_product_state, id="complex_product"),
    ],
)
def test_static_pruning_zero_cnots(method: str, n: int, make_vec) -> None:
    """Verify basis, uniform, and complex product states prune down to 0 CNOTs (except wrapped Möttönen phases)."""
    # Möttönen compares raw unwrapped angles in reduce_controls, so wrapped sums of qubit phases don't prune to 0 CX.
    max_cx = max_cx_for(n, True, method) if (method == "mottonen" and make_vec is random_product_state) else 0
    assert_static_prep(make_vec(n), method, max_cx=max_cx)


def test_static_ghz_prunes_cnots(method: str) -> None:
    """Verify don't-care propagation prunes a 5-qubit complex GHZ state."""
    n = 5
    ghz = np.zeros(1 << n, dtype=np.complex128)
    ghz[0], ghz[-1] = 1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0)
    max_cx = (n - 1) if method == "iten" else 4 * (n - 1)
    assert_static_prep(ghz, method, max_cx=max_cx)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "make_vec",
    [
        pytest.param(lambda n: random_state(n, False, 500 + n), id="real"),
        pytest.param(lambda n: 1j * random_state(n, False, 500 + n), id="imag"),
        pytest.param(lambda n: random_state(n, True, 500 + n), id="complex"),
        pytest.param(sparse_real_state, id="sparse_real"),
    ],
)
def test_static_custom_control_exact_unitary(method: str, n: int, make_vec) -> None:
    """Verify controlled prepare matches block_diag(I, U) on all 2**(n+1) basis states."""
    assert_controlled_unitary(make_vec(n), method)


def test_static_near_zero_amplitudes_and_list_input(method: str) -> None:
    """Verify Python list input and near-zero amplitudes prepare accurately."""
    assert_static_prep([1.0, EPSILON, 0.0, 0.0, 0.0, EPSILON * 1j, -EPSILON, 0.0], method)


def test_issue_1116_qiskit_near_zero_regression(method: str) -> None:
    """Regression test for issue #1116 where Qiskit's StatePreparation fails on near-zero entries."""
    # Tight atol so a sign flip on the 1e-8 entry (error ~2e-8) fails.
    assert_static_prep([-0.5, 1e-8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], method, atol=1e-12)


def test_static_control_and_invert(method: str) -> None:
    """Verify prepare works inside control() and invert() environments."""
    vec = random_state(3, is_complex=True, seed=123)
    ctrl = QuantumBool()
    qv = QuantumVariable(3)
    h(ctrl)
    with control(ctrl):
        prepare(qv, vec, method=method)
        with invert():
            prepare(qv, vec, method=method)
    h(ctrl)
    assert ctrl.get_measurement() == {False: 1.0}
    assert qv.get_measurement() == {"000": 1.0}


@pytest.mark.parametrize("dtype", [np.int64, np.float32, np.complex64])
def test_prepare_input_dtypes(method: str, dtype) -> None:
    """Verify integer, float32, and complex64 statevectors are coerced and prepared accurately."""
    vec = np.array([1, 2, 0, 2], dtype=dtype)
    if np.issubdtype(dtype, np.complexfloating):
        vec = vec + np.array([0, 1j, 0, -1j], dtype=dtype)
    assert_static_prep(vec, method)


@pytest.mark.parametrize("vec", _EDGE_CASE_STATES)
@pytest.mark.parametrize("reversed", [False, True])
def test_explicit_edge_case_states(method: str, vec: np.ndarray, reversed: bool) -> None:
    """Verify zero-leading/orthogonal pairs, basis, uniform, and GHZ states."""
    n = int(vec.size).bit_length() - 1
    assert_static_prep(vec, method, max_cx=max_cx_for(n, np.iscomplexobj(vec), method), reversed=reversed)


@pytest.mark.parametrize("reversed", [False, True])
def test_prepare_with_preallocated_qubits(method: str, reversed: bool) -> None:
    """Verify prepare() works when target qubits do not start at circuit index 0."""
    n = 3
    vec = random_state(n, is_complex=True, seed=404)
    offset = QuantumVariable(2)
    h(offset[0])
    qv = QuantumVariable(n, qs=offset.qs)
    prepare(qv, vec, reversed=reversed, method=method)

    # logical_statevector conditions on all non-target qubits = 0 (amplitude 1/sqrt(2) from h(offset[0])).
    np.testing.assert_allclose(logical_statevector(qv, reversed=reversed) * np.sqrt(2.0), vec, atol=SV_ATOL)
