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

"""Shared helpers and fixtures for Iten and Möttönen state preparation tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from qrisp import QuantumBool, QuantumFloat, QuantumVariable, control, prepare

if TYPE_CHECKING:
    import jax

SV_ATOL: float = 1e-5
FORBIDDEN_RUNTIME_MATH = {"sin", "cos", "atan2", "sqrt", "exp", "complex", "div", "abs"}

EDGE_CASE_STATES = [
    pytest.param(np.array([0.0, 1.0, 0.0, 1j]), id="zero_leading_pairs"),
    pytest.param(np.array([0.0, 1.0, 1j, 0.0]), id="mixed_zero_leading"),
    pytest.param(np.array([1.0, 0.0, 0.0, 1j]), id="orthogonal_pair"),
    pytest.param(np.array([1.0, 0.0, 0.0, 1.0, 0.0, 1j, 1.0, 0.0]), id="orthogonal_3q"),
    pytest.param(np.array([1.0, 0.0]), id="n1_real_basis"),
    pytest.param(np.array([0.0, 1j]), id="n1_imag_basis"),
    pytest.param(np.ones(8) / np.sqrt(8), id="uniform_real_3q"),
    pytest.param(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1j]), id="ghz_3q"),
]


def random_state(n: int, is_complex: bool, seed: int) -> np.ndarray:
    """Return a reproducible normalized random n-qubit statevector."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=1 << n)
    if is_complex:
        vec = vec + 1j * rng.normal(size=1 << n)
    return vec / np.linalg.norm(vec)


def random_product_state(n: int) -> np.ndarray:
    """Return a reproducible normalized random n-qubit complex product state."""
    vec = np.array([1.0 + 0.0j])
    for q in range(n):
        vec = np.kron(vec, random_state(1, is_complex=True, seed=77 * n + q))
    return vec


def sparse_real_state(n: int) -> np.ndarray:
    """Return a reproducible sparse real n-qubit state."""
    rng = np.random.default_rng(500 + n)
    return np.array([rng.normal() if i % 3 == 0 else 0.0 for i in range(1 << n)])


def gaussian_state(n: int, is_complex: bool = False) -> np.ndarray:
    """Return a smooth normalized n-qubit Gaussian (optionally with linear phase)."""
    xs = np.linspace(-3.0, 3.0, 1 << n)
    amp = np.exp(-0.5 * xs**2)
    vec = amp * np.exp(1j * 0.7 * xs) if is_complex else amp
    return vec / np.linalg.norm(vec)


def max_cx_for(n: int, is_complex: bool, method: str) -> int:
    """Return the theoretical CNOT upper bound for exact ``method`` preparation."""
    if method == "iten":
        return max(0, (1 << n) - n - 1)
    return max(0, 2 * ((1 << n) - 2)) if is_complex else max(0, (1 << n) - 2)


def logical_statevector(qv: QuantumVariable, reversed: bool = False) -> np.ndarray:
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


def assert_static_prep(
    vec: np.ndarray | list,
    method: str,
    max_cx: int | None = None,
    reversed: bool = False,
):
    """Prepare ``vec`` in static mode, assert exact statevector + 0 ancillas + optional CX bound."""
    arr = np.asarray(vec)
    expected = arr / np.linalg.norm(arr)
    n = int(arr.size).bit_length() - 1

    qv = QuantumVariable(n)
    prepare(qv, vec, reversed=reversed, method=method)
    np.testing.assert_allclose(logical_statevector(qv, reversed=reversed), expected, atol=SV_ATOL)

    qc = qv.qs.compile()
    assert len(qc.qubits) == n
    if max_cx is not None:
        assert qc.count_ops().get("cx", 0) <= max_cx
    return qc


def assert_controlled_unitary(
    vec: np.ndarray,
    method: str,
    threshold: float = 0.0,
) -> None:
    """Verify controlled prepare() matches block_diag(I, U) on all 2**(n+1) basis states."""
    n = int(vec.size).bit_length() - 1
    qv_unc = QuantumVariable(n)
    prepare(qv_unc, vec, method=method, threshold=threshold)
    u_unc = qv_unc.qs.compile().get_unitary()

    ctrl = QuantumBool()
    qv_ctrl = QuantumVariable(n)
    with control(ctrl):
        prepare(qv_ctrl, vec, method=method, threshold=threshold)
    u_ctrl = qv_ctrl.qs.compile().get_unitary()

    dim = 1 << n
    expected = np.block([[np.eye(dim), np.zeros((dim, dim))], [np.zeros((dim, dim)), u_unc]])
    np.testing.assert_allclose(u_ctrl, expected, atol=1e-6)


def make_jasp_prep(
    n: int,
    method: str,
    const_vec: np.ndarray | jax.Array | None = None,
    controlled: bool = False,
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
