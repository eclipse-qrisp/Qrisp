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

"""Tests for the dictionary-based block-encoding constructor."""

import numpy as np
import pytest
from scipy.sparse import csr_array

from qrisp import QuantumFloat, h, prepare, terminal_sampling
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings.constructors.from_dictionary import (
    _dictionary_items,
    _lookup_low_depth,
    _lookup_sequential,
)
from qrisp.jasp import make_jaspr


def _check_rus(BE, M, v=None, atol=1e-6):
    """Assert that ``BE.apply_rus`` on the state ``v`` yields the distribution of ``M v``.

    ``v`` defaults to the uniform superposition.
    """
    N = M.shape[0]
    v = np.ones(N) if v is None else np.asarray(v)
    v = v / np.linalg.norm(v)

    def operand_prep():
        operand = QuantumFloat(int(np.log2(N)))
        prepare(operand, v)
        return operand

    @terminal_sampling
    def main():
        return BE.apply_rus(operand_prep)()

    res = main()
    w = M @ v
    expected = np.abs(w) ** 2 / np.sum(np.abs(w) ** 2)
    assert np.allclose([res.get(float(k), 0.0) for k in range(N)], expected, atol=atol)


def _laplacian(N):
    A = 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)
    A[0, N - 1] = A[N - 1, 0] = -1
    return A


# Small matrices with negative, repeated and complex values (and a zero column).
MATRICES = {
    "2x2_complex": np.array([[0.5, -1.0], [0.25j, 0.5]]),
    "4x4_mixed": np.array([[1.0, 0, -2, 0], [0, 0.5, 0, 0], [0, 0, 0, 1j], [2, 0, 0, 0.5]]),
    "4x4_repeated": np.array([[1.0, 1.0, 0, 0], [1.0, 0, 0, -1.0], [0, 0, 1.0, 0], [0, -1.0, 0, 0]]),
    # Few entries, so that the wide low-depth circuit stays small.
    "4x4_two_entries": np.array([[0, 0, 0, 0], [0, 0, 0, 0], [-1.0, 0, 0, 0], [0, 0.5j, 0, 0]]),
}


# ---------------------------------------------------------------------------
# Classical parts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dictionary_items(seed):
    rng = np.random.default_rng(seed)
    N = 8
    A = np.zeros((N, N))
    A.flat[rng.choice(N * N, 30, replace=False)] = rng.choice([1.0, -1.0, 0.5], 30)
    rows, cols = np.nonzero(A)
    values, items = _dictionary_items(rows, cols, A[rows, cols], decimals=12)
    reconstructed = np.zeros((N, N))
    reconstructed[rows, cols] = values[items]
    assert np.allclose(reconstructed, A)
    for item in range(len(values)):
        mask = items == item
        assert len(set(rows[mask])) == np.sum(mask)  # c_l is injective
        assert len(set(cols[mask])) == np.sum(mask)


@pytest.mark.parametrize("lookup", [_lookup_sequential, _lookup_low_depth])
def test_lookup(lookup):
    rng = np.random.default_rng(3)
    k, w = 4, 3
    addresses = rng.choice(2**k, 6, replace=False)
    words = rng.integers(1, 2**w, 6)  # lookups expect nonzero words
    table = dict(zip(addresses.tolist(), words.tolist()))

    @terminal_sampling
    def main():
        index, target = QuantumFloat(k), QuantumFloat(w)
        h(index)
        lookup([index[i] for i in range(k)], [target[i] for i in range(w)], addresses, words)
        return index, target

    res = main()
    expected = {(float(x), float(table.get(x, 0))): 2**-k for x in range(2**k)}
    assert res.keys() == expected.keys()
    assert np.allclose([res[key] for key in expected], list(expected.values()))


# ---------------------------------------------------------------------------
# Exact block-encodings
# ---------------------------------------------------------------------------


def _random_state(N, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=N) + 1j * rng.normal(size=N)


@pytest.mark.parametrize(
    ("method", "name"),
    [
        ("sequential", "2x2_complex"),
        ("sequential", "4x4_mixed"),
        ("sequential", "4x4_repeated"),
        ("low_depth", "2x2_complex"),
        ("low_depth", "4x4_two_entries"),
    ],
)
def test_dictionary_block(method, name):
    A = MATRICES[name]
    BE = BlockEncoding.from_dictionary(A, method=method)
    rows, cols = np.nonzero(A)
    values, _ = _dictionary_items(rows, cols, A[rows, cols], decimals=12)
    assert np.isclose(BE.alpha, np.sum(np.abs(values)))
    _check_rus(BE, A)
    _check_rus(BE, A, _random_state(A.shape[0]))


def test_dictionary_many_items():
    # 10 distinct values -> 4-qubit data index register.
    rng = np.random.default_rng(5)
    N = 4
    A = np.zeros((N, N))
    A.flat[rng.choice(N * N, 10, replace=False)] = np.arange(1, 11) * rng.choice([-1, 1], 10) / 10
    BE = BlockEncoding.from_dictionary(csr_array(A))  # sparse input
    assert np.isclose(BE.alpha, np.sum(np.abs(A)))
    _check_rus(BE, A, _random_state(N))


def test_dictionary_laplacian_subnormalization():
    BE = BlockEncoding.from_dictionary(_laplacian(8))
    assert np.isclose(BE.alpha, 4.0)


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


def test_low_depth_reduces_depth():
    A = _laplacian(8)
    res_seq = BlockEncoding.from_dictionary(A).resources(QuantumFloat(3))
    res_ld = BlockEncoding.from_dictionary(A, method="low_depth").resources(QuantumFloat(3))
    assert res_ld["depth"] < res_seq["depth"] / 4
    assert res_ld["qubits"] > res_seq["qubits"]


def test_jaspr_size_does_not_grow_with_matrix_data():
    # Holds for the sequential lookup only; the low-depth lookup allocates qubits per entry.
    n = 3
    sizes = []
    for nnz in [3, 30]:
        rng = np.random.default_rng(nnz)
        A = np.zeros((2**n, 2**n))
        A.flat[rng.choice(4**n, nnz, replace=False)] = rng.uniform(-1, 1, nnz)
        BE = BlockEncoding.from_dictionary(A)

        def main():
            operand = QuantumFloat(n)
            ancillas = BE.create_ancillas()
            BE.unitary(*ancillas, operand)
            return operand

        sizes.append(len(make_jaspr(main)().flatten_environments().eqns))
    assert sizes[0] == sizes[1]


# ---------------------------------------------------------------------------
# Application and composition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "name"), [("sequential", "4x4_mixed"), ("low_depth", "2x2_complex")])
def test_dictionary_apply_rus_and_dagger(method, name):
    A = MATRICES[name]
    BE = BlockEncoding.from_dictionary(A, method=method)
    _check_rus(BE, A)
    _check_rus(BE.dagger(), A.conj().T)


@pytest.mark.parametrize("method", ["sequential", "low_depth"])
def test_dictionary_poly(method):
    A = np.array([[0.4, -0.2], [-0.2, -0.3]])
    coeffs = np.array([0.1, 0.3, 0.5])
    P = coeffs[0] * np.eye(2) + coeffs[1] * A + coeffs[2] * A @ A
    BE = BlockEncoding.from_dictionary(A, method=method).poly(coeffs)
    _check_rus(BE, P)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_invalid_inputs():
    with pytest.raises(ValueError, match="square"):
        BlockEncoding.from_dictionary(np.ones((2, 4)))
    with pytest.raises(ValueError, match="power of two"):
        BlockEncoding.from_dictionary(np.ones((3, 3)))
    with pytest.raises(ValueError, match="zero"):
        BlockEncoding.from_dictionary(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="method"):
        BlockEncoding.from_dictionary(np.eye(2), method="fast")
