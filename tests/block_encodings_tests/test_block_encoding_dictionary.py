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

"""Tests for the dictionary-based method of BlockEncoding.from_array."""

import numpy as np
import pytest
from scipy.sparse import coo_array, csr_array, csr_matrix

from qrisp import QuantumFloat, h, multi_measurement, prepare, terminal_sampling
from qrisp.block_encodings import BlockEncoding
from qrisp.block_encodings.constructors._data_loading_compat import _unary_lookup
from qrisp.block_encodings.constructors.from_array.dictionary import (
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
    # Entries only in row 0 / col 0 exercise empty lookup tables in O_c2 / O_c3.
    "2x2_row0": np.array([[1.0, -0.5], [0.0, 0.0]]),
    "2x2_col0": np.array([[1.0, 0.0], [-0.5, 0.0]]),
    # Single data item (s0 = 1).
    "2x2_single_item": -0.5 * np.eye(2),
}

_HERMITIAN_2X2 = np.array([[2.0, 1.0], [1.0, 2.0]])
_HERMITIAN_4X4 = np.array([[2.0, 1.0, 0, 1.0], [1.0, 2.0, 1.0, 0], [0, 1.0, 2.0, 1.0], [1.0, 0, 1.0, 2.0]])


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


def test_dictionary_items_optimal_coloring():
    # Greedy first-fit in row-major order uses 3 items (alpha=3); optimal coloring uses 2 (alpha=2).
    A = np.zeros((4, 4))
    for r, c in [(0, 0), (0, 2), (1, 1), (1, 2)]:
        A[r, c] = 1.0
    BE = BlockEncoding.from_array(A, method="dictionary")
    assert np.isclose(BE.alpha, 2.0)


@pytest.mark.parametrize("lookup", [_lookup_sequential, _lookup_low_depth, _unary_lookup])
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
    ("lookup", "name"),
    [
        ("sequential", "2x2_complex"),
        ("sequential", "4x4_mixed"),
        ("sequential", "4x4_repeated"),
        ("sequential", "2x2_row0"),
        ("sequential", "2x2_col0"),
        ("sequential", "2x2_single_item"),
        ("low_depth", "2x2_complex"),
        ("low_depth", "4x4_two_entries"),
        ("low_depth", "2x2_row0"),
        ("low_depth", "2x2_col0"),
        ("low_depth", "2x2_single_item"),
        ("unary", "2x2_complex"),
        ("unary", "4x4_mixed"),
        ("unary", "4x4_repeated"),
        ("unary", "4x4_two_entries"),
        ("unary", "2x2_row0"),
        ("unary", "2x2_col0"),
        ("unary", "2x2_single_item"),
    ],
)
def test_dictionary_block(lookup, name):
    A = MATRICES[name]
    BE = BlockEncoding.from_array(A, method="dictionary", lookup=lookup)
    rows, cols = np.nonzero(A)
    values, _ = _dictionary_items(rows, cols, A[rows, cols], decimals=12)
    assert np.isclose(BE.alpha, np.sum(np.abs(values)))
    _check_rus(BE, A)
    _check_rus(BE, A, _random_state(A.shape[0]))


@pytest.mark.parametrize("sparse_cls", [csr_array, csr_matrix])
def test_dictionary_many_items(sparse_cls):
    # 10 distinct values -> 4-qubit data index register.
    rng = np.random.default_rng(5)
    N = 4
    A = np.zeros((N, N))
    A.flat[rng.choice(N * N, 10, replace=False)] = np.arange(1, 11) * rng.choice([-1, 1], 10) / 10
    BE = BlockEncoding.from_array(sparse_cls(A), method="dictionary")  # sparse input
    assert np.isclose(BE.alpha, np.sum(np.abs(A)))
    _check_rus(BE, A, _random_state(N))


def test_dictionary_decimals():
    A = np.array([[1.0, 1e-13], [-1e-13, 1.0 + 1e-13]])
    BE = BlockEncoding.from_array(A, method="dictionary", decimals=12)
    assert np.isclose(BE.alpha, 1.0)
    _check_rus(BE, np.eye(2), _random_state(2))


def test_dictionary_list_input():
    A = [[2.0, 1.0], [1.0, 2.0]]
    BE = BlockEncoding.from_array(A, method="dictionary", hermitian=True)
    assert BE.is_hermitian
    assert np.isclose(BE.alpha, 3.0)
    _check_rus(BE, np.asarray(A))


@pytest.mark.parametrize("sparse_cls", [coo_array, csr_array, csr_matrix])
def test_dictionary_sparse_non_power_of_two(sparse_cls):
    A = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
    BE = BlockEncoding.from_array(sparse_cls(A), method="dictionary")
    assert np.isclose(BE.alpha, 4.0)
    _check_rus(BE, np.pad(A, ((0, 1), (0, 1))), _random_state(4, seed=2))


def test_dictionary_zero_after_rounding():
    with pytest.raises(ValueError, match="zero after rounding"):
        BlockEncoding.from_array(1e-6 * np.eye(2), method="dictionary", decimals=3)


def test_dictionary_laplacian_subnormalization():
    BE = BlockEncoding.from_array(_laplacian(8), method="dictionary")
    assert np.isclose(BE.alpha, 4.0)


def test_dictionary_wider_operand():
    # A 2x2 block-encoding on a 2-qubit (4-dim) register applies kron(I_2, A).
    A = MATRICES["2x2_complex"]
    BE = BlockEncoding.from_array(A, method="dictionary")
    _check_rus(BE, np.kron(np.eye(2), A), _random_state(4, seed=1))


@pytest.mark.parametrize("hermitian", [False, True])
def test_dictionary_non_power_of_two(hermitian):
    # Non-power-of-two 3x3 matrix is zero-padded to 4x4 at no extra gate or alpha cost.
    A = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]])
    A_pad = np.pad(A, ((0, 1), (0, 1)))
    BE = BlockEncoding.from_array(A, method="dictionary", hermitian=hermitian)
    assert np.isclose(BE.alpha, 4.0)
    assert BE.is_hermitian is hermitian
    _check_rus(BE, A_pad, _random_state(4, seed=2))


@pytest.mark.parametrize("lookup", ["sequential", "low_depth", "unary"])
@pytest.mark.parametrize("name", ["2x2_complex", "2x2_row0", "2x2_single_item"])
def test_dictionary_static_mode(lookup, name):
    A = MATRICES[name]
    N = A.shape[0]
    n = int(np.log2(N))
    BE = BlockEncoding.from_array(A, method="dictionary", lookup=lookup)

    operand = QuantumFloat(n)
    h(operand)
    ancillas = BE.apply(operand)

    counts = multi_measurement(ancillas + [operand])
    zero_anc = tuple(anc.decoder(0) for anc in ancillas)
    postselected = {int(k[-1]): p for k, p in counts.items() if k[:-1] == zero_anc}
    total = sum(postselected.values())
    probs = np.array([postselected.get(k, 0.0) / total for k in range(N)])

    v = np.ones(N) / np.sqrt(N)
    w = A @ v
    expected = np.abs(w) ** 2 / np.sum(np.abs(w) ** 2)
    # multi_measurement rounds probabilities to 5 decimals, which post-selection amplifies.
    assert np.allclose(probs, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Hermitian block-encodings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lookup", "A"),
    [
        ("sequential", _HERMITIAN_2X2),  # m == n (no idx_hi padding)
        ("sequential", _HERMITIAN_4X4),  # m < n
        ("low_depth", _HERMITIAN_2X2),
        ("unary", _HERMITIAN_2X2),
        ("unary", _HERMITIAN_4X4),
    ],
)
def test_dictionary_hermitian(lookup, A):
    BE = BlockEncoding.from_array(A, method="dictionary", lookup=lookup, hermitian=True)
    assert BE.is_hermitian
    _check_rus(BE, A)
    _check_rus(BE, A, _random_state(A.shape[0]))
    _check_rus(BE.dagger(), A)


@pytest.mark.parametrize("lookup", ["sequential", "low_depth", "unary"])
def test_dictionary_hermitian_involutory_and_poly(lookup):
    A = _HERMITIAN_2X2
    BE = BlockEncoding.from_array(A, method="dictionary", lookup=lookup, hermitian=True)

    # U_A is Hermitian iff U_A^2 = I; check on |0>_anc |+>_sys.
    @terminal_sampling
    def apply_twice():
        operand = QuantumFloat(1)
        h(operand)
        ancillas = BE.create_ancillas()
        BE.unitary(*ancillas, operand)
        BE.unitary(*ancillas, operand)
        return (*ancillas, operand)

    res = apply_twice()
    assert len(res) == 2
    assert {k[-1] for k in res} == {0.0, 1.0}
    assert all(a in (0, 0.0, False) or set(str(a)) == {"0"} for k in res for a in k[:-1])
    assert np.allclose(list(res.values()), [0.5, 0.5], atol=1e-6)

    # Also verify poly() using the is_hermitian=True fast path.
    coeffs = np.array([0.1, 0.3, 0.5])
    P = coeffs[0] * np.eye(2) + coeffs[1] * A + coeffs[2] * A @ A
    _check_rus(BE.poly(coeffs), P)


def test_dictionary_hermitian_low_depth_resources():
    # Wide 4x4 low-depth Hermitian circuit is verified via resource estimation rather than simulation.
    be_seq = BlockEncoding.from_array(_HERMITIAN_4X4, method="dictionary", lookup="sequential", hermitian=True)
    be_ld = BlockEncoding.from_array(_HERMITIAN_4X4, method="dictionary", lookup="low_depth", hermitian=True)
    assert be_ld.is_hermitian
    res_seq = be_seq.resources(QuantumFloat(2))
    res_ld = be_ld.resources(QuantumFloat(2), max_qubits=4096)
    assert res_ld["depth"] < res_seq["depth"]
    assert res_ld["qubits"] > res_seq["qubits"]


def test_dictionary_hermitian_invalid():
    with pytest.raises(ValueError, match="non-negative"):
        BlockEncoding.from_array(np.array([[1.0, -1.0], [-1.0, 1.0]]), method="dictionary", hermitian=True)
    with pytest.raises(ValueError, match="symmetric"):
        BlockEncoding.from_array(np.array([[1.0, 2.0], [0.0, 1.0]]), method="dictionary", hermitian=True)
    with pytest.raises(ValueError, match=r"s0 <= 2\*\*n"):
        BlockEncoding.from_array(np.array([[1.0, 2.0], [2.0, 3.0]]), method="dictionary", hermitian=True)


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


def test_low_depth_reduces_depth():
    A = _laplacian(8)
    res_seq = BlockEncoding.from_array(A, method="dictionary").resources(QuantumFloat(3))
    res_ld = BlockEncoding.from_array(A, method="dictionary", lookup="low_depth").resources(QuantumFloat(3))
    assert res_ld["depth"] < res_seq["depth"] / 4
    assert res_ld["qubits"] > res_seq["qubits"]


def test_unary_reduces_t_count():
    A = _laplacian(8)
    res_seq = BlockEncoding.from_array(A, method="dictionary").resources(QuantumFloat(3))
    res_un = BlockEncoding.from_array(A, method="dictionary", lookup="unary").resources(QuantumFloat(3))
    t_count = lambda res: res["gate counts"].get("t", 0) + res["gate counts"].get("t_dg", 0)  # noqa: E731
    assert t_count(res_un) < t_count(res_seq) / 10
    assert res_un["qubits"] <= res_seq["qubits"]


def test_unary_dagger_reuses_ancillas():
    # A lookup is its own inverse, so the dagger frees each elbow ancilla as early as the forward circuit does.
    BE = BlockEncoding.from_array(_laplacian(8), method="dictionary", lookup="unary")
    assert BE.dagger().resources(QuantumFloat(3))["qubits"] == BE.resources(QuantumFloat(3))["qubits"]


def test_jaspr_size_does_not_grow_with_matrix_data():
    # Holds for the sequential lookup only; the low-depth lookup allocates qubits per entry.
    n = 3
    sizes = []
    for nnz in [3, 30]:
        rng = np.random.default_rng(nnz)
        A = np.zeros((2**n, 2**n))
        A.flat[rng.choice(4**n, nnz, replace=False)] = rng.uniform(-1, 1, nnz)
        BE = BlockEncoding.from_array(A, method="dictionary")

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


@pytest.mark.parametrize(
    ("lookup", "name"),
    [("sequential", "4x4_mixed"), ("low_depth", "2x2_complex"), ("unary", "4x4_mixed")],
)
def test_dictionary_apply_rus_and_dagger(lookup, name):
    A = MATRICES[name]
    BE = BlockEncoding.from_array(A, method="dictionary", lookup=lookup)
    _check_rus(BE, A)
    _check_rus(BE.dagger(), A.conj().T)


@pytest.mark.parametrize("lookup", ["sequential", "low_depth", "unary"])
@pytest.mark.parametrize(
    "A",
    [
        np.array([[0.4, -0.2], [-0.2, -0.3]]),
        np.array([[-0.4, 0.2], [0.2, 0.3]]),  # negative leading data value
    ],
)
def test_dictionary_poly(lookup, A):
    coeffs = np.array([0.1, 0.3, 0.5])
    P = coeffs[0] * np.eye(2) + coeffs[1] * A + coeffs[2] * A @ A
    BE = BlockEncoding.from_array(A, method="dictionary", lookup=lookup).poly(coeffs)
    _check_rus(BE, P)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_invalid_inputs():
    with pytest.raises(ValueError, match="square"):
        BlockEncoding.from_array(np.ones((2, 4)), method="dictionary")
    with pytest.raises(ValueError, match="square"):
        BlockEncoding.from_array(np.ones(4), method="dictionary")
    with pytest.raises(ValueError, match="at least 2"):
        BlockEncoding.from_array(np.ones((1, 1)), method="dictionary")
    with pytest.raises(ValueError, match="zero"):
        BlockEncoding.from_array(np.zeros((4, 4)), method="dictionary")
    with pytest.raises(ValueError, match="finite"):
        BlockEncoding.from_array(np.array([[1.0, np.nan], [0.0, 1.0]]), method="dictionary")
    with pytest.raises(ValueError, match="finite"):
        BlockEncoding.from_array(np.array([[1.0, np.inf], [0.0, 1.0]]), method="dictionary")
    with pytest.raises(ValueError, match="lookup"):
        BlockEncoding.from_array(np.eye(2), method="dictionary", lookup="fast")
