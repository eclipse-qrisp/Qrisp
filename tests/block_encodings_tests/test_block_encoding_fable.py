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

"""Tests for the FABLE, S-FABLE and LS-FABLE methods of BlockEncoding.from_array."""

import numpy as np
import pytest
from _helpers import assert_controlled_unitary, check_distribution, encoded_matrix
from scipy.linalg import hadamard
from scipy.sparse import coo_array, csr_array

from qrisp import QuantumFloat
from qrisp.block_encodings import BlockEncoding
from qrisp.jasp import make_jaspr


def _random_dense(n, complex_values=False, seed=0):
    rng = np.random.default_rng(seed)
    N = 2**n
    A = rng.uniform(-1, 1, (N, N))
    if complex_values:
        A = A + 1j * rng.uniform(-1, 1, (N, N))
    return A


def _random_sparse(n, nnz, seed=0):
    rng = np.random.default_rng(seed)
    N = 2**n
    A = np.zeros((N, N))
    A.flat[rng.choice(N * N, nnz, replace=False)] = rng.uniform(-1, 1, nnz)
    return A


def _laplacian(n):
    N = 2**n
    return 2 * np.eye(N) - np.eye(N, k=1) - np.eye(N, k=-1)


def _walsh(n):
    return hadamard(2**n) / np.sqrt(2**n)


def _gate_count(BE, n, gate):
    return BE.resources(QuantumFloat(n))["gate counts"].get(gate, 0)


# ---------------------------------------------------------------------------
# Exact block-encodings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("complex_values", [False, True])
def test_fable_exact_block(n, complex_values):
    A = 3 * _random_dense(n, complex_values, seed=n)
    BE = BlockEncoding.from_array(A, method="fable")
    assert np.isclose(BE.alpha, 2**n * np.max(np.abs(A)))
    np.testing.assert_allclose(encoded_matrix(BE, n), A, atol=1e-9)


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("complex_values", [False, True])
def test_sfable_exact_block(n, complex_values):
    A = _random_sparse(n, 2**n, seed=n).astype(complex if complex_values else float)
    if complex_values:
        A[0, 1] = 0.5j
    BE = BlockEncoding.from_array(A, method="sfable")
    Hn = _walsh(n)
    assert np.isclose(BE.alpha, 2**n * np.max(np.abs(Hn @ A @ Hn)))
    np.testing.assert_allclose(encoded_matrix(BE, n), A, atol=1e-9)


def test_fable_custom_scale_and_sparse_input():
    A = _random_sparse(2, 6, seed=4)
    BE = BlockEncoding.from_array(csr_array(A), method="fable", scale=2.0)
    assert np.isclose(BE.alpha, 8.0)
    np.testing.assert_allclose(encoded_matrix(BE, 2), A, atol=1e-9)


def test_fable_larger_operand():
    # Applied to an operand with an extra qubit, the block-encoding acts as I (x) A.
    A = _random_dense(1, seed=7)
    BE = BlockEncoding.from_array(A, method="fable")
    np.testing.assert_allclose(encoded_matrix(BE, 2), np.kron(np.eye(2), A), atol=1e-9)


@pytest.mark.filterwarnings("ignore:LS-FABLE encodes A with a relative error")
@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("scale", [1.0, 0.5])
def test_lsfable_encodes_sine(n, scale):
    A = _random_sparse(n, 2**n, seed=10 + n)
    BE = BlockEncoding.from_array(A, method="lsfable", scale=scale)
    assert np.isclose(BE.alpha, 2**n * scale)
    Hn = _walsh(n)
    expected = scale * Hn @ np.sin(Hn @ A @ Hn / scale) @ Hn
    B = encoded_matrix(BE, n)
    np.testing.assert_allclose(B, expected, atol=1e-9)
    # LS-FABLE approximates A to third order in the entries of HAH / scale.
    assert np.max(np.abs(B - A)) <= scale * np.max(np.abs(Hn @ A @ Hn / scale)) ** 3 * 2**n


@pytest.mark.parametrize("structured", [False, True])
def test_lsfable_automatic_scale(structured):
    # The default scale bounds the relative error (Frobenius norm) by 1%, also for a structured matrix
    # (periodic Laplacian) whose Walsh-transformed entries are large.
    n = 3
    if structured:
        A = _laplacian(n)
        A[0, -1] = A[-1, 0] = -1
    else:
        A = _random_sparse(n, 2**n, seed=5)
    B = encoded_matrix(BlockEncoding.from_array(A, method="lsfable"), n)
    assert np.linalg.norm(B - A) / np.linalg.norm(A) <= 0.01 + 1e-9


def test_lsfable_warning_points_to_caller():
    A = _laplacian(3)
    with pytest.warns(UserWarning, match="relative error") as record:
        BlockEncoding.from_array(A, method="lsfable", scale=1.0)
    assert record[0].filename == __file__


@pytest.mark.filterwarnings("error:LS-FABLE")  # the sparse path must not warn about the error
def test_lsfable_sparse_input_with_explicit_scale():
    # Sparse input with an explicit scale skips computing HAH (and the error warning)
    # even when the scale is inaccurate, while encoding the same matrix.
    n = 3
    A = _laplacian(n)
    BE_sparse = BlockEncoding.from_array(csr_array(A), method="lsfable", scale=1.0)
    with pytest.warns(UserWarning, match="relative error"):
        BE_dense = BlockEncoding.from_array(A, method="lsfable", scale=1.0)
    assert np.isclose(BE_sparse.alpha, 2**n * 1.0)
    np.testing.assert_allclose(encoded_matrix(BE_sparse, n), encoded_matrix(BE_dense, n), atol=1e-9)


def test_near_real_input_is_treated_as_real():
    A = _random_sparse(3, 16, seed=6)
    A_noisy = A + 1e-15j * _random_sparse(3, 16, seed=7)
    assert _gate_count(BlockEncoding.from_array(A_noisy, method="fable"), 3, "rz") == 0
    assert np.isclose(
        BlockEncoding.from_array(A_noisy, method="lsfable").alpha,
        BlockEncoding.from_array(A, method="lsfable").alpha,
    )


def test_fable_float16_no_overflow():
    A = np.array([[200.0, -200.0], [200.0, 200.0]], dtype=np.float16)
    BE = BlockEncoding.from_array(A, method="fable")
    assert np.isclose(BE.alpha, 400.0)
    np.testing.assert_allclose(encoded_matrix(BE, 1), A.astype(np.float64), atol=1e-9)


def test_sfable_complex_sparse_input():
    A = _random_sparse(2, 6, seed=8).astype(np.complex128)
    A[0, 1] = 0.5j
    BE = BlockEncoding.from_array(csr_array(A), method="sfable")
    np.testing.assert_allclose(encoded_matrix(BE, 2), A, atol=1e-9)


@pytest.mark.parametrize("method", ["fable", "sfable", "lsfable"])
def test_static_mode_execution(method):
    # Verify that the unitary compiles, runs cleanly, and encodes A outside Jasp tracing.
    A = np.array([[0.4, -0.2], [0.1, 0.3]])
    BE = BlockEncoding.from_array(A, method=method)
    operand = QuantumFloat(1)
    ancillas = BE.create_ancillas()
    BE.unitary(*ancillas, operand)
    qc = operand.qs.compile()
    assert qc.num_qubits() == 3
    # Extract the operand block with all ancilla qubits fixed to |0>.
    pos = qc.qubits.index(operand[0])
    bit = 1 << (qc.num_qubits() - 1 - pos)
    block = qc.get_unitary()[np.ix_([0, bit], [0, bit])] * BE.alpha
    tol = 1e-2 if method == "lsfable" else 1e-9
    np.testing.assert_allclose(block, A, atol=tol)


# ---------------------------------------------------------------------------
# Gate counts and compression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("complex_values", [False, True])
def test_fable_rotation_counts(complex_values):
    n = 3
    BE = BlockEncoding.from_array(_random_dense(n, complex_values, seed=1), method="fable")
    assert _gate_count(BE, n, "ry") == 4**n
    assert _gate_count(BE, n, "rz") == (4**n if complex_values else 0)


def test_fable_threshold_compression():
    n = 3
    N = 2**n
    A = _random_dense(n, seed=2)
    gamma = np.max(np.abs(A))
    previous = _gate_count(BlockEncoding.from_array(A, method="fable"), n, "ry")
    for threshold in [1e-3, 1e-2, 5e-2]:
        BE = BlockEncoding.from_array(A, method="fable", threshold=threshold)
        count = _gate_count(BE, n, "ry")
        assert count <= previous
        previous = count
        error = np.linalg.norm(encoded_matrix(BE, n) - A, 2)
        assert error <= gamma * N**3 * threshold
    assert previous < 4**n


def test_fable_threshold_drops_all_rotations():
    A = _random_dense(2, complex_values=True, seed=9)
    BE = BlockEncoding.from_array(A, method="fable", threshold=10.0)
    assert _gate_count(BE, 2, "ry") == 0
    assert _gate_count(BE, 2, "rz") == 0


def test_sfable_compresses_sparse_matrix():
    n = 4
    A = _random_sparse(n, 2 * 2**n, seed=1)
    count_s = _gate_count(BlockEncoding.from_array(A, method="sfable", threshold=1e-2), n, "ry")
    count_f = _gate_count(BlockEncoding.from_array(A, method="fable", threshold=1e-2), n, "ry")
    assert count_s < count_f / 2


def test_lsfable_rotation_count():
    n = 4
    A = _random_sparse(n, 20, seed=3)
    A[0, 0] = 0.0
    BE = BlockEncoding.from_array(A, method="lsfable")
    assert _gate_count(BE, n, "ry") == np.count_nonzero(A) + 1


def test_lsfable_huge_coo_preserves_sparse_memory():
    # 30-qubit COO matrix with 1 nonzero: converting to CSR would allocate 2**30 + 1 row pointers (~8 GB).
    n = 30
    N = 2**n
    A = coo_array(([0.5], ([3], [7])), shape=(N, N))
    BE = BlockEncoding.from_array(A, method="lsfable", scale=1.0)
    assert np.isclose(BE.alpha, float(N))
    assert _gate_count(BE, n, "ry") == 2


def test_jaspr_size_does_not_grow_with_matrix_data():
    n = 3
    sizes = []
    for A in [_random_sparse(n, 3, seed=0), _random_dense(n, seed=0)]:
        BE = BlockEncoding.from_array(A, method="fable")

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


def test_fable_apply_and_dagger():
    A = np.array([[1.0, 0, -2, 0], [0, 0.5, 0, 0], [0, 0, 0, 1j], [2, 0, 0, 0.5]])
    BE = BlockEncoding.from_array(A, method="fable")
    check_distribution(BE, A)
    check_distribution(BE.dagger(), A.conj().T)


@pytest.mark.parametrize("method", ["fable", "sfable"])
def test_fable_poly(method):
    A = np.array([[0.4, 0.2, 0, 0], [0.2, -0.3, 0.1, 0], [0, 0.1, 0.5, 0.2], [0, 0, 0.2, -0.1]])
    coeffs = np.array([0.1, 0.3, 0.5])
    P = coeffs[0] * np.eye(4) + coeffs[1] * A + coeffs[2] * A @ A
    BE = BlockEncoding.from_array(A, method=method).poly(coeffs)
    check_distribution(BE, P)


def test_fable_sum_with_other_block_encoding():
    A = np.array([[0.5, 0.2], [0.2, -0.1]])
    B = np.array([[0.0, 1.0], [1.0, 0.0]])
    BE = BlockEncoding.from_array(A, method="fable") + BlockEncoding.from_array(B)
    check_distribution(BE, A + B)


@pytest.mark.parametrize("method", ["fable", "sfable", "lsfable"])
def test_controlled_unitary_exact_and_no_ucr_toffolis(method):
    # Verify @custom_control produces block_diag(I, U) with Toffolis only from the n=1 SWAP (0 from UCR).
    A = np.array([[0.4, -0.2], [0.1, 0.3]]) if method == "lsfable" else _random_dense(1, complex_values=True, seed=3)
    qc_c = assert_controlled_unitary(BlockEncoding.from_array(A, method=method), num_qubits=1)
    assert qc_c.count_ops().get("ccx", 0) == 1


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["fable", "sfable", "lsfable"])
def test_invalid_inputs(method):
    with pytest.raises(ValueError, match="square"):
        BlockEncoding.from_array(np.ones((2, 4)), method=method)
    with pytest.raises(ValueError, match="power of two"):
        BlockEncoding.from_array(np.ones((3, 3)), method=method)
    with pytest.raises(ValueError, match="zero"):
        BlockEncoding.from_array(np.zeros((4, 4)), method=method)


def test_invalid_scale_and_complex_lsfable():
    with pytest.raises(ValueError, match="scale"):
        BlockEncoding.from_array(np.array([[2.0, 0], [0, 1.0]]), method="fable", scale=1.0)
    with pytest.raises(ValueError, match="scale"):
        BlockEncoding.from_array(np.eye(2), method="lsfable", scale=0.0)
    with pytest.raises(ValueError, match="real"):
        BlockEncoding.from_array(np.array([[1j, 0], [0, 1.0]]), method="lsfable")


@pytest.mark.parametrize("method", ["fable", "sfable", "lsfable"])
def test_non_finite_inputs(method):
    with pytest.raises(ValueError, match="finite entries"):
        BlockEncoding.from_array(np.array([[np.nan, 0], [0, 1.0]]), method=method)
    with pytest.raises(ValueError, match="threshold"):
        BlockEncoding.from_array(np.eye(2), method=method, threshold=np.nan)
    with pytest.raises(ValueError, match="threshold"):
        BlockEncoding.from_array(np.eye(2), method=method, threshold=-1.0)
    with pytest.raises(ValueError, match="scale"):
        BlockEncoding.from_array(np.eye(2), method=method, scale=np.inf)
    with pytest.raises(ValueError, match="scale"):
        BlockEncoding.from_array(np.eye(2), method=method, scale=np.nan)
