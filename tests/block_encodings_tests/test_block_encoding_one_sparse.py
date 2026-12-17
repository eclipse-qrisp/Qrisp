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

"""Tests the 1-sparse decomposition method of BlockEncoding.from_array (arXiv:2610.27915)."""

import warnings

import numpy as np
import pytest
from scipy.sparse import csr_array

from qrisp import QuantumFloat, cx, h, prepare, terminal_sampling
from qrisp.block_encodings import (
    BlockEncoding,
    decompose_one_sparse,
    one_sparse_layout,
    rcm_reorder,
)
from qrisp.block_encodings.constructors._data_loading_compat import HAS_DATA_LOADING
from qrisp.block_encodings.constructors.from_array.one_sparse_decomposition import bin_values, digitise_values
from qrisp.jasp import count_ops

ADDRESSING = ("row_col", "offset", "offset_list")

# The 4x4 examples of Eqs. (9)-(11) of the paper.
_a, _b, _c, _d = 0.9, -0.4, 0.7, 0.3
EQ9 = np.array([[0, 0, _a, 0], [_b, 0, 0, 0], [0, 0, 0, _c], [0, _d, 0, 0]])
EQ10 = np.array([[0, _a, 0, 0], [_b, 0, 0, 0], [0, 0, 0, _c], [0, 0, _d, 0]])
EQ11 = np.array([[0, _b, 0, 0], [_a, 0, 0, 0], [0, 0, 0, _a], [0, 0, _b, 0]])
LAP8 = 2 * np.eye(8) - np.eye(8, k=1) - np.eye(8, k=-1)


def _random_sparse(N, per_row, seed, complex_values=False):
    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), dtype=complex if complex_values else float)
    for i in range(N):
        for j in rng.choice(N, per_row, replace=False):
            A[i, j] = rng.uniform(-1, 1)
            if complex_values:
                A[i, j] *= np.exp(1j * rng.uniform(0, 2 * np.pi))
    return A


RAND8 = _random_sparse(8, 3, seed=1)


def _static_block(BE, n):
    r"""Return alpha * <0|U|0> from one statevector simulation of the static circuit on $\sum_j|j\rangle|j\rangle$."""
    ref_var = QuantumFloat(n)
    operand = QuantumFloat(n)
    h(ref_var)
    for t in range(n):
        cx(ref_var[t], operand[t])
    ancillas = BE.create_ancillas()
    BE.unitary(*ancillas, operand)
    qc = operand.qs.compile()
    op_qubits, ref = list(operand.reg), list(ref_var.reg)
    sv = qc.statevector_array()

    nq = len(qc.qubits)
    pos = {q: k for k, q in enumerate(qc.qubits)}
    N = 1 << n

    def index(reg, value):
        return sum(1 << (nq - 1 - pos[reg[t]]) for t in range(n) if (value >> t) & 1)

    rows = np.array([index(op_qubits, i) for i in range(N)])
    cols = np.array([index(ref, j) for j in range(N)])
    return BE.alpha * np.sqrt(N) * sv[rows[:, None] + cols[None, :]]


def _check_rus(BE, M, seed=0, atol=1e-6):
    """Assert that BE.apply_rus on a random signed state yields the distribution of M v."""
    N = M.shape[0]
    v = np.random.default_rng(seed).normal(size=N)
    v /= np.linalg.norm(v)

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


# ---------------------------------------------------------------------------------------------
# Classical decomposition
# ---------------------------------------------------------------------------------------------


def _naive_sequential(A, order):
    """The paper's search: fill one 1-sparse matrix per sweep over the ordered entry list."""
    rows, cols = np.nonzero(A)
    entries = [(int(rows[t]), int(cols[t])) for t in order(A, rows, cols)]
    layers, remaining = [], entries
    while remaining:
        used_r, used_c, layer, rest = set(), set(), [], []
        for i, j in remaining:
            if i not in used_r and j not in used_c:
                layer.append((i, j))
                used_r.add(i)
                used_c.add(j)
            else:
                rest.append((i, j))
        layers.append(sorted(layer))
        remaining = rest
    return [sorted(layer) for layer in layers]


@pytest.mark.parametrize(
    ("method", "order"),
    [
        ("max", lambda A, r, c: np.lexsort((c, r, -np.abs(A[r, c])))),
        ("row", lambda A, r, c: np.lexsort((c, r))),
        ("rowmax", lambda A, r, c: np.lexsort((c, -np.abs(A[r, c]), r))),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_decomposition_matches_sequential_search(method, order, seed):
    A = _random_sparse(32, 5, seed=seed)
    dec = decompose_one_sparse(A, method=method)
    layers = [sorted((i, j) for i, j, _ in dec.layer(k)) for k in range(dec.S)]
    assert layers == _naive_sequential(A, order)


@pytest.mark.parametrize("method", ["max", "row", "rowmax"])
def test_decomposition_invariants(method):
    A = _random_sparse(16, 4, seed=7)
    dec = decompose_one_sparse(csr_array(A), method=method)
    assert np.allclose(dec.to_sparse().toarray(), A)
    assert np.isclose(dec.alpha, sum(max(abs(v) for _, _, v in dec.layer(k)) for k in range(dec.S)))
    for k in range(dec.S):
        layer = dec.layer(k)
        assert len({i for i, _, _ in layer}) == len(layer)
        assert len({j for _, j, _ in layer}) == len(layer)
    assert all(abs(a) <= 1 + 1e-12 for *_, a in dec.entries)
    assert dec.s == int(np.ceil(np.log2(dec.S))) if dec.S > 1 else dec.s == 0


def test_decomposition_laplacian():
    dec = decompose_one_sparse(LAP8)
    assert (dec.S, dec.alpha, dec.offsets) == (3, 4.0, (-1, 0, 1))


def test_max_search_hides_small_entries():
    # One large and many small off-diagonal entries: max-search groups the large ones.
    A = np.eye(8) + 0.01 * (np.eye(8, k=1) + np.eye(8, k=-1))
    assert np.isclose(decompose_one_sparse(A).alpha, 1.02)


def test_truncation():
    A = np.eye(8) + 0.1 * np.eye(8, k=1) + 0.01 * np.eye(8, k=-1)
    dec = decompose_one_sparse(A, max_matrices=2)
    assert dec.S == 2
    assert np.allclose(dec.to_sparse().toarray(), np.eye(8) + 0.1 * np.eye(8, k=1))


@pytest.mark.parametrize("rounding", ["floor", "nearest"])
def test_digitisation(rounding):
    A = _random_sparse(32, 6, seed=3)
    d = 4
    dec = decompose_one_sparse(A, digits=d, rounding=rounding)
    # Eq. 16: all normalised values are multiples of 2^-d, so at most 2^(d+1) + 1 distinct values.
    vals = np.array(dec.unique_values)
    assert np.allclose(vals * 2**d, np.round(vals * 2**d))
    assert len(vals) <= 2 ** (d + 1) + 1
    tol = 2**-d if rounding == "floor" else 2 ** -(d + 1)
    assert np.max(np.abs(dec.to_sparse().toarray() - A)) <= dec.beta.max() * tol + 1e-12
    assert np.allclose(digitise_values([0.3, -0.3], 2, "floor"), [0.25, -0.5])


def test_bin_values():
    vals = np.array([1.0, 1.001, 1.002, 0.5, -0.3, -0.3005, 0.0])
    out = bin_values(vals, 0.0025)
    # Relative bins: 1.0 ... 1.0 * (1 + w) / (1 - w) merge, 0.5 stays alone, signs are binned separately.
    assert np.allclose(out, [1.001, 1.001, 1.001, 0.5, -0.30025, -0.30025, 0.0])
    assert np.array_equal(bin_values(vals, 0.0), vals)
    assert np.allclose(bin_values(vals + 0.5j * vals, 0.0025), out + 0.5j * out)

    rng = np.random.default_rng(1)
    a = rng.uniform(-1, 1, size=500)
    w = 0.01
    b = bin_values(a, w)
    assert len(np.unique(b)) < len(np.unique(a))
    assert np.all(np.sign(b) == np.sign(a))
    assert np.all(np.abs(b - a) <= ((1 + w) / (1 - w) - 1) * np.abs(a) + 1e-15)
    with pytest.raises(ValueError, match="width"):
        bin_values(a, 1.0)


def test_decomposition_binning_retightens_beta():
    # One 1-sparse matrix with entries 1 and 0.999: binning merges them to their mean, which lowers
    # the max-norm of the layer, so beta must shrink and the normalised values return to |a| = 1.
    A = np.diag([1.0, 0.999, 0.5, 0.5])
    dec = decompose_one_sparse(A, bin_width=0.001)
    assert dec.S == 1
    assert np.isclose(dec.beta[0], 0.9995)
    assert np.isclose(max(abs(v) for v in dec.unique_values), 1.0)
    assert np.allclose(dec.to_sparse().toarray(), np.diag([0.9995, 0.9995, 0.5, 0.5]))
    BE = BlockEncoding.from_array(dec, method="one_sparse")
    assert np.isclose(BE.alpha, 0.9995)


def test_rcm_reorder_reduces_offsets():
    A = np.diag(np.full(64, 4.0)) - np.eye(64, k=1) - np.eye(64, k=-1) - np.eye(64, k=8) - np.eye(64, k=-8)
    perm = np.random.default_rng(0).permutation(64)
    A_shuffled = A[np.ix_(perm, perm)]
    A_rcm, p = rcm_reorder(A_shuffled)
    assert np.allclose(A_rcm, A_shuffled[np.ix_(p, p)])
    assert len(decompose_one_sparse(A_rcm).offsets) < len(decompose_one_sparse(A_shuffled).offsets)
    # A skew-symmetric matrix has A + A^T = 0; its pattern must still drive the reordering.
    skew = np.eye(32, k=1) - np.eye(32, k=-1)
    p32 = np.random.default_rng(1).permutation(32)
    skew_rcm, _ = rcm_reorder(csr_array(skew[np.ix_(p32, p32)]))
    rows, cols = skew_rcm.nonzero()
    assert np.max(np.abs(rows - cols)) == 1


def test_layout_widths():
    # Table 1 of the paper: ancillas n+s+1 (row-column), l+s+1 (offsets), l+s+b+1 (value list).
    A = _random_sparse(16, 3, seed=4)
    dec = decompose_one_sparse(A)
    n, s, L = dec.n, dec.s, len(dec.offsets)
    assert one_sparse_layout(dec, "row_col").num_ancillas == n + s + 1
    lay = one_sparse_layout(dec, "offset_list")
    assert lay.num_ancillas == int(np.ceil(np.log2(L))) + s + 1
    lay = one_sparse_layout(dec, "offset_list", "list")
    R = len(dec.unique_values) + (dec.nnz < dec.S * dec.N)
    assert lay.n_val == int(np.ceil(np.log2(R)))
    assert lay.num_rotations == len(dec.unique_values)
    assert one_sparse_layout(dec, "offset_list", "direct").num_rotations == dec.nnz
    assert one_sparse_layout(decompose_one_sparse(LAP8), "offset").n_d == 2


# ---------------------------------------------------------------------------------------------
# Circuits
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("A", [EQ9, EQ10, EQ11, RAND8, LAP8], ids=["eq9", "eq10", "eq11", "rand8", "lap8"])
@pytest.mark.parametrize("addressing", ADDRESSING)
@pytest.mark.parametrize("rotations", ["direct", "list"])
def test_block_static(A, addressing, rotations):
    BE = BlockEncoding.from_array(A, method="one_sparse", addressing=addressing, rotations=rotations)
    assert np.allclose(_static_block(BE, int(np.log2(len(A)))), A, atol=1e-5)


@pytest.mark.parametrize("addressing", ADDRESSING)
def test_block_bitwise(addressing):
    bits = 8
    BE = BlockEncoding.from_array(EQ10, method="one_sparse", addressing=addressing, rotations="bitwise", rot_bits=bits)
    assert np.max(np.abs(_static_block(BE, 2) - EQ10)) <= BE.alpha * np.pi / 2**bits


@pytest.mark.parametrize("addressing", ADDRESSING)
def test_block_complex(addressing):
    A = _random_sparse(4, 2, seed=5, complex_values=True)
    BE = BlockEncoding.from_array(A, method="one_sparse", addressing=addressing)
    assert np.allclose(_static_block(BE, 2), A, atol=1e-5)
    with pytest.raises(ValueError, match="real"):
        BlockEncoding.from_array(A, method="one_sparse", rotations="bitwise")


def test_block_non_power_of_two():
    A = np.eye(6) - 0.5 * np.eye(6, k=2)
    BE = BlockEncoding.from_array(A, method="one_sparse")
    expected = np.zeros((8, 8))
    expected[:6, :6] = A
    assert np.allclose(_static_block(BE, 3), expected, atol=1e-5)


@pytest.mark.parametrize("addressing", ADDRESSING)
def test_dagger_and_wider_operand(addressing):
    BE = BlockEncoding.from_array(RAND8, method="one_sparse", addressing=addressing)
    assert np.allclose(_static_block(BE.dagger(), 3), RAND8.T, atol=1e-5)
    assert np.allclose(_static_block(BE, 4), np.kron(np.eye(2), RAND8), atol=1e-5)


@pytest.mark.parametrize("addressing", ADDRESSING)
def test_controlled(addressing):
    # BE - 0.5 * BE controls both unitaries on an LCU ancilla.
    BE = BlockEncoding.from_array(RAND8, method="one_sparse", addressing=addressing)
    assert np.allclose(_static_block(BE - 0.5 * BE, 3), 0.5 * RAND8, atol=1e-5)


@pytest.mark.parametrize("A", [RAND8, LAP8], ids=["rand8", "lap8"])
@pytest.mark.parametrize("addressing", ADDRESSING)
def test_controlled_jasp(A, addressing):
    # Same in Jasp, plus a sum with the adjoint. The "offset" move is deliberately left uncontrolled
    # (the address register is |0> when the control is off): a controlled gidney_adder with a quantum
    # summand has wrong relative phases (Qrisp issue #1087), which this test would catch.
    BE = BlockEncoding.from_array(A, method="one_sparse", addressing=addressing)
    _check_rus(BE - 0.5 * BE, 0.5 * A)
    _check_rus(BE + BE.dagger(), A + A.T)


@pytest.mark.parametrize("addressing", ADDRESSING)
@pytest.mark.parametrize("rotations", ["direct", "list"])
def test_apply_rus(addressing, rotations):
    BE = BlockEncoding.from_array(RAND8, method="one_sparse", addressing=addressing, rotations=rotations)
    _check_rus(BE, RAND8, seed=3)


def test_symmetric_matrix_is_not_marked_hermitian_and_poly_works():
    # The unitary is not Hermitian even for symmetric A: qubitization must hermitianise it.
    BE = BlockEncoding.from_array(LAP8, method="one_sparse")
    assert not BE.is_hermitian
    _check_rus(BE.poly(np.array([0.1, 0.0, 0.8])), 0.1 * np.eye(8) + 0.8 * LAP8 @ LAP8, seed=5, atol=1e-4)


def test_digitised_list_encodes_digitised_matrix():
    A = _random_sparse(8, 3, seed=6)
    dec = decompose_one_sparse(A, digits=3)
    BE = BlockEncoding.from_array(None, method="one_sparse", decomposition=dec, rotations="list")
    assert np.allclose(_static_block(BE, 3), dec.to_sparse().toarray(), atol=1e-5)


@pytest.mark.skipif(not HAS_DATA_LOADING, reason="needs qrisp.alg_primitives.data_loading (QROM PR #1078)")
@pytest.mark.parametrize("addressing", ADDRESSING)
@pytest.mark.parametrize("rotations", ["direct", "list", "bitwise"])
def test_mbu(addressing, rotations):
    BE = BlockEncoding.from_array(
        RAND8, method="one_sparse", addressing=addressing, rotations=rotations, mbu=True, rot_bits=12
    )
    # The MBU circuits are wide (completed permutations, ~30 qubits with the lookup workspace). Qrisp's
    # simulator drops amplitudes below QRISP_SIMULATOR_CUTOFF_RATIO (2e-4 of the largest, float32), which
    # moves the sampled probabilities by ~5e-4 on such states; with the cutoff disabled they match to 1e-7.
    # "bitwise" additionally carries its angle rounding.
    atol = 2e-3
    _check_rus(BE, RAND8, seed=2, atol=atol)
    _check_rus(BE.dagger(), RAND8.T, seed=4, atol=atol)

    def main():
        operand = QuantumFloat(3)
        BE.unitary(*BE.create_ancillas(), operand)
        return operand

    assert count_ops(meas_behavior="0")(main)().get("measure", 0) > 0


@pytest.mark.skipif(not HAS_DATA_LOADING, reason="needs qrisp.alg_primitives.data_loading (QROM PR #1078)")
@pytest.mark.parametrize("addressing", ADDRESSING)
@pytest.mark.parametrize("rotations", ["direct", "list"])
def test_tree_engine(addressing, rotations):
    # The tree engine calls the leaves with a traced index, so the tables are indexed in Jasp.
    BE = BlockEncoding.from_array(RAND8, method="one_sparse", addressing=addressing, rotations=rotations, engine="tree")
    _check_rus(BE, RAND8, seed=1)
    _check_rus(BE.dagger(), RAND8.T, seed=2)
    _check_rus(BE - 0.5 * BE, 0.5 * RAND8, seed=3)


@pytest.mark.skipif(not HAS_DATA_LOADING, reason="needs qrisp.alg_primitives.data_loading (QROM PR #1078)")
@pytest.mark.parametrize("engine", ["elbow", "tree"])
def test_mbu_controlled(engine):
    # Measurement-based uncomputation inside a control environment (LCU ancilla) and under dagger.
    BE = BlockEncoding.from_array(RAND8, method="one_sparse", mbu=True, engine=engine)
    atol = 2e-3  # simulator cutoff on wide states, see test_mbu
    _check_rus(BE - 0.5 * BE, 0.5 * RAND8, seed=5, atol=atol)
    _check_rus(BE.dagger(), RAND8.T, seed=6, atol=atol)


@pytest.mark.skipif(not HAS_DATA_LOADING, reason="needs qrisp.alg_primitives.data_loading (QROM PR #1078)")
@pytest.mark.parametrize("mbu", [False, True])
def test_qroam(mbu):
    # A 4x4 Laplacian (three 1-sparse matrices): the lambda = 2 target copies make the simulated
    # states wide (35 qubits for an 8x8 matrix, 19 here).
    A = 2 * np.eye(4) - np.eye(4, k=1) - np.eye(4, k=-1)
    BE = BlockEncoding.from_array(A, method="one_sparse", rotations="list", mbu=mbu, qroam_k=1)
    _check_rus(BE, A, seed=7, atol=2e-3)
    _check_rus(BE - 0.5 * BE, 0.5 * A, seed=8, atol=2e-3)


def test_qroam_k_without_effect_warns():
    # With direct rotations the loading lookup holds the rotations and MBU erases by measurement.
    with pytest.warns(UserWarning, match="qroam_k has no effect"):
        BlockEncoding.from_array(LAP8, method="one_sparse", mbu=True, qroam_k=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BlockEncoding.from_array(LAP8, method="one_sparse", rotations="list", mbu=True, qroam_k=2)
        BlockEncoding.from_array(LAP8, method="one_sparse", mbu=False, qroam_k=2)


def test_invalid_inputs():
    with pytest.raises(ValueError, match="square"):
        decompose_one_sparse(np.ones((2, 3)))
    with pytest.raises(ValueError, match="zero"):
        decompose_one_sparse(np.zeros((4, 4)))
    with pytest.raises(ValueError, match="method"):
        decompose_one_sparse(LAP8, method="colour")
    with pytest.raises(ValueError, match="addressing"):
        BlockEncoding.from_array(LAP8, method="one_sparse", addressing="diag")
    with pytest.raises(ValueError, match="rotations"):
        BlockEncoding.from_array(LAP8, method="one_sparse", rotations="digital")
    with pytest.raises(ValueError, match="engine"):
        BlockEncoding.from_array(LAP8, method="one_sparse", engine="gray")
    with pytest.raises(ValueError, match="Provide"):
        BlockEncoding.from_array(None, method="one_sparse")
