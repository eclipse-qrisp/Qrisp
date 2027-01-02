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

"""Tests for BlockEncoding.from_diags (constant-diagonal Toeplitz and Circulant block encodings)."""

import numpy as np
import pytest
from _helpers import assert_controlled_encoded_matrix, assert_encoded_matrix
from qrisp import (
    QuantumFloat,
    jaspify,
    measure,
    ry,
    terminal_sampling,
    x,
)
from qrisp.block_encodings import BlockEncoding
from scipy.linalg import circulant
from scipy.sparse import diags


def _build_dense_diags_matrix(diagonals, offsets, n_qubits: int, *, periodic: bool = False) -> np.ndarray:
    """Build exact classical N x N reference matrix via SciPy diags / circulant."""
    N = 1 << n_qubits
    if not periodic:
        return diags(diagonals, offsets, shape=(N, N), dtype=complex).toarray()
    first_col = np.zeros(N, dtype=complex)
    for val, off in zip(diagonals, offsets):
        first_col[(-int(off)) % N] += val
    return circulant(first_col)


@pytest.mark.parametrize(
    ("diagonals", "offsets", "periodic", "n_qubits"),
    [
        # Real non-negative (uses conjugate(prepare) path)
        ([0.5, 2.0, 0.25], [-1, 0, 1], False, 2),
        ([0.5, 2.0, 0.25], [-1, 0, 1], True, 2),
        # Asymmetric signed tridiagonal (advection-diffusion stencil)
        ([-2.0, 4.0, -1.0], [-1, 0, 1], False, 2),
        ([-2.0, 4.0, -1.0], [-1, 0, 1], True, 2),
        ([-2.0, 4.0, -1.0], [-1, 0, 1], False, 3),
        # Complex non-Hermitian & Hermitian stencils
        ([0.4 - 0.3j, 1.5, -0.2 + 0.5j], [-1, 0, 2], False, 3),
        ([0.4 + 0.3j, 1.5, 0.4 - 0.3j], [-2, 0, 2], True, 3),
        # Strictly lower / strictly upper non-centered offsets (testing k < 0 and k > 0)
        ([1.2, -0.7], [-3, -2], False, 3),
        ([0.8, 1.1j], [1, 3], False, 3),
        ([1.2, -0.7], [-3, -2], True, 2),
        # Corner extremes |offset| == N - 1 on N = 4
        ([-0.5, 1.0, 0.75], [-3, 0, 3], False, 2),
    ],
)
def test_from_diags_toeplitz_and_circulant(diagonals, offsets, periodic, n_qubits):
    """Verify coherent state action and alpha of BlockEncoding.from_diags across modes and types."""
    BE = BlockEncoding.from_diags(diagonals, offsets, periodic=periodic)
    expected_alpha = sum(abs(complex(v)) for v in diagonals)
    assert np.isclose(BE.alpha, expected_alpha)

    M = _build_dense_diags_matrix(diagonals, offsets, n_qubits, periodic=periodic)
    assert_encoded_matrix(BE, M)


@pytest.mark.parametrize(
    ("diagonals", "offsets", "periodic", "n_qubits"),
    [
        # Real non-negative (conjugate(prepare) branch)
        ([0.5, 2.0, 0.25], [-1, 0, 1], False, 2),
        ([0.5, 2.0, 0.25], [-1, 0, 1], True, 2),
        # Signed asymmetric ((prep_l, prep_r) branch)
        ([-2.0, 4.0, -1.0], [-1, 0, 1], False, 2),
        # Complex non-Hermitian
        ([0.4 - 0.3j, 1.5, -0.2 + 0.5j], [-1, 0, 1], False, 2),
        # Single-diagonal fast paths (0-ancilla main/periodic and 1-ancilla shift)
        ([-2.5], [0], False, 2),
        ([1.5j], [1], True, 2),
        ([-1.25], [-2], False, 2),
    ],
)
def test_from_diags_controlled(diagonals, offsets, periodic, n_qubits):
    """Verify controlled BE.unitary coherently implements I on |0> and M / alpha on |1> in Jasp."""
    BE = BlockEncoding.from_diags(diagonals, offsets, periodic=periodic)
    M = _build_dense_diags_matrix(diagonals, offsets, n_qubits, periodic=periodic)
    assert_controlled_encoded_matrix(BE, M)


@pytest.mark.parametrize("periodic", [False, True])
def test_from_diags_apply_and_dagger(periodic):
    """Verify BE and BE.dagger() match M and M.conj().T both uncontrolled and controlled."""
    diags_vals = [0.6 - 0.4j, 2.0 + 0.5j, -0.8 + 0.2j]
    offs = [-2, 0, 1]
    BE = BlockEncoding.from_diags(diags_vals, offs, periodic=periodic)
    M = _build_dense_diags_matrix(diags_vals, offs, n_qubits=3, periodic=periodic)

    v = np.array([1.0, -0.5, 0.25, 0.75, -0.2, 0.6, -0.4, 0.9])
    assert_encoded_matrix(BE, M, v=v)
    assert_encoded_matrix(BE.dagger(), M.conj().T, v=v)
    assert_controlled_encoded_matrix(BE.dagger(), M.conj().T, v=v)


def test_from_diags_duplicate_and_zero_pruning():
    """Duplicate offsets are summed and vanishing diagonals do not inflate alpha or ancillas."""
    BE = BlockEncoding.from_diags([1.0, 0.5, 0.0, -0.25, 1.5], [0, 1, -3, 1, 0])
    # Effective: offset 0 -> 2.5, offset 1 -> 0.25 (span = 1 -> d = 1 + 1 ovf = 2 ancillas)
    expected_ancs = 2
    assert np.isclose(BE.alpha, 2.75)
    assert BE.num_ancs == expected_ancs

    M = _build_dense_diags_matrix([2.5, 0.25], [0, 1], n_qubits=2, periodic=False)
    assert_encoded_matrix(BE, M, v=[0.8, -0.4, 0.6, 1.0])


def test_from_diags_single_diagonal_fast_paths_and_phase():
    """Single active diagonal uses minimal ancillas and preserves global and relative phases."""
    # Main diagonal: 0 ancillas, Hermitian iff real
    BE_main_real = BlockEncoding.from_diags([-2.5], [0])
    assert BE_main_real.num_ancs == 0
    assert BE_main_real.is_hermitian is True
    assert np.isclose(BE_main_real.alpha, 2.5)
    assert_controlled_encoded_matrix(BE_main_real, -2.5 * np.eye(4))

    BE_main_cplx = BlockEncoding.from_diags([1.0 + 1.0j])
    assert BE_main_cplx.num_ancs == 0
    assert BE_main_cplx.is_hermitian is False
    assert_controlled_encoded_matrix(BE_main_cplx, (1.0 + 1.0j) * np.eye(4))

    # Single periodic off-diagonal: 0 ancillas (purely unitary circular shift)
    BE_cyc = BlockEncoding.from_diags([1.5j], [1], periodic=True)
    assert BE_cyc.num_ancs == 0
    M_cyc = _build_dense_diags_matrix([1.5j], [1], n_qubits=2, periodic=True)
    assert_encoded_matrix(BE_cyc, M_cyc)

    # Sum tests LCU composition of single-diagonal encodings
    BE_sum = BE_main_cplx + BE_cyc
    M_sum = (1.0 + 1.0j) * np.eye(4) + M_cyc
    assert_encoded_matrix(BE_sum, M_sum, v=[1.0, 0.5, -0.5, 0.8])

    # Single non-periodic off-diagonal: 1 overflow ancilla
    BE_shift = BlockEncoding.from_diags([-1.25], [-2], periodic=False)
    assert np.isclose(BE_shift.alpha, 1.25)
    M_shift = _build_dense_diags_matrix([-1.25], [-2], n_qubits=3, periodic=False)
    assert_encoded_matrix(BE_shift, M_shift)


def test_from_diags_expectation_value_static_and_jasp():
    """Verify controlled execution inside Hadamard-test expectation_value (static & Jasp)."""
    diags = [-1.0, 3.0, -1.0]
    offs = [-1, 0, 1]
    BE = BlockEncoding.from_diags(diags, offs)
    M = _build_dense_diags_matrix(diags, offs, n_qubits=2, periodic=False).real

    phi = np.pi / 3
    psi_vec = np.array([np.cos(phi / 2), np.sin(phi / 2), 0.0, 0.0])
    exact_ev = float(psi_vec @ (M @ psi_vec))

    def operand_prep(angle):
        qv = QuantumFloat(2)
        ry(angle, qv[0])
        return qv

    ev_static = BE.expectation_value(operand_prep, shots=200_000)(phi)

    @jaspify(terminal_sampling=True)
    def run_jasp():
        return BE.expectation_value(operand_prep, shots=200_000)(phi)

    ev_jasp = float(run_jasp())
    ev_tol = 3e-2

    assert abs(ev_static - exact_ev) < ev_tol
    assert abs(ev_jasp - exact_ev) < ev_tol


def test_from_diags_kron_and_resources_scaling():
    """Verify operand-size agnosticism, Kronecker composition, and O(D + n) resource scaling."""
    # 5-diagonal stencil -> span 4 -> d = 3 qubits + 1 ovf = 4 persistent BE ancilla qubits
    diags_5 = [0.25, -1.0, 3.0, -1.0, 0.25]
    offs_5 = [-2, -1, 0, 1, 2]
    L1 = BlockEncoding.from_diags(diags_5, offs_5)
    res_4 = L1.resources(QuantumFloat(4))
    res_10 = L1.resources(QuantumFloat(10))
    # Peak qubits = 2*n + d + 1 (12 at n=4, 24 at n=10 -> delta = 2 * 6 = 12)
    expected_qubits_n4 = 12
    expected_qubit_delta = 12
    assert res_4["qubits"] == expected_qubits_n4
    assert res_10["qubits"] - res_4["qubits"] == expected_qubit_delta

    # Compare 9-diagonal stencil at n=8 against naive LCU of from_eye shifts
    offs_9 = list(range(-4, 5))
    diags_9 = [1.0 / (1 + abs(k)) for k in offs_9]
    BE_fast = BlockEncoding.from_diags(diags_9, offs_9)
    BE_naive = BlockEncoding.linear_combination([BlockEncoding.from_eye(k) for k in offs_9], diags_9)
    res_fast = BE_fast.resources(QuantumFloat(8))
    res_naive = BE_naive.resources(QuantumFloat(8))
    assert res_fast["gate counts"]["cx"] < res_naive["gate counts"]["cx"]

    # 2-D Laplacian via Kronecker sum on 2 x 2 = 4-qubit grid
    S1 = BlockEncoding.from_diags([-0.5, 2.0, -0.5], [-1, 0, 1])
    I1 = BlockEncoding.from_eye(0)
    L2 = S1.kron(I1) + I1.kron(S1)

    M1 = _build_dense_diags_matrix([-0.5, 2.0, -0.5], [-1, 0, 1], n_qubits=2)
    M2 = np.kron(M1, np.eye(4)) + np.kron(np.eye(4), M1)
    expected_col0 = M2[:, 0]
    expected_probs = (np.abs(expected_col0) ** 2) / np.sum(np.abs(expected_col0) ** 2)

    @terminal_sampling
    def main():
        return L2.apply_rus(lambda: (QuantumFloat(2), QuantumFloat(2)))()

    res = main()
    for i in range(4):
        for j in range(4):
            flat = 4 * i + j
            p_got = res.get((float(i), float(j)), 0.0)
            assert np.isclose(p_got, expected_probs[flat], atol=1e-5)


def test_from_diags_dynamic_traced_weights():
    """Verify BlockEncoding.from_diags works when diagonal weights are dynamic Jasp tracers."""

    @terminal_sampling
    def main():
        qf_param = QuantumFloat(2)
        x(qf_param[1])  # value = 2
        dyn_w = measure(qf_param)  # dynamic JAX tracer = 2

        BE = BlockEncoding.from_diags([1.0, dyn_w], [-1, 0])
        return BE.apply_rus(lambda: QuantumFloat(2))()

    # Matrix col 0 is [2.0, 1.0, 0.0, 0.0] -> probs {0.0: 4/5, 1.0: 1/5}
    res = main()
    assert np.isclose(res.get(0.0, 0.0), 0.8, atol=1e-5)
    assert np.isclose(res.get(1.0, 0.0), 0.2, atol=1e-5)

    # Static zero mixed with dynamic tracer prunes static 0.0 into 0-ancilla single-diagonal path
    @terminal_sampling
    def main_pruned_periodic():
        qf_param = QuantumFloat(2)
        x(qf_param[0])
        dyn_w = measure(qf_param)  # dynamic JAX tracer = 1
        BE_single = BlockEncoding.from_diags([0.0, dyn_w], [-2, -1], periodic=True)
        assert BE_single.num_ancs == 0
        return BE_single.apply_rus(lambda: QuantumFloat(2))()

    assert main_pruned_periodic() == {1.0: 1.0}


def test_from_diags_small_scale_weights_and_phases():
    """Small nonzero weights (<= 1e-12) are not pruned and preserve their exact signs and phases."""
    # Small nonzero real weights scale alpha without being rejected as a zero matrix
    BE_small = BlockEncoding.from_diags([1e-13, 2e-13], [0, 1])
    assert np.isclose(BE_small.alpha, 3e-13, rtol=1e-12, atol=0.0)
    M_small = _build_dense_diags_matrix([1e-13, 2e-13], [0, 1], n_qubits=2)
    assert_encoded_matrix(BE_small, M_small)

    # Small complex weight retains its imaginary component and phase
    w_cplx = 2e-12 + 1e-12j
    BE_cplx = BlockEncoding.from_diags([w_cplx], [0])
    assert np.isclose(BE_cplx.alpha, abs(w_cplx), rtol=1e-12, atol=0.0)
    assert_controlled_encoded_matrix(BE_cplx, w_cplx * np.eye(4))

    # Small negative traced weight preserves its minus sign in interference
    @terminal_sampling
    def main_small_traced():
        qf_param = QuantumFloat(1)
        x(qf_param[0])
        one = measure(qf_param)  # dynamic JAX tracer = 1
        BE_tr = BlockEncoding.from_diags([-1e-13 * one, 2e-13 * one], [-1, 0]) + BlockEncoding.from_diags([1e-13], [-1])
        return BE_tr.apply_rus(lambda: QuantumFloat(2))()

    # -1e-13 and +1e-13 on offset -1 cancel on col 0 -> state |0> with probability 1.0
    res_tr = main_small_traced()
    assert np.isclose(res_tr.get(0.0, 0.0), 1.0, atol=1e-5)


@pytest.mark.parametrize(
    ("diagonals", "offsets", "kwargs", "err_type"),
    [
        ([], [], {}, ValueError),  # empty
        ([1.0, 2.0], [0], {}, ValueError),  # length mismatch
        ([[1.0, 2.0]], [0], {}, ValueError),  # 2-D diagonals
        ([1.0], [[0]], {}, ValueError),  # 2-D offsets
        ([0.0, 0.0], [-1, 1], {}, ValueError),  # zero matrix
        ([1.0, -1.0], [1, 1], {}, ValueError),  # cancelling duplicates -> zero matrix
        ([np.nan, 1.0], [0, 1], {}, ValueError),  # non-finite NaN
        ([np.inf], [0], {}, ValueError),  # non-finite Inf
        ([1.0], [1.5], {}, TypeError),  # float offset
        ([1.0], [True], {}, TypeError),  # bool offset
        ([1.0, 2.0], [-1, 0], {"periodic": 1}, TypeError),  # non-bool periodic
    ],
)
def test_from_diags_input_validation(diagonals, offsets, kwargs, err_type):
    """Verify invalid arguments raise clear ValueError or TypeError diagnostics."""
    with pytest.raises(err_type):
        BlockEncoding.from_diags(diagonals, offsets, **kwargs)


def test_from_diags_static_operand_too_small_raises():
    """Applying non-periodic from_diags with |offset| > 2^n in static mode raises ValueError."""
    BE = BlockEncoding.from_diags([1.0, 1.0], [0, 5], periodic=False)
    with pytest.raises(ValueError, match="smaller than"):
        BE.apply(QuantumFloat(2))
