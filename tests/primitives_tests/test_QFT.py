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

"""Tests for the unified static and Jasp QFT primitive."""

import jax.numpy as jnp
import numpy as np
import pytest

import qrisp
from qrisp import (
    QFT,
    QuantumFloat,
    QuantumVariable,
    gidney_adder,
    jaspify,
    measure,
    prepare,
    x,
)
from qrisp.alg_primitives import qft as qft_module


def _reference_qft_matrix(
    n: int,
    *,
    inv: bool = False,
    exec_swap: bool = True,
    qiskit_endian: bool = True,
    inplace_mult: int = 1,
) -> np.ndarray:
    """Build the exact QFT unitary matrix in Qrisp's qubit ordering."""
    dim = 1 << n

    def _bit_reverse(val: int) -> int:
        res = 0
        for _ in range(n):
            res = (res << 1) | (val & 1)
            val >>= 1
        return res

    # Qrisp's get_unitary() orders computational basis states in big-endian
    # (qubit 0 is MSB), whereas qiskit_endian=True treats qubit 0 as LSB.
    sign = -1.0 if inv else 1.0
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        x_val = _bit_reverse(col) if qiskit_endian else col
        for row in range(dim):
            k_val = _bit_reverse(row) if qiskit_endian else row
            if not exec_swap:
                k_val = _bit_reverse(k_val)
            mat[row, col] = np.exp(sign * 2j * np.pi * inplace_mult * x_val * k_val / dim) / np.sqrt(dim)

    if inv and not exec_swap:
        # Inverse of (no-swap QFT) is the conjugate transpose of the forward no-swap QFT
        fwd = _reference_qft_matrix(
            n, inv=False, exec_swap=False, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult
        )
        return fwd.conj().T

    return mat


def test_qft_public_exports():
    """Only QFT should be exported from qft.py."""
    assert qft_module.__all__ == ["QFT"]
    assert hasattr(qrisp, "QFT")
    assert not hasattr(qrisp, "QFT_inner")
    assert not hasattr(qrisp, "jasp_qft")


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("inv", [False, True])
@pytest.mark.parametrize("exec_swap", [True, False])
@pytest.mark.parametrize("qiskit_endian", [True, False])
def test_qft_static_unitary(n, inv, exec_swap, qiskit_endian):
    """Static QFT unitary matches the exact DFT matrix across flag combinations."""
    qv = QuantumVariable(n)
    res = QFT(qv, inv=inv, exec_swap=exec_swap, qiskit_endian=qiskit_endian)
    assert res is qv

    actual = qv.qs.get_unitary()
    expected = _reference_qft_matrix(n, inv=inv, exec_swap=exec_swap, qiskit_endian=qiskit_endian)
    assert np.allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize("inplace_mult", [1, 3, -1, 5])
@pytest.mark.parametrize("inv", [False, True])
def test_qft_static_inplace_mult(inplace_mult, inv):
    """Static QFT with odd inplace_mult matches the exact scaled DFT matrix."""
    n = 3
    qv = QuantumVariable(n)
    QFT(qv, inv=inv, inplace_mult=inplace_mult)

    actual = qv.qs.get_unitary()
    expected = _reference_qft_matrix(n, inv=inv, inplace_mult=inplace_mult)
    assert np.allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize("exec_swap", [True, False])
@pytest.mark.parametrize("qiskit_endian", [True, False])
@pytest.mark.parametrize("inplace_mult", [1, 3])
def test_qft_jasp_roundtrip_and_distribution(exec_swap, qiskit_endian, inplace_mult):
    """Jasp QFT matches static QFT across exec_swap, qiskit_endian, and inplace_mult."""
    n = 3
    # Prepare a random normalized state, run QFT in Jasp, then invert in Jasp
    rng = np.random.default_rng(42)
    target_state = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    target_state /= np.linalg.norm(target_state)

    # Compute expected output state of forward QFT on |1> (basis state index 1 in QF)
    qf_static = QuantumFloat(n)
    x(qf_static[0])
    QFT(qf_static, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult)
    QFT(qf_static, inv=True, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult)
    assert qf_static.get_measurement() == {1: 1.0}

    # Verify Jasp forward QFT matches static QFT by preparing static's output in Jasp and inverting,
    # and by running forward+inverse roundtrip in Jasp.
    @jaspify
    def jasp_roundtrip():
        qf = QuantumFloat(n)
        x(qf[0])
        QFT(qf, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult)
        QFT(qf, inv=True, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult)
        return measure(qf)

    assert float(jasp_roundtrip()) == 1.0

    # Verify that Jasp forward QFT actually respects qiskit_endian and inplace_mult by
    # preparing the exact expected QFT|2> state and applying Jasp inverse QFT -> must give |2>.
    expected_val = 2.0
    qf_prep = QuantumFloat(n)
    x(qf_prep[1])
    QFT(qf_prep, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult)
    expected_sv = qf_prep.qs.statevector_array().astype(np.complex128)
    expected_sv /= np.linalg.norm(expected_sv)

    @jaspify
    def jasp_matches_static():
        qf = QuantumFloat(n)
        prepare(qf, expected_sv, reversed=True)
        QFT(qf, inv=True, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inplace_mult=inplace_mult)
        return measure(qf)

    assert float(jasp_matches_static()) == expected_val


def test_qft_jasp_dynamic_size_and_traced_inplace_mult():
    """Jasp QFT works with dynamic QuantumFloat size and traced inplace_mult."""

    @jaspify
    def run(n, mult):
        qf = QuantumFloat(n)
        x(qf[0])
        QFT(qf, inplace_mult=mult)
        QFT(qf, inv=True, inplace_mult=mult)
        return measure(qf)

    for n in (2, 3, 4):
        assert float(run(n, 3)) == 1.0


@pytest.mark.parametrize("exec_swap", [True, False])
@pytest.mark.parametrize("qiskit_endian", [True, False])
def test_qft_adder_supported_static(exec_swap, qiskit_endian):
    """Addition-based QFT matches standard QFT in static mode."""
    for n in (1, 2, 3):
        qf = QuantumFloat(n)
        x(qf[0])
        QFT(qf, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inpl_adder=gidney_adder)
        QFT(qf, inv=True, exec_swap=exec_swap, qiskit_endian=qiskit_endian)
        assert qf.get_measurement() == {1: 1.0}


@pytest.mark.parametrize("exec_swap", [True, False])
@pytest.mark.parametrize("qiskit_endian", [True, False])
def test_qft_adder_supported_jasp_dynamic(exec_swap, qiskit_endian):
    """Addition-based QFT works in Jasp mode including dynamic register sizes."""

    @jaspify
    def run(n):
        qf = QuantumFloat(n)
        x(qf[0])
        QFT(qf, exec_swap=exec_swap, qiskit_endian=qiskit_endian, inpl_adder=gidney_adder)
        QFT(qf, inv=True, exec_swap=exec_swap, qiskit_endian=qiskit_endian)
        return measure(qf)

    for n in (1, 2, 3):
        assert float(run(n)) == 1.0


def test_qft_gms_static():
    """GMS-compiled QFT matches standard QFT in static mode."""
    qf = QuantumFloat(3)
    x(qf[0])
    QFT(qf, use_gms=True)
    QFT(qf, inv=True, use_gms=False)
    assert qf.get_measurement() == {1: 1.0}


def test_qft_sequence_inputs_and_empty():
    """QFT accepts list and tuple qubit sequences as well as empty registers."""
    # Empty register
    qv0 = QuantumVariable(0)
    assert QFT(qv0) is qv0
    assert QFT(qv0, inpl_adder=gidney_adder) is qv0

    # List and tuple inputs in static mode
    for seq_type in (list, tuple):
        qf = QuantumFloat(3)
        x(qf[0])
        seq = seq_type(qf.reg)
        QFT(seq)
        QFT(seq, inv=True)
        assert qf.get_measurement() == {1: 1.0}

    # List and tuple inputs in Jasp mode
    for seq_type in (list, tuple):

        @jaspify
        def run():
            qf = QuantumFloat(3)
            x(qf[0])
            seq = seq_type([qf[0], qf[1], qf[2]])
            QFT(seq)
            QFT(seq, inv=True)
            return measure(qf)

        assert float(run()) == 1.0


def test_qft_validation_errors():
    """Invalid argument combinations raise clear errors in both static and Jasp modes."""
    qv = QuantumVariable(2)

    with pytest.raises(ValueError, match="must be odd"):
        QFT(qv, inplace_mult=2)

    with pytest.raises(ValueError, match="must be odd"):
        QFT(qv, inplace_mult=0)

    with pytest.raises(TypeError, match="Expected 'inplace_mult' to be an integer"):
        QFT(qv, inplace_mult=1.5)

    with pytest.raises(TypeError, match="Expected 'inplace_mult' to be an integer"):
        QFT(qv, inplace_mult=True)

    with pytest.raises(ValueError, match="Cannot combine 'use_gms=True' with 'inpl_adder'"):
        QFT(qv, use_gms=True, inpl_adder=gidney_adder)

    with pytest.raises(ValueError, match="'inplace_mult != 1' is not supported when using 'inpl_adder'"):
        QFT(qv, inplace_mult=3, inpl_adder=gidney_adder)

    with pytest.raises(NotImplementedError, match="use_gms=True is not supported in Jasp"):

        @jaspify
        def bad_gms():
            q = QuantumVariable(2)
            QFT(q, use_gms=True)
            return measure(q)

        bad_gms()

    with pytest.raises(TypeError, match="integer dtype"):

        @jaspify
        def bad_float_tracer(m):
            q = QuantumVariable(2)
            QFT(q, inplace_mult=m)
            return measure(q)

        bad_float_tracer(1.5)

    with pytest.raises(ValueError, match="Expected scalar 'inplace_mult' tracer"):

        @jaspify
        def bad_vec_tracer(m):
            q = QuantumVariable(2)
            QFT(q, inplace_mult=m)
            return measure(q)

        bad_vec_tracer(jnp.array([1, 3]))
