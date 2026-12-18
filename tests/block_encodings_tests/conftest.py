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

"""Shared fixtures for the block-encoding tests."""

import numpy as np
import pytest

from qrisp import QuantumFloat, prepare, terminal_sampling
from qrisp.jasp import make_jaspr

_MAX_UNITARY_QUBITS = 10


def _encoded_matrix(BE, num_qubits):
    """Return alpha * <0|_anc U |0>_anc for an operand of ``num_qubits`` qubits.

    The unitary is traced into a Jaspr and converted with ``to_qc``. Small circuits use the full
    unitary (complex128), larger ones one statevector simulation per column (complex64).
    Only for circuits without mid-circuit measurements; otherwise use :func:`_check_rus`.
    """

    def main():
        operand = QuantumFloat(num_qubits)
        ancillas = BE.create_ancillas()
        BE.unitary(*ancillas, operand)
        return operand

    res = make_jaspr(main)().to_qc()
    operand_qubits, qc = list(res[0]), res[-1]

    # Statevector index (big-endian in the circuit's qubit order) of operand basis state v
    nq = len(qc.qubits)
    pos = {q: k for k, q in enumerate(qc.qubits)}
    N = 2**num_qubits
    ids = [sum(1 << (nq - 1 - pos[q]) for k, q in enumerate(operand_qubits) if (v >> k) & 1) for v in range(N)]

    if nq <= _MAX_UNITARY_QUBITS:
        return BE.alpha * qc.get_unitary()[np.ix_(ids, ids)]
    block = np.zeros((N, N), dtype=complex)
    for j in range(N):
        qc_j = qc.clearcopy()
        for k, q in enumerate(operand_qubits):
            if (j >> k) & 1:
                qc_j.x(q)
        qc_j.extend(qc)
        block[:, j] = qc_j.statevector_array()[ids]
    return BE.alpha * block


@pytest.fixture
def encoded_matrix():
    """Fixture returning :func:`_encoded_matrix`."""
    return _encoded_matrix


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


@pytest.fixture
def check_rus():
    """Fixture returning :func:`_check_rus`."""
    return _check_rus
