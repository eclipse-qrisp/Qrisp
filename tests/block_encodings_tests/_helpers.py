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

"""Shared post-selection and distribution-comparison helpers for block-encoding tests."""

import numpy as np

from qrisp import QuantumBool, QuantumFloat, control, prepare, terminal_sampling
from qrisp.jasp import make_jaspr

_MAX_UNITARY_QUBITS = 10


def postselect_results(res_dict, num_ops=1, *, return_success_prob=False):
    """Filter a measurement dict to all-zero ancillas and renormalize."""
    if not res_dict:
        return ({}, 0.0) if return_success_prob else {}
    sample_key = next(iter(res_dict))
    if not isinstance(sample_key, tuple):
        return (res_dict, sum(res_dict.values())) if return_success_prob else res_dict

    filtered = {}
    for key, prob in res_dict.items():
        if all(anc == 0 for anc in key[num_ops:]):
            out_key = key[0] if num_ops == 1 else key[:num_ops]
            filtered[out_key] = filtered.get(out_key, 0.0) + prob

    success_prob = sum(filtered.values())
    assert success_prob > 0, "Post-selection onto all-zero ancillas had zero success probability."
    normalized = {k: p / success_prob for k, p in filtered.items()}
    return (normalized, success_prob) if return_success_prob else normalized


def sample_postselected(block_encoding, operand_prep):
    """Apply ``block_encoding`` once via ``.apply()`` and post-select on all ancillas being 0."""

    @terminal_sampling
    def main(be):
        prepared = operand_prep()
        operands = prepared if isinstance(prepared, tuple) else (prepared,)
        ancillas = be.apply(*operands)
        if len(operands) == 1 and len(ancillas) == 0:
            return operands[0]
        return (*operands, *ancillas)

    return postselect_results(main(block_encoding), num_ops=block_encoding.num_ops)


def compare_distributions(res_dict_1, res_dict_2, n, atol=1e-8):
    """Assert two outcome probability dictionaries match on all n-qubit computational basis states."""
    for k in range(2**n):
        assert np.isclose(res_dict_1.get(k, 0), res_dict_2.get(k, 0), atol=atol)


def check_distribution(BE, M, v=None, atol=1e-6):
    """Assert that post-selected ``BE.apply()`` on state ``v`` yields the distribution of ``M v``.

    ``v`` defaults to the uniform superposition.
    """
    N = M.shape[0]
    v = np.ones(N) if v is None else np.asarray(v)
    v = v / np.linalg.norm(v)

    def operand_prep():
        operand = QuantumFloat(int(np.log2(N)))
        prepare(operand, v)
        return operand

    res = sample_postselected(BE, operand_prep)
    w = M @ v
    expected = np.abs(w) ** 2 / np.sum(np.abs(w) ** 2)
    assert np.allclose([res.get(float(k), 0.0) for k in range(N)], expected, atol=atol)


def encoded_matrix(BE, num_qubits):
    """Return alpha * <0|_anc U |0>_anc for an operand of ``num_qubits`` qubits.

    The unitary is traced into a Jaspr and converted with ``to_qc``. Small circuits use the full
    unitary (complex128), larger ones one statevector simulation per column (complex64).
    Only for circuits without mid-circuit measurements; otherwise use :func:`check_distribution`.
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


def assert_controlled_unitary(BE, num_qubits, atol=1e-6):
    """Assert controlled ``BE.unitary`` matches ``block_diag(I, U)`` and return the compiled controlled circuit."""
    op = QuantumFloat(num_qubits)
    anc = BE.create_ancillas()
    BE.unitary(*anc, op)
    u_unc = op.qs.compile().get_unitary()

    ctrl = QuantumBool()
    op_c = QuantumFloat(num_qubits)
    anc_c = BE.create_ancillas()
    with control(ctrl):
        BE.unitary(*anc_c, op_c)
    qc_c = op_c.qs.compile()
    u_ctrl = qc_c.get_unitary()

    dim = u_unc.shape[0]
    expected = np.block([[np.eye(dim), np.zeros((dim, dim))], [np.zeros((dim, dim)), u_unc]])
    np.testing.assert_allclose(u_ctrl, expected, atol=atol)
    return qc_c
