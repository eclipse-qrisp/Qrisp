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
from qrisp import QuantumBool, QuantumFloat, control, h, prepare, swap, terminal_sampling
from qrisp.jasp import make_jaspr

_MAX_UNITARY_QUBITS = 10
_ZERO_NORM_TOL = 1e-14


def postselect_results(res_dict, num_ops=1):
    """Filter a terminal_sampling dict to all-zero ancillas and renormalize."""
    if not res_dict:
        return {}
    sample_key = next(iter(res_dict))
    if not isinstance(sample_key, tuple):
        return res_dict

    filtered = {}
    for key, prob in res_dict.items():
        if all(anc == 0 for anc in key[num_ops:]):
            out_key = key[0] if num_ops == 1 else key[:num_ops]
            filtered[out_key] = filtered.get(out_key, 0.0) + prob

    success_prob = sum(filtered.values())
    assert success_prob > 0, "Post-selection onto all-zero ancillas had zero success probability."
    return {k: p / success_prob for k, p in filtered.items()}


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


def _default_test_state(N):
    """Return a deterministic normalized complex test vector of length ``N``."""
    rng = np.random.default_rng(137 + N)
    v = rng.standard_normal(N) + 0.4j * rng.standard_normal(N)
    return v / np.linalg.norm(v)


def assert_encoded_matrix(BE, M, v=None, atol=1e-5):
    """Assert ``BE`` encodes ``M`` (amplitudes, relative phases, and ``alpha``) via a Jasp swap test.

    Applies ``BE.apply()`` once on input state ``v`` under ``@terminal_sampling`` and performs a
    swap test against ``M v / ||M v||``, checking the raw ``ancillas == 0`` probabilities so that
    both ``BE.alpha`` and relative output phases are verified without ``apply_rus`` overhead.
    """
    M = np.asarray(M, dtype=complex)
    N = M.shape[0]
    n = int(np.log2(N))
    v = _default_test_state(N) if v is None else np.asarray(v, dtype=complex)
    v = v / np.linalg.norm(v)

    w = M @ v
    w_norm = float(np.linalg.norm(w))
    expected_p0 = (w_norm / float(BE.alpha)) ** 2

    # When M v == 0 (v lies in ker(M)), w / ||w|| cannot be normalized for a reference state;
    # the ancillas == 0 subspace must simply carry zero probability.
    if w_norm < _ZERO_NORM_TOL:

        @terminal_sampling
        def main_zero():
            operand = QuantumFloat(n)
            prepare(operand, v)
            ancillas = BE.apply(operand)
            return (operand, *ancillas) if ancillas else operand

        res_zero = main_zero()
        if BE.num_ancs == 0:
            p_anc0 = sum(res_zero.values())
        else:
            p_anc0 = sum(p for key, p in res_zero.items() if all(anc == 0 for anc in key[1:]))
        assert np.isclose(p_anc0, 0.0, atol=atol)
        return

    w_hat = w / w_norm

    @terminal_sampling
    def main():
        operand = QuantumFloat(n)
        prepare(operand, v)
        ancillas = BE.apply(operand)

        psi = QuantumFloat(n)
        prepare(psi, w_hat)

        qb = QuantumBool()
        h(qb)
        with control(qb):
            swap(operand, psi)
        h(qb)

        return (qb, *ancillas) if ancillas else qb

    res = main()
    if BE.num_ancs == 0:
        p_false = res.get(False, 0.0)
        p_true = res.get(True, 0.0)
    else:
        p_false = sum(p for key, p in res.items() if not key[0] and all(anc == 0 for anc in key[1:]))
        p_true = sum(p for key, p in res.items() if key[0] and all(anc == 0 for anc in key[1:]))

    assert np.isclose(p_false, expected_p0, atol=atol)
    assert np.isclose(p_true, 0.0, atol=atol)


def assert_controlled_encoded_matrix(BE, M, v=None, atol=1e-5):
    """Assert controlled ``BE.unitary`` coherently implements ``I`` on ``|0>`` and ``M / alpha`` on ``|1>``.

    Runs a Jasp Hadamard interferometric circuit (``h(ctrl)`` - controlled ``BE.unitary`` - ``h(ctrl)``)
    via ``@terminal_sampling`` and compares the raw ``ancillas == 0`` outcome probabilities against
    ``|(I +/- M / alpha) v|^2 / 4``, verifying controlled execution, ``BE.alpha``, and the global
    and relative phases of ``M``.
    """
    M = np.asarray(M, dtype=complex)
    N = M.shape[0]
    n = int(np.log2(N))
    v = _default_test_state(N) if v is None else np.asarray(v, dtype=complex)
    v = v / np.linalg.norm(v)
    alpha = float(BE.alpha)

    @terminal_sampling
    def main():
        operand = QuantumFloat(n)
        prepare(operand, v)
        ancillas = BE.create_ancillas()

        ctrl = QuantumBool()
        h(ctrl)
        with control(ctrl):
            BE.unitary(*ancillas, operand)
        h(ctrl)

        return (operand, ctrl, *ancillas)

    res = main()
    got_0 = np.zeros(N, dtype=float)
    got_1 = np.zeros(N, dtype=float)
    for key, prob in res.items():
        if all(anc == 0 for anc in key[2:]):
            idx = int(round(float(key[0])))
            if key[1]:
                got_1[idx] += prob
            else:
                got_0[idx] += prob

    expected_0 = 0.25 * np.abs(v + (M @ v) / alpha) ** 2
    expected_1 = 0.25 * np.abs(v - (M @ v) / alpha) ** 2
    np.testing.assert_allclose(got_0, expected_0, atol=atol)
    np.testing.assert_allclose(got_1, expected_1, atol=atol)


# NOTE: Discouraged for new tests — prefer ``assert_encoded_matrix`` and
# ``assert_controlled_encoded_matrix`` instead.
# ``encoded_matrix`` converts the traced Jaspr to a static QuantumCircuit via ``to_qc()`` and
# evaluates ``get_unitary()`` / ``statevector_array()``, both of which fail whenever the Jasp
# lowering emits mid-circuit measurements (e.g. Gidney's measurement-based logical-AND
# uncomputation in ``gidney_adder`` / ``mcx(..., method="gidney_inv")``).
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


# NOTE: Discouraged for new tests — prefer ``assert_controlled_encoded_matrix`` instead.
# ``assert_controlled_unitary`` has two limitations:
# 1. It compiles via ``qs.compile().get_unitary()`` and therefore only tests the static
#    (non-Jasp) execution path, missing ``ControlledJaspr`` and Jasp ``@custom_control`` paths.
# 2. Comparing ``u_ctrl`` directly against ``block_diag(I, u_unc)`` assumes controlling
#    ``BE.unitary`` introduces zero additional compiled workspace qubits and preserves exact
#    wire ordering, which breaks for primitives that allocate temporary clean ancillas.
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
