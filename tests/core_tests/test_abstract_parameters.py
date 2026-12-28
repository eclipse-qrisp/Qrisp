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

"""Tests for abstract (symbolic) parameters in gates such as PGate and xxyy."""

# Created by ann81984 at 04.05.2022
import random
import time

import numpy as np
from sympy import Symbol, simplify

from qrisp.circuit import PGate
from qrisp.core import QuantumVariable, xxyy


def test_abstract_parameters():
    n = 3
    ctrl_qv = QuantumVariable(n)
    target_qv = QuantumVariable(1)

    phi = Symbol("phi")
    multi_cp_gate_0 = PGate(phi).control(n)

    xi = Symbol("xi")
    multi_cp_gate_1 = PGate(-xi).control(n)

    # x(ctrl_qv)
    ctrl_qv.qs.append(multi_cp_gate_0, ctrl_qv.reg + target_qv.reg)
    ctrl_qv.qs.append(multi_cp_gate_1, ctrl_qv.reg + target_qv.reg)

    subs_dic = {xi: 2, phi: 3}
    print(target_qv.get_measurement(subs_dic=subs_dic))

    assert not str(target_qv.get_measurement(subs_dic=subs_dic)) == "{'1': 5.0}"
    assert str(target_qv.get_measurement(subs_dic=subs_dic)) == "{'0': 1.0}"

    ###################
    unitary = simplify(ctrl_qv.qs.get_unitary())

    for i in range(unitary.shape[0]):
        for j in range(unitary.shape[1]):
            if i != j:
                assert unitary[i, j] == 0

    #
    #
    # unitary = Matrix(unitary)
    # init_session()

    ###################
    use_qiskit = False

    if use_qiskit:
        from qiskit.circuit import Parameter, QuantumCircuit
    else:
        from sympy import Symbol as Parameter

        from qrisp.circuit import QuantumCircuit

    n = 1000
    param_name_list = ["p_" + str(i) for i in range(n)]
    parameter_list = [Parameter(x) for x in param_name_list]

    qc = QuantumCircuit(n + 1)

    for i in range(n):
        qc.cx(i, i + 1)
        qc.p(parameter_list[i] ** (i % 10), i)

    m = 100

    start_time = time.time()
    for i in range(int(m)):
        param_values = [random.randint(0, 100) / 100 * 2 * np.pi for j in range(len(parameter_list))]
        qc.bind_parameters({parameter_list[j]: param_values[j] for j in range(len(parameter_list))})

    duration = time.time() - start_time
    print("Took " + str(duration / m) + " per binding iteration")

    # Test the fix for https://github.com/eclipse-qrisp/Qrisp/issues/540
    phi = Symbol("phi")
    psi = Symbol("psi")

    qv = QuantumVariable(2)
    xxyy(phi, psi, qv[0], qv[1])

    op = qv.qs.data[2].op

    inv_op = op.inverse()

    assert len(inv_op.params)


def test_fast_append_preserves_abstract_params():
    """Ensure fast_append (xla_mode > 0) propagates abstract_params on append, transpile, and fuse_adjacents."""
    from qrisp import Instruction, QuantumCircuit, fast_append, fuse_adjacents
    from qrisp.circuit import RZZGate

    gamma = Symbol("gamma")

    # 1. Direct Operation and Instruction appends under fast_append
    for mode in (1, 2, 3):
        qc_op = QuantumCircuit(2)
        with fast_append(mode):
            qc_op.append(RZZGate(0.2 * gamma), [qc_op.qubits[0], qc_op.qubits[1]])
        assert qc_op.abstract_params == {gamma}

        qc_ins = QuantumCircuit(2)
        ins = Instruction(RZZGate(0.2 * gamma), [qc_ins.qubits[0], qc_ins.qubits[1]])
        with fast_append(mode):
            qc_ins.append(ins)
        assert qc_ins.abstract_params == {gamma}

    # 2. transpile() runs inside fast_append() and must preserve abstract_params
    qc = QuantumCircuit(2)
    qc.rzz(0.1 * gamma, 0, 1)
    qc.rzz(0.2 * gamma, 0, 1)
    assert qc.transpile().abstract_params == {gamma}

    # 3. fuse_adjacents under fast_append(3) fuses adjacent RZZ gates via _fuse_via_transpile -> to_gate()
    with fast_append(3):
        qc_opt = fuse_adjacents(qc)

    assert qc_opt.abstract_params == {gamma}
    assert qc_opt.data[0].op.abstract_params == {gamma}

    bound_qc = qc_opt.bind_parameters({gamma: 0.5})
    assert bound_qc.abstract_params == set()
    assert bound_qc.data[0].op.abstract_params == set()

    transpiled = bound_qc.transpile()
    for ins in transpiled.data:
        assert ins.op.abstract_params == set()
        for par in ins.op.params:
            assert not (hasattr(par, "free_symbols") and par.free_symbols)
        assert ins.op.get_unitary().dtype != object

    expected_qc = QuantumCircuit(2)
    expected_qc.rzz(0.15, 0, 1)
    assert np.allclose(bound_qc.get_unitary(), expected_qc.get_unitary())


def test_operation_bind_parameters_clears_abstract_params():
    """Ensure Operation.bind_parameters clears abstract_params on bound composite gates."""
    from qrisp.circuit import RZZGate

    gamma = Symbol("gamma")
    op = RZZGate(0.4 * gamma)
    assert op.abstract_params == {gamma}

    bound_op = op.bind_parameters({gamma: 0.5})
    assert bound_op.abstract_params == set()
    assert bound_op.definition.abstract_params == set()
    assert np.isclose(bound_op.params[0], 0.2)

    # Re-binding an already-bound operation must not fail due to stale lambdified_params
    rebound_op = bound_op.bind_parameters({gamma: 0.5})
    assert rebound_op.abstract_params == set()
    assert np.isclose(rebound_op.params[0], 0.2)

    # Original operation's cache remains intact and reusable
    assert hasattr(op, "lambdified_params")
    bound_op_2 = op.bind_parameters({gamma: 1.0})
    assert np.isclose(bound_op_2.params[0], 0.4)


def test_symbolic_rebind_preserves_remaining_abstract_params():
    """Ensure binding a symbol to another symbol preserves remaining abstract_params."""
    from qrisp import QuantumCircuit
    from qrisp.circuit import RZZGate

    gamma = Symbol("gamma")
    theta = Symbol("theta")

    # Direct Operation symbolic-to-symbolic bind followed by numeric bind
    op = RZZGate(0.4 * gamma)
    rebound_sym = op.bind_parameters({gamma: theta})
    assert rebound_sym.abstract_params == {theta}
    assert rebound_sym.definition.abstract_params == {theta}

    bound_num = rebound_sym.bind_parameters({theta: 0.5})
    assert bound_num.abstract_params == set()
    assert bound_num.definition.abstract_params == set()
    assert np.isclose(bound_num.params[0], 0.2)

    # Circuit-level symbolic-to-symbolic bind followed by numeric bind
    qc = QuantumCircuit(2)
    qc.rzz(0.4 * gamma, 0, 1)
    qc_sym = qc.bind_parameters({gamma: theta})
    assert qc_sym.abstract_params == {theta}
    assert qc_sym.data[0].op.abstract_params == {theta}

    qc_num = qc_sym.bind_parameters({theta: 0.5})
    assert qc_num.abstract_params == set()
    assert qc_num.data[0].op.abstract_params == set()

    expected = QuantumCircuit(2)
    expected.rzz(0.2, 0, 1)
    assert np.allclose(qc_num.get_unitary(), expected.get_unitary())


def test_fuse_adjacents_drops_cancelled_symbols():
    """Ensure fuse_adjacents does not retain abstract_params from cancelled gates."""
    from qrisp import QuantumCircuit, fast_append, fuse_adjacents

    x, y = Symbol("x"), Symbol("y")

    for mode in (0, 2):
        # All symbolic gates cancel
        qc_cancel = QuantumCircuit(1)
        qc_cancel.p(x, 0)
        qc_cancel.p(-x, 0)
        with fast_append(mode):
            opt_cancel = fuse_adjacents(qc_cancel)
        assert opt_cancel.abstract_params == set()
        assert opt_cancel.bind_parameters({}).data == []

        # One symbol cancels while another survives
        qc_mixed = QuantumCircuit(2)
        qc_mixed.p(x, 0)
        qc_mixed.p(-x, 0)
        qc_mixed.p(y, 1)
        with fast_append(mode):
            opt_mixed = fuse_adjacents(qc_mixed)
        assert opt_mixed.abstract_params == {y}
        bound_mixed = opt_mixed.bind_parameters({y: 0.5})
        assert bound_mixed.abstract_params == set()
        assert np.isclose(bound_mixed.data[0].op.params[0], 0.5)


def test_bind_parameters_invalidates_cached_unitary():
    """Ensure bind_parameters invalidates any cached symbolic unitary on the returned copy."""
    from qrisp.circuit import RZZGate

    gamma = Symbol("gamma")
    op = RZZGate(0.4 * gamma)
    sym_unitary = op.get_unitary()
    assert sym_unitary.dtype == object

    bound_op = op.bind_parameters({gamma: 0.5})
    bound_unitary = bound_op.get_unitary()
    assert bound_unitary.dtype != object
    assert np.allclose(bound_unitary, RZZGate(0.2).get_unitary())
    # Original operation's cached symbolic unitary remains intact
    assert op.get_unitary().dtype == object


def test_controlled_operation_bind_parameters_metadata():
    """Ensure PTControlledOperation.bind_parameters derives abstract_params from the bound op."""
    from qrisp import QuantumCircuit

    gamma, theta = Symbol("gamma"), Symbol("theta")

    # 1. Numeric bind on scaled expression must clear abstract_params
    qc = QuantumCircuit(2)
    qc.append(PGate(0.4 * gamma).control(), [0, 1])
    bound_qc = qc.bind_parameters({gamma: 0.5})
    assert bound_qc.abstract_params == set()
    assert bound_qc.data[0].op.abstract_params == set()

    # Wrapping the bound circuit and binding {} must not raise KeyError
    outer = QuantumCircuit(2)
    outer.append(bound_qc.to_gate(), [0, 1])
    assert outer.bind_parameters({}).abstract_params == set()

    # 2. Symbolic-to-symbolic bind must preserve the new symbol
    qc_sym = QuantumCircuit(2)
    qc_sym.append(PGate(gamma).control(), [0, 1])
    qc_rebound = qc_sym.bind_parameters({gamma: theta})
    assert qc_rebound.abstract_params == {theta}
    assert qc_rebound.data[0].op.abstract_params == {theta}

    qc_num = qc_rebound.bind_parameters({theta: 0.5})
    assert qc_num.abstract_params == set()
    assert qc_num.data[0].op.abstract_params == set()

    expected = QuantumCircuit(2)
    expected.append(PGate(0.5).control(), [0, 1])
    assert np.allclose(qc_num.get_unitary(), expected.get_unitary())


def test_bind_parameters_preserves_parameter_free_authoritative_unitaries():
    """Ensure parameter-free ops with authoritative .unitary keep their matrices on bind."""
    from qrisp import QuantumCircuit
    from qrisp.circuit import QubitAlloc, QubitDealloc

    for op in (QubitAlloc(), QubitDealloc()):
        bound = op.bind_parameters({})
        assert np.allclose(bound.get_unitary(), np.eye(2))

    qc_u = QuantumCircuit(1)
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    qc_u.unitary(x_mat, 0)
    bound_u = qc_u.data[0].op.bind_parameters({})
    assert np.allclose(bound_u.get_unitary(), x_mat)


def test_controlled_operation_bind_invalidates_unitary_array_cache():
    """Ensure controlled ops invalidate both unitary and base unitary_array caches on bind."""
    from qrisp.circuit import RZZGate

    gamma = Symbol("gamma")

    # Single-controlled RZZGate with pre-populated symbolic unitary & unitary_array caches
    cop = RZZGate(0.4 * gamma).control()
    assert cop.get_unitary().dtype == object
    assert hasattr(cop.base_operation, "unitary_array")

    bound_cop = cop.bind_parameters({gamma: 0.5})
    bound_u = bound_cop.get_unitary()
    assert bound_u.dtype != object
    assert np.allclose(bound_u, RZZGate(0.2).control().get_unitary())
    # Original controlled op and its base op keep their symbolic caches intact
    assert cop.get_unitary().dtype == object
    assert cop.base_operation.unitary_array.dtype == object

    # Nested controlled RZZGate (control().control())
    ncop = RZZGate(0.4 * gamma).control().control()
    assert ncop.get_unitary().dtype == object
    bound_ncop = ncop.bind_parameters({gamma: 0.5})
    assert bound_ncop.get_unitary().dtype != object
    assert np.allclose(bound_ncop.get_unitary(), RZZGate(0.2).control().control().get_unitary())


def test_cl_controlled_and_sympy_constant_bind():
    """Ensure ClControlledOperation binds base_op and symbol-free SymPy constants normalize to float."""
    import sympy as sp

    from qrisp.circuit import RZZGate

    gamma, theta = Symbol("gamma"), Symbol("theta")

    cc = PGate(gamma).c_if()
    cc_sym = cc.bind_parameters({gamma: theta})
    assert cc_sym.abstract_params == {theta}
    assert cc_sym.base_op.abstract_params == {theta}

    cc_num = cc_sym.bind_parameters({theta: 0.5})
    assert cc_num.abstract_params == set()
    assert cc_num.base_op.abstract_params == set()
    assert np.isclose(cc_num.base_op.params[0], 0.5)

    # Binding to a symbol-free SymPy constant (e.g. sp.pi) normalizes params to float
    bound_pi = RZZGate(0.4 * gamma).bind_parameters({gamma: sp.pi})
    assert bound_pi.abstract_params == set()
    assert isinstance(bound_pi.params[0], float)
    assert np.isclose(bound_pi.params[0], 0.4 * np.pi)
