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

"""Tests for standard operations defined in qrisp.circuit.standard_operations."""

import numpy as np
import pytest
import sympy

from qrisp.circuit import U3Gate
from qrisp.circuit.standard_operations import (
    Barrier,
    CPGate,
    CXGate,
    CYGate,
    CZGate,
    IDGate,
    MCRXGate,
    MCXGate,
    Measurement,
    PRXGate,
    QubitAlloc,
    QubitDealloc,
    Reset,
    RGate,
    RXGate,
    RXXGate,
    RYYGate,
    RZZGate,
    SwapGate,
    SXDGGate,
    SXGate,
    U1Gate,
    XGate,
    XXYYGate,
    u3Gate,
)
from qrisp.misc.exceptions import QrispDeprecationWarning


class TestSXGate:
    """Tests for SXGate (sqrt-X) and SXDGGate (its adjoint)."""

    def test_sx_name_and_params(self):
        """SXGate has name 'sx' and no parameters."""
        gate = SXGate()
        assert gate.name == "sx"
        assert gate.params == []

    def test_sx_permeability_and_qfree(self):
        """SXGate is not permeable and not qfree."""
        gate = SXGate()
        assert gate.permeability[0] is False
        assert gate.is_qfree is False

    def test_sx_unitary(self):
        """SXGate unitary matches √X = (1/2)*[[1 + i, 1 -i], [1 - i, 1 + i]]."""
        gate = SXGate()
        expected = (1 / 2) * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)

    def test_sx_squared_is_x_up_to_phase(self):
        """SX @ SX = X"""
        sx = SXGate().get_unitary()
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        assert np.allclose(sx @ sx, x, atol=1e-6)

    def test_sxdg_name_and_params(self):
        """SXDGGate has name 'sx_dg' and no parameters."""
        gate = SXDGGate()
        assert gate.name == "sx_dg"
        assert gate.params == []

    def test_sxdg_unitary(self):
        """SXDGGate unitary is the conjugate transpose of SXGate."""
        sx = SXGate().get_unitary()
        sxdg = SXDGGate().get_unitary()
        assert np.allclose(sxdg, sx.conj().T, atol=1e-6)

    def test_sxdg_permeability_and_qfree(self):
        """SXDGGate is not permeable and not qfree."""
        gate = SXDGGate()
        assert gate.permeability[0] is False
        assert gate.is_qfree is False

    def test_sx_sxdg_compose_to_identity(self):
        """SX @ SX† = I."""
        sx = SXGate().get_unitary()
        sxdg = SXDGGate().get_unitary()
        assert np.allclose(sx @ sxdg, np.eye(2), atol=1e-6)


class TestIDGate:
    """Tests for the single-qubit identity gate."""

    def test_id_name(self):
        """IDGate has name 'id'."""
        assert IDGate().name == "id"

    def test_id_unitary_is_identity(self):
        """IDGate unitary is the 2x2 identity matrix."""
        assert np.allclose(IDGate().get_unitary(), np.eye(2), atol=1e-6)


class TestU1Gate:
    """Tests for U1Gate (equivalent to RZGate up to global phase)."""

    def test_u1_name_and_params(self):
        """U1Gate has name 'u1' and stores phi in params."""
        phi = 1.5
        gate = U1Gate(phi)
        assert gate.name == "u1"
        assert gate.params == [phi]

    def test_u1_permeability_and_qfree(self):
        """U1Gate is permeable and qfree."""
        gate = U1Gate(1.0)
        assert gate.permeability[0] is True
        assert gate.is_qfree is True

    @pytest.mark.parametrize("phi", [0.0, np.pi / 4, np.pi / 2, np.pi, 2.5])
    def test_u1_unitary(self, phi):
        """U1Gate(phi) unitary matches diag(exp(-i*phi/2), exp(i*phi/2))."""
        gate = U1Gate(phi)
        expected = np.diag([np.exp(-1j * phi / 2), np.exp(1j * phi / 2)])
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)


class TestPRXGateConstruction:
    """Tests for PRXGate parameter mapping and U3 inheritance."""

    def test_u3_parameter_mapping(self):
        """PRX(alpha, beta) maps to U3(alpha, beta - pi/2, pi/2 - beta)."""
        alpha, beta = np.pi / 2, np.pi / 4
        prx = PRXGate(alpha, beta)

        assert prx.alpha == alpha
        assert prx.beta == beta
        assert abs(prx.theta - alpha) < 1e-10
        assert abs(prx.phi - (beta - np.pi / 2)) < 1e-10
        assert abs(prx.lam - (np.pi / 2 - beta)) < 1e-10

    def test_is_subclass_of_U3Gate(self):
        """PRXGate must inherit from U3Gate."""
        prx = PRXGate(0.5, 0.3)
        assert isinstance(prx, U3Gate)
        assert issubclass(PRXGate, U3Gate)

    def test_name_is_prx(self):
        """PRXGate is named 'prx'."""
        assert PRXGate(0.1, 0.2).name == "prx"

    def test_u3_equivalence(self):
        """PRXGate parameters should reproduce an equivalent U3Gate."""
        alpha, beta = np.pi / 2, np.pi / 4
        prx = PRXGate(alpha, beta)
        u3 = U3Gate(alpha, beta - np.pi / 2, np.pi / 2 - beta)
        assert abs(prx.theta - u3.theta) < 1e-10
        assert abs(prx.phi - u3.phi) < 1e-10
        assert abs(prx.lam - u3.lam) < 1e-10


class TestPRXGateEdgeCases:
    """Parameter edge cases: zero, negative, and large values."""

    def test_zero_parameters(self):
        """PRX(0, 0) maps to U3(0, -pi/2, pi/2)."""
        prx = PRXGate(0, 0)
        assert prx.alpha == 0
        assert prx.beta == 0
        assert abs(prx.phi - (-np.pi / 2)) < 1e-10
        assert abs(prx.lam - np.pi / 2) < 1e-10

    def test_negative_parameters(self):
        """Negative alpha and beta are stored unchanged."""
        prx = PRXGate(-np.pi / 3, -np.pi / 6)
        assert prx.alpha == -np.pi / 3
        assert prx.beta == -np.pi / 6

    def test_large_parameters(self):
        """Angles beyond 2*pi are stored unchanged."""
        alpha = 2 * np.pi + np.pi / 2
        beta = 3 * np.pi
        prx = PRXGate(alpha, beta)
        assert prx.alpha == alpha
        assert prx.beta == beta


class TestPRXGateInverse:
    """Tests for the inverse() method."""

    def test_inverse_returns_prxgate(self):
        """inverse() returns a PRXGate named 'prx'."""
        prx = PRXGate(0.7, 1.2)
        inv = prx.inverse()
        assert isinstance(inv, PRXGate)
        assert inv.name == "prx"

    def test_inverse_negates_alpha_preserves_beta(self):
        """inverse() maps PRX(alpha, beta) to PRX(-alpha, beta)."""
        alpha, beta = 0.7, 1.2
        prx = PRXGate(alpha, beta)
        inv = prx.inverse()
        assert abs(inv.alpha - (-alpha)) < 1e-10
        assert abs(inv.beta - beta) < 1e-10

    def test_double_inverse_is_identity(self):
        """Inverting twice restores the original alpha and beta."""
        prx = PRXGate(0.7, 1.2)
        inv_inv = prx.inverse().inverse()
        assert abs(inv_inv.alpha - prx.alpha) < 1e-10
        assert abs(inv_inv.beta - prx.beta) < 1e-10


class TestPRXGateBindParameters:
    """Tests for binding symbolic PRXGate parameters."""

    def test_bind_parameters_keeps_prx_gate(self):
        """Binding symbolic parameters returns a PRXGate with bound alpha and beta, not a plain U3Gate."""
        alpha, beta = sympy.symbols("alpha beta")
        gate = PRXGate(alpha, beta).bind_parameters({alpha: 0.7, beta: 1.2})
        assert isinstance(gate, PRXGate)
        assert np.isclose(gate.alpha, 0.7)
        assert np.isclose(gate.beta, 1.2)
        assert np.allclose(gate.get_unitary(), PRXGate(0.7, 1.2).get_unitary())


class TestPRXGateUnitary:
    """Tests for the PRXGate unitary."""

    @pytest.mark.parametrize(
        "alpha, beta",
        [
            (0.0, 0.0),
            (np.pi, 0.0),
            (np.pi / 2, 0.0),
            (np.pi, np.pi / 2),
            (1.2, 0.7),
            (2.5, -1.3),
        ],
    )
    def test_matches_analytical_formula(self, alpha, beta):
        """PRX(alpha, beta) = RZ(beta) RX(alpha) RZ(-beta), matching the IQM SDK definition."""
        gate = PRXGate(alpha, beta)
        c = np.cos(alpha / 2)
        s = np.sin(alpha / 2)
        expected = np.array(
            [[c, -1j * np.exp(-1j * beta) * s], [-1j * np.exp(1j * beta) * s, c]],
            dtype=complex,
        )
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)

    def test_zero_alpha_is_identity(self):
        """PRX(0, beta) is identity for any beta."""
        for beta in [0.0, 1.0, np.pi]:
            gate = PRXGate(0.0, beta)
            assert np.allclose(gate.get_unitary(), np.eye(2), atol=1e-6)


class TestRGate:
    """Tests for the deprecated RGate alias of PRXGate."""

    def test_r_is_deprecated_alias_of_prx(self):
        """RGate(theta, phi) warns and builds PRXGate(theta, phi)."""
        theta, phi = 1.2, 0.8
        with pytest.warns(
            QrispDeprecationWarning, match="RGate is deprecated and will be removed in v0.12 release of Qrisp."
        ):
            gate = RGate(theta, phi)
        assert isinstance(gate, PRXGate)
        assert gate.name == "prx"
        assert (gate.alpha, gate.beta) == (theta, phi)
        assert np.allclose(gate.get_unitary(), PRXGate(theta, phi).get_unitary())

    def test_r_bind_parameters_returns_prx_gate(self):
        """Binding symbolic parameters returns a PRXGate, not a plain U3Gate."""
        theta, phi = sympy.symbols("theta phi")
        gate = RGate(theta, phi).bind_parameters({theta: 1.2, phi: 0.7})
        assert isinstance(gate, PRXGate)
        assert np.allclose([gate.alpha, gate.beta], [1.2, 0.7])
        assert np.allclose(gate.get_unitary(), PRXGate(1.2, 0.7).get_unitary())


class TestCPGate:
    """Tests for CPGate and its special-case short-circuits."""

    def test_cp_near_pi_returns_cz(self):
        """CPGate(phi ≈ π) returns a CZ gate."""
        gate = CPGate(np.pi)
        assert gate.name == "cz"

    def test_cp_near_pi_tolerance(self):
        """CPGate returns CZ for values within 1e-8 of π."""
        gate = CPGate(np.pi + 5e-9)
        assert gate.name == "cz"

    def test_cp_near_zero_returns_empty_circuit(self):
        """CPGate(phi ≈ 0) returns an empty 2-qubit gate with params=[0]."""
        gate = CPGate(0.0)
        assert gate.name == "cp"
        assert gate.params == [0]
        assert gate.num_qubits == 2

    def test_cp_near_two_pi_returns_empty_circuit(self):
        """CPGate(2π) is equivalent to 0 and returns the empty gate."""
        gate = CPGate(2 * np.pi)
        assert gate.name == "cp"
        assert gate.params == [0]

    @pytest.mark.parametrize("phi", [np.pi / 4, np.pi / 2, 1.5, 2.0])
    def test_cp_generic_phase_unitary(self, phi):
        """CPGate(phi) unitary matches diag(1,1,1,exp(i*phi))."""
        gate = CPGate(phi)
        expected = np.diag([1.0, 1.0, 1.0, np.exp(1j * phi)])
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)

    def test_cp_symbolic_returns_controlled_p(self):
        """CPGate with a sympy symbol returns a controlled PGate."""
        phi = sympy.Symbol("phi")
        gate = CPGate(phi)
        assert gate.num_qubits == 2


class TestMCXGate:
    """Tests for MCXGate (multi-controlled X)."""

    def test_mcx_default_is_cx(self):
        """MCXGate() with default control_amount=1 matches CXGate."""
        mcx = MCXGate(control_amount=1)
        cx = CXGate()
        assert np.allclose(mcx.get_unitary(), cx.get_unitary(), atol=1e-6)

    @pytest.mark.parametrize("n_ctrl", [1, 2, 3])
    def test_mcx_num_qubits(self, n_ctrl):
        """MCXGate has n_ctrl + 1 qubits."""
        gate = MCXGate(control_amount=n_ctrl)
        assert gate.num_qubits == n_ctrl + 1

    def test_mcx_2ctrl_unitary(self):
        """MCXGate(2) (Toffoli) unitary flips the target only when both controls are |1⟩."""
        gate = MCXGate(control_amount=2)
        u = gate.get_unitary()
        expected = np.eye(8, dtype=complex)
        expected[6:8, 6:8] = np.array([[0, 1], [1, 0]])
        assert np.allclose(u, expected, atol=1e-6)


class TestMCRXGate:
    """Tests for MCRXGate (multi-controlled RX)."""

    def test_mcrx_name(self):
        """MCRXGate has name 'mcrx'."""
        assert MCRXGate(1.0, control_amount=1).name == "mcrx"

    def test_mcrx_1ctrl_unitary(self):
        """MCRXGate with 1 control applies RX only when control is |1⟩."""
        phi = 1.0
        gate = MCRXGate(phi, control_amount=1)
        u = gate.get_unitary()
        rx_u = RXGate(phi).get_unitary()
        expected = np.eye(4, dtype=complex)
        expected[2:4, 2:4] = rx_u
        assert np.allclose(u, expected, atol=1e-6)


class TestSwapGate:
    """Tests for SwapGate."""

    def test_swap_permeability_and_qfree(self):
        """SwapGate has permeability False on both qubits but is qfree."""
        gate = SwapGate()
        assert gate.permeability[0] is False
        assert gate.permeability[1] is False
        assert gate.is_qfree is True

    def test_swap_unitary(self):
        """SwapGate unitary exchanges the two qubit states."""
        expected = np.array(
            [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]],
            dtype=complex,
        )
        assert np.allclose(SwapGate().get_unitary(), expected, atol=1e-6)

    def test_swap_is_self_inverse(self):
        """SWAP @ SWAP = I."""
        u = SwapGate().get_unitary()
        assert np.allclose(u @ u, np.eye(4), atol=1e-6)

    def test_swap_inverse_is_self(self):
        """SwapGate.inverse() returns a gate with the same unitary."""
        gate = SwapGate()
        inv = gate.inverse()
        assert np.allclose(inv.get_unitary(), gate.get_unitary(), atol=1e-6)


class TestRXXGate:
    """Tests for RXXGate (Ising XX-coupling)."""

    def test_rxx_name_and_params(self):
        """RXXGate has name 'rxx' and stores phi in params."""
        phi = 1.2
        gate = RXXGate(phi)
        assert gate.name == "rxx"
        assert gate.params == [phi]

    def test_rxx_permeability_and_qfree(self):
        """RXXGate is not permeable on either qubit and not qfree."""
        gate = RXXGate(1.0)
        assert gate.permeability[0] is False
        assert gate.permeability[1] is False
        assert gate.is_qfree is False

    @pytest.mark.parametrize("phi", [0.0, np.pi / 4, np.pi / 2, np.pi, 1.5])
    def test_rxx_unitary(self, phi):
        """RXX(phi) = exp(-i*phi/2 * X⊗X) matches the analytical formula."""
        gate = RXXGate(phi)
        c = np.cos(phi / 2)
        s = np.sin(phi / 2)
        expected = np.array(
            [
                [c, 0, 0, -1j * s],
                [0, c, -1j * s, 0],
                [0, -1j * s, c, 0],
                [-1j * s, 0, 0, c],
            ],
            dtype=complex,
        )
        # Uses atol=1e-6 because the unitary is computed from a circuit decomposition.
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)

    def test_rxx_is_unitary(self):
        """RXXGate unitary satisfies U @ U† = I."""
        u = RXXGate(1.3).get_unitary()
        assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-6)


class TestRYYGate:
    """Tests for RYYGate (Ising YY-coupling)."""

    def test_ryy_name_and_params(self):
        """RYYGate has name 'ryy' and stores phi in params."""
        phi = 1.2
        gate = RYYGate(phi)
        assert gate.name == "ryy"
        assert gate.params == [phi]

    def test_ryy_permeability_and_qfree(self):
        """RYYGate is not permeable on either qubit and not qfree."""
        gate = RYYGate(1.0)
        assert gate.permeability[0] is False
        assert gate.permeability[1] is False
        assert gate.is_qfree is False

    @pytest.mark.parametrize("phi", [0.0, np.pi / 4, np.pi / 2, np.pi, 1.5])
    def test_ryy_unitary(self, phi):
        """RYY(phi) = exp(-i*phi/2 * Y⊗Y) matches the analytical formula."""
        gate = RYYGate(phi)
        c = np.cos(phi / 2)
        s = np.sin(phi / 2)
        expected = np.array(
            [
                [c, 0, 0, 1j * s],
                [0, c, -1j * s, 0],
                [0, -1j * s, c, 0],
                [1j * s, 0, 0, c],
            ],
            dtype=complex,
        )
        # Uses atol=1e-6 because the unitary is computed from a circuit decomposition.
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)

    def test_ryy_is_unitary(self):
        """RYYGate unitary satisfies U @ U† = I."""
        u = RYYGate(1.3).get_unitary()
        assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-6)


class TestRZZGate:
    """Tests for RZZGate (Ising ZZ-coupling)."""

    def test_rzz_name_and_params(self):
        """RZZGate has name 'rzz' and stores phi in params."""
        phi = 0.9
        gate = RZZGate(phi)
        assert gate.name == "rzz"
        assert gate.params == [phi]

    def test_rzz_permeability_and_qfree(self):
        """RZZGate is permeable on both qubits and qfree."""
        gate = RZZGate(1.0)
        assert gate.permeability[0] is True
        assert gate.permeability[1] is True
        assert gate.is_qfree is True

    @pytest.mark.parametrize("phi", [0.0, np.pi / 4, np.pi / 2, np.pi, 1.5])
    def test_rzz_unitary(self, phi):
        """RZZ(phi) = exp(-i*phi/2 * Z⊗Z) matches the analytical formula."""
        gate = RZZGate(phi)
        expected = np.diag(
            [
                np.exp(-1j * phi / 2),
                np.exp(1j * phi / 2),
                np.exp(1j * phi / 2),
                np.exp(-1j * phi / 2),
            ]
        )
        assert np.allclose(gate.get_unitary(), expected, atol=1e-6)

    def test_rzz_is_unitary(self):
        """RZZGate unitary satisfies U @ U† = I."""
        u = RZZGate(2.1).get_unitary()
        assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-6)


class TestXXYYGate:
    """Tests for XXYYGate (XX+YY interaction)."""

    def test_xxyy_name_and_params(self):
        """XXYYGate has name 'xxyy' and stores [phi, beta] in params."""
        phi, beta = 1.2, 0.5
        gate = XXYYGate(phi, beta)
        assert gate.name == "xxyy"
        assert gate.params == [phi, beta]

    def test_xxyy_is_unitary(self):
        """XXYYGate unitary satisfies U @ U† = I."""
        u = XXYYGate(1.2, 0.5).get_unitary()
        # Uses atol=1e-6 because the unitary is computed from a circuit decomposition
        assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-6)

    def test_xxyy_zero_phi_is_identity(self):
        """XXYYGate(0, beta) is the identity for any beta."""
        for beta in [0.0, 1.0, np.pi]:
            gate = XXYYGate(0.0, beta)
            # Uses atol=1e-6 because the unitary is computed from a circuit decomposition
            assert np.allclose(gate.get_unitary(), np.eye(4), atol=1e-6)

    def test_xxyy_unitary_matches_definition(self):
        """XXYYGate unitary matches its decomposed definition circuit."""
        phi, beta = 1.2, 0.5
        gate = XXYYGate(phi, beta)
        u_direct = gate.get_unitary()
        u_from_def = gate.definition.transpile().get_unitary()
        assert np.allclose(u_direct, u_from_def, atol=1e-6)


class TestMeasurement:
    """Tests for the Measurement operation."""

    def test_measurement_name_and_shape(self):
        """Measurement has name 'measure', 1 qubit and 1 classical bit."""
        op = Measurement()
        assert op.name == "measure"
        assert op.num_qubits == 1
        assert op.num_clbits == 1


class TestReset:
    """Tests for the Reset operation."""

    def test_reset_name_and_shape(self):
        """Reset has name 'reset' and acts on 1 qubit."""
        op = Reset()
        assert op.name == "reset"
        assert op.num_qubits == 1


class TestBarrier:
    """Tests for the Barrier operation."""

    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_barrier_num_qubits(self, n):
        """Barrier spans the requested number of qubits."""
        assert Barrier(n).num_qubits == n

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_barrier_permeability_all_false(self, n):
        """Barrier permeability is False on every qubit it spans."""
        gate = Barrier(n)
        for i in range(n):
            assert gate.permeability[i] is False


class TestQubitAllocDealloc:
    """Tests for internal QubitAlloc and QubitDealloc markers."""

    def test_qubit_alloc_name_and_unitary(self):
        """QubitAlloc has name 'qb_alloc' and an identity unitary."""
        op = QubitAlloc()
        assert op.name == "qb_alloc"
        assert np.allclose(op.unitary, np.eye(2), atol=1e-6)

    def test_qubit_dealloc_name_and_unitary(self):
        """QubitDealloc has name 'qb_dealloc' and an identity unitary."""
        op = QubitDealloc()
        assert op.name == "qb_dealloc"
        assert np.allclose(op.unitary, np.eye(2), atol=1e-6)


class TestU3GateAlias:
    """Tests for the u3Gate factory (thin alias for U3Gate)."""

    def test_u3gate_alias_returns_u3gate(self):
        """u3Gate returns an instance of U3Gate."""
        assert isinstance(u3Gate(1.0, 2.0, 3.0), U3Gate)

    def test_u3gate_alias_same_unitary(self):
        """u3Gate unitary matches U3Gate with the same parameters."""
        theta, phi, lam = 1.0, 2.0, 3.0
        assert np.allclose(
            u3Gate(theta, phi, lam).get_unitary(),
            U3Gate(theta, phi, lam).get_unitary(),
            atol=1e-6,
        )


class TestControlledPauliGates:
    """Tests for CXGate, CYGate, CZGate."""

    def test_cx_unitary(self):
        """CXGate unitary matches the standard CNOT matrix."""
        expected = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
            dtype=complex,
        )
        assert np.allclose(CXGate().get_unitary(), expected, atol=1e-6)

    def test_cy_unitary(self):
        """CYGate unitary applies Y on the target when control is |1⟩."""
        expected = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, -1j], [0, 0, 1j, 0]],
            dtype=complex,
        )
        assert np.allclose(CYGate().get_unitary(), expected, atol=1e-6)

    def test_cz_unitary(self):
        """CZGate unitary matches diag(1,1,1,-1)."""
        expected = np.diag([1.0, 1.0, 1.0, -1.0])
        assert np.allclose(CZGate().get_unitary(), expected, atol=1e-6)


@pytest.mark.parametrize(("ctrl_state", "expected"), [(-1, "11"), (1, "10"), ("01", "01")])
def test_control_state_as_integer_or_string(ctrl_state, expected):
    """An integer control state sets control i to its bit i, a string lists the states."""
    assert XGate().control(2, ctrl_state=ctrl_state).ctrl_state == expected
