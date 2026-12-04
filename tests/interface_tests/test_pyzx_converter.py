"""Tests for the Qrisp <-> PyZX circuit converter."""

from __future__ import annotations

import sys
from collections.abc import Callable
from fractions import Fraction
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import pyzx
from pyzx import Circuit
from pyzx.circuit import ParityPhase
from pyzx.circuit import gates as pyzx_gates
from pyzx.graph.base import BaseGraph
from pyzx.symbolic import new_var
from sympy import symbols

from qrisp import QPE, Clbit, QuantumCircuit, QuantumVariable, U1Gate, h, p
from qrisp.circuit import Instruction, Operation
from qrisp.circuit import standard_operations as qrisp_ops
from qrisp.interface.converter.pyzx_converter import (
    _emit_phase_gate,
    _has_standard_definition,
    _import_pyzx,
    _phase,
    _standard_definition_signature,
    _transpile,
    _ungadget,
    _zero_control_indices,
)

# ---------------------------------------------------------------------------
# Gate specifications and builders
# ---------------------------------------------------------------------------


class PyzxGateSpec(NamedTuple):
    """Specification for constructing a PyZX gate instance."""

    gate_cls: type
    args: tuple
    kwargs: dict


class QrispGateSpec(NamedTuple):
    """Specification for appending a standard Qrisp gate."""

    num_qubits: int
    method: str
    args: tuple


# Aliases accepted by Circuit.add_gate that resolve to a canonical gate class.
PYZX_ALIASES = {"CP": "CPhase", "H": "HAD", "U": "U3", "TOF": "Tof"}

SINGLE_QUBIT_PYZX_GATES = [
    ("NOT", 0),
    ("Y", 1),
    ("Z", 2),
    ("HAD", 3),
    ("XPhase", 0, Fraction(2, 3)),
    ("YPhase", 1, Fraction(1, 3)),
    ("ZPhase", 2, Fraction(1, 6)),
    ("U2", 3, Fraction(2, 7), Fraction(9, 8)),
    ("U3", 0, Fraction(6, 7), Fraction(3, 2), Fraction(5, 4)),
    # adjoint versions
    ("SX", 1, True),
    ("S", 2, True),
    ("T", 3, True),
    # non-adjoint versions
    ("SX", 3, False),
    ("S", 0, False),
    ("T", 1, False),
]

MULTI_QUBIT_PYZX_GATES = [
    ("CNOT", 0, 1),
    ("CY", 2, 3),
    ("CZ", 1, 2),
    ("CRX", 0, 2, Fraction(2, 3)),
    ("CRY", 0, 2, Fraction(4, 3)),
    ("CRZ", 0, 2, Fraction(1, 2)),
    ("CPhase", 0, 1, Fraction(4, 5)),
    ("ParityPhase", Fraction(6, 5), 0, 2, 3),
    ("PhaseGadget", Fraction(3, 5), 1, 2, 3),
    ("XCX", 0, 1),
    ("CSX", 0, 1),
    ("SWAP", 0, 2),
    ("CSWAP", 0, 1, 3),
    ("CHAD", 0, 1),
    ("TOF", 1, 2, 3),
    ("CCZ", 0, 2, 3),
    ("CU3", 0, 1, Fraction(6, 5), Fraction(3, 2), Fraction(7, 4)),
    ("CU", 1, 3, Fraction(7, 9), Fraction(6, 5), Fraction(3, 2), Fraction(7, 4)),
    ("RZZ", 0, 2, Fraction(2, 9)),
    ("RXX", 0, 2, Fraction(7, 10)),
]

SINGLE_QUBIT_QRISP_OPERATIONS = [
    ("h", (0,)),
    ("x", (1,)),
    ("y", (3,)),
    ("z", (2,)),
    ("rx", (0.3, 3)),
    ("ry", (0.4, 1)),
    ("rz", (0.2, 2)),
    ("u1", (U1Gate(1.2), 0)),
    ("u3", (0.2, 0.3, 0.4, 0)),
    ("r", (0.1, 0.5, 2)),
    ("p", (0.6, 0)),
    ("s", (0,)),
    ("t", (1,)),
    ("sx", (3,)),
    ("t_dg", (3,)),
    ("s_dg", (2,)),
    ("sx_dg", (3,)),
    ("gphase", (0.5, 0)),
    ("id", (0,)),
    ("barrier", ()),
]

MULTI_QUBIT_QRISP_OPERATIONS = [
    ("cx", (0, 1)),
    ("cy", (2, 3)),
    ("cz", (0, 2)),
    ("swap", (2, 3)),
    ("xxyy", (0.1, 0.3, 2, 3)),
    ("rxx", (0.1, 0, 3)),
    ("rzz", (0.2, 1, 2)),
]

# Canonical PyZX gate construction data used by the breadth tests.
PYZX_GATE_SPECS = {
    "XPhase": PyzxGateSpec(pyzx_gates.XPhase, (0, Fraction(1, 4)), {}),
    "NOT": PyzxGateSpec(pyzx_gates.NOT, (0,), {}),
    "SX": PyzxGateSpec(pyzx_gates.SX, (0,), {"adjoint": False}),
    "CSX": PyzxGateSpec(pyzx_gates.CSX, (0, 1), {}),
    "YPhase": PyzxGateSpec(pyzx_gates.YPhase, (0, Fraction(1, 3)), {}),
    "Y": PyzxGateSpec(pyzx_gates.Y, (0,), {}),
    "CY": PyzxGateSpec(pyzx_gates.CY, (0, 1), {}),
    "ZPhase": PyzxGateSpec(pyzx_gates.ZPhase, (0, Fraction(1, 5)), {}),
    "CPhase": PyzxGateSpec(pyzx_gates.CPhase, (0, 1, Fraction(1, 5)), {}),
    "Z": PyzxGateSpec(pyzx_gates.Z, (0,), {}),
    "S": PyzxGateSpec(pyzx_gates.S, (0,), {"adjoint": False}),
    "T": PyzxGateSpec(pyzx_gates.T, (0,), {"adjoint": False}),
    "CNOT": PyzxGateSpec(pyzx_gates.CNOT, (0, 1), {}),
    "CZ": PyzxGateSpec(pyzx_gates.CZ, (0, 1), {}),
    "ParityPhase": PyzxGateSpec(pyzx_gates.ParityPhase, (Fraction(1, 2), 0, 1, 2), {}),
    "PhaseGadget": PyzxGateSpec(pyzx_gates.PhaseGadget, (Fraction(1, 2), 0, 1, 2), {}),
    "XCX": PyzxGateSpec(pyzx_gates.XCX, (0, 1), {}),
    "SWAP": PyzxGateSpec(pyzx_gates.SWAP, (0, 1), {}),
    "CSWAP": PyzxGateSpec(pyzx_gates.CSWAP, (0, 1, 2), {}),
    "CRZ": PyzxGateSpec(pyzx_gates.CRZ, (0, 1, Fraction(1, 5)), {}),
    "HAD": PyzxGateSpec(pyzx_gates.HAD, (0,), {}),
    "CHAD": PyzxGateSpec(pyzx_gates.CHAD, (0, 1), {}),
    "Tof": PyzxGateSpec(pyzx_gates.Tofolli, (0, 1, 2), {}),
    "CCZ": PyzxGateSpec(pyzx_gates.CCZ, (0, 1, 2), {}),
    "U2": PyzxGateSpec(pyzx_gates.U2, (0, Fraction(2, 7), Fraction(9, 8)), {}),
    "U3": PyzxGateSpec(pyzx_gates.U3, (0, Fraction(6, 7), Fraction(3, 2), Fraction(5, 4)), {}),
    "CU3": PyzxGateSpec(pyzx_gates.CU3, (0, 1, Fraction(6, 5), Fraction(3, 2), Fraction(7, 4)), {}),
    "CU": PyzxGateSpec(pyzx_gates.CU, (1, 3, Fraction(7, 9), Fraction(6, 5), Fraction(3, 2), Fraction(7, 4)), {}),
    "CRX": PyzxGateSpec(pyzx_gates.CRX, (0, 2, Fraction(2, 3)), {}),
    "CRY": PyzxGateSpec(pyzx_gates.CRY, (0, 2, Fraction(4, 3)), {}),
    "RZZ": PyzxGateSpec(pyzx_gates.RZZ, (0, 2, Fraction(2, 9)), {}),
    "RXX": PyzxGateSpec(pyzx_gates.RXX, (0, 2, Fraction(7, 10)), {}),
    "FSim": PyzxGateSpec(pyzx_gates.FSim, (0, 1, Fraction(1, 2), Fraction(1, 3)), {}),
    "InitAncilla": PyzxGateSpec(pyzx_gates.InitAncilla, (0,), {}),
    "Reset": PyzxGateSpec(pyzx_gates.Reset, (1,), {}),
    "PostSelect": PyzxGateSpec(pyzx_gates.PostSelect, (0,), {}),
    "DiscardBit": PyzxGateSpec(pyzx_gates.DiscardBit, (0,), {}),
    "Measurement": PyzxGateSpec(pyzx_gates.Measurement, (0,), {"result_bit": 0}),
    "ConditionalGate": PyzxGateSpec(
        pyzx_gates.ConditionalGate,
        ("c", 1, pyzx_gates.ZPhase(2, Fraction(1, 2)), 1),
        {},
    ),
}

# (number of qubits, QuantumCircuit method, positional args) per Qrisp gate.
QRISP_GATE_SPECS = {
    "h": QrispGateSpec(1, "h", (0,)),
    "x": QrispGateSpec(1, "x", (0,)),
    "y": QrispGateSpec(1, "y", (0,)),
    "z": QrispGateSpec(1, "z", (0,)),
    "s": QrispGateSpec(1, "s", (0,)),
    "s_dg": QrispGateSpec(1, "s_dg", (0,)),
    "t": QrispGateSpec(1, "t", (0,)),
    "t_dg": QrispGateSpec(1, "t_dg", (0,)),
    "sx": QrispGateSpec(1, "sx", (0,)),
    "sx_dg": QrispGateSpec(1, "sx_dg", (0,)),
    "id": QrispGateSpec(1, "id", (0,)),
    "p": QrispGateSpec(1, "p", (0.3, 0)),
    "u1": QrispGateSpec(1, "append", (qrisp_ops.U1Gate(0.3), [0])),
    "u3": QrispGateSpec(1, "u3", (0.3, 0.2, 0.1, 0)),
    "rx": QrispGateSpec(1, "rx", (0.3, 0)),
    "ry": QrispGateSpec(1, "ry", (0.3, 0)),
    "rz": QrispGateSpec(1, "rz", (0.3, 0)),
    "prx": QrispGateSpec(1, "prx", (0.3, 0.2, 0)),
    "r": QrispGateSpec(1, "r", (0.3, 0.2, 0)),
    "gphase": QrispGateSpec(1, "gphase", (0.3, 0)),
    "cx": QrispGateSpec(2, "cx", (0, 1)),
    "cy": QrispGateSpec(2, "cy", (0, 1)),
    "cz": QrispGateSpec(2, "cz", (0, 1)),
    "swap": QrispGateSpec(2, "swap", (0, 1)),
    "cp": QrispGateSpec(2, "cp", (0.3, 0, 1)),
    "crx": QrispGateSpec(2, "crx", (0.3, 0, 1)),
    "cry": QrispGateSpec(2, "append", (qrisp_ops.RYGate(0.3).control(), [0, 1])),
    "crz": QrispGateSpec(2, "append", (qrisp_ops.RZGate(0.3).control(), [0, 1])),
    "cu3": QrispGateSpec(2, "append", (qrisp_ops.u3Gate(0.3, 0.2, 0.1).control(), [0, 1])),
    "ch": QrispGateSpec(2, "append", (qrisp_ops.HGate().control(), [0, 1])),
    "rxx": QrispGateSpec(2, "rxx", (0.3, 0, 1)),
    "ryy": QrispGateSpec(2, "ryy", (0.3, 0, 1)),
    "rzz": QrispGateSpec(2, "rzz", (0.3, 0, 1)),
    "xxyy": QrispGateSpec(2, "xxyy", (0.3, 0.2, 0, 1)),
    "ccx": QrispGateSpec(3, "ccx", (0, 1, 2)),
    "ccz": QrispGateSpec(3, "append", (qrisp_ops.ZGate().control(2), [0, 1, 2])),
    "mcx": QrispGateSpec(3, "mcx", ([0, 1], 2)),
    "mcrx": QrispGateSpec(3, "append", (qrisp_ops.MCRXGate(0.3, 2), [0, 1, 2])),
    "measure": QrispGateSpec(1, "measure", (0,)),
    "reset": QrispGateSpec(1, "reset", (0,)),
    "barrier": QrispGateSpec(2, "barrier", ([0, 1],)),
}

# PyZX gates that legitimately have no Qrisp equivalent and no decomposition.
PYZX_UNSUPPORTED = {"FSim", "InitAncilla", "PostSelect", "DiscardBit", "ConditionalGate"}

# Non-unitary PyZX gates and the Qrisp operation each one converts to.
PYZX_NON_UNITARY = {"Measurement": "measure", "Reset": "reset"}

# Non-unitary Qrisp gates and the PyZX gate each one converts to.
QRISP_NON_UNITARY = {"measure": "Measurement", "reset": "Reset"}

QRISP_FIXTURE_GATES = {name for name, _ in (*SINGLE_QUBIT_QRISP_OPERATIONS, *MULTI_QUBIT_QRISP_OPERATIONS)} | {
    "measure",
    "reset",
}

QRISP_GAP_SUPPORTED = sorted(set(QRISP_GATE_SPECS) - QRISP_FIXTURE_GATES)

CONTROLLED_PARAMETRIC_GATES = ("crx", "cry", "crz", "cp", "cu3", "rxx", "rzz")


def build_qrisp_circuit(num_qubits: int, operations: list[tuple[str, tuple]]) -> QuantumCircuit:
    """Build a Qrisp circuit from standard gate names and positional arguments."""
    qc = QuantumCircuit(num_qubits)
    for name, args in operations:
        spec = QRISP_GATE_SPECS[name]
        getattr(qc, spec.method)(*args)
    return qc


def build_pyzx_circuit(qubit_amount: int, gates: list[tuple]) -> Circuit:
    """Build a PyZX circuit from add_gate arguments."""
    c = Circuit(qubit_amount)
    for gate, *args in gates:
        c.add_gate(gate, *args)
    return c


def build_single_qubit_qrisp_circuit() -> QuantumCircuit:
    """Qrisp circuit with single-qubit gates. Example adapted from cirq converter test."""
    return build_qrisp_circuit(4, SINGLE_QUBIT_QRISP_OPERATIONS)


def build_multi_qubit_qrisp_circuit() -> QuantumCircuit:
    """Qrisp circuit with multi-qubit gates."""
    return build_qrisp_circuit(4, MULTI_QUBIT_QRISP_OPERATIONS)


def build_single_qubit_pyzx_circuit() -> Circuit:
    """PyZX circuit with single-qubit gates."""
    return build_pyzx_circuit(4, SINGLE_QUBIT_PYZX_GATES)


def build_multi_qubit_pyzx_circuit() -> Circuit:
    """PyZX circuit with multi-qubit gates."""
    return build_pyzx_circuit(4, MULTI_QUBIT_PYZX_GATES)


def pyzx_gate_instance(name: str) -> pyzx_gates.Gate:
    """Return a fresh instance of the named PyZX gate."""
    spec = PYZX_GATE_SPECS[name]
    return spec.gate_cls(*spec.args, **spec.kwargs)


def qrisp_gate_circuit(name: str) -> QuantumCircuit:
    """Build a fresh Qrisp circuit containing the named standard gate."""
    spec = QRISP_GATE_SPECS[name]
    qc = QuantumCircuit(spec.num_qubits)
    getattr(qc, spec.method)(*spec.args)
    return qc


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def assert_unit_phase(phase: complex) -> None:
    """Assert that a global-phase factor has unit magnitude."""
    np.testing.assert_allclose(np.abs(phase), 1.0, rtol=0, atol=1e-6)


def pyzx_reference_matrix(circuit: Circuit) -> np.ndarray:
    """Return the circuit matrix with phase gadgets expanded to basic gates."""
    reference = Circuit(circuit.qubits, circuit.name, circuit.bits)
    reference.gates = [_ungadget(gate) for gate in circuit.gates]
    return reference.to_matrix()


def compare_unitaries(U1: np.ndarray, U2: np.ndarray) -> None:
    """Compare two unitaries, taking into account a potential phase mismatch."""
    # PyZX does not keep track of global phases and instead normalizes the phase,
    # which leads to a potential phase mismatch.
    # We determine the phase difference by dividing the matrix entries with the largest magnitude
    ind_max = np.unravel_index(np.argmax(np.abs(U1)), U1.shape)
    phase = U2[ind_max] / U1[ind_max]
    assert_unit_phase(phase)

    np.testing.assert_array_almost_equal(phase * U1, U2)


def check_qrisp_to_pyzx(qc: QuantumCircuit) -> None:
    """Check conversion of a Qrisp circuit to PyZX."""
    c = qc.to_pyzx()
    compare_unitaries(qc.get_unitary(), c.to_matrix())


def check_pyzx_to_qrisp(c: Circuit) -> None:
    """Check conversion of a PyZX circuit to Qrisp."""
    qc = QuantumCircuit.from_pyzx(c)
    compare_unitaries(qc.get_unitary(), pyzx_reference_matrix(c))


def check_roundtrip(qc: QuantumCircuit) -> QuantumCircuit:
    """Check a Qrisp -> PyZX -> Qrisp round trip and return the result."""
    c = qc.to_pyzx()
    qc2 = QuantumCircuit.from_pyzx(c)
    compare_unitaries(qc.get_unitary(), qc2.get_unitary())
    return qc2


def check_roundtrip_reverse(c: Circuit) -> None:
    """Check a PyZX -> Qrisp -> PyZX round trip."""
    qc = QuantumCircuit.from_pyzx(c)
    c2 = qc.to_pyzx()
    compare_unitaries(pyzx_reference_matrix(c), c2.to_matrix())


QRISP_CIRCUIT_BUILDERS = [
    pytest.param(build_single_qubit_qrisp_circuit, id="single_qubit"),
    pytest.param(build_multi_qubit_qrisp_circuit, id="multi_qubit"),
]
PYZX_CIRCUIT_BUILDERS = [
    pytest.param(build_single_qubit_pyzx_circuit, id="single_qubit"),
    pytest.param(build_multi_qubit_pyzx_circuit, id="multi_qubit"),
]


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def convert_symbolic_qrisp_circuit() -> None:
    """Convert a Qrisp circuit with an unresolved symbolic parameter."""
    theta = symbols("theta")
    qc = QuantumCircuit(1)
    qc.p(theta, 0)
    qc.to_pyzx()


def convert_symbolic_pyzx_circuit() -> None:
    """Convert a PyZX circuit with an unresolved symbolic phase."""
    c = Circuit(1)
    c.add_gate("ZPhase", 0, new_var("theta", False))
    QuantumCircuit.from_pyzx(c)


def initialize_qubits(circuit: Circuit) -> None:
    """Mark a qubit as explicitly initialized."""
    circuit.initialize_qubits([True])


def leave_qubits_open(circuit: Circuit) -> None:
    """Declare all qubits as open inputs."""
    circuit.initialize_qubits([False])


def postselect_no_qubits(circuit: Circuit) -> None:
    """Configure an empty circuit-level postselection, which PyZX treats as none."""
    circuit.add_gate("HAD", 0)
    circuit.postselect_qubits([])


def postselect_measurement(circuit: Circuit) -> None:
    """Configure a circuit-level postselection."""
    circuit.add_gate("HAD", 0)
    circuit.add_gate("Measurement", 0)
    circuit.postselect_qubits([1])


def measure_undeclared_result_bit() -> Circuit:
    """Measure into an explicitly undeclared result bit."""
    c = Circuit(1, bit_amount=1)
    c.add_gate("Measurement", 0, result_bit=1)
    return c


def measure_undeclared_result_bit_after_allocated_clbit() -> Circuit:
    """Measure into an undeclared result bit after another measurement allocates one."""
    c = Circuit(2, bit_amount=1)
    c.add_gate("Measurement", 0)
    c.add_gate("Measurement", 1, result_bit=1)
    return c


def measure_negative_result_bit() -> Circuit:
    """Measure into a negative result bit."""
    c = Circuit(1, bit_amount=1)
    c.add_gate("Measurement", 0, result_bit=-1)
    return c


def measure_without_destination() -> Circuit:
    """Measure without a classical destination."""
    c = Circuit(1)
    c.add_gate("Measurement", 0)
    return c


def measure_unparseable_symbol() -> Circuit:
    """Measure into a destination that is not a declared register entry."""
    c = Circuit(1, bit_amount=1)
    c.add_gate("Measurement", 0, result_symbol="result")
    return c


def mock_unknown_circuit() -> QuantumCircuit:
    """Qrisp circuit with a genuinely unknown mock operation (triggers an error during transpile)."""
    op = MagicMock()
    op.name = "some_gate"
    op.params = []

    qc = QuantumCircuit(1)
    qc.data = [MagicMock(op=op, qubits=[MagicMock()])]
    return qc


def real_unknown_circuit() -> QuantumCircuit:
    """Circuit with a real operation not in gate_map and no definition."""
    qc = QuantumCircuit(1)
    op = Operation(name="foo", num_qubits=1)
    qc.data = [Instruction(op, qc.qubits, [])]
    return qc


def classically_controlled_circuit() -> QuantumCircuit:
    """Qrisp circuit with a classically controlled gate."""
    qc = QuantumCircuit(2, 1)
    qc.append(qrisp_ops.CZGate().c_if(1), [0, 1], 0)
    return qc


def build_pyzx_circuit_with_mock_gate() -> Circuit:
    """PyZX circuit with an unknown mock gate that cannot be decomposed."""
    gate = MagicMock()
    gate.name = "some_gate"
    gate.as_gadget = False
    gate.to_basic_gates.side_effect = NotImplementedError("no decomposition")

    c = Circuit(1)
    c.add_gate(gate)
    return c


def build_pyzx_circuit_with_undecomposable_gate() -> Circuit:
    """PyZX circuit with a gate that always decomposes back to itself."""

    class SelfDecomposingGate(ParityPhase):
        def to_basic_gates(self) -> list[pyzx_gates.Gate]:
            """Return a fresh instance of the same undecomposable gate."""
            return [SelfDecomposingGate(self.phase, *self.targets)]

    c = Circuit(2)
    c.add_gate(SelfDecomposingGate(0, 0, 1))
    return c


def build_pyzx_graph_with_gadget_and_measurement() -> BaseGraph:
    """PyZX ZX-graph that mixes a phase gadget and a measurement."""
    circuit = Circuit(2, bit_amount=1)
    circuit.add_gate("PhaseGadget", Fraction(1, 2), 0, 1)
    circuit.add_gate("Measurement", 0, result_bit=0)
    return circuit.to_graph()


def measure_into_allocated_clbit(qc: QuantumCircuit) -> None:
    """Measure into a newly allocated clbit."""
    qc.measure(0, qc.add_clbit())


def measure_into_duplicate_clbit(qc: QuantumCircuit) -> None:
    """Measure into a distinct Clbit with the declared identifier."""
    qc.add_clbit(Clbit("c0"))
    qc.measure(0, Clbit("c0"))


# ---------------------------------------------------------------------------
# Basic unit tests
# ---------------------------------------------------------------------------


def test_import_error() -> None:
    """to_pyzx raises ImportError when PyZX is not installed."""
    qc = QuantumCircuit(1)

    with patch.dict(sys.modules, {"pyzx": None}), pytest.raises(ImportError, match="PyZX must be installed"):
        qc.to_pyzx()


@pytest.mark.parametrize(
    "angle, expected",
    [
        (0.0, Fraction(0)),
        (np.pi / 4, Fraction(1, 4)),
        (np.pi / 3, Fraction(1, 3)),
        (2 * np.pi / 3, Fraction(2, 3)),
        (-np.pi / 2, Fraction(-1, 2)),
        (np.pi, Fraction(1)),
    ],
)
def test_phase_snaps_to_small_denominators(angle: float, expected: Fraction) -> None:
    """Common angles are snapped to small rational phases (in units of pi)."""
    assert _phase(angle) == expected


def test_phase_keeps_non_rational_angles_exact() -> None:
    """Angles that are not close to a small rational are not snapped."""
    max_denominator = 1024
    phase = _phase(0.3)
    assert float(phase) == 0.3 / np.pi
    assert phase.denominator > max_denominator


@pytest.mark.parametrize(
    "method, args, expected",
    [
        ("p", (np.pi / 3, 0), Fraction(1, 3)),
        ("s_dg", (0,), Fraction(-1, 2)),
        ("t_dg", (0,), Fraction(-1, 4)),
    ],
)
def test_convert_to_pyzx_zphase_gates(method: str, args: tuple, expected: Fraction) -> None:
    """Phase gates are emitted as snapped PyZX ZPhase gates."""
    qc = QuantumCircuit(1)
    getattr(qc, method)(*args)

    gate = qc.to_pyzx().gates[0]

    assert gate.name == "ZPhase"
    assert gate.phase == expected


def test_prx_maps_to_u3_decomposition() -> None:
    """PRX is converted with the correct three-parameter U3 decomposition."""
    theta, phi = 0.3, 0.2
    qc = QuantumCircuit(1)
    qc.prx(theta, phi, 0)

    gate = qc.to_pyzx().gates[0]

    assert gate.name == "U3"
    expected = [theta / np.pi, (phi - np.pi / 2) / np.pi, (np.pi / 2 - phi) / np.pi]
    np.testing.assert_allclose([float(gate.theta), float(gate.phi), float(gate.rho)], expected)


@pytest.mark.parametrize(
    "pyzx_module, expect_error",
    [
        (pyzx, False),
        (SimpleNamespace(__version__="0.9.0"), True),
    ],
    ids=["current_version", "too_old"],
)
def test_import_pyzx_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    pyzx_module: object,
    expect_error: bool,
) -> None:
    """Importing PyZX accepts supported versions and rejects old ones."""
    if pyzx_module is not pyzx:
        monkeypatch.setitem(sys.modules, "pyzx", pyzx_module)

    if expect_error:
        with pytest.raises(ImportError, match="PyZX >= 0.10.1"):
            _import_pyzx()
    else:
        assert _import_pyzx() is pyzx_module


@pytest.mark.parametrize(
    "name, params",
    [
        ("swap", (0,)),
        ("definitionless_gate", ()),
    ],
    ids=["invalid_parameters", "no_definition"],
)
def test_standard_definition_signature_returns_none(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    params: tuple,
) -> None:
    """A missing signature is returned for invalid parameters or a definition-less canonical gate."""
    module = sys.modules["qrisp.interface.converter.pyzx_converter"]
    monkeypatch.setitem(
        module._STANDARD_DEFINITIONAL_GATES,
        "definitionless_gate",
        lambda *params: SimpleNamespace(definition=None),
    )

    assert _standard_definition_signature(name, params) is None


@pytest.mark.parametrize("name", ["x", "h"])
def test_has_standard_definition_without_definition(name: str) -> None:
    """An operation without a definition is not treated as a standard gate definition."""
    assert _has_standard_definition(Operation(name=name, num_qubits=1)) is False


@pytest.mark.parametrize(
    "qubits, params, match",
    [
        ([0, 1], [0.3], "exactly one target qubit"),
        ([0], [], "exactly one phase parameter"),
        ([0], [0.3, 0.4], "exactly one phase parameter"),
    ],
    ids=["multiple_qubits", "no_parameter", "multiple_parameters"],
)
def test_emit_phase_gate_rejects_invalid_shape(qubits: list[int], params: list[float], match: str) -> None:
    """Variable phase gates must target one qubit and carry one phase."""
    with pytest.raises(ValueError, match=match):
        _emit_phase_gate(None, qubits, params, gate_name="ZPhase")


@pytest.mark.parametrize(
    "gate, native",
    [
        (qrisp_ops.XGate, "CNOT"),
        (qrisp_ops.YGate, "CY"),
        (qrisp_ops.ZGate, "CZ"),
    ],
    ids=["x", "y", "z"],
)
def test_inverted_control_is_converted(gate: Callable[[], Operation], native: str) -> None:
    """Controls that trigger on |0> are conjugated with NOT gates, not transpiled."""
    qc = QuantumCircuit(2)
    qc.append(gate().control(ctrl_state=0), [0, 1])

    check_qrisp_to_pyzx(qc)
    check_roundtrip(qc)

    names = [pyzx_gate.name for pyzx_gate in qc.to_pyzx().gates]
    assert names == ["NOT", native, "NOT"]


@pytest.mark.parametrize(
    "ctrl_state, expected",
    [
        (3, []),
        (2, [0]),
        (1, [1]),
        ("11", []),
        ("10", [1]),
        ("01", [0]),
        ("1", []),
        (-1, []),
    ],
    ids=[
        "integer_all_ones",
        "integer_low_zero",
        "integer_high_zero",
        "string_all_ones",
        "string_high_zero",
        "string_low_zero",
        "string_length_mismatch",
        "integer_negative",
    ],
)
def test_zero_control_indices(ctrl_state: int | str, expected: list[int]) -> None:
    """Integer and string control states identify the controls that trigger on |0>."""
    op = SimpleNamespace(ctrl_state=ctrl_state, controls=[object(), object()])

    assert _zero_control_indices(op) == expected


@pytest.mark.parametrize(
    "convert",
    [convert_symbolic_qrisp_circuit, convert_symbolic_pyzx_circuit],
    ids=["qrisp_to_pyzx", "pyzx_to_qrisp"],
)
def test_symbolic_parameter_raises(convert: Callable[[], None]) -> None:
    """Symbolic parameters produce a clear error instead of a TypeError."""
    with pytest.raises(ValueError, match="Bind symbolic parameters"):
        convert()


# ---------------------------------------------------------------------------
# Conversion equivalence tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("builder", QRISP_CIRCUIT_BUILDERS)
def test_circuit_qrisp_to_pyzx(builder: Callable[[], QuantumCircuit]) -> None:
    """Test conversion of qrisp circuits to pyzx circuits."""
    check_qrisp_to_pyzx(builder())


@pytest.mark.parametrize("as_graph", [False, True], ids=["circuit", "graph"])
@pytest.mark.parametrize("builder", PYZX_CIRCUIT_BUILDERS)
def test_circuit_pyzx_to_qrisp(builder: Callable[[], Circuit], as_graph: bool) -> None:
    """Test conversion of pyzx circuits and ZX-graphs to qrisp circuits."""
    c = builder()

    if as_graph:
        qc = QuantumCircuit.from_pyzx(c.to_graph())
        compare_unitaries(qc.get_unitary(), pyzx_reference_matrix(c))
    else:
        check_pyzx_to_qrisp(c)


@pytest.mark.parametrize("as_graph", [False, True], ids=["circuit", "graph"])
@pytest.mark.parametrize("builder", QRISP_CIRCUIT_BUILDERS)
def test_circuit_roundtrip(builder: Callable[[], QuantumCircuit], as_graph: bool) -> None:
    """Test roundtrip starting from qrisp circuits, through circuits or ZX-graphs."""
    qc = builder()

    if as_graph:
        graph = qc.to_pyzx(as_graph=True)

        assert isinstance(graph, BaseGraph)
        compare_unitaries(qc.get_unitary(), QuantumCircuit.from_pyzx(graph).get_unitary())
    else:
        check_roundtrip(qc)


@pytest.mark.parametrize("builder", PYZX_CIRCUIT_BUILDERS)
def test_circuit_roundtrip_reverse(builder: Callable[[], Circuit]) -> None:
    """Test roundtrip starting from pyzx circuits."""
    check_roundtrip_reverse(builder())


def test_qrisp_transpilation() -> None:
    """Test transpilation for a circuit that has to be decomposed first.

    Example adapted from test_cirq_converter.py.
    """

    def U(qv: QuantumVariable) -> None:
        """Apply phase gates with non-trivial angles to ``qv``."""
        x = 0.5
        y = 0.125

        p(x * 2 * np.pi, qv[0])
        p(y * 2 * np.pi, qv[1])

    qv = QuantumVariable(2)
    h(qv)
    QPE(qv, U, precision=3)
    qc = qv.qs.compile()

    check_qrisp_to_pyzx(qc)
    check_roundtrip(qc)


@pytest.mark.parametrize("skip_transpile", [False, True], ids=["transpiled", "emission_guard"])
@pytest.mark.parametrize("name", ["x", "swap"])
def test_custom_operation_named_native_uses_definition(
    monkeypatch: pytest.MonkeyPatch,
    skip_transpile: bool,
    name: str,
) -> None:
    """A custom operation sharing a native name is transpiled via its definition."""
    source = QuantumCircuit(1)
    source.h(0)
    custom = source.to_gate(name=name)

    qc = QuantumCircuit(1)
    qc.append(custom, [0])

    if skip_transpile:
        monkeypatch.setattr(
            "qrisp.interface.converter.pyzx_converter._transpile",
            lambda circuit, *args, **kwargs: circuit,
        )
        with pytest.raises(ValueError, match="could not be transpiled to a native PyZX gate"):
            qc.to_pyzx()
    else:
        assert [gate.name for gate in qc.to_pyzx().gates] == ["HAD"]


@pytest.mark.parametrize("name, num_ctrl_qubits", [("x", 1), ("z", 2), ("p", 1)])
def test_controlled_custom_operation_named_native_uses_definition(name: str, num_ctrl_qubits: int) -> None:
    """A controlled custom operation whose base shares a native name is transpiled via its definition."""
    source = QuantumCircuit(1)
    source.h(0)
    custom = source.to_gate(name=name)

    qc = QuantumCircuit(num_ctrl_qubits + 1)
    qc.append(custom.control(num_ctrl_qubits), list(range(num_ctrl_qubits + 1)))

    check_qrisp_to_pyzx(qc)


# ---------------------------------------------------------------------------
# Metadata and measurement tests
# ---------------------------------------------------------------------------


def test_convert_from_pyzx_does_not_mutate_input() -> None:
    """Converting a phase gadget must not change the source PyZX circuit."""
    c = Circuit(3)
    c.add_gate("PhaseGadget", Fraction(1, 2), 0, 1, 2)

    QuantumCircuit.from_pyzx(c)

    assert c.gates[0].as_gadget is True


@pytest.mark.parametrize(
    "configure, match",
    [
        (initialize_qubits, "initialization"),
        (leave_qubits_open, None),
        (postselect_measurement, "postselected"),
        (postselect_no_qubits, None),
    ],
    ids=["initialized", "open", "postselected", "empty_postselection"],
)
def test_circuit_metadata(configure: Callable[[Circuit], None], match: str | None) -> None:
    """Unsupported circuit-level metadata is rejected; open inputs are accepted."""
    c = Circuit(1)
    configure(c)

    if match is None:
        assert QuantumCircuit.from_pyzx(c).num_qubits() == 1
    else:
        with pytest.raises(ValueError, match=match):
            QuantumCircuit.from_pyzx(c)


@pytest.mark.parametrize(
    "circuit_builder, expected_index, expected_bits",
    [
        (measure_without_destination, 0, 1),
        (measure_unparseable_symbol, 1, 2),
    ],
    ids=["no_destination", "unparseable_symbol"],
)
def test_measurement_without_declared_destination_allocates_clbit(
    circuit_builder: Callable[[], Circuit],
    expected_index: int,
    expected_bits: int,
) -> None:
    """A measurement without a usable PyZX destination gets a fresh classical bit."""
    qc = QuantumCircuit.from_pyzx(circuit_builder())

    assert len(qc.clbits) == expected_bits
    assert qc.data[0].clbits == [qc.clbits[expected_index]]


@pytest.mark.parametrize(
    "circuit_builder, match",
    [
        (measure_undeclared_result_bit, "targets result bit 1"),
        (measure_undeclared_result_bit_after_allocated_clbit, "targets result bit 1"),
        (measure_negative_result_bit, "targets result bit -1"),
    ],
    ids=["direct", "after_allocated_clbit", "negative"],
)
def test_measurement_result_bit_out_of_range_raises(
    circuit_builder: Callable[[], Circuit],
    match: str,
) -> None:
    """An explicit but undeclared measurement destination raises a clear error."""
    with pytest.raises(ValueError, match=match):
        QuantumCircuit.from_pyzx(circuit_builder())


@pytest.mark.parametrize(
    "measure",
    [measure_into_allocated_clbit, measure_into_duplicate_clbit],
    ids=["allocated", "duplicate_identifier"],
)
def test_measurement_destination_qrisp_to_pyzx(measure: Callable[[QuantumCircuit], None]) -> None:
    """A measurement's explicit clbit survives as a PyZX result bit and in QASM."""
    qc = QuantumCircuit(2)
    measure(qc)

    pyzx_circuit = qc.to_pyzx()

    assert pyzx_circuit.gates[0].result_bit == 0
    assert "measure" in pyzx_circuit.to_qasm()


def test_measurement_unregistered_clbit_raises() -> None:
    """A measurement into a clbit absent from the circuit raises a clear error."""
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    op = qc.data[0].op
    qc.data = [Instruction(op, qc.qubits, [Clbit("missing")])]

    with pytest.raises(ValueError, match="not part of the circuit"):
        qc.to_pyzx()


def test_measurement_destination_pyzx_to_qrisp() -> None:
    """PyZX measurements sharing a result_bit must share a Qrisp clbit."""
    c = Circuit(2, bit_amount=2)
    c.add_gate("Measurement", 0, result_bit=1)
    c.add_gate("Measurement", 1, result_bit=1)

    qc = QuantumCircuit.from_pyzx(c)
    assert qc.data[0].clbits == qc.data[1].clbits


@pytest.mark.parametrize(
    "bit_amount, expected_index",
    [(0, 0), (2, 1)],
    ids=["undeclared", "declared"],
)
def test_measurement_named_destination_reuses_clbit(bit_amount: int, expected_index: int) -> None:
    """PyZX measurements sharing a result_symbol must share a Qrisp clbit."""
    c = Circuit(2, bit_amount=bit_amount)
    c.add_gate("Measurement", 0, result_symbol="c[1]")
    c.add_gate("Measurement", 1, result_symbol="c[1]")

    qc = QuantumCircuit.from_pyzx(c)

    assert qc.data[0].clbits == qc.data[1].clbits
    assert qc.data[0].clbits[0] == qc.clbits[expected_index]


QASM_HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'


@pytest.mark.parametrize(
    "registers, measurements, expected_indices",
    [
        ("creg meas[2];", "measure q[0] -> meas[0];\nmeasure q[1] -> meas[1];", [0, 1]),
        ("creg c[2];", "measure q[0] -> c[1];\nmeasure q[1] -> c[0];", [1, 0]),
        ("creg a[1];\ncreg c[2];", "measure q[0] -> a[0];\nmeasure q[1] -> c[1];", [2, 1]),
        ("creg meas[2];", "measure q -> meas;", [0, 1]),
    ],
    ids=["non_c_register", "out_of_order", "multiple_registers", "register_broadcast"],
)
def test_measurement_qasm_registers_use_declared_bits(
    registers: str, measurements: str, expected_indices: list[int]
) -> None:
    """Named QASM measurement destinations map onto declared bits without allocating extra clbits."""
    c = Circuit.from_qasm(f"{QASM_HEADER}{registers}\n{measurements}\n")

    qc = QuantumCircuit.from_pyzx(c)

    assert len(qc.clbits) == c.bits
    assert [qc.clbits.index(instr.clbits[0]) for instr in qc.data] == expected_indices


@pytest.mark.parametrize(
    "destinations, expected_indices",
    [
        ([{"result_bit": 0}, {"result_symbol": "x[0]"}], [0, 1]),
        ([{"result_symbol": "a[0]"}, {"result_bit": 0}], [1, 0]),
        ([{"result_symbol": "a[0]"}, {"result_symbol": "c[0]"}], [1, 0]),
        ([{"result_bit": 1}, {"result_symbol": "c[1]"}], [1, 1]),
    ],
    ids=["bit_then_other_register", "other_register_then_bit", "c_register_second", "bit_matches_c_symbol"],
)
def test_measurement_mixed_destinations_follow_pyzx_c_register(
    destinations: list[dict[str, int | str]], expected_indices: list[int]
) -> None:
    """``result_bit=i`` and ``c[i]`` share a clbit, and other registers never overlap them."""
    c = Circuit(2, bit_amount=2)
    for qubit, destination in enumerate(destinations):
        c.add_gate(pyzx_gates.Measurement(qubit, **destination))

    qc = QuantumCircuit.from_pyzx(c)

    assert len(qc.clbits) == c.bits
    assert [qc.clbits.index(instr.clbits[0]) for instr in qc.data] == expected_indices


def test_measurement_symbol_takes_precedence_over_result_bit() -> None:
    """A measurement with both destination fields uses the symbol, as PyZX's QASM export does."""
    c = Circuit(1, bit_amount=2)
    c.add_gate(pyzx_gates.Measurement(0, result_bit=0, result_symbol="c[1]"))

    qc = QuantumCircuit.from_pyzx(c)

    assert "c[1]" in c.to_qasm()
    assert qc.data[0].clbits == [qc.clbits[1]]


def test_measurement_and_reset_qrisp_to_pyzx() -> None:
    """Measurement and reset are emitted as the corresponding PyZX operations."""
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    qc.reset(1)

    c = qc.to_pyzx()

    assert [gate.name for gate in c.gates] == ["Measurement", "Reset"]
    assert [gate.target for gate in c.gates] == [0, 1]
    assert c.gates[0].result_bit == 0


def test_measurement_and_reset_pyzx_to_qrisp() -> None:
    """PyZX measurement and reset preserve their qubit and clbit wiring."""
    c = Circuit(2, bit_amount=2)
    c.add_gate("Measurement", 0, 1)
    c.add_gate("Reset", 1)

    qc = QuantumCircuit.from_pyzx(c)

    assert [gate.op.name for gate in qc.data] == ["measure", "reset"]
    assert [gate.qubits[0] for gate in qc.data] == [qc.qubits[0], qc.qubits[1]]
    assert qc.data[0].clbits[0] == qc.clbits[1]


# ---------------------------------------------------------------------------
# Error handling tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "circuit_builder, match",
    [
        (mock_unknown_circuit, "could not be transpiled and are not supported"),
        (real_unknown_circuit, "could not be decomposed into elementary"),
        (classically_controlled_circuit, "Classically controlled gates.*transpiling will not help"),
    ],
    ids=["unknown_gate", "real_unknown_no_progress", "classically_controlled"],
)
def test_convert_to_pyzx_raises(circuit_builder: Callable[[], QuantumCircuit], match: str) -> None:
    """Verify convert_to_pyzx raises ValueError for unsupported gates."""
    qc = circuit_builder()

    with pytest.raises(ValueError, match=match):
        qc.to_pyzx()


@pytest.mark.parametrize(
    "circuit_builder, kwargs, match",
    [
        (lambda: qrisp_gate_circuit("h"), {"needs_transpile": lambda op: False}, None),
        (lambda: qrisp_gate_circuit("h"), {"max_iterations": 0}, None),
        (real_unknown_circuit, {"max_iterations": 0}, "did not converge after 0 iterations"),
    ],
    ids=["custom_predicate", "native_iteration_limit", "non_convergence"],
)
def test_transpile(
    circuit_builder: Callable[[], QuantumCircuit],
    kwargs: dict,
    match: str | None,
) -> None:
    """Transpilation uses predicates, respects the iteration limit, and reports non-convergence."""
    qc = circuit_builder()

    if match is None:
        assert _transpile(qc, **kwargs) is qc
    else:
        with pytest.raises(ValueError, match=match):
            _transpile(qc, **kwargs)


@pytest.mark.parametrize(
    "circuit_builder, match",
    [
        (build_pyzx_circuit_with_mock_gate, "of PyZX is unknown"),
        (build_pyzx_circuit_with_undecomposable_gate, "cannot be decomposed either"),
        (build_pyzx_graph_with_gadget_and_measurement, "mix phase gadgets with measurements"),
    ],
    ids=["unknown_gate", "undecomposable_gate", "gadget_with_measurement"],
)
def test_convert_from_pyzx_raises(
    circuit_builder: Callable[[], Circuit | BaseGraph],
    match: str,
) -> None:
    """Verify convert_from_pyzx raises ValueError for unsupported gates."""
    with pytest.raises(ValueError, match=match):
        QuantumCircuit.from_pyzx(circuit_builder())


# ---------------------------------------------------------------------------
# Gate coverage tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(pyzx_gates.gate_types))
def test_pyzx_gate_key(key: str) -> None:
    """Every PyZX gate key either converts correctly or is explicitly unsupported."""
    canonical = PYZX_ALIASES.get(key, key)
    if canonical not in PYZX_GATE_SPECS:
        pytest.fail(f"New PyZX gate {key!r}: add it to PYZX_GATE_SPECS (and PYZX_UNSUPPORTED if needed).")

    # Only the measurement needs a classical bit; it would change the unitary check's matrix size.
    c = Circuit(4, bit_amount=int(canonical in PYZX_NON_UNITARY))
    c.add_gate(pyzx_gate_instance(canonical))

    if canonical in PYZX_UNSUPPORTED:
        with pytest.raises(ValueError):
            QuantumCircuit.from_pyzx(c)
    elif canonical in PYZX_NON_UNITARY:
        assert [instr.op.name for instr in QuantumCircuit.from_pyzx(c).data] == [PYZX_NON_UNITARY[canonical]]
    else:
        check_pyzx_to_qrisp(c)


@pytest.mark.parametrize("name", ["CRX", "CRY", "CRZ", "CPhase", "RXX", "RZZ", "CU3"])
def test_pyzx_two_qubit_parametric_gate_roundtrip(name: str) -> None:
    """PyZX two-qubit parametric gates round-trip without attribute errors."""
    c = Circuit(4)
    c.add_gate(pyzx_gate_instance(name))
    check_roundtrip_reverse(c)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("ccx", "Tof"),
        ("cp", "CPhase"),
        ("ccz", "CCZ"),
        ("ch", "CHAD"),
        ("swap", "SWAP"),
        ("rzz", "RZZ"),
        ("rxx", "RXX"),
    ],
)
def test_native_pyzx_gate_mapping(name: str, expected: str) -> None:
    """Qrisp gates with a native PyZX equivalent map directly, without decomposition."""
    gates = qrisp_gate_circuit(name).to_pyzx().gates
    assert [gate.name for gate in gates] == [expected]


def test_phase_tolerant_toffoli_has_distinct_name() -> None:
    """Phase-tolerant Toffoli variants are not confused with the native TOF mapping."""
    qc = QuantumCircuit(3)
    qc.mcx([0, 1], 2, method="gray_pt")

    assert qc.data[0].op.name == "pt2cx"
    assert "Tof" not in [gate.name for gate in qc.to_pyzx().gates]

    check_qrisp_to_pyzx(qc)


@pytest.mark.parametrize("name", CONTROLLED_PARAMETRIC_GATES)
def test_qrisp_controlled_parametric_gate_roundtrip_phase_is_global(name: str) -> None:
    """A Qrisp controlled round-trip may differ by a global phase only.

    These Qrisp gates are transpiled before conversion, so this test covers that
    path rather than the direct PyZX CRX/CRY/CRZ/CU3 handlers (which are covered
    by ``test_pyzx_two_qubit_parametric_gate_roundtrip``). PyZX intentionally
    drops global phases, so exact equality is not preserved. Because these
    gates act on two qubits, a phase error on only some basis states would be a
    relative phase and is caught by requiring ``U2 @ U1^dagger`` to be a
    multiple of the identity.
    """
    qc = qrisp_gate_circuit(name)
    qc_roundtrip = QuantumCircuit.from_pyzx(qc.to_pyzx())

    U1 = qc.get_unitary()
    U2 = qc_roundtrip.get_unitary()
    residual = U2 @ U1.conj().T
    phase = residual[0, 0]
    assert_unit_phase(phase)

    np.testing.assert_array_almost_equal(residual, phase * np.eye(U1.shape[0]))


@pytest.mark.parametrize("name", sorted(QRISP_GATE_SPECS))
def test_qrisp_gate(name: str) -> None:
    """Every Qrisp standard gate converts to an equivalent PyZX circuit."""
    qc = qrisp_gate_circuit(name)

    if name in QRISP_NON_UNITARY:
        assert [gate.name for gate in qc.to_pyzx().gates] == [QRISP_NON_UNITARY[name]]
    else:
        check_qrisp_to_pyzx(qc)


def test_empty_circuit_smoke() -> None:
    """Empty circuits convert in both directions without error."""
    c = QuantumCircuit(0).to_pyzx()
    assert isinstance(c, Circuit)
    assert c.qubits == 0 and c.gates == []

    qc = QuantumCircuit.from_pyzx(Circuit(0))
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits() == 0


@pytest.mark.parametrize("name", QRISP_GAP_SUPPORTED)
def test_qrisp_gap_gate_roundtrip(name: str) -> None:
    """Gap gates survive a full round-trip; ``test_qrisp_gate`` covers Qrisp -> PyZX."""
    qc = qrisp_gate_circuit(name)

    qc2 = check_roundtrip(qc)
    assert qc2.num_qubits() == qc.num_qubits()
