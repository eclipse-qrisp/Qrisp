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

"""This module provides functionalities for converting between Qrisp and PyZX quantum circuits."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from fractions import Fraction
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from qrisp.circuit import (
    Clbit,
    ControlledOperation,
    HGate,
    QuantumCircuit,
    RYGate,
    RZGate,
    SwapGate,
    SXGate,
    ZGate,
    u3Gate,
)

if TYPE_CHECKING:
    from types import ModuleType

    from pyzx import Circuit
    from pyzx.circuit.gates import Gate
    from pyzx.graph.base import BaseGraph

    from qrisp import Instruction, Operation, Qubit


__all__ = ["convert_to_pyzx", "convert_from_pyzx"]

# We rely on the circuit gate set PyZX added in 0.10 (``Reset``,
# ``ConditionalGate``, and ``PhaseGadget``/``as_gadget``); ``Circuit.bits`` is
# older than that. We require 0.10.1 because it's the first release with Python
# 3.13 support, matching the Python versions Qrisp supports. Release notes:
# https://github.com/zxcalc/pyzx/releases/tag/v0.10.0
# https://github.com/zxcalc/pyzx/releases/tag/v0.10.1
MIN_PYZX_VERSION = "0.10.1"

PyZXGateTable = dict[str, tuple[Callable[..., None] | None, Callable[..., None] | None]]


def _import_pyzx() -> ModuleType:
    """Load PyZX and make sure the installed version is supported.

    PyZX is optional, so it is imported only when the converter is used. If it
    is missing or too old, an ``ImportError`` explains what to install.
    """
    try:
        import pyzx
    except ImportError as exc:
        raise ImportError("PyZX must be installed to be able to use the PyZX converter.") from exc

    # Imported here rather than at module level: this module is loaded on every
    # ``import qrisp``, and only the converter needs ``packaging``. It is always
    # available, since matplotlib (a Qrisp dependency) depends on it.
    from packaging.version import Version

    installed = Version(pyzx.__version__)
    if installed < Version(MIN_PYZX_VERSION):
        raise ImportError(f"PyZX >= {MIN_PYZX_VERSION} is required by the Qrisp PyZX converter (found {installed}).")

    # PyZX is optional, so import it lazily here and return the module for callers to use.
    return pyzx


def _to_float(value: object, description: str = "parameter") -> float:
    """Turn a value into a float.

    If the value is symbolic or cannot be converted, raise a ``ValueError``
    that tells the user to bind parameters first. ``description`` names the
    value in the error message.
    """
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot convert symbolic {description} {value!r} to a float. Bind symbolic parameters before converting."
        ) from exc


def _phase(angle: float, max_denominator: int = 1024, tol: float = 1e-9) -> Fraction:
    """Turn an angle in radians into a PyZX phase measured in units of pi.

    PyZX works best with simple fractions such as ``1/4`` or ``1/2``. This
    function rounds the angle to a nearby fraction with a small denominator
    when possible. Otherwise it keeps the exact value. ``max_denominator`` and
    ``tol`` control how close the fraction must be.

    Examples
    --------
    >>> _phase(np.pi / 3)
    Fraction(1, 3)
    >>> _phase(np.pi / 4) == Fraction(1, 4)
    True

    """
    x = _to_float(angle, "phase") / np.pi
    fraction = Fraction(x).limit_denominator(max_denominator)
    return fraction if abs(float(fraction) - x) < tol else Fraction(x)


def _ungadget(gate: Gate) -> Gate:
    """Return a copy of a phase gadget with its gadget flag turned off.

    PyZX gadgets cannot always be decomposed as-is. Turning the flag off lets
    PyZX break the gate into basic gates. A copy is returned so the original
    gate is not changed. Gates that are not gadgets are returned unchanged.
    """
    if not getattr(gate, "as_gadget", False):
        return gate
    result = copy.copy(gate)
    result.as_gadget = False
    return result


def _measurement_clbit(
    qc: QuantumCircuit,
    result_bit: int | None,
    result_symbol: str | None,
    declared_bits: int,
    symbol_map: dict[str, Clbit],
) -> Clbit:
    """Pick the Qrisp classical bit that a PyZX measurement writes its result to.

    A PyZX measurement can say where its result goes in three ways:

    - By name, such as ``meas[1]``. ``symbol_map`` gives the declared bit for
      names that :func:`_named_destination_layout` could place. Any other name
      gets a new classical bit named after it. Names are remembered, so
      several measurements with the same name write to the same Qrisp bit.
    - By number, such as ``result_bit=2``. This uses the matching bit that the
      circuit already has.
    - Not at all. In that case a new classical bit is created.

    A name wins over a number if both are given. If the number is outside the
    bits the circuit declares, a ``ValueError`` is raised.
    """
    if result_symbol is not None:
        clbit = symbol_map.get(result_symbol)
        if clbit is None:
            clbit = qc.add_clbit(Clbit(result_symbol))
            symbol_map[result_symbol] = clbit
        return clbit

    if result_bit is not None:
        if not 0 <= result_bit < declared_bits:
            raise ValueError(
                f"Measurement targets result bit {result_bit}, but the PyZX circuit "
                f"only declares {declared_bits} classical bits."
            )
        return qc.clbits[result_bit]

    return qc.add_clbit()


def _named_destination_layout(measurements: list[Gate], declared_bits: int, numbered: bool) -> dict[str, int] | None:
    """Place named PyZX measurement destinations, such as ``meas[1]``, on the declared bits.

    PyZX's QASM parser stores every destination as a name. The circuit only
    records the total number of classical bits, not where each register
    starts. The names can therefore be placed only when they all belong to one
    register whose highest index is the last declared bit: that register then
    holds every declared bit, and ``meas[i]`` is bit ``i``. This covers the
    common single-register case.

    Otherwise ``None`` is returned, and the caller gives each name a classical
    bit of its own, named after it, instead of guessing positions.
    ``numbered`` says whether some measurement uses only ``result_bit``. PyZX
    reads ``result_bit=i`` as ``c[i]``, so then only register ``c`` can be
    placed. Names that do not look like ``register[index]`` are skipped here
    and always get a bit of their own.

    Examples
    --------
    >>> from pyzx.circuit.gates import Measurement
    >>> gates = [Measurement(0, result_symbol="meas[1]"), Measurement(1, result_symbol="meas[0]")]
    >>> _named_destination_layout(gates, 2, numbered=False)
    {'meas[1]': 1, 'meas[0]': 0}
    >>> gates = [Measurement(0, result_symbol="a[0]"), Measurement(1, result_symbol="c[1]")]
    >>> _named_destination_layout(gates, 3, numbered=False) is None
    True

    """
    indices: dict[str, int] = {}
    registers: set[str] = set()
    for gate in measurements:
        match = re.fullmatch(r"(\w+)\[(\d+)\]", gate.result_symbol or "")
        if match is not None:
            registers.add(match.group(1))
            indices[gate.result_symbol] = int(match.group(2))

    if not indices:
        return {}
    if len(registers) > 1 or max(indices.values()) + 1 != declared_bits:
        return None
    if numbered and registers != {"c"}:
        return None
    return indices


def _unsupported_names(circuit: QuantumCircuit) -> list[str]:
    """Return the sorted names of the operations without a native PyZX equivalent."""
    return sorted({instr.op.name for instr in circuit.data if not _is_native_operation(instr.op)})


def _raise_unsupported(names: list[str]) -> None:
    """Raise a ``ValueError`` naming the operations that cannot be converted."""
    classically_controlled = [name for name in names if name.startswith("c_if_")]
    if classically_controlled:
        raise ValueError(
            f"Classically controlled gates ({', '.join(classically_controlled)}) cannot be converted to PyZX. "
            "PyZX has no way to make a gate depend on a classical bit, so transpiling will not help."
        )
    raise ValueError(
        f"The following gates could not be decomposed into elementary instructions: {', '.join(names)}. "
        "Use only gates the converter supports, or gates whose definition breaks down into them."
    )


def _transpile(qrisp_circuit: QuantumCircuit) -> QuantumCircuit:
    """Break gates down until only gates the converter understands remain.

    Qrisp's transpiler inlines definitions recursively, so one call breaks
    down everything that can be broken down. Any unsupported gate left after
    that call has no definition, and a ``ValueError`` is raised.
    """
    unsupported = _unsupported_names(qrisp_circuit)
    if not unsupported:
        return qrisp_circuit
    if any(name.startswith("c_if_") for name in unsupported):
        _raise_unsupported(unsupported)

    transpiled = qrisp_circuit.transpile(transpile_predicate=lambda op: not _is_native_operation(op))

    unsupported = _unsupported_names(transpiled)
    if unsupported:
        _raise_unsupported(unsupported)
    return transpiled


def _emit_phase_gate(
    pyzx_circuit: Circuit,
    qubits: list[int],
    params: list[float],
    *,
    gate_name: str,
    fixed_phase: float | None = None,
) -> None:
    """Add a PyZX phase gate for a Qrisp gate.

    The phase can be fixed (``fixed_phase``) or taken from the gate's
    parameter. Raises ``ValueError`` if the gate does not act on exactly one
    qubit or does not have exactly one phase parameter.
    """
    if len(qubits) != 1:
        raise ValueError(f"Phase gate {gate_name!r} expects exactly one target qubit, got {len(qubits)}.")
    if fixed_phase is None:
        if len(params) != 1:
            raise ValueError(f"Phase gate {gate_name!r} expects exactly one phase parameter, got {len(params)}.")
        phase = params[0]
    else:
        phase = fixed_phase
    pyzx_circuit.add_gate(gate_name, qubits[0], _phase(phase))


# Qrisp operation names mapped to PyZX gates or emitter callables. Looked up by
# ``_is_native_operation`` and ``_emit_pyzx_gate``.
_QRISP_TO_PYZX: dict[str, str | Callable[..., None]] = {
    "cx": "CNOT",
    "cy": "CY",
    "cz": "CZ",
    "cp": "CPhase",
    "swap": "SWAP",
    "2cx": "TOF",
    "2cz": "CCZ",
    "ch": "CHAD",
    "h": "HAD",
    "x": "NOT",
    "y": "Y",
    "z": "Z",
    "rx": "XPhase",
    "ry": "YPhase",
    "rz": "ZPhase",
    "u1": "ZPhase",
    "u3": "U3",
    "prx": "U3",
    "s": "S",
    "t": "T",
    "sx": "SX",
    "rxx": "RXX",
    "rzz": "RZZ",
    "measure": "Measurement",
    "reset": "Reset",
    # Gates without a direct PyZX equivalent are handled by these callables.
    "s_dg": partial(_emit_phase_gate, gate_name="ZPhase", fixed_phase=-np.pi / 2),
    "t_dg": partial(_emit_phase_gate, gate_name="ZPhase", fixed_phase=-np.pi / 4),
    "p": partial(_emit_phase_gate, gate_name="ZPhase"),
    "sx_dg": partial(_emit_phase_gate, gate_name="XPhase", fixed_phase=-np.pi / 2),
}

# Operations that are intentionally dropped during conversion. Checked by
# ``_is_native_operation`` and ``_emit_pyzx_gate``.
_QRISP_SKIP_GATES = frozenset({"qb_alloc", "qb_dealloc", "gphase", "id", "barrier"})


def _is_native_operation(op: Operation) -> bool:
    """Check whether an operation can be converted to PyZX directly.

    Operations are identified by name, as in Qrisp's other converters. A custom
    gate that reuses a standard name is therefore converted as that standard
    gate.
    """
    return op.name in _QRISP_TO_PYZX or op.name in _QRISP_SKIP_GATES


def _zero_control_indices(op: Operation) -> list[int]:
    """Return the positions of controls that activate on ``|0>``.

    These controls are handled by adding ``NOT`` gates before and after the
    converted gate. Qrisp always stores ``ctrl_state`` as a string with one
    character per control.
    """
    if not isinstance(op, ControlledOperation):
        return []
    return [index for index, bit in enumerate(op.ctrl_state) if bit == "0"]


def _emit_pyzx_gate(
    pyzx_circuit: Circuit,
    instr: Instruction,
    qubit_map: dict[Qubit, int],
    clbit_map: dict[str, int],
) -> None:
    """Add one Qrisp instruction to a PyZX circuit.

    Handles skipped gates, measurements, inverted controls, and the actual
    gate conversion.
    """
    name = instr.op.name
    if name in _QRISP_SKIP_GATES:
        return

    params = instr.op.params if hasattr(instr.op, "params") else []
    pyzx_op_qubits = [qubit_map[qubit] for qubit in instr.qubits]

    if name == "measure" and instr.clbits:
        # PyZX stores a measurement destination as a result-bit index.
        identifier = instr.clbits[0].identifier
        if identifier not in clbit_map:
            raise ValueError(f"Measurement targets classical bit {identifier!r}, which is not part of the circuit.")
        pyzx_circuit.add_gate("Measurement", pyzx_op_qubits[0], clbit_map[identifier])
        return

    zero_controls = _zero_control_indices(instr.op)
    for index in zero_controls:
        pyzx_circuit.add_gate("NOT", pyzx_op_qubits[index])

    mapping = _QRISP_TO_PYZX[name]
    if not isinstance(mapping, str):
        mapping(pyzx_circuit, pyzx_op_qubits, params)
    elif params:
        pyzx_circuit.add_gate(mapping, *pyzx_op_qubits, *[_phase(p) for p in params])
    else:
        pyzx_circuit.add_gate(mapping, *pyzx_op_qubits)

    for index in zero_controls:
        pyzx_circuit.add_gate("NOT", pyzx_op_qubits[index])


def convert_to_pyzx(qrisp_circuit: QuantumCircuit, *, as_graph: bool = False) -> Circuit | BaseGraph:
    """Convert a Qrisp QuantumCircuit to a PyZX Circuit or ZX-graph.

    Parameters
    ----------
    qrisp_circuit : qrisp.QuantumCircuit
        The Qrisp QuantumCircuit to convert.
    as_graph : bool, optional
        If True, return a PyZX ZX-graph instead of a PyZX circuit. The default
        is False.

    Returns
    -------
    pyzx.Circuit or pyzx.graph.base.BaseGraph
        A PyZX circuit (or ZX-graph if ``as_graph`` is True) equivalent to the
        input Qrisp circuit, up to global phase.

    Raises
    ------
    ImportError
        If PyZX is not installed or older than ``0.10.1``.
    ValueError
        If a gate is not supported by the converter or a parameter is symbolic.

    Notes
    -----
    Requires PyZX >= 0.10.1.

    Unknown gates are decomposed by Qrisp's transpiler before conversion,
    which inlines their definitions recursively. Gates that are still unknown
    afterwards raise a ``ValueError``.

    Because PyZX does not track global phases, global-phase gates (``gphase``)
    are dropped. Conversions are therefore only equivalent up to global phase.
    Symbolic parameters are not supported and must be bound before conversion.

    When ``as_graph`` is True, this is equivalent to calling
    ``convert_to_pyzx(qrisp_circuit).to_graph()``.

    """
    pyzx = _import_pyzx()

    qrisp_circuit = _transpile(qrisp_circuit)

    pyzx_circuit = pyzx.Circuit(qubit_amount=qrisp_circuit.num_qubits(), bit_amount=len(qrisp_circuit.clbits))

    qubit_map: dict[Qubit, int] = {}
    for i, q in enumerate(qrisp_circuit.qubits):
        qubit_map[q] = i
    # Resolve clbits by identifier: distinct Clbit objects can share an
    # identifier but are not equal as dictionary keys.
    clbit_map = {clbit.identifier: i for i, clbit in enumerate(qrisp_circuit.clbits)}

    for instr in qrisp_circuit.data:
        _emit_pyzx_gate(pyzx_circuit, instr, qubit_map, clbit_map)

    if as_graph:
        return pyzx_circuit.to_graph()
    return pyzx_circuit


def _append_controlled_sx(qc: QuantumCircuit, x: Qubit, y: Qubit) -> None:
    """Add a controlled SX gate.

    ``x`` is the control and ``y`` is the target.
    """
    qc.append(SXGate().control(), [x, y])


def _handle_measurement(
    qc: QuantumCircuit,
    method: Callable[..., None],
    gate: Gate,
    declared_bits: int,
    symbol_map: dict[str, Clbit],
) -> None:
    """Add a PyZX measurement to a Qrisp circuit.

    The target classical bit comes from the measurement, or a new one is
    created if PyZX did not specify one.
    """
    method(gate.target, _measurement_clbit(qc, gate.result_bit, gate.result_symbol, declared_bits, symbol_map))


_PYZX_ADJOINT_GATES = frozenset({"S", "T", "SX"})
_PYZX_PHASE_GATES = frozenset({"XPhase", "YPhase", "ZPhase", "CRX", "CRY", "CRZ", "CPhase", "RZZ", "RXX"})
_PYZX_MULTI_PHASE_GATES = frozenset({"U2", "U3", "CU3"})

# Gate attributes that identify a decomposition, used to detect self-decomposing gates.
_GATE_SIGNATURE_ATTRIBUTES = (
    "targets",
    "target",
    "phase",
    "phases",
    "control",
    "ctrl1",
    "ctrl2",
    "adjoint",
)


def _handle_pyzx_gate(qc: QuantumCircuit, method: Callable[..., None], gate: Gate) -> None:
    """Add a PyZX gate to a Qrisp circuit.

    Reads the gate's phase, adjoint flag, and qubits, then calls the matching
    Qrisp method.
    """
    args: list[object] = []

    if gate.name in _PYZX_ADJOINT_GATES:
        args.append(gate.adjoint)
    if gate.name in _PYZX_MULTI_PHASE_GATES:
        args.extend(_to_float(phase, "phase") * np.pi for phase in gate.phases)
    elif gate.name in _PYZX_PHASE_GATES:
        args.append(_to_float(gate.phase, "phase") * np.pi)

    for attribute in ("ctrl1", "ctrl2", "control", "target"):
        if hasattr(gate, attribute):
            args.append(getattr(gate, attribute))

    method(*args)


def _qrisp_gate_table(
    qc: QuantumCircuit,
    declared_bits: int,
    measurement_symbols: dict[str, Clbit],
) -> PyZXGateTable:
    """Build a lookup table from PyZX gate names to Qrisp methods.

    Some entries also provide a custom handler for gates that need extra work,
    such as measurements. Gates without a direct Qrisp equivalent are marked
    so they can be decomposed later.
    """
    return {
        # single-qubit gates
        "NOT": (qc.x, _handle_pyzx_gate),
        "Y": (qc.y, _handle_pyzx_gate),
        "Z": (qc.z, _handle_pyzx_gate),
        "HAD": (qc.h, _handle_pyzx_gate),
        "XPhase": (qc.rx, _handle_pyzx_gate),
        "YPhase": (qc.ry, _handle_pyzx_gate),
        "ZPhase": (qc.rz, _handle_pyzx_gate),
        "U2": (partial(qc.u3, np.pi / 2), _handle_pyzx_gate),
        "U3": (qc.u3, _handle_pyzx_gate),
        "SX": (lambda adj, x: qc.sx_dg(x) if adj else qc.sx(x), _handle_pyzx_gate),
        "S": (lambda adj, x: qc.s_dg(x) if adj else qc.s(x), _handle_pyzx_gate),
        "T": (lambda adj, x: qc.t_dg(x) if adj else qc.t(x), _handle_pyzx_gate),
        # multi-qubit gates
        "CNOT": (qc.cx, _handle_pyzx_gate),
        "CY": (qc.cy, _handle_pyzx_gate),
        "CZ": (qc.cz, _handle_pyzx_gate),
        "CRX": (qc.crx, _handle_pyzx_gate),
        "CRY": (lambda phase, x, y: qc.append(RYGate(phase).control(), [x, y]), _handle_pyzx_gate),
        "CRZ": (lambda phase, x, y: qc.append(RZGate(phase).control(), [x, y]), _handle_pyzx_gate),
        "CSX": (partial(_append_controlled_sx, qc), _handle_pyzx_gate),
        "CPhase": (qc.cp, _handle_pyzx_gate),
        "ParityPhase": (None, None),
        # PyZX >= 0.10.9 has separate classes for these. Both are decomposed
        # with ``to_basic_gates()``.
        "PhaseGadget": (None, None),
        "PauliExponential": (None, None),
        "XCX": (None, None),
        "SWAP": (qc.swap, _handle_pyzx_gate),
        "CSWAP": (
            lambda x, y, z: qc.append(SwapGate().control(), [x, y, z]),
            _handle_pyzx_gate,
        ),
        "CHAD": (lambda x, y: qc.append(HGate().control(), [x, y]), _handle_pyzx_gate),
        "Tof": (qc.ccx, _handle_pyzx_gate),
        "CCZ": (lambda x, y, z: qc.append(ZGate().control(2), [x, y, z]), _handle_pyzx_gate),
        "CU3": (
            lambda theta, phi, lam, x, y: qc.append(u3Gate(theta, phi, lam).control(), [x, y]),
            _handle_pyzx_gate,
        ),
        "CU": (None, None),
        "RZZ": (qc.rzz, _handle_pyzx_gate),
        "RXX": (qc.rxx, _handle_pyzx_gate),
        "FSim": (None, None),
        # non-unitary operations
        "Measurement": (
            qc.measure,
            partial(_handle_measurement, declared_bits=declared_bits, symbol_map=measurement_symbols),
        ),
        "Reset": (qc.reset, _handle_pyzx_gate),
        "InitAncilla": (None, None),
        "PostSelect": (None, None),
        "DiscardBit": (None, None),
        "ConditionalGate": (None, None),
    }


def _convert_pyzx_gate(
    qc: QuantumCircuit,
    gate: Gate,
    gate_table: PyZXGateTable,
    seen: frozenset[tuple[object, ...]] = frozenset(),
) -> None:
    """Convert one PyZX gate to Qrisp, breaking it down if needed.

    If there is no direct Qrisp equivalent, the gate is decomposed with
    ``to_basic_gates()``. ``seen`` remembers gates already being decomposed so
    a gate that never gets simpler does not recurse forever.
    """
    entry = gate_table.get(gate.name)
    if entry is None:
        raise ValueError(f"{gate.name} of PyZX is unknown and thus cannot be converted to Qrisp.")

    method, handler = entry
    if method is not None and handler is not None:
        handler(qc, method, gate)
        return

    decomposable = _ungadget(gate)
    signature = (
        decomposable.name,
        *(repr(getattr(decomposable, attribute, None)) for attribute in _GATE_SIGNATURE_ATTRIBUTES),
    )
    if signature in seen:
        raise ValueError(f"{gate.name} gate has no Qrisp equivalent and cannot be decomposed either.")

    for sub_gate in decomposable.to_basic_gates():
        _convert_pyzx_gate(qc, sub_gate, gate_table, seen | {signature})


def convert_from_pyzx(pyzx_input: Circuit | BaseGraph) -> QuantumCircuit:
    """Convert a PyZX Circuit or ZX-graph to a Qrisp QuantumCircuit.

    Parameters
    ----------
    pyzx_input : pyzx.Circuit or pyzx.graph.base.BaseGraph
        The PyZX circuit or circuit-like ZX-graph to convert. A graph is first
        converted with :meth:`pyzx.Circuit.from_graph`; graphs that are not
        circuit-like are simplified and extracted with PyZX's circuit
        extraction instead.

    Returns
    -------
    qrisp.QuantumCircuit
        A qrisp.QuantumCircuit equivalent to the input PyZX circuit or graph,
        up to global phase.

    Raises
    ------
    ImportError
        If PyZX is not installed or older than ``0.10.1``.
    ValueError
        If a gate is not supported by the converter, a parameter is symbolic,
        the graph is not circuit-like, or the circuit uses qubit initialization
        or postselection.

    Notes
    -----
    Requires PyZX >= 0.10.1.

    Gates that exist in PyZX but not in Qrisp are either substituted directly if they
    have a straightforward equivalent (which applies to U2 and several controlled
    gates), or PyZX's ``to_basic_gates()`` method is used to decompose them.

    Because PyZX does not track global phases, round-trips are only equivalent
    up to global phase. Symbolic PyZX phases are not supported and must be
    replaced by numeric values before conversion.

    """
    pyzx = _import_pyzx()
    from pyzx.graph.base import BaseGraph

    pyzx_circuit = pyzx_input
    if isinstance(pyzx_input, BaseGraph):
        try:
            pyzx_circuit = pyzx.Circuit.from_graph(pyzx_input)
        except TypeError:
            # Graphs with gadgets or other non-circuit structure are first
            # simplified into a graph-like form, then extracted as a circuit.
            pyzx_graph = copy.deepcopy(pyzx_input)
            pyzx.full_reduce(pyzx_graph)
            try:
                pyzx_circuit = pyzx.extract_circuit(pyzx_graph)
            except ValueError as exc:
                raise ValueError(
                    "The PyZX ZX-graph is not circuit-like, and PyZX could not extract a circuit "
                    "from it (for example, graphs that mix phase gadgets with measurements are "
                    "not supported)."
                ) from exc

    # Private PyZX attributes, set in ``Circuit.__init__`` since at least 0.10.1.
    # They are read without a default so that a rename in PyZX raises an error
    # instead of silently dropping the initialization or postselection.
    if pyzx_circuit._initialize_qubits is not None and any(pyzx_circuit._initialize_qubits):
        raise ValueError("PyZX circuits with explicit qubit initialization cannot be converted to Qrisp.")

    if pyzx_circuit._postselect_qubits:
        raise ValueError("PyZX circuits with postselected measurements cannot be converted to Qrisp.")

    measurements = [gate for gate in pyzx_circuit.gates if gate.name == "Measurement"]
    numbered = any(gate.result_symbol is None and gate.result_bit is not None for gate in measurements)
    declared_bits = pyzx_circuit.bits
    layout = _named_destination_layout(measurements, declared_bits, numbered)
    if layout is None and not numbered:
        # The named destinations cannot be matched to the declared bits, and no
        # measurement refers to those bits by number, so leave them out.
        declared_bits = 0

    qc = QuantumCircuit(pyzx_circuit.qubits, declared_bits)
    measurement_symbols: dict[str, Clbit] = {symbol: qc.clbits[index] for symbol, index in (layout or {}).items()}

    gate_table = _qrisp_gate_table(qc, declared_bits, measurement_symbols)

    for gate in pyzx_circuit.gates:
        _convert_pyzx_gate(qc, gate, gate_table)

    return qc
