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
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from typing import TYPE_CHECKING

import numpy as np

# ``packaging`` is not a direct Qrisp dependency, but it is always available as
# a transitive dependency through matplotlib, which both Qrisp and PyZX depend
# on. Importing it here therefore does not require adding it to pyproject.toml.
from packaging.version import InvalidVersion, Version

from qrisp.circuit import (
    ControlledOperation,
    HGate,
    QuantumCircuit,
    RXXGate,
    RYGate,
    RZGate,
    RZZGate,
    SwapGate,
    SXGate,
    ZGate,
    u3Gate,
)

if TYPE_CHECKING:
    from pyzx import Circuit
    from pyzx.circuit.gates import Gate
    from pyzx.graph.base import BaseGraph

    from qrisp import Clbit, Instruction, Operation, Qubit


# We rely on the circuit gate set PyZX added in 0.10 (``Reset``,
# ``ConditionalGate``, and ``PhaseGadget``/``as_gadget``); ``Circuit.bits`` is
# older than that. We require 0.10.1 because it's the first release with Python
# 3.13 support, matching the Python versions Qrisp supports. Release notes:
# https://github.com/zxcalc/pyzx/releases/tag/v0.10.0
# https://github.com/zxcalc/pyzx/releases/tag/v0.10.1
MIN_PYZX_VERSION = "0.10.1"

PyZXGateTable = dict[str, tuple[Callable[..., None] | None, Callable[..., None] | None]]


def _check_pyzx_compatibility(pyzx_module: object, circuit_cls: type) -> None:
    """Raise a clear ``ImportError`` if the installed PyZX is too old.

    Used by :func:`_import_pyzx` before any conversion starts. Raises
    ``ImportError`` if the installed PyZX is older than ``MIN_PYZX_VERSION`` or
    lacks ``Circuit.bits``.
    """
    installed = getattr(pyzx_module, "__version__", None)
    if installed is None:
        try:
            installed = package_version("pyzx")
        except PackageNotFoundError:
            installed = "unknown"

    try:
        too_old = installed != "unknown" and Version(str(installed)) < Version(MIN_PYZX_VERSION)
    except InvalidVersion:
        too_old = False

    try:
        has_bits = hasattr(circuit_cls(0), "bits")
    except (TypeError, ValueError):
        has_bits = False

    if not too_old and has_bits:
        return

    raise ImportError(f"PyZX >= {MIN_PYZX_VERSION} is required by the Qrisp PyZX converter (found {installed}).")


def _import_pyzx() -> tuple[object, type]:
    """Import PyZX, verify compatibility, and return its module and ``Circuit`` class.

    Used by :func:`convert_to_pyzx` and :func:`convert_from_pyzx`. Raises
    ``ImportError`` if PyZX is not installed or too old.
    """
    try:
        import pyzx
        from pyzx import Circuit
    except ImportError as exc:
        raise ImportError("PyZX must be installed to be able to use the PyZX converter.") from exc

    _check_pyzx_compatibility(pyzx, Circuit)
    return pyzx, Circuit


def _to_float(value: object, description: str = "parameter") -> float:
    """Convert a numeric value to float, raising a clear error for symbolic values.

    Used by :func:`_phase` and :func:`_handle_pyzx_gate` to reject symbolic
    parameters. ``description`` is used in the error message, which is a
    ``ValueError`` raised when ``value`` is symbolic or otherwise not
    convertible to ``float``.
    """
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot convert symbolic {description} {value!r} to a float. Bind symbolic parameters before converting."
        ) from exc


def _phase(angle: float, max_denominator: int = 1024, tol: float = 1e-9) -> Fraction:
    """Convert an angle in radians to a PyZX phase in units of pi.

    Used by :func:`_emit_phase_gate` and :func:`_emit_pyzx_gate` to build PyZX
    phase arguments.

    PyZX simplification rules key on small rational phases such as ``1/4`` or
    ``1/2``. Since most angles are not exactly representable as binary floats,
    the result is snapped to a rational with denominator at most
    ``max_denominator`` (default 1024) whenever the approximation is within
    ``tol`` (default 1e-9). Angles that are not close to such a rational are
    kept as their exact float value. Returns the angle expressed in units of pi.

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
    """Return a copy of a phase gadget with its gadget flag disabled.

    Used by :func:`_convert_pyzx_gate` before asking PyZX to decompose a gate.
    A copy is made so that converting a PyZX circuit does not mutate the
    caller's gate objects. Gates that are not gadgets are returned unchanged.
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
    """Return the Qrisp clbit for a PyZX measurement destination.

    Used by :func:`_handle_measurement` in the PyZX-to-Qrisp gate table.
    Like PyZX, a named destination takes precedence over a numeric one. Named
    destinations are resolved through ``symbol_map``, which
    :func:`_symbol_clbit_layout` prefills with declared clbits; names it could
    not place get a fresh clbit on first use, and repeated uses of the same
    name share it. Numeric destinations reuse the declared clbit. A
    measurement with neither destination field gets a fresh clbit. Raises
    ``ValueError`` if ``result_bit`` indexes beyond the circuit's declared
    classical bits.
    """
    if result_symbol is not None:
        clbit = symbol_map.get(result_symbol)
        if clbit is None:
            clbit = qc.add_clbit()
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


def _symbol_clbit_layout(gates: list[Gate], declared_bits: int) -> dict[str, int]:
    """Return the declared-bit index for each named measurement destination.

    Used by :func:`convert_from_pyzx` to prefill the measurement symbol map.

    PyZX's QASM parser stores measurement destinations as ``reg[i]`` symbols
    and sets ``bits`` to the total size of all classical registers, but does
    not record where each register starts. PyZX itself treats ``result_bit=i``
    as ``c[i]``, so register ``c`` is placed at bit 0 and sized to cover the
    numeric destinations as well. The other registers follow contiguously in
    order of first appearance, each sized by its largest measured index. This
    is exact for a single register. Symbols without the ``reg[i]`` form are
    left out and get a fresh clbit. If the layout does not fit into the
    declared bits, an empty mapping is returned and every name gets a fresh
    clbit.

    Examples
    --------
    >>> from pyzx.circuit.gates import Measurement
    >>> gates = [Measurement(0, result_symbol="meas[1]"), Measurement(1, result_symbol="meas[0]")]
    >>> _symbol_clbit_layout(gates, 2)
    {'meas[1]': 1, 'meas[0]': 0}
    >>> gates = [Measurement(0, result_symbol="a[0]"), Measurement(1, result_bit=0)]
    >>> _symbol_clbit_layout(gates, 2)
    {'a[0]': 1}

    """
    register_sizes: dict[str, int] = {"c": 0}
    indexed_symbols: dict[str, tuple[str, int]] = {}
    for gate in gates:
        if gate.name != "Measurement":
            continue
        symbol = getattr(gate, "result_symbol", None)
        if symbol is None:
            if gate.result_bit is not None:
                register_sizes["c"] = max(register_sizes["c"], gate.result_bit + 1)
            continue
        match = re.fullmatch(r"(\w+)\[(\d+)\]", symbol)
        if match is None or symbol in indexed_symbols:
            continue
        register, index = match.group(1), int(match.group(2))
        register_sizes[register] = max(register_sizes.get(register, 0), index + 1)
        indexed_symbols[symbol] = (register, index)

    if sum(register_sizes.values()) > declared_bits:
        return {}

    offsets: dict[str, int] = {}
    offset = 0
    # ``register_sizes`` starts with ``c``, so it is placed at bit 0.
    for register, size in register_sizes.items():
        offsets[register] = offset
        offset += size
    return {symbol: offsets[register] + index for symbol, (register, index) in indexed_symbols.items()}


def _circuit_signature(circuit: QuantumCircuit) -> tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...]:
    """Return a comparable signature of a circuit's instructions.

    Used by :func:`_transpile` to detect whether a transpilation round made
    progress, including cases where the set of unknown operation names stays
    the same but the circuit itself changed.
    """
    return tuple(
        (
            instr.op.name,
            repr(getattr(instr.op, "params", ())),
            tuple(qubit.identifier for qubit in instr.qubits),
            tuple(clbit.identifier for clbit in instr.clbits),
        )
        for instr in circuit.data
    )


def _transpile(
    qrisp_circuit: QuantumCircuit,
    max_iterations: int = 100,
    needs_transpile: Callable[[Operation], bool] | None = None,
) -> QuantumCircuit:
    """Transpile a circuit until only supported operations remain.

    Used by :func:`convert_to_pyzx` to expand gates without native PyZX
    mappings. Operations are repeatedly transpiled until no further progress can
    be made. The code was adapted from the Cirq converter. Raises ``ValueError``
    if an operation cannot be transpiled, if transpilation makes no further
    progress, or if ``max_iterations`` is exceeded. By default, operations that
    are not native PyZX gates are transpiled.
    """

    def _needs_transpile(op: Operation) -> bool:
        """Return whether ``op`` has to be transpiled.

        Used by :func:`_transpile` to select operations for each round.
        """
        if needs_transpile is not None:
            return needs_transpile(op)
        return not _is_native_operation(op)

    def _unknown_names(circuit: QuantumCircuit) -> set[str]:
        """Return the names of all operations that must be transpiled.

        Used by :func:`_transpile` for progress checks and error messages.
        """
        return {instr.op.name for instr in circuit.data if _needs_transpile(instr.op)}

    for _ in range(max_iterations):
        unknown = _unknown_names(qrisp_circuit)
        if not unknown:
            return qrisp_circuit

        def _transpile_predicate(op: Operation) -> bool:
            """Return whether ``op`` must be transpiled.

            Used by :func:`_transpile` as the predicate passed to
            :meth:`QuantumCircuit.transpile`.
            """
            return _needs_transpile(op)

        try:
            transpiled = qrisp_circuit.transpile(transpile_predicate=_transpile_predicate)
        except (KeyError, TypeError, ValueError, AttributeError, RuntimeError, NotImplementedError) as exc:
            raise ValueError(
                f"Gates {unknown} could not be transpiled and are not supported by the Qrisp to PyZX converter."
            ) from exc

        if _circuit_signature(transpiled) == _circuit_signature(qrisp_circuit):
            names = ", ".join(sorted(unknown))
            raise ValueError(
                f"The following gates could not be decomposed into elementary "
                f"instructions: {names}. Try transpiling the circuit with "
                f"Qrisp's transpile() method before calling to_pyzx(), or "
                f"use only gates supported natively by the converter."
            )

        qrisp_circuit = transpiled

    if not _unknown_names(qrisp_circuit):
        return qrisp_circuit

    names = ", ".join(sorted(_unknown_names(qrisp_circuit)))
    raise ValueError(
        f"Transpilation did not converge after {max_iterations} iterations. Remaining unsupported gates: {names}."
    )


def _emit_phase_gate(
    pyzx_circuit: Circuit,
    qubits: list[int],
    params: list[float],
    *,
    gate_name: str,
    fixed_phase: float | None = None,
) -> None:
    """Emit a PyZX phase gate with a fixed or parameter-derived phase.

    Used by the phase-gate entries of :data:`_QRISP_TO_PYZX`, which are invoked
    by :func:`_emit_pyzx_gate`. Raises ``ValueError`` if the operation does not
    act on exactly one qubit or, when no fixed phase is given, does not carry
    exactly one phase parameter.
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


# Standard Qrisp gates that carry a definition even though they map directly to a
# PyZX gate. Their definitions are compared against freshly built canonical gates
# so that custom operations reusing one of these names are still transpiled.
_STANDARD_DEFINITIONAL_GATES: dict[str, Callable[..., Operation]] = {
    "swap": SwapGate,
    "rzz": RZZGate,
    "rxx": RXXGate,
}


def _definition_signature(circuit: QuantumCircuit) -> tuple[tuple[str, str, tuple[int, ...], tuple[str, ...]], ...]:
    """Return a structural signature of a gate definition, ignoring qubit identifiers.

    Used by :func:`_has_standard_definition` to compare operation definitions.
    """
    qubit_indices = {qubit: i for i, qubit in enumerate(circuit.qubits)}
    return tuple(
        (
            instr.op.name,
            repr(getattr(instr.op, "params", ())),
            tuple(qubit_indices[qubit] for qubit in instr.qubits),
            tuple(clbit.identifier for clbit in instr.clbits),
        )
        for instr in circuit.data
    )


@lru_cache(maxsize=None)
def _standard_definition_signature(name: str, params: tuple) -> tuple[tuple, int] | None:
    """Return the expected definition signature for a standard gate.

    Used by :func:`_has_standard_definition`; results are cached per gate name
    and parameter tuple.
    """
    factory = _STANDARD_DEFINITIONAL_GATES.get(name)
    if factory is None:
        return None
    try:
        canonical = factory(*params)
    except (TypeError, ValueError):
        return None
    if canonical.definition is None:
        return None
    return _definition_signature(canonical.definition), canonical.num_qubits


def _has_standard_definition(op: Operation) -> bool:
    """Return whether ``op`` matches the canonical definition of a standard gate.

    Used by :func:`_is_native_operation` to accept standard gates that carry a
    definition while still transpiling custom operations that reuse a native
    name with their own definition.
    """
    if op.definition is None:
        return False
    expected = _standard_definition_signature(op.name, tuple(getattr(op, "params", ())))
    if expected is None:
        return False
    signature, num_qubits = expected
    return op.num_qubits == num_qubits and _definition_signature(op.definition) == signature


def _is_native_operation(op: Operation) -> bool:
    """Return whether ``op`` can be mapped directly to a PyZX gate.

    Used by :func:`_transpile` and :func:`_emit_pyzx_gate`.

    A matching name is not sufficient: custom operations may reuse a native
    name while carrying their own definition. Controlled operations always
    carry a definition, so their base operation is checked instead; this way a
    controlled custom gate that reuses a native base name is still transpiled.
    Standard gates that legitimately carry a definition are recognized by
    matching their canonical definition.
    """
    if op.name not in _QRISP_TO_PYZX and op.name not in _QRISP_SKIP_GATES:
        return False
    if isinstance(op, ControlledOperation):
        return _is_native_operation(op.base_operation)
    return op.definition is None or _has_standard_definition(op)


def _zero_control_indices(op: Operation) -> list[int]:
    """Return the indices of controls that trigger on ``|0>``.

    Used by :func:`_emit_pyzx_gate` to conjugate inverted controls with NOT
    gates before and after the mapped gate.
    """
    controls = getattr(op, "controls", None)
    ctrl_state = getattr(op, "ctrl_state", None)
    if controls is None or ctrl_state is None:
        return []
    if isinstance(ctrl_state, int):
        if ctrl_state == -1:
            return []
        state = format(ctrl_state, f"0{len(controls)}b")[::-1]
    else:
        state = str(ctrl_state)
    if len(state) != len(controls):
        return []
    return [index for index, bit in enumerate(state) if bit == "0"]


def _emit_pyzx_gate(
    pyzx_circuit: Circuit,
    instr: Instruction,
    qubit_map: dict[Qubit, int],
    clbit_map: dict[str, int],
) -> None:
    """Emit one Qrisp instruction as the corresponding PyZX gate.

    Used by :func:`convert_to_pyzx` to emit one gate per instruction.
    """
    name = instr.op.name
    if name in _QRISP_SKIP_GATES:
        return
    if not _is_native_operation(instr.op):
        raise ValueError(f"Operation {name!r} could not be transpiled to a native PyZX gate.")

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

    Unknown gates are decomposed by Qrisp's transpiler before conversion.
    The converter transpiles all unknown gates together, then checks if any
    new unknown gates appeared.  This repeats until all gates are known
    or transpilation makes no progress.

    Because PyZX does not track global phases, global-phase gates (``gphase``)
    are dropped. Conversions are therefore only equivalent up to global phase.
    Symbolic parameters are not supported and must be bound before conversion.

    When ``as_graph`` is True, this is equivalent to calling
    ``convert_to_pyzx(qrisp_circuit).to_graph()``.

    """
    _, Circuit = _import_pyzx()

    qrisp_circuit = _transpile(qrisp_circuit)

    pyzx_circuit = Circuit(qubit_amount=qrisp_circuit.num_qubits(), bit_amount=len(qrisp_circuit.clbits))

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
    """Append a controlled SX gate acting on ``x`` (control) and ``y`` (target).

    Used as the ``CSX`` entry of the table built by :func:`_qrisp_gate_table`.
    """
    qc.append(SXGate().control(), [x, y])


def _handle_measurement(
    qc: QuantumCircuit,
    method: Callable[..., None],
    gate: Gate,
    declared_bits: int,
    symbol_map: dict[str, Clbit],
) -> None:
    """Append a measurement, allocating a clbit when PyZX has no destination.

    Used as the ``Measurement`` handler in the table built by
    :func:`_qrisp_gate_table`.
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
    """Append a PyZX gate by extracting its phase, adjoint, and qubit operands.

    Used as the default handler in the table built by :func:`_qrisp_gate_table`.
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
    """Build the table of PyZX gates with direct Qrisp equivalents.

    Used by :func:`convert_from_pyzx` to map PyZX gates onto Qrisp methods.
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
    """Convert one PyZX gate, decomposing it recursively when no direct mapping exists.

    Used by :func:`convert_from_pyzx` for each gate in the circuit. ``seen``
    tracks decomposition signatures to detect gates that decompose to
    themselves, which would otherwise recurse forever.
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
    pyzx, Circuit = _import_pyzx()
    from pyzx.graph.base import BaseGraph

    pyzx_circuit = pyzx_input
    if isinstance(pyzx_input, BaseGraph):
        try:
            pyzx_circuit = Circuit.from_graph(pyzx_input)
        except TypeError:
            # Graphs with gadgets or other non-circuit structure are first
            # simplified into a graph-like form, then extracted as a circuit.
            pyzx_graph = copy.deepcopy(pyzx_input)
            pyzx.full_reduce(pyzx_graph)
            pyzx_circuit = pyzx.extract_circuit(pyzx_graph)

    initialize_qubits = getattr(pyzx_circuit, "_initialize_qubits", None)
    if initialize_qubits is not None and any(initialize_qubits):
        raise ValueError("PyZX circuits with explicit qubit initialization cannot be converted to Qrisp.")

    if getattr(pyzx_circuit, "_postselect_qubits", None):
        raise ValueError("PyZX circuits with postselected measurements cannot be converted to Qrisp.")

    declared_bits = pyzx_circuit.bits
    qc = QuantumCircuit(pyzx_circuit.qubits, declared_bits)
    measurement_symbols: dict[str, Clbit] = {
        symbol: qc.clbits[index] for symbol, index in _symbol_clbit_layout(pyzx_circuit.gates, declared_bits).items()
    }

    gate_table = _qrisp_gate_table(qc, declared_bits, measurement_symbols)

    for gate in pyzx_circuit.gates:
        _convert_pyzx_gate(qc, gate, gate_table)

    return qc
