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

"""Bidirectional converter between Qrisp and Qiskit quantum circuits."""

# Naming convention: names in this file follow Qrisp's terms:
# - An "operation" is a gate, measurement, reset, etc. on its own.
# - An "instruction" is an operation together with the qubits and clbits it acts on.
# In Qiskit, the analogues of a Qrisp operation are:
# - Operation (the general interface)
# - Instruction (Operation's main subclass, with params and definition)
# Qiskit's CircuitInstruction is the analogue of Qrisp's instruction.
# Qiskit's names only appear where its API requires them.

import inspect
from collections.abc import Callable, Sequence
from functools import reduce
from typing import TypeAlias, cast

import numpy as np
import qiskit.circuit.library.standard_gates as qsk_gates
from qiskit import ClassicalRegister, QiskitError, QuantumRegister
from qiskit import QuantumCircuit as QiskitQuantumCircuit
from qiskit.circuit import Barrier as QiskitBarrier
from qiskit.circuit import Clbit as QiskitClbit
from qiskit.circuit import (
    ControlFlowOp,
    ControlledGate,
    IfElseOp,
    Measure,
    Parameter,
    ParameterExpression,
    Reset,
)
from qiskit.circuit import Gate as QiskitGate
from qiskit.circuit import Instruction as QiskitInstruction
from qiskit.circuit import Operation as QiskitOperation
from qiskit.circuit import Qubit as QiskitQubit
from qiskit.circuit.classical import expr
from sympy import Basic, Expr, lambdify, sympify

from qrisp import Clbit, QuantumCircuit, Qubit
from qrisp.circuit import Barrier, ClControlledOperation, ControlledOperation, Instruction, Operation, PRXGate, U3Gate
from qrisp.circuit.standard_operations import op_list
from qrisp.typing import FloatLike

try:
    from qiskit.circuit import AnnotatedOperation, ControlModifier
except ImportError:  # Qiskit < 0.45, where such operations cannot occur
    AnnotatedOperation = ControlModifier = None

GLOBAL_PHASE_TOLERANCE = 1e-10

# Qiskit >= 2.5 binds Parameter and ParameterExpression to Rust classes without type stubs
ParamBySymbol: TypeAlias = dict[Basic, Parameter]  # pyright: ignore[reportInvalidTypeForm]
QiskitParam: TypeAlias = ParameterExpression | float  # pyright: ignore[reportInvalidTypeForm]

_CONTROL_SUPPORTS_ANNOTATED = "annotated" in inspect.signature(QiskitGate.control).parameters


def _control_qiskit_gate(
    base_gate: QiskitGate, num_ctrl_qubits: int, ctrl_state: str | int | None = None
) -> QiskitOperation:
    if not _CONTROL_SUPPORTS_ANNOTATED:
        return base_gate.control(num_ctrl_qubits, ctrl_state=ctrl_state)
    try:
        return base_gate.control(
            num_ctrl_qubits,
            ctrl_state=ctrl_state,
            annotated=False,
        )
    except QiskitError:
        return base_gate.control(
            num_ctrl_qubits,
            ctrl_state=ctrl_state,
            annotated=True,
        )


def convert_to_qiskit(qc: QuantumCircuit, transpile: bool = False) -> QiskitQuantumCircuit:
    """Convert a Qrisp QuantumCircuit to a Qiskit QuantumCircuit.

    Each Qrisp qubit and clbit becomes its own single-bit Qiskit register named after
    its identifier. Symbolic parameters become Qiskit Parameters. With transpile=True,
    the circuit is transpiled in Qrisp first.
    """
    if transpile:
        from qrisp.circuit.transpiler import transpile as qrisp_transpile

        qc = qrisp_transpile(qc)

    return _convert_to_qiskit(qc, {})


def _convert_to_qiskit(qc: QuantumCircuit, param_by_symbol: ParamBySymbol) -> QiskitQuantumCircuit:

    qiskit_qc = QiskitQuantumCircuit()

    # These dicts give the qiskit qubits/clbits when presented with their identifier
    qubit_by_id: dict[str, QiskitQubit] = {}
    clbit_by_id: dict[str, QiskitClbit] = {}

    for qubit in qc.qubits:
        qiskit_qc.add_register(QuantumRegister(1, name=qubit.identifier))
        qubit_by_id[qubit.identifier] = qiskit_qc.qubits[-1]

    for clbit in qc.clbits:
        qiskit_qc.add_register(ClassicalRegister(1, name=clbit.identifier))
        clbit_by_id[clbit.identifier] = qiskit_qc.clbits[-1]

    for instruction in qc.data:
        op = instruction.op
        # An uncontrolled global phase moves to the circuit, which keeps the exported gates standard
        if op.name == "gphase":
            qiskit_qc.global_phase += _convert_param_to_qiskit(op.params[0], op, param_by_symbol)
            continue

        if (
            qiskit_instruction := _convert_instruction_to_qiskit(instruction, param_by_symbol, qubit_by_id, clbit_by_id)
        ) is not None:
            qiskit_qc.append(*qiskit_instruction)

        # Qiskit's U3Gate has no global phase, so an uncontrolled one moves its phase to the circuit
        if isinstance(op, U3Gate) and op.name == "u3" and op.global_phase != 0:
            qiskit_qc.global_phase += _convert_param_to_qiskit(op.global_phase, op, param_by_symbol)

    return qiskit_qc


def _convert_instruction_to_qiskit(
    instruction: Instruction,
    param_by_symbol: ParamBySymbol,
    qubit_by_id: dict[str, QiskitQubit],
    clbit_by_id: dict[str, QiskitClbit],
) -> tuple[QiskitOperation, list[QiskitQubit], list[QiskitClbit]] | None:
    op = instruction.op
    qiskit_params = [_convert_param_to_qiskit(param, op, param_by_symbol) for param in op.params]

    qubits = [qubit_by_id[qubit.identifier] for qubit in instruction.qubits]
    clbits = [clbit_by_id[clbit.identifier] for clbit in instruction.clbits]

    if op.name in ["qb_alloc", "qb_dealloc"]:
        return None

    if isinstance(op, ClControlledOperation):
        qiskit_op = _convert_cl_controlled_operation_to_qiskit(op, qiskit_params, qubits, clbits, param_by_symbol)
        return qiskit_op, qubits, clbits

    if isinstance(op, ControlledOperation):
        return _convert_controlled_operation_to_qiskit(op, qiskit_params, param_by_symbol), qubits, clbits
    return _convert_operation_to_qiskit(op, qiskit_params, param_by_symbol), qubits, clbits


def _convert_cl_controlled_operation_to_qiskit(
    op: ClControlledOperation,
    params: list[QiskitParam],
    qubits: list[QiskitQubit],
    clbits: list[QiskitClbit],
    param_by_symbol: ParamBySymbol,
) -> IfElseOp:
    # Disjoint, since QuantumCircuit.append rejects duplicate clbits, so the body never writes its condition bits
    ctrl_clbits = clbits[: op.num_control]
    base_clbits = clbits[op.num_control :]

    body_qc = QiskitQuantumCircuit(qubits + clbits)
    if op.base_op.definition:
        body_qc.compose(
            _convert_to_qiskit(op.base_op.definition, param_by_symbol),
            qubits=qubits,
            clbits=base_clbits,
            inplace=True,
        )
    else:
        base_qiskit_op = _convert_operation_to_qiskit(op.base_op, params, param_by_symbol)
        body_qc.append(base_qiskit_op, qubits, base_clbits)

    condition = reduce(
        expr.logic_and,
        [expr.lift(b) if s == "1" else expr.logic_not(b) for b, s in zip(ctrl_clbits, op.ctrl_state)],
    )
    return IfElseOp(condition, true_body=body_qc)


def _convert_controlled_operation_to_qiskit(
    op: ControlledOperation, params: list[QiskitParam], param_by_symbol: ParamBySymbol
) -> QiskitOperation:
    if op.base_operation.definition:
        qiskit_definition = _convert_to_qiskit(op.base_operation.definition, param_by_symbol)
        base_gate = qiskit_definition.to_gate()
        base_gate.name = op.base_operation.name
        return _control_qiskit_gate(base_gate, len(op.controls), ctrl_state=op.ctrl_state[::-1])

    elif op.base_operation.name == "gphase":
        return _convert_operation_to_qiskit(op, params, param_by_symbol)
    elif op.num_qubits == op.base_operation.num_qubits:
        return _convert_operation_to_qiskit(op.base_operation, params, param_by_symbol)
    elif (base := op.base_operation).name == "u3" and isinstance(base, U3Gate) and base.global_phase != 0:
        # Qiskit's U3Gate has no global phase, and under a control the phase is a relative phase.
        # With one control, Qiskit's CUGate carries it as gamma.
        gamma = _convert_param_to_qiskit(base.global_phase, op, param_by_symbol)
        if len(op.controls) == 1:
            return qsk_gates.CUGate(params[0], params[1], params[2], gamma, ctrl_state=op.ctrl_state)
        # Qiskit has no standard multi-controlled gate with gamma, so the U3 is wrapped in a gate
        # whose definition carries the phase.
        temp_qc = QiskitQuantumCircuit(1, global_phase=gamma)
        temp_qc.append(qsk_gates.U3Gate(params[0], params[1], params[2]), [0])
        base_gate = temp_qc.to_gate()
        base_gate.name = "u3_with_global_phase"
        return _control_qiskit_gate(base_gate, len(op.controls), ctrl_state=op.ctrl_state[::-1])
    else:
        base_gate = cast(QiskitGate, _convert_operation_to_qiskit(op.base_operation, params, param_by_symbol))
        return _control_qiskit_gate(base_gate, len(op.controls), ctrl_state=op.ctrl_state[::-1])


def _convert_param_to_qiskit(param: FloatLike, op: Operation, param_by_symbol: ParamBySymbol) -> QiskitParam:
    return _convert_expression_to_qiskit(param, op, param_by_symbol) if isinstance(param, Expr) else float(param)


def _convert_expression_to_qiskit(param: Expr, op: Operation, param_by_symbol: ParamBySymbol) -> QiskitParam:
    free_symbols = list(param.free_symbols)
    for symbol in free_symbols:
        if symbol not in param_by_symbol:
            param_by_symbol[symbol] = Parameter(str(symbol))

    lambd_expr = lambdify(free_symbols, param)

    try:
        return lambd_expr(*[param_by_symbol[symbol] for symbol in free_symbols])
    except (TypeError, AttributeError) as e:
        raise NotImplementedError(
            f"Could not convert the parameter {param} of operation {op.name} to a Qiskit parameter expression"
        ) from e


def _gphase_to_qiskit(phase: QiskitParam) -> QiskitOperation:
    temp_qc = QiskitQuantumCircuit(1)
    temp_qc.global_phase += phase
    qiskit_op = temp_qc.to_gate()
    qiskit_op.name = "gphase"
    return qiskit_op


qiskit_op_constructor_by_name: dict[str, Callable[[Operation, list[QiskitParam]], QiskitOperation]] = {
    "cx": lambda op, params: qsk_gates.XGate().control(ctrl_state=getattr(op, "ctrl_state", None)),
    "cz": lambda op, params: qsk_gates.ZGate().control(ctrl_state=getattr(op, "ctrl_state", None)),
    "cy": lambda op, params: qsk_gates.YGate().control(ctrl_state=getattr(op, "ctrl_state", None)),
    "rxx": lambda op, params: qsk_gates.RXXGate(params[0]),
    "rzz": lambda op, params: qsk_gates.RZZGate(params[0]),
    "ryy": lambda op, params: qsk_gates.RYYGate(params[0]),
    "swap": lambda op, params: qsk_gates.SwapGate(),
    "measure": lambda op, params: Measure(),
    "barrier": lambda op, params: QiskitBarrier(op.num_qubits),
    "cp": lambda op, params: qsk_gates.CPhaseGate(params[0]),
    "x": lambda op, params: qsk_gates.XGate(),
    "y": lambda op, params: qsk_gates.YGate(),
    "z": lambda op, params: qsk_gates.ZGate(),
    "rx": lambda op, params: qsk_gates.RXGate(params[0]),
    "ry": lambda op, params: qsk_gates.RYGate(params[0]),
    "rz": lambda op, params: qsk_gates.RZGate(params[0]),
    "sx": lambda op, params: qsk_gates.SXGate(),
    "h": lambda op, params: qsk_gates.HGate(),
    "p": lambda op, params: qsk_gates.PhaseGate(params[0]),
    "u1": lambda op, params: qsk_gates.RZGate(params[0]),
    "s": lambda op, params: qsk_gates.SGate(),
    "s_dg": lambda op, params: qsk_gates.SdgGate(),
    "sx_dg": lambda op, params: qsk_gates.SXdgGate(),
    "xxyy": lambda op, params: qsk_gates.XXPlusYYGate(params[0], params[1], label="(XX+YY)"),
    "t": lambda op, params: qsk_gates.TGate(),
    "t_dg": lambda op, params: qsk_gates.TdgGate(),
    "id": lambda op, params: qsk_gates.IGate(),
    "reset": lambda op, params: Reset(),
    "u3": lambda op, params: qsk_gates.U3Gate(params[0], params[1], params[2]),
    "gphase": lambda op, params: _gphase_to_qiskit(params[0]),
}


def _convert_operation_to_qiskit(
    op: Operation, params: list[QiskitParam], param_by_symbol: ParamBySymbol
) -> QiskitOperation:

    if isinstance(op, PRXGate):
        return qsk_gates.RGate(params[0], params[1] + np.pi / 2)

    if constructor := qiskit_op_constructor_by_name.get(op.name, None):
        return constructor(op, params)

    if not op.definition:
        raise NotImplementedError("Could not convert operation " + str(op.name) + " to Qiskit")

    qiskit_definition = _convert_to_qiskit(op.definition, param_by_symbol)
    try:
        qiskit_op = qiskit_definition.to_gate()
    except QiskitError:
        qiskit_op = qiskit_definition.to_instruction()

    qiskit_op.name = op.name
    return qiskit_op


op_constructor_by_name = {op().name: op for op in op_list}
op_constructor_by_name["u"] = op_constructor_by_name["u3"]
# Qiskit's u1 is the phase gate, while Qrisp's U1Gate is RZ
op_constructor_by_name["u1"] = op_constructor_by_name["p"]


def convert_from_qiskit(qiskit_qc: QiskitQuantumCircuit) -> QuantumCircuit:
    """Convert a Qiskit QuantumCircuit to a Qrisp QuantumCircuit.

    Controlled gates become ControlledOperations, if/else blocks become classically
    controlled operations and the circuit's global phase is kept. Loops and switches
    raise NotImplementedError.
    """
    qc = QuantumCircuit()

    for qubit in qiskit_qc.qubits:
        _add_qubit_from_qiskit(qubit, qiskit_qc, qc)

    for clbit in qiskit_qc.clbits:
        _add_clbit_from_qiskit(clbit, qiskit_qc, qc)

    to_qrisp_qubit = {qiskit_qc.qubits[i]: qc.qubits[i] for i in range(qiskit_qc.num_qubits)}
    to_qrisp_clbit = {qiskit_qc.clbits[i]: qc.clbits[i] for i in range(qiskit_qc.num_clbits)}

    # Propagate Qiskit's global phase (stored as a circuit attribute,
    # not an instruction).  Dropping it changes the unitary — critical
    # for controlled operations built from gate definitions with phase.
    # It goes first, since a global phase commutes with everything, so final measurements stay last.
    qiskit_global_phase = qiskit_qc.global_phase
    for instruction in qiskit_qc.data:
        if instruction.operation.name == "global_phase":
            qiskit_global_phase += instruction.operation.params[0]

    global_phase = _convert_param_from_qiskit(qiskit_global_phase)
    if isinstance(global_phase, Expr) or abs(global_phase) > GLOBAL_PHASE_TOLERANCE:
        if not qc.qubits:
            raise NotImplementedError("Converting a Qiskit circuit with a global phase but no qubits is not supported")
        qc.gphase(global_phase, qc.qubits[0])

    for instruction in qiskit_qc.data:
        qiskit_op = instruction.operation
        if qiskit_op.name == "global_phase":
            # Skip appending a Qrisp gphase, since GlobalPhaseGate acts on no qubits and its phase was added above
            continue

        qubits = [to_qrisp_qubit[qb] for qb in instruction.qubits]
        clbits = [to_qrisp_clbit[cb] for cb in instruction.clbits]

        condition_bits, condition_value = _extract_condition_from_qiskit(qiskit_op, to_qrisp_clbit)
        if isinstance(qiskit_op, IfElseOp):
            # ``ClControlledOperation`` expects its control clbits before the
            # clbits of the operation it wraps.
            for qrisp_op, body_clbits in _convert_if_else_from_qiskit(
                qiskit_op, clbits, condition_bits, condition_value
            ):
                qc.append(qrisp_op, qubits, condition_bits + body_clbits)
            continue

        # Loops and switches cannot be expressed as a single conditioned
        # operation, and approximating them as one would silently change the
        # circuit's semantics.
        if isinstance(qiskit_op, ControlFlowOp):
            raise NotImplementedError(f"Converting Qiskit {qiskit_op.name} operations to Qrisp is not supported")

        qrisp_op = _convert_operation_from_qiskit(qiskit_op)
        if condition_bits:
            clbits += condition_bits
            qrisp_op = qrisp_op.c_if(len(condition_bits), condition_value)

        qc.append(qrisp_op, qubits, clbits)

    return qc


def _add_qubit_from_qiskit(qubit: QiskitQubit, qiskit_qc: QiskitQuantumCircuit, qc: QuantumCircuit) -> None:
    registers = qiskit_qc.find_bit(qubit).registers
    if registers:
        register, index = registers[0]
        qc.add_qubit(Qubit(register.name if register.size == 1 else f"{register.name}.{index}"))
    else:
        qc.add_qubit()


def _add_clbit_from_qiskit(clbit: QiskitClbit, qiskit_qc: QiskitQuantumCircuit, qc: QuantumCircuit) -> None:
    registers = qiskit_qc.find_bit(clbit).registers
    if registers:
        register, index = registers[0]
        qc.add_clbit(Clbit(register.name if register.size == 1 else f"{register.name}.{index}"))
    else:
        qc.add_clbit()


def _convert_param_from_qiskit(param: object) -> float | Expr:
    match param:
        case ParameterExpression():
            # Decided by free symbols, since e.g. ``a - a`` keeps ``a`` in its parameters
            # The instance call, since ``ParameterExpression.sympify(param)`` gives None for a
            # plain Parameter on Qiskit 2.1, where Parameter overrides ``sympify``
            expression = sympify(param.sympify())
            return expression if expression.free_symbols else float(expression)
        case np.floating() | np.integer() | float() | int():
            return float(param)
        case _:
            raise NotImplementedError(f"Could not convert parameter type {type(param)}")


def _convert_params_from_qiskit(params: Sequence[object]) -> list[float | Expr]:
    return [_convert_param_from_qiskit(param) for param in params]


def _extract_condition_from_qiskit(
    qiskit_op: QiskitOperation, to_qrisp_clbit: dict[QiskitClbit, Clbit]
) -> tuple[list[Clbit], int]:
    # ``condition`` is the common ground across Qiskit versions:
    # gates, and other operations carry it before 2.0, as well as in ``IfElseOp``
    # Qiskit >= 2.0 where ``c_if`` and ``condition_bits`` are removed.
    # For the change release notes, see:
    # https://quantum.cloud.ibm.com/docs/en/api/qiskit/release-notes/2.0.
    # For the condition prior to 2.0:
    # https://github.com/Qiskit/qiskit/blob/1.4.0/qiskit/circuit/instruction.py#L178-L186,
    # For the condition in ifelseop 2.0 onwards:
    # https://github.com/Qiskit/qiskit/blob/88df8ee7bcae4711580b55a4c1a69edc01d79caf/qiskit/circuit/controlflow/if_else.py#L96-L99
    condition = getattr(qiskit_op, "condition", None)
    if condition is None:
        return [], 0

    if isinstance(condition, tuple):
        target, value = condition
        qiskit_bits = [target] if isinstance(target, QiskitClbit) else list(target)
    else:
        qiskit_bits, value = _convert_condition_expr_from_qiskit(condition)

    return [to_qrisp_clbit[cb] for cb in qiskit_bits], int(value)


def _convert_condition_expr_from_qiskit(condition: expr.Expr) -> tuple[list[QiskitClbit], int]:
    """Convert a condition like ``a AND NOT b AND c`` to Qrisp's form.

    Qrisp's form is the clbits and the value they must have, where bit i of the value
    belongs to clbit i (here ``[a, b, c]`` and ``0b101``).
    """

    def clbit_values(node: expr.Expr) -> list[tuple[QiskitClbit, int]]:
        match node:
            case expr.Binary(op=expr.Binary.Op.LOGIC_AND, left=left, right=right):
                return clbit_values(left) + clbit_values(right)
            case expr.Var(var=QiskitClbit() as clbit):
                return [(clbit, 1)]
            case expr.Unary(op=expr.Unary.Op.LOGIC_NOT, operand=expr.Var(var=QiskitClbit() as clbit)):
                return [(clbit, 0)]
        raise NotImplementedError(
            f"Converting the Qiskit condition {condition} is not supported, only ANDs of clbits and negated clbits are"
        )

    pairs = clbit_values(condition)
    clbits = [clbit for clbit, _ in pairs]
    if len(set(clbits)) != len(clbits):
        raise NotImplementedError("Converting Qiskit conditions that use a clbit more than once is not supported")
    return clbits, sum(bit << i for i, (_, bit) in enumerate(pairs))


def _convert_operation_from_qiskit(qiskit_op: QiskitOperation) -> Operation:
    """Convert a Qiskit operation that is not control flow to the equivalent Qrisp operation."""
    # Qrisp represents controls as a wrapper around the uncontrolled operation,
    # so the base gate is converted on its own and then wrapped.
    if isinstance(qiskit_op, ControlledGate) and qiskit_op.base_gate is not None:
        if qiskit_op.base_gate.name == "u":
            # Qiskit's CU gates take a fourth parameter gamma, the global phase of the
            # controlled U.
            # Note: unlike CUGate, the ccu, cccu, ... gates generated by UGate.control with
            # two or more controls have no gamma parameter.
            theta, phi, lam, *gamma = _convert_params_from_qiskit(qiskit_op.params)
            base_operation = U3Gate(theta, phi, lam, global_phase=gamma[0] if gamma else 0)
        else:
            base_operation = _convert_operation_from_qiskit(qiskit_op.base_gate)
        return ControlledOperation(
            base_operation=base_operation,
            num_ctrl_qubits=qiskit_op.num_ctrl_qubits,
            ctrl_state=qiskit_op.ctrl_state,
        )

    # Qiskit's ``control()`` can return an AnnotatedOperation instead of a ControlledGate,
    # e.g. for gates with symbolic parameters and two or more controls.
    if AnnotatedOperation is not None and ControlModifier is not None and isinstance(qiskit_op, AnnotatedOperation):
        modifier = qiskit_op.modifiers[0] if len(qiskit_op.modifiers) == 1 else None
        if not isinstance(modifier, ControlModifier):
            raise NotImplementedError(
                f"Converting Qiskit annotated operations with modifiers {qiskit_op.modifiers} to Qrisp is not supported"
            )
        return ControlledOperation(
            base_operation=_convert_operation_from_qiskit(qiskit_op.base_op),
            num_ctrl_qubits=modifier.num_ctrl_qubits,
            # ControlModifier.__init__ converts ctrl_state to an int, so it is safe to assume one here
            ctrl_state=cast(int, modifier.ctrl_state),
        )

    # Other Operations (e.g. Clifford) have no params or definition to convert
    if not isinstance(qiskit_op, QiskitInstruction):
        raise NotImplementedError(f"Converting Qiskit operation {qiskit_op.name} to Qrisp is not supported")

    # The barrier in ``op_constructor_by_name`` is constructed with its default span of one
    # qubit, so the qubit count has to be passed explicitly.
    if qiskit_op.name == "barrier":
        return Barrier(qiskit_op.num_qubits)

    # The Qiskit gate's params are extracted in one of two ways:
    # - If Qrisp has a constructor for the gate, they are converted and passed to it.
    # - Otherwise the gate is converted from its definition, which already carries the params'
    #   values; those params themselves can be arrays or complex numbers (e.g. UnitaryGate's matrix).
    if qiskit_op.name == "r":
        theta, phi = _convert_params_from_qiskit(qiskit_op.params)
        return PRXGate(theta, phi)

    for name in (qiskit_op.name, qiskit_op.name.lower()):
        if name in op_constructor_by_name:
            return op_constructor_by_name[name](*_convert_params_from_qiskit(qiskit_op.params))

    if qiskit_op.definition is not None:
        return convert_from_qiskit(qiskit_op.definition).to_gate(name=qiskit_op.name)

    raise NotImplementedError("Could not convert Qiskit operation " + str(qiskit_op.name) + " to Qrisp")


def _convert_if_else_body_from_qiskit(body: QiskitQuantumCircuit, clbits: list[Clbit]) -> tuple[Operation, list[Clbit]]:
    """Convert an ``IfElseOp`` branch body to a Qrisp operation and the outer clbits it acts on."""
    qc = convert_from_qiskit(body)

    # Qiskit's ``if_test`` builder adds the condition clbits to every body as
    # wires, even if the body never touches them. Keeping those would make the
    # branch act on its own condition bits.
    used_clbits = {cb for instr in qc.data for cb in instr.clbits}
    outer_clbits = [clbits[i] for i, cb in enumerate(qc.clbits) if cb in used_clbits]
    qc.clbits = [cb for cb in qc.clbits if cb in used_clbits]
    return qc.to_op(name=body.name), outer_clbits


def _convert_if_else_from_qiskit(
    qiskit_op: IfElseOp, clbits: list[Clbit], condition_bits: list[Clbit], condition_value: int
) -> list[tuple[ClControlledOperation, list[Clbit]]]:
    """Convert a Qiskit ``IfElseOp`` to classically controlled Qrisp operations, one per branch.

    Returns a list of ``(operation, body_clbits)`` pairs. ``body_clbits`` are the outer
    clbits the branch acts on, excluding the condition clbits.
    """
    true_body, false_body = qiskit_op.params

    branches = [(true_body, condition_value)]

    if false_body is not None:
        # Qrisp's ``c_if`` can only express "clbits == value". For a single clbit the
        # else branch is simply "clbit == not value", but for several clbits
        # "!= value" would need one operation per remaining value.
        if len(condition_bits) != 1:
            raise NotImplementedError(
                "Converting Qiskit if/else operations conditioned on multiple clbits is not supported"
            )
        branches.append((false_body, 1 - condition_value))

    ops = []
    for body, value in branches:
        op, body_clbits = _convert_if_else_body_from_qiskit(body, clbits)
        # The branch is flattened into individually conditioned instructions,
        # so a branch that writes a condition bit would change whether its
        # remaining instructions (and the else branch) run.
        if set(body_clbits) & set(condition_bits):
            raise NotImplementedError(
                "Converting Qiskit if/else branches that use their own condition clbits is not supported"
            )
        ops.append((op.c_if(len(condition_bits), value), body_clbits))

    return ops


__all__ = ["convert_to_qiskit", "convert_from_qiskit"]
