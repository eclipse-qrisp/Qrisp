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

"""Circuit fingerprints that are stable across processes."""

import hashlib
import json
import numbers
from typing import Any, NamedTuple

from sympy import Expr, srepr

from qrisp.circuit.operation import ClControlledOperation, Operation
from qrisp.circuit.quantum_circuit import QuantumCircuit


def circuit_fingerprint(qc: QuantumCircuit) -> str:
    """Return a SHA-256 fingerprint of ``qc`` that is stable across processes.

    Note: Qubit and clbit names are ignored; only their positions in the circuit matter.
    Composite gates are identified by their definition, not their name, since Qrisp
    generates a new name for each unnamed gate.

    Parameters
    ----------
    qc : QuantumCircuit
        The circuit to fingerprint.

    Returns
    -------
    str
        ``"sha256:"`` followed by the hex digest.

    """
    canonical = json.dumps(_canonical_form(qc), separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


class _CanonicalInstruction(NamedTuple):
    """One instruction of a :class:`_CanonicalCircuit`."""

    # The gate name for a primitive gate (with the classical condition for c_if), the definition for a composite gate.
    op: "str | tuple[str, str] | _CanonicalCircuit"
    params: list[str]
    qubits: list[int]
    clbits: list[int]


class _CanonicalCircuit(NamedTuple):
    """A circuit description that ignores bit names."""

    num_qubits: int
    num_clbits: int
    instructions: list[_CanonicalInstruction]


def _canonical_form(qc: QuantumCircuit) -> _CanonicalCircuit:
    """Return a JSON-serializable description of ``qc`` that ignores bit names."""
    qubit_index = {qb: i for i, qb in enumerate(qc.qubits)}
    clbit_index = {cb: i for i, cb in enumerate(qc.clbits)}
    return _CanonicalCircuit(
        num_qubits=len(qc.qubits),
        num_clbits=len(qc.clbits),
        instructions=[
            _CanonicalInstruction(
                op=_canonical_op(instr.op),
                params=[_canonical_param(p) for p in instr.op.params],
                qubits=[qubit_index[qb] for qb in instr.qubits],
                clbits=[clbit_index[cb] for cb in instr.clbits],
            )
            for instr in qc.data
        ],
    )


def _canonical_op(op: Operation) -> "str | tuple[str, str] | _CanonicalCircuit":
    """Return what identifies ``op``: its definition if it has one, otherwise its name.

    A classically controlled gate keeps its condition only in ``ctrl_state``, so
    ``c_if(1, 0)`` and ``c_if(1, 1)`` of the same gate share a name; the condition
    is added to tell them apart.
    """
    if op.definition is not None:
        return _canonical_form(op.definition)
    if isinstance(op, ClControlledOperation):
        return (op.name, op.ctrl_state)
    return op.name


def _canonical_param(param: Any) -> str:
    """Return a process-independent string for a gate parameter.

    Numbers go through ``float``/``complex`` so that ``1``, ``1.0`` and
    ``np.float64(1.0)`` give the same string.
    """
    if isinstance(param, numbers.Real):
        return repr(float(param))
    if isinstance(param, numbers.Complex):
        return repr(complex(param))
    if isinstance(param, Expr):
        return srepr(param)
    raise TypeError(f"Cannot fingerprint gate parameter of type {type(param).__name__}")
