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

"""What a recording stores per ``run_async`` call, and its JSON form."""

import copy
import json
import operator
from collections.abc import Iterable, Set
from dataclasses import asdict, dataclass
from typing import Any, Literal, SupportsIndex

from qrisp.circuit.quantum_circuit import QuantumCircuit
from qrisp.interface.job import Job, JobCancelledError, JobFailureError, JobStatus
from qrisp.interface.recording.fingerprint import circuit_fingerprint


def _normalize_shots(shots: SupportsIndex | Iterable[SupportsIndex] | None) -> int | list[int] | None:
    """Return ``shots`` as an ``int`` or a new ``list[int]``, the types ``run_async`` declares.

    Any other iterable of integers, such as a tuple, a NumPy array or a
    generator, becomes a list, so a recording compares equal after a JSON round
    trip and the caller's object is never stored.

    Raises
    ------
    TypeError
        If ``shots`` is a set, whose order would decide which circuit gets which
        shot count, or if it or one of its items is not an integer.

    """
    if shots is None:
        return None
    if isinstance(shots, Set):
        raise TypeError(f"'shots' must be an int or a list of ints, got a {type(shots).__name__}, which has no order.")
    if isinstance(shots, Iterable):
        return [operator.index(s) for s in shots]
    return operator.index(shots)


@dataclass(frozen=True)
class CircuitInfo:
    """What a record keeps of a submitted circuit."""

    fingerprint: str
    num_clbits: int

    @classmethod
    def from_circuit(cls, qc: QuantumCircuit) -> "CircuitInfo":
        """Fingerprint ``qc`` and count its clbits."""
        return cls(circuit_fingerprint(qc), len(qc.clbits))


@dataclass
class DoneRecord:
    """A recorded ``run_async`` call whose job finished successfully."""

    shots: int | list[int] | None
    circuits: list[CircuitInfo]
    counts: list[dict]
    metadata: dict[str, object]

    @property
    def status(self) -> Literal[JobStatus.DONE]:
        """Always :attr:`~JobStatus.DONE`."""
        return JobStatus.DONE


@dataclass
class FailedRecord:
    """A recorded ``run_async`` call whose job ended in ERROR or CANCELLED."""

    shots: int | list[int] | None
    circuits: list[CircuitInfo]
    status: Literal[JobStatus.ERROR, JobStatus.CANCELLED]


@dataclass
class IncompleteRecord:
    """A recorded ``run_async`` call whose result was not collected when the recording ended.

    Its job had not finished when the ``with`` block was interrupted, or fetching
    its result raised an unexpected error. It keeps the call's position, so the
    records after it still replay in order.
    """

    shots: int | list[int] | None
    circuits: list[CircuitInfo]

    @property
    def status(self) -> Literal[JobStatus.RUNNING]:
        """Always :attr:`~JobStatus.RUNNING`: the job was never seen finishing."""
        return JobStatus.RUNNING


Record = DoneRecord | FailedRecord | IncompleteRecord

FORMAT_VERSION = 1


def _record_to_json(record: Record) -> tuple[dict[str, object], list[str]]:
    """Return the file representation of one record, and the metadata keys left out of it."""
    circuits = [asdict(info) for info in record.circuits]
    if isinstance(record, IncompleteRecord):
        # No "status" key: the job's final status is unknown, and JobStatus has no value for that.
        return {"incomplete": True, "shots": record.shots, "circuits": circuits}, []
    data = {"status": record.status.name, "shots": record.shots, "circuits": circuits}
    dropped: list[str] = []
    if isinstance(record, DoneRecord):
        for counts in record.counts:
            # JSON turns every key into a string, so other keys would come back changed.
            non_string = [key for key in counts if not isinstance(key, str)]
            if non_string:
                raise TypeError(
                    f"Count keys must be strings to be saved, got {non_string[0]!r} ({type(non_string[0]).__name__})."
                )
        data["counts"] = [dict(counts) for counts in record.counts]
        data["metadata"], dropped = _json_safe_metadata(record.metadata)
    return data, dropped


def _record_from_json(data: dict[str, Any]) -> Record:
    """Rebuild one record from its file representation."""
    circuits = [CircuitInfo(**info) for info in data["circuits"]]
    if "incomplete" in data:
        return IncompleteRecord(shots=data["shots"], circuits=circuits)
    if data["status"] not in JobStatus.__members__:
        raise ValueError(f"Unknown job status {data['status']!r} in the recording.")
    status = JobStatus[data["status"]]
    match status:
        case JobStatus.DONE:
            return DoneRecord(
                shots=data["shots"],
                circuits=circuits,
                counts=data["counts"],
                metadata=data["metadata"],
            )
        case JobStatus.ERROR | JobStatus.CANCELLED:
            return FailedRecord(shots=data["shots"], circuits=circuits, status=status)
    raise ValueError(f"A recorded job cannot have the non-final status {status.name!r}.")


def _json_safe_metadata(metadata: dict[str, object]) -> tuple[dict[str, object], list[str]]:
    """Split ``metadata`` into the entries JSON stores unchanged and the keys of the others.

    An entry is left out if it is not JSON-serializable, or if it would load back
    different, e.g. a dict with ``int`` keys or a tuple.
    """
    safe: dict[str, object] = {}
    dropped: list[str] = []
    for key, value in metadata.items():
        try:
            unchanged = json.loads(json.dumps(value)) == value
        except (TypeError, ValueError):
            unchanged = False
        if unchanged:
            safe[key] = value
        else:
            dropped.append(key)
    return safe, dropped


@dataclass
class PendingRecord:
    """A ``run_async`` call made while recording, whose job may not have finished yet."""

    shots: int | list[int] | None
    circuits: list[CircuitInfo]
    job: Job

    def collect(self) -> Record:
        """Wait for the job and turn this slot into a :class:`Record`."""
        try:
            result = self.job.result()
        except JobFailureError:
            return FailedRecord(self.shots, self.circuits, JobStatus.ERROR)
        except JobCancelledError:
            return FailedRecord(self.shots, self.circuits, JobStatus.CANCELLED)
        return DoneRecord(self.shots, self.circuits, copy.deepcopy(result.all_counts), dict(result.metadata))

    def incomplete(self) -> IncompleteRecord:
        """Turn this slot into an :class:`IncompleteRecord`, without waiting for the job."""
        return IncompleteRecord(self.shots, self.circuits)
