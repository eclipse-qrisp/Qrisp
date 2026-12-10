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

"""The backend that replays a recording, and the job it returns."""

import copy
import gzip
import json
import os
import warnings
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from typing import Any, SupportsIndex

from typing_extensions import override

import qrisp
from qrisp.circuit.quantum_circuit import QuantumCircuit
from qrisp.interface.backend import Backend
from qrisp.interface.job import Job, JobCancelledError, JobFailureError, JobResult, JobStatus
from qrisp.interface.recording.fingerprint import circuit_fingerprint
from qrisp.interface.recording.records import (
    FORMAT_VERSION,
    DoneRecord,
    FailedRecord,
    IncompleteRecord,
    Record,
    _normalize_shots,
    _record_from_json,
    _record_to_json,
)


class RecordingIncompleteError(TimeoutError):
    """The replayed job's result was not collected when the recording ended.

    A subclass of :class:`TimeoutError`, which :meth:`Job.result` raises for a
    job that has not finished in time: the recorded job never finished within
    the recording.
    """


class ReplayJob(Job):
    """A job replaying one :class:`Record`.

    For a :class:`DoneRecord` or :class:`FailedRecord`, the job is in its final
    state from the start. For an :class:`IncompleteRecord`, it stays
    :attr:`~JobStatus.RUNNING`, so code that polls :meth:`status` until the job
    finishes loops forever, as it would for a job that hangs on the device.
    """

    def __init__(self, backend: Backend, record: Record):
        """Wrap ``record`` as a job of ``backend``."""
        super().__init__(backend=backend)
        self._record = record
        self._last_known_status = record.status

    @override
    def result(self, timeout: float | None = None) -> JobResult:
        match self._record:
            case DoneRecord(counts=counts, metadata=metadata):
                return JobResult(copy.deepcopy(counts), **metadata)
            case FailedRecord(status=status):
                if status == JobStatus.ERROR:
                    error_type, message = JobFailureError, "The recorded job failed (ERROR); replaying that failure."
                else:
                    error_type, message = (
                        JobCancelledError,
                        "The recorded job was cancelled; replaying that cancellation.",
                    )
                raise error_type(message)
            case IncompleteRecord():
                # Unlike Job.result, this does not wait for the timeout (forever for None): the job never finishes.
                raise RecordingIncompleteError(
                    "The result of this job was not collected when the recording ended, so it cannot be replayed."
                )

    @override
    def cancel(self) -> bool:
        return False

    @override
    def status(self) -> JobStatus:
        return self._record.status


class RecordingMismatchError(ValueError):
    """A replayed call does not match the recorded call at the same position."""


_MISMATCH_HINT = (
    "A likely cause is that the experiment's circuits or shots depend on something replay does not "
    "reproduce: the recorded backend's hardware properties, its options other than the default shot "
    "count, or methods specific to its class."
)


class RecordingExhaustedError(RuntimeError):
    """A call was made after the last record was replayed."""


class ReplayBackend(Backend):
    """Backend that replays the jobs recorded by :class:`BackendRecorder`.

    The *i*-th ``run_async`` call returns record *i* as a finished job; a
    recorded failure raises the same error from ``result()``. Before that, the
    call is checked against the record: the number of circuits, the clbits per
    circuit and the resolved shots, and with ``strict=True`` (the default) also
    the circuit fingerprints, which catches an experiment that submits other
    circuits than were recorded. A mismatch raises
    :class:`RecordingMismatchError`, and a call after the last record raises
    :class:`RecordingExhaustedError`; call :meth:`reset` to replay again.

    :meth:`to_file` saves the recording as JSON, gzipped when the file name ends
    in ``.gz``. Pickle is avoided because recordings are shared, and loading
    someone else's pickle can execute arbitrary code.

    Notes
    -----
    A ReplayBackend reproduces only the results of ``run_async``. It does not
    provide the recorded backend's hardware properties (``num_qubits``,
    ``connectivity``, ``gate_set``, ``error_rates`` and ``info`` return
    ``None``), its options other than the default shot count, or methods
    specific to its class. An experiment whose logic or submitted circuits
    depend on any of these cannot be replayed. Transpilation the backend does
    inside ``run_async`` is unaffected, since recordings identify circuits as
    they were submitted.

    ``max_circuits`` is the largest number of circuits in any recorded call.
    For the same experiment, this splits batches into the same jobs as during
    recording: if the recorded backend's limit was reached, some call has
    exactly that many circuits, and if it was not, no batch is larger than the
    largest recorded call.

    """

    records: list[Record]
    strict: bool
    _backend_class: str
    _backend_name: str
    _default_shots: int | None
    _cursor: int

    def __init__(
        self,
        records: Sequence[Record],
        *,
        backend_class: str,
        backend_name: str,
        default_shots: int | None,
        strict: bool = True,
    ):
        """Replay ``records`` in order; with ``strict``, also check that each circuit matches the recorded one.

        ``backend_class`` and ``backend_name`` only go into this backend's name.
        ``default_shots`` is the recorded backend's ``shots`` option, used when
        ``run_async`` is called with ``shots=None``.
        """
        super().__init__(
            name=f"ReplayBackend for {backend_name} of type {backend_class}", options={"shots": default_shots}
        )
        self.records = list(records)
        self.strict = strict
        self._backend_class = backend_class
        self._backend_name = backend_name
        self._default_shots = default_shots
        self._cursor = 0

    @property
    @override
    def max_circuits(self) -> int | None:
        """Largest number of circuits in any recorded call, or ``None`` if there are no records."""
        return max((len(record.circuits) for record in self.records), default=None)

    def __len__(self) -> int:
        """Return the total number of records."""
        return len(self.records)

    @property
    def remaining(self) -> int:
        """Number of records not replayed yet."""
        return len(self.records) - self._cursor

    def reset(self) -> None:
        """Rewind to the first record and restore the initial options, so the recording can be replayed again."""
        self._cursor = 0
        self._options = {"shots": self._default_shots}

    def to_file(self, fname: str | os.PathLike[str]) -> None:
        """Write the recording to ``fname`` as JSON, gzipped if the name ends in ``.gz``.

        Metadata values that are not JSON-serializable are left out of the file,
        with a warning; this recording in memory keeps them.

        The file has one entry per recorded ``run_async`` call, in order. A failed
        job has no ``counts`` or ``metadata``, and an incomplete record (see
        :class:`BackendRecorder`) has no ``status`` either::

            {
              "format_version": 1,
              "qrisp_version": "0.10.0",
              "created": "2026-11-17T09:57:11Z",
              "backend": {"class": "IQMBackend", "name": "IQM-emerald", "default_shots": 1000},
              "records": [
                {"status": "DONE", "shots": 1000,
                 "circuits": [{"fingerprint": "sha256:bbb18600...", "num_clbits": 2}],
                 "counts": [{"00": 479, "11": 521}],
                 "metadata": {"job_id": "..."}},
                {"status": "ERROR", "shots": 1000,
                 "circuits": [{"fingerprint": "sha256:5f0c2e91...", "num_clbits": 2}]},
                {"incomplete": true, "shots": 1000,
                 "circuits": [{"fingerprint": "sha256:0d4a77e3...", "num_clbits": 2}]}
              ]
            }

        Raises
        ------
        TypeError
            If the recording cannot be saved, e.g. because a backend returned
            counts with keys that are not strings or values that are not
            JSON-serializable. An existing file at ``fname`` is then left
            unchanged.

        """
        fname = os.fspath(fname)
        # Serialize before opening: opening for writing empties an existing file.
        try:
            records_json = []
            dropped_keys = set()
            for record in self.records:
                record_json, dropped = _record_to_json(record)
                records_json.append(record_json)
                dropped_keys.update(dropped)
            payload = {
                "format_version": FORMAT_VERSION,
                "qrisp_version": qrisp.__version__,
                "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "backend": {
                    "class": self._backend_class,
                    "name": self._backend_name,
                    "default_shots": self._default_shots,
                },
                "records": records_json,
            }
            text = json.dumps(payload)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"The recording could not be saved to {fname!r}, which was left unchanged: {error}"
            ) from error
        if fname.endswith(".gz"):
            with gzip.open(fname, "wt", encoding="utf-8") as f:
                f.write(text)
        else:
            with open(fname, "w", encoding="utf-8") as f:
                f.write(text)
        if dropped_keys:
            warnings.warn(
                f"Metadata entries {sorted(dropped_keys)} would not load back unchanged from JSON and were left "
                "out of the file.",
                stacklevel=2,
            )

    @classmethod
    def from_file(cls, fname: str | os.PathLike[str], strict: bool = True) -> "ReplayBackend":
        """Load a recording written by :meth:`to_file`, gunzipping it if the name ends in ``.gz``.

        Raises
        ------
        ValueError
            If the file has an unknown ``format_version`` or a record with a non-final status.

        """
        fname = os.fspath(fname)
        if fname.endswith(".gz"):
            with gzip.open(fname, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            with open(fname, encoding="utf-8") as f:
                data = json.load(f)
        if data["format_version"] != FORMAT_VERSION:
            raise ValueError(f"Unsupported recording: unexpected format version {data['format_version']!r}.")
        backend = data["backend"]
        records = [_record_from_json(record) for record in data["records"]]
        return cls(
            records,
            backend_class=backend["class"],
            backend_name=backend["name"],
            default_shots=backend["default_shots"],
            strict=strict,
        )

    @override
    def run_async(
        self,
        circuits: QuantumCircuit | Sequence[QuantumCircuit],
        shots: SupportsIndex | Iterable[SupportsIndex] | None = None,
        **kwargs: Any,
    ) -> Job:
        """Return the next record as an already finished job.

        Vendor-specific keyword arguments of the recorded backend (e.g. IQM's
        ``use_timeslot``) are accepted and ignored, since the results come from
        the recording.

        ``shots`` is normalized as during recording: any integer or iterable
        of integers is compared as an ``int`` or a ``list[int]``, so a tuple or
        NumPy array matches a record made from a list.

        Raises
        ------
        TypeError
            If ``shots`` is a set or another unordered collection, or contains
            something other than integers.
        RecordingExhaustedError
            If every record has been replayed; call :meth:`reset` to replay again.
        RecordingMismatchError
            If the call does not match the recorded call at this position.

        """
        if self.remaining == 0:
            raise RecordingExhaustedError(f"All {len(self)} records have been replayed; call reset() to replay again.")
        record = self.records[self._cursor]
        circuit_seq = [circuits] if isinstance(circuits, QuantumCircuit) else circuits
        shots = _normalize_shots(shots)
        resolved_shots = self.options.get("shots") if shots is None else shots
        mismatch = self._mismatch(record, circuit_seq, resolved_shots)
        if mismatch is not None:
            raise RecordingMismatchError(f"Record {self._cursor}: {mismatch} {_MISMATCH_HINT}")
        self._cursor += 1
        return ReplayJob(self, record)

    def _mismatch(
        self, record: Record, circuit_seq: Sequence[QuantumCircuit], shots: int | list[int] | None
    ) -> str | None:
        """Describe how the call differs from ``record``, or return ``None`` if it matches."""
        if len(circuit_seq) != len(record.circuits):
            return f"{len(record.circuits)} circuit(s) were recorded, but {len(circuit_seq)} were submitted."
        if shots != record.shots:
            return f"recorded with shots={record.shots}, replayed with {shots}."
        for i, (qc, info) in enumerate(zip(circuit_seq, record.circuits)):
            if len(qc.clbits) != info.num_clbits:
                return f"circuit {i} has {info.num_clbits} clbit(s) recorded, {len(qc.clbits)} submitted."
            if self.strict and circuit_fingerprint(qc) != info.fingerprint:
                return f"circuit {i} differs from the recorded one."
        return None
