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

"""The context manager that records the jobs a backend runs."""

import warnings
from collections.abc import Callable, Iterable, Sequence
from types import TracebackType
from typing import Any, SupportsIndex

from qrisp.circuit.quantum_circuit import QuantumCircuit
from qrisp.interface.backend import Backend
from qrisp.interface.job import JOB_FINAL_STATES, Job
from qrisp.interface.recording.records import CircuitInfo, PendingRecord, Record, _normalize_shots
from qrisp.interface.recording.replay import ReplayBackend


class BackendRecorder:
    """Context manager that records every ``run_async`` call a backend answers.

    Hardware runs are expensive, and each one draws new shot noise. Recording a
    run once lets variants of the experiment's classical side, such as the
    decoder, post-selection or the estimator, be compared on the exact same
    device data, without running on the device again.

    On enter, a wrapper is put over ``backend.run_async`` on the instance; on
    exit it is removed, also when the ``with`` block raises. The experiment
    keeps using the backend object itself, so calls through :meth:`Backend.run`,
    ``BatchedBackend``, vendor methods and code that captured the backend
    earlier are all recorded, and the backend's class needs no changes.

    There is one record per ``run_async`` call, in submission order. It keeps
    the fingerprint and clbit count of each circuit, the resolved shots (see
    the note on shot types below), the
    final job status, and the counts and metadata of the result. Jobs that
    ended in ``ERROR`` or ``CANCELLED`` are recorded too. Of the backend
    itself, only its class name, its name and its ``shots`` option at the
    start of the ``with`` block are kept. The replay backend has no other
    options, so an experiment that calls ``update_options`` with any other
    key fails on replay with :exc:`AttributeError`.

    After the ``with`` block, an :attr:`recording` is created.
    :attr:`recording` is a :class:`ReplayBackend` that replays the recorded calls.

    Notes
    -----
    - The recording reproduces only the results of ``run_async``, not the
      backend's hardware properties, its options other than ``shots``, or
      methods specific to its class; see :class:`ReplayBackend`. An experiment
      whose logic or submitted circuits depend on these cannot be replayed.
    - Replay is only meaningful while the submitted circuits do not depend on
      the setting being changed, as with a VQE run using another optimizer.
    - Backends return counts, not individual shots. Results summed over all
      shots replay identically; results compared shot by shot only if both
      runs use ``backend_sampler(backend, seed=...)``.
    - If ``run_async`` itself raises, no job exists and nothing is recorded. An
      experiment that then retries a different call cannot be replayed.
    - A job whose result could not be collected on exit, because fetching it
      raised an unexpected error or the ``with`` block was stopped (e.g. by
      ``KeyboardInterrupt``) before it finished, is kept as an incomplete
      record, with a warning. Replaying it returns a job that stays ``RUNNING``
      and whose ``result()`` raises :class:`RecordingIncompleteError`.
    - Results are collected when the ``with`` block exits. If the experiment
      changes a result's counts in place inside the block, for example during
      post-selection, the record holds the changed counts. Changes made after
      the block do not affect the record.
    - Shots can be any integer or iterable of integers, such as a tuple or a
      NumPy array. They are passed to the backend and stored normalized, as an
      ``int`` or a new ``list[int]``, so the record does not necessarily keep
      the caller's type. Sets, or any other unordered collection, raise
      :exc:`TypeError`, since their order would decide which circuit gets
      which shot count.

    Examples
    --------
    >>> with BackendRecorder(backend) as recorder:
    ...     run_memory_experiment(backend)
    >>> rec = recorder.recording
    >>> rec.to_file("memory_d3.json.gz")

    Later, possibly on another machine:

    >>> rec = ReplayBackend.from_file("memory_d3.json.gz")
    >>> run_memory_experiment(rec, decoder="bposd")  # same shots as above

    An interrupt such as Ctrl-C still stops the program after the recording is
    built, so code after the ``with`` block does not run. To save what was
    recorded in that case too, save in a ``finally`` block:

    >>> recorder = BackendRecorder(backend)
    >>> try:
    ...     with recorder:
    ...         run_memory_experiment(backend)
    ... finally:
    ...     recorder.recording.to_file("memory_d3.json.gz")

    """

    _slots: list[PendingRecord]
    _default_shots: int | None
    _previous_run_async: Callable[..., Job]
    _recording: ReplayBackend
    _backend: Backend

    def __init__(self, backend: Backend):
        """Prepare to record ``backend``; nothing is patched until the ``with`` block is entered."""
        self._backend = backend

    @property
    def recording(self) -> ReplayBackend:
        """The recording made by the last ``with`` block.

        Raises
        ------
        RuntimeError
            If no ``with`` block on this recorder has exited yet.

        """
        if "_recording" not in vars(self):
            raise RuntimeError("The recording is available only after the `with` block has exited.")
        return self._recording

    def __enter__(self) -> "BackendRecorder":
        """Note the backend's default shot count, then patch ``backend.run_async`` to record calls."""
        backend = self._backend
        vars(self).pop("_recording", None)
        self._slots = []
        self._default_shots = backend.options.get("shots")
        # Something may already sit on the instance (a test mock, an outer recorder); __exit__ puts it back.
        if "run_async" in vars(backend):
            self._previous_run_async = vars(backend)["run_async"]
        # Picks defined instance run_async, or fall back to class's run_async.
        original_run_async = backend.run_async

        def recording_run(
            circuits: QuantumCircuit | Sequence[QuantumCircuit],
            shots: SupportsIndex | Iterable[SupportsIndex] | None = None,
            **kwargs: Any,
        ) -> Job:
            if not isinstance(circuits, QuantumCircuit):
                circuits = list(circuits)
            circuit_seq = [circuits] if isinstance(circuits, QuantumCircuit) else circuits
            circuit_infos = [CircuitInfo.from_circuit(qc) for qc in circuit_seq]
            shots = _normalize_shots(shots)

            # Vendor-specific keywords (e.g. IQM's use_timeslot) are passed through unchanged.
            job = original_run_async(circuits, shots, **kwargs)

            resolved_shots = backend.options.get("shots") if shots is None else shots
            self._slots.append(PendingRecord(resolved_shots, circuit_infos, job))
            return job

        backend.run_async = recording_run
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Remove the patch, then wait for every recorded job and build :attr:`recording`.

        A job whose result cannot be collected is kept as an incomplete record, so
        the records after it still replay in order.

        On an exit that stops the program rather than reporting an error
        (``KeyboardInterrupt``, ``SystemExit``, ``asyncio.CancelledError``),
        nothing is waited for: only jobs already known to be finished are
        collected, and the others are kept as incomplete records. The same
        happens when such an interrupt arrives while this method waits for a
        job; the interrupt is raised again once :attr:`recording` is built.
        """
        backend = self._backend
        # Unpatch before waiting, so the patch is already removed if the wait is interrupted.
        if "_previous_run_async" in vars(self):
            backend.run_async = self._previous_run_async
            del self._previous_run_async
        else:
            del backend.run_async

        stopping = exc_type is not None and not issubclass(exc_type, Exception)
        stopped_by = exc
        interrupt: BaseException | None = None
        records: list[Record] = []
        unfinished: list[int] = []
        collection_errors: list[tuple[int, Exception]] = []
        for index, slot in enumerate(self._slots):
            # last_known_status is cached, so checking it does not query the backend.
            if stopping and slot.job.last_known_status not in JOB_FINAL_STATES:
                records.append(slot.incomplete())
                unfinished.append(index)
                continue
            try:
                records.append(slot.collect())
            except Exception as error:
                records.append(slot.incomplete())
                collection_errors.append((index, error))
            except BaseException as error:
                # Interrupted while waiting here: stop waiting, as for an interrupt in the with block.
                records.append(slot.incomplete())
                unfinished.append(index)
                stopping = True
                stopped_by = interrupt = error

        self._recording = ReplayBackend(
            records,
            backend_class=type(backend).__name__,
            backend_name=backend.name,
            default_shots=self._default_shots,
        )
        if unfinished:
            warnings.warn(
                f"Recording stopped by {stopped_by!r}: records {unfinished} had not finished and are kept "
                "as incomplete records; replaying them raises RecordingIncompleteError.",
                stacklevel=2,
            )
        if collection_errors:
            first_index, first_error = collection_errors[0]
            warnings.warn(
                f"The results of records {[index for index, _ in collection_errors]} could not be collected and "
                "are kept as incomplete records; replaying them raises RecordingIncompleteError. "
                f"Record {first_index} failed with: {first_error!r}",
                stacklevel=2,
            )
        if interrupt is not None:
            raise interrupt
