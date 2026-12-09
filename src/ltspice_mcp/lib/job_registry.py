"""In-memory registry for experiment jobs.

Owns the ``jobs`` dict plus all disk-persistence coordination (record
writes, eviction, interrupted-job recovery). Split out of ``SessionState``
so the per-session container stays focused on simulator catalog, caches,
and configuration.

``SessionState`` delegates its job-facing API to this class; call sites
continue to use ``state.all_jobs``, ``state.add_experiment_job``, etc.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ltspice_mcp.errors import JobRecordUnreadableError
from ltspice_mcp.lib import progress
from ltspice_mcp.lib.background import BackgroundTasks
from ltspice_mcp.lib.experiment_types import OWNER_STOPPED, ExperimentJob
from ltspice_mcp.lib.job_lifecycle import LiveJob, WaitFor, finished
from ltspice_mcp.lib.job_types import NON_TERMINAL_LIVE_STATUSES, TERMINAL_STATUSES
from ltspice_mcp.lib.observability import emit_job_event

logger = logging.getLogger(__name__)


def _cases_finished(job: ExperimentJob) -> tuple[int, int, str]:
    """How many of a job's cases have finished, of how many, as a wait reports it."""
    counts = job.completeness
    return (
        counts.terminal,
        counts.expanded,
        f"Job {job.job_id}: {counts.terminal} of {counts.expanded} cases finished",
    )


# Maximum finished jobs to retain.
_MAX_FINISHED_JOBS = 200

# How long shutdown waits on one stage of cancels (see ``_issue_cancels``).
# Every such wait is on live work that may never end — a simulator process
# wedged past its kill, a task that swallows its cancellation — so an unbounded
# await would hold shutdown open indefinitely, and with it the job-persistence
# flush that follows.
_SHUTDOWN_CANCEL_TIMEOUT_S = 10.0


#: The jobs another process runs whose record the current call's last refresh
#: could not read, with why, by job id; None outside a call that records them
#: (:func:`recording_unread_records`).
_UNREAD_RECORDS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "_UNREAD_RECORDS", default=None
)


@contextlib.contextmanager
def recording_unread_records() -> Iterator[bool]:
    """Record, for the reply of the call inside, each job whose record its
    refresh could not read (:func:`unread_record_observations`).

    Yields True where this opened the record, False inside a record already
    open: the call that opened it states it, once.
    """
    if _UNREAD_RECORDS.get() is not None:
        yield False
        return
    token = _UNREAD_RECORDS.set({})
    try:
        yield True
    finally:
        _UNREAD_RECORDS.reset(token)


def unread_record_observations() -> list[dict[str, Any]]:
    """What the reply of the current call says of each job whose status it
    shows or reads by, as last read because the job's record could not be read
    at the call's last refresh of it. Empty where every refresh read it, and
    outside a call that records them.

    The one statement of a status that is not current, whichever reader
    resolved the job: every tool reply and Python API result states it from
    here (``tools._base.state_reading``, ``api._primitives``).
    """
    return [
        {
            "code": "job_record_unreadable",
            "kind": "coverage",
            "detail": (
                f"The record of job {job_id} could not be read now: {reason}. The "
                "status and runs shown are the last ones read; ask again for the "
                "current ones."
            ),
        }
        for job_id, reason in (_UNREAD_RECORDS.get() or {}).items()
    ]


def unread_record_statement() -> str | None:
    """:func:`unread_record_observations` as the words a refusal of the call
    ends with, or None."""
    details = [note["detail"] for note in unread_record_observations()]
    return " ".join(details) if details else None


def _last_read(job: ExperimentJob, exc: JobRecordUnreadableError) -> ExperimentJob:
    """``job`` as last read, marked with why its record could not be read now,
    and recorded for the current call's reply. A copy, so the registry keeps
    the job unmarked and the next read that succeeds replaces it."""
    unread = _UNREAD_RECORDS.get()
    if unread is not None:
        unread[job.job_id] = exc.reason
    return replace(job, record_unread=exc.reason)


def _read_again(job: ExperimentJob) -> None:
    """Forget, for the current call's reply, that ``job``'s record could not
    be read: a wait answers from its last read alone, so a refusal one of its
    earlier reads met says nothing of that answer. Only a wait calls this; a
    call that read part of its answer by the status last read keeps the
    statement, whatever a later refresh of the same job reads."""
    unread = _UNREAD_RECORDS.get()
    if unread is not None and job.record_unread is None:
        unread.pop(job.job_id, None)


def _discard_outcome(task: asyncio.Future[Any]) -> None:
    """Retrieve a finished cancel's result so asyncio does not log it unhandled."""
    with contextlib.suppress(BaseException):
        task.exception()


async def _issue_cancels(cancels: list[Awaitable[Any]]) -> None:
    """Run one shutdown stage's cancels: together, bounded, and isolated.

    Every cancel here waits on live work — a runner's kill of a simulator
    process, or a job's own task winding down — so any of them can hang or
    raise outright (a runner refuses when it no longer owns the job).
    Awaited one by one, the first such failure ends the whole shutdown: the
    stages after it are never reconciled, and neither is the persistence flush
    that would have recorded them. So every outcome is discarded rather than
    raised; what a failed cancel leaves behind is a job still in a live status,
    which the caller's own bookkeeping then finishes.

    Issued together so the timeout bounds the stage rather than each job: a
    per-job wait would multiply a client's shutdown grace by the number of live
    jobs, spending on cancels the time the flush needs.

    ``asyncio.wait`` and not ``wait_for``, because ``wait_for`` bounds only the
    cooperative case: on timeout it cancels its awaitable and then *awaits that
    cancellation*, so anything that declines to stop — the very case this bound
    exists for — hangs it as surely as a bare await. ``wait`` returns on the
    deadline regardless; the stragglers are asked to stop and left to it,
    because this process is exiting anyway and the flush is waiting.
    """
    if not cancels:
        return
    tasks = [asyncio.ensure_future(cancel) for cancel in cancels]
    for task in tasks:
        task.add_done_callback(_discard_outcome)
    _, pending = await asyncio.wait(tasks, timeout=_SHUTDOWN_CANCEL_TIMEOUT_S)
    for task in pending:
        task.cancel()


def _cancel_tasks(jobs: list[LiveJob]) -> list[Awaitable[Any]]:
    """Cancel each job's still-live coordinator; return the awaits for the bound above.

    Requesting cancellation is not the same as being stopped: a task that
    swallows ``CancelledError``, or is blocked inside a shielded section, keeps
    its await open for as long as it likes. Unbounded, that stalls shutdown
    exactly as a wedged runner cancel does — and the persistence flush is still
    behind it.
    """
    pending: list[Awaitable[Any]] = []
    for live in jobs:
        if (task := live.coordinator) is not None:
            task.cancel()
            pending.append(task)
    return pending


@dataclass
class JobRegistry:
    """Tracks all job kinds with optional disk persistence.

    Attributes:
        persist_enabled: When True, sidecar files are written alongside
            circuits and evictions delete them. When False, the registry
            behaves as a pure in-memory store.
        jobs: The single source of truth for every job this session knows.
        live: The jobs this process admitted, with what their waiters wait on.
            A live job's id always resolves to its live record in ``jobs``.
    """

    persist_enabled: bool
    working_dir: Path = field(default_factory=Path.cwd)
    jobs: dict[str, ExperimentJob] = field(default_factory=dict)
    live: dict[str, LiveJob] = field(default_factory=dict)
    observations: list[dict] = field(default_factory=list)
    _loaded_circuits: set[Path] = field(default_factory=set, repr=False)
    """Resolved circuit paths whose persisted jobs have been loaded this session."""
    _pending_persist: BackgroundTasks = field(default_factory=BackgroundTasks, repr=False)
    """In-flight persistence writes, keyed by job id; drained on shutdown."""
    _persist_locks: dict[str, asyncio.Lock] = field(default_factory=dict, repr=False)
    """Per-job-id locks serialising successive writes.

    Eviction removes a lock only after earlier writes and the persisted-record
    deletion have completed. Removing it inside a write would let a new writer
    allocate a second lock while the old one is still held.
    """

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def add_experiment_job(
        self,
        job: ExperimentJob,
        *,
        already_persisted: bool = False,
    ) -> None:
        """Register an experiment after its durable receipt barrier."""
        self.jobs[job.job_id] = job
        self._evict_finished()
        if not already_persisted:
            self.persist_job(job)
        emit_job_event("submitted", job, total_cases=job.completeness.expanded)

    def reserve(self, job: ExperimentJob) -> LiveJob:
        """Make ``job`` one this session runs, and the one its id resolves to.

        Called before the job's record or request index is written, so any
        reader that finds the id on disk from then on, a replay above all, gets
        this record and can wait on its live job rather than on a copy nothing
        signals. ``add_experiment_job`` completes the registration. Reserving a
        job already reserved returns its live job; reserving another record
        under the same id (a recovery attempt taking over) replaces it.
        """
        live = self.live.get(job.job_id)
        if live is None or live.job is not job:
            live = LiveJob(job)
            self.live[job.job_id] = live
        self.jobs[job.job_id] = job
        return live

    def owns(self, job: ExperimentJob) -> bool:
        """Whether this session runs ``job``: it admitted the job, so its live
        job is here (``reserve``).

        The one answer to "is this job ours?". A pid never answers it: a record
        a dead server left can carry this process's pid once the pid is reused,
        quickly on Windows, another session of this process (an ``Api`` opened
        after another closed) runs nothing the first admitted, and a record
        read back from the store is never one this session can wait on, cancel
        or resume without a token, or settle at shutdown.
        """
        return job.job_id in self.live

    def release(self, job: ExperimentJob) -> None:
        """Withdraw a reservation whose record was never written."""
        live = self.live.get(job.job_id)
        if live is not None and live.job is job:
            del self.live[job.job_id]
        if self.jobs.get(job.job_id) is job:
            del self.jobs[job.job_id]

    def _evict_finished(self) -> None:
        """Evict the oldest terminal jobs once the registry is over the limit.

        When persistence is enabled, the on-disk record is deleted alongside
        the in-memory entry so the two never drift. Async deletion drains
        earlier writes before it drops the per-job lock.
        """
        done = [(jid, j) for jid, j in self.jobs.items() if j.status in TERMINAL_STATUSES]
        overflow = len(done) - _MAX_FINISHED_JOBS
        if overflow <= 0:
            return
        done.sort(key=lambda pair: getattr(pair[1], "started_at", None) or 0)
        for jid, j in done[:overflow]:
            del self.jobs[jid]
            self.live.pop(jid, None)
            self._delete_persisted(j)

    # ------------------------------------------------------------------
    # Lookup — the one route from a job id to a job
    # ------------------------------------------------------------------

    @staticmethod
    def _on_event_loop() -> bool:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return False
        return True

    def _adopt(self, job: ExperimentJob) -> ExperimentJob:
        """Take a freshly-read record into the registry, if this caller may.

        Registry mutations are loop-only, the same contract that governs the
        cached editors (see ``tools/_base.py``): a worker thread swapping an
        entry could race a loop-side transition on the same job. So an off-loop
        caller — a resource read — gets the record it just read as a
        read-only view and the registry is left untouched; the next on-loop
        resolution adopts it. This is the ONLY place that decides between the
        two, so no caller can quietly pick the other answer.

        A record the store had to reconcile (its owner died mid-run) is written
        back, because the reconciliation is a fact about the job that nothing
        else will persist.

        A job this process runs (``owns``) is answered by its live job: a read
        that started before the job was reserved and returned after it brings
        back a record nothing here updates, and must not replace the job.
        """
        if not self._on_event_loop():
            return job
        live = self.live.get(job.job_id)
        if live is not None:
            return live.job
        self.jobs[job.job_id] = job
        if job.restart_reconciled:
            self.persist_job(job)
        return job

    def adopt(self, job: ExperimentJob) -> ExperimentJob:
        """Take in a record no store read returns: a recovery journal's copy of
        an attempt whose record is not written yet, or any record while
        persistence is off. Adopted as a store read is (``_adopt``), so the id
        resolves from then on and a job this process runs keeps its live job.
        """
        return self._adopt(job)

    def _load_from_store(self, job_id: str) -> ExperimentJob | None:
        """Blocking read of one experiment record from this session's store."""
        if not self.persist_enabled:
            return None
        from ltspice_mcp.lib import experiment_store

        return experiment_store.load_job(job_id, self.working_dir)  # noqa: TID251 - the registry reads job records

    def get_or_load(self, job_id: str) -> ExperimentJob | None:
        """A job by id: in memory, else from the store. None if there is none.

        The single discovery route. Everything that resolves an id — the tools,
        the resources, the Python API — comes through here, so "the registry
        did not have it" and "the store did not have it either" are one answer
        rather than a sequence of fallbacks each caller re-assembles.

        Raises ``ValueError`` for an id that could never name a record.
        """
        job = self.jobs.get(job_id)
        if job is not None:
            return job
        from ltspice_mcp.lib.store import validate_job_id

        validate_job_id(job_id)
        loaded = self._load_from_store(job_id)
        return self._adopt(loaded) if loaded is not None else None

    async def get_or_load_async(self, job_id: str) -> ExperimentJob | None:
        """Loop-safe ``get_or_load``: offload the store read, adopt on the loop."""
        job = self.jobs.get(job_id)
        if job is not None:
            return job
        from ltspice_mcp.lib.store import validate_job_id

        validate_job_id(job_id)
        loaded = await asyncio.to_thread(self._load_from_store, job_id)
        return self._adopt(loaded) if loaded is not None else None

    def _load_foreign_job_sync(self, job: ExperimentJob) -> ExperimentJob | None:
        """Blocking store read for refreshing one foreign-owned job."""
        from ltspice_mcp.lib import experiment_store

        return experiment_store.load_job_from_path(job.store_path, self.working_dir)  # noqa: TID251 - the registry reads job records

    def _needs_refresh(self, job: ExperimentJob) -> bool:
        """Whether ``job`` is a live job another process runs, whose record
        only that process updates: never with persistence off.

        A job last read as finished is not re-read, so a reader never states
        its status as the last one read: its owner writes nothing to the record
        after a finished status, so the status read is the current one."""
        return (
            self.persist_enabled
            and not self.owns(job)
            and job.status in NON_TERMINAL_LIVE_STATUSES
        )

    def refresh_foreign_job(self, job: ExperimentJob) -> ExperimentJob:
        """Re-read a parallel session's live job from its sidecar.

        A job loaded while its owning process was alive sits in this
        registry as running/queued, but only the owner updates it — nothing
        in this process would ever see it finish. Re-reading the sidecar at
        resolution time picks up the owner's latest persisted state
        (including the interrupted translation once the owner has died).
        Own jobs (``owns``), terminal jobs, and persistence-off sessions return
        unchanged. When the record is there and cannot be read now, the answer
        is a copy of the job as last read, marked ``record_unread`` with why
        and recorded for the call's reply (:func:`unread_record_observations`),
        so no reply passes the old status off as current.
        """
        if not self._needs_refresh(job):
            return job
        try:
            fresh = self._load_foreign_job_sync(job)
        except JobRecordUnreadableError as e:
            return _last_read(job, e)
        except Exception as e:
            logger.debug("refresh_foreign_job %s: %s", job.job_id, e)
            return job
        if fresh is None:
            return job
        return self._adopt(fresh)

    async def refresh_foreign_job_async(self, job: ExperimentJob) -> ExperimentJob:
        """Loop-safe ``refresh_foreign_job``: offload the sidecar re-read.

        Same contract as the sync version, but the single-file ``load_job``
        read runs in a worker thread so a wedged filesystem can't freeze the
        loop. The guard (no IO for own/terminal jobs) and the registry swap
        both stay on the loop; only the foreign non-terminal case does IO.
        """
        if not self._needs_refresh(job):
            return job
        try:
            fresh = await asyncio.to_thread(self._load_foreign_job_sync, job)
        except JobRecordUnreadableError as e:
            return _last_read(job, e)
        except Exception as e:
            logger.debug("refresh_foreign_job %s: %s", job.job_id, e)
            return job
        if fresh is None:
            return job
        # On the loop here (awaited from a handler), so ``_adopt`` swaps it in.
        return self._adopt(fresh)

    async def _wait_for_foreign(
        self, job: ExperimentJob, timeout_s: float, wait_for: WaitFor
    ) -> tuple[ExperimentJob, bool]:
        """Re-read another process's job until it is finished or time runs out.

        Nothing in this process is told when another process's job moves, so
        the record is re-read every ``FOREIGN_RECORD_POLL_S``. Returns the
        latest view and whether the wait ran out first.
        """
        from ltspice_mcp.lib import experiment_store

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        current = job
        while True:
            current = await self.refresh_foreign_job_async(current)
            _read_again(current)
            if finished(current, wait_for):
                return current, False
            remaining = deadline - loop.time()
            if remaining <= 0:
                return current, True
            await asyncio.sleep(min(experiment_store.FOREIGN_RECORD_POLL_S, remaining))

    async def wait(
        self, job: ExperimentJob, timeout_s: float, *, wait_for: WaitFor = "all"
    ) -> tuple[ExperimentJob, bool]:
        """Wait for a job to finish, or its runs to; the latest view, and whether time ran out.

        One answer for every caller, chosen by who can change the job: this
        process's live job is waited on; any other job is re-read from its
        record, which the store reconciles once its owner is gone. Without
        persistence there is no record, so nothing will change it here and it
        answers at once, not timed out (``wait_cannot_end``). A job whose
        record already says it is done (``finished``) answers at once, live or
        not, so this wait and every reader of the record agree on when the runs
        are done.

        A caller who asked for progress is told how many of the job's cases
        have finished as that count grows (``progress.watch``), read from the
        registry's own view of the job: the live job, or the record last re-read.
        """

        def cases_finished() -> tuple[int, int, str]:
            return _cases_finished(self.jobs.get(job.job_id, job))

        if self.wait_cannot_end(job, wait_for):
            # Time did not run out: no wait here could see the job change.
            return job, False
        live = self.live.get(job.job_id)
        if live is not None:
            if finished(live.job, wait_for):
                return live.job, False
            done = await progress.watch(live.wait(timeout_s, wait_for=wait_for), cases_finished)
            return live.job, not done
        if finished(job, wait_for):
            return job, False
        return await progress.watch(
            self._wait_for_foreign(job, timeout_s, wait_for), cases_finished
        )

    def wait_cannot_end(self, job: ExperimentJob, wait_for: WaitFor = "all") -> bool:
        """Whether no wait in this session can see ``job`` finish, or its runs
        with ``wait_for="runs"``: it is not finished, this session does not run
        it, and job records are not kept (persistence off), so there is no
        record to re-read for a process that might.

        ``wait`` then answers at once and not as a timeout, and the reply that
        reports the wait says why, so a caller that waits until the job ends
        stops instead of asking again for ever.
        """
        return (
            not self.persist_enabled
            and job.job_id not in self.live
            and not finished(job, wait_for)
        )

    def refreshed_jobs(self) -> list[ExperimentJob]:
        """Snapshot of every job, with parallel sessions' live jobs re-read.

        The listing surfaces (``check_job`` with no id, the results resource)
        call this so a foreign job doesn't show "running" forever after its
        owner finished it. Own and terminal jobs pass through unchanged.
        """
        return [self.refresh_foreign_job(job) for job in list(self.jobs.values())]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def persist_job(self, job: ExperimentJob) -> None:
        """Write a job's current state to its per-circuit sidecar file.

        When called from an asyncio event loop, the file IO is scheduled on
        a worker thread so the loop doesn't stall on slow filesystems (WSL
        cross-filesystem, network mounts). Successive writes for the same
        ``job_id`` are serialised through ``_persist_locks`` so on-disk
        order matches call order — a "completed" write after "running"
        always wins.
        """
        if not self.persist_enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Not in an event loop (tests, CLI usage) — write synchronously.
            self._persist_sync(job)
            return
        self._pending_persist.spawn(self._persist_async(job), key=job.job_id, loop=loop)

    async def persist_strict(self, job: ExperimentJob) -> None:
        """Await an ordered durable checkpoint and propagate storage failures."""
        if not self.persist_enabled:
            raise RuntimeError("Recovery requires durable job persistence")
        # Queue this writer in the same event-loop order as persist_job. Taking
        # its lock inline could overtake an older task that has not run yet.
        task = self._pending_persist.spawn(self._persist_async(job, strict=True), key=job.job_id)
        await self._await_persistence(task)

    @staticmethod
    async def _await_persistence(task: asyncio.Future[None]) -> None:
        """Finish a write before honoring cancellation, including repeated requests.

        A write handed to a thread runs to its end whatever its waiter does, so
        a waiter that left early would release the per-job lock while the write
        still runs, and a later write of the job could reach the disk first.
        Holding a cancel back is bounded by the write itself, which needs only
        a thread of the default pool; no thread of that pool hands the loop a
        coroutine and waits for it (``tests/test_loop_waits.py`` lists the
        threads that do). A waiter that must not wait for
        the write, such as a launch whose job was stopped, races this wait
        against the stop instead of cancelling it
        (``ExperimentRunner._record_launch``).
        """
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        # A strict storage failure still propagates if its caller was cancelled.
        task.result()
        if cancelled:
            raise asyncio.CancelledError

    async def _persist_async(self, job: ExperimentJob, *, strict: bool = False) -> None:
        """Order writes per job; strict checkpoints propagate storage failures."""
        lock = self._persist_locks.get(job.job_id)
        if lock is None:
            lock = self._persist_locks.setdefault(job.job_id, asyncio.Lock())
        async with lock:
            if strict:
                from ltspice_mcp.lib import experiment_store

                # A launch checkpoint cannot retry a storage error as though
                # it were executor teardown, or hide a failed write.
                # Keep the executor future itself: cancelling coroutine tasks
                # during shutdown must not detach the write from its lock.
                context = contextvars.copy_context()

                def persist() -> None:
                    context.run(experiment_store.save_job, job)

                write = asyncio.get_running_loop().run_in_executor(None, persist)
                await self._await_persistence(write)
            else:
                await self._offload_persistence(self._persist_sync, job)

    async def _offload_persistence(
        self, fn: Callable[[ExperimentJob], None], job: ExperimentJob
    ) -> None:
        """Run one blocking persistence step off-loop, surviving teardown.

        During interpreter teardown the default executor is gone and
        ``asyncio.to_thread`` raises "cannot schedule new futures after
        shutdown" — as an unretrieved task exception it printed a scary
        irrelevant traceback while the write it carried was silently lost
        (observed live: a ``wait=False`` script exiting while its job
        settled). Blocking is fine during teardown; run synchronously.
        Shared by the write and delete halves — a lost delete resurrects a
        stale sidecar as a job on the next preload.
        """
        try:
            await asyncio.to_thread(fn, job)
        except RuntimeError:
            fn(job)

    def _persist_sync(self, job: ExperimentJob) -> None:
        try:
            from ltspice_mcp.lib import experiment_store

            if job.recovery is not None and job.restart_reconciled:
                from ltspice_mcp.lib.experiment_resume import persist_reconciled
                from ltspice_mcp.lib.store import Store

                persist_reconciled(job, Store(self.working_dir))
            else:
                experiment_store.save_job(job)
        except Exception as e:
            # Persistence failures must never break simulation flow.
            logger.warning("Failed to persist job %s: %s", job.job_id, e)

    def _delete_persisted(self, job: ExperimentJob) -> None:
        """Remove a job's on-disk record (used on eviction)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._delete_persisted_sync(job)
            self._persist_locks.pop(job.job_id, None)
            return
        self._pending_persist.spawn(self._delete_persisted_async(job), key=job.job_id, loop=loop)

    async def _delete_persisted_async(self, job: ExperimentJob) -> None:
        """Delete only after earlier writes for the same job have drained."""
        lock = self._persist_locks.get(job.job_id)
        if lock is None:
            lock = self._persist_locks.setdefault(job.job_id, asyncio.Lock())
        try:
            async with lock:
                await self._offload_persistence(self._delete_persisted_sync, job)
        finally:
            self._persist_locks.pop(job.job_id, None)

    def _delete_persisted_sync(self, job: ExperimentJob) -> None:
        """Blocking deletion half, including dependent immutable result sets."""
        try:
            from ltspice_mcp.lib import experiment_store

            experiment_store.guard_recovery_retention(job, self.working_dir)
            if self.persist_enabled:
                experiment_store.delete_job(job, self.working_dir)
            from ltspice_mcp.lib import result_store

            result_store.invalidate_for_job(self.working_dir, job.job_id)
        except Exception as e:
            logger.debug("Failed to delete persisted job %s: %s", job.job_id, e)

    # ------------------------------------------------------------------
    # Recovery
    # ------------------------------------------------------------------

    def _claim_circuit_load(self, circuit_path: Path) -> Path | None:
        """Resolve + dedup a circuit for a one-shot load; None if nothing to do.

        Adds to ``_loaded_circuits`` BEFORE the read so a concurrent dispatch
        for the same circuit skips it (benign: the second caller proceeds
        without the jobs for the brief read window, then sees them applied).
        """
        if not self.persist_enabled:
            return None
        try:
            resolved = circuit_path.resolve()
        except OSError:
            return None
        if resolved in self._loaded_circuits:
            return None
        self._loaded_circuits.add(resolved)
        return resolved

    def _read_persisted_jobs(
        self,
        resolved: Path,
    ) -> tuple[list, list, list] | None:
        """File-read half of the load — offloadable (touches no registry state).

        A record that cannot be read now is not loaded, and the circuit's claim
        is given back (``_apply_read``), so a later call loads the circuit
        again rather than leaving that job out of every listing of the
        registry for the rest of the session.
        """
        try:
            from ltspice_mcp.lib import experiment_store

            jobs, observations, unreadable = experiment_store.load_jobs_for_circuit(
                resolved, self.working_dir
            )
            return jobs, observations, unreadable
        except Exception as e:
            logger.warning("Failed to load persisted jobs for %s: %s", resolved, e)
            return None

    def ensure_loaded_for(self, circuit_path: Path) -> None:
        """Load any persisted jobs for this circuit into memory, once per session.

        No-op when persistence is disabled, the path is not a circuit file,
        or the store holds no record naming it. Jobs in non-terminal states
        at load time are marked ``interrupted`` (their owning server is gone).

        Synchronous — for off-loop callers. On the event loop use ``ensure_loaded_for_async`` so the store read (a glob +
        JSON reads that stalls the whole loop on a wedged ``/mnt/c``) is offloaded.
        """
        resolved = self._claim_circuit_load(circuit_path)
        if resolved is None:
            return
        self._apply_read(resolved, self._read_persisted_jobs(resolved))

    async def ensure_loaded_for_async(self, circuit_path: Path) -> None:
        """Loop-safe ``ensure_loaded_for``: offload the read, apply on the loop.

        The store read runs in a worker thread (an unresponsive filesystem
        must not freeze the shared event loop — this runs on the common tool-
        dispatch path). The registry mutation stays on the loop, per the
        loop-only contract that also governs the cached editors.
        """
        resolved = self._claim_circuit_load(circuit_path)
        if resolved is None:
            return
        applied = False
        try:
            loaded = await asyncio.to_thread(self._read_persisted_jobs, resolved)
            self._apply_read(resolved, loaded)
            applied = True
        finally:
            # The claim goes in before the cancellable read; if that read is
            # cancelled (or the apply raises), release it so a later call
            # retries instead of deduping to a permanent no-op that would leave
            # an on-disk job unloadable. A failed read (loaded is None) keeps
            # the claim, matching the sync path.
            if not applied:
                self._loaded_circuits.discard(resolved)

    def _apply_read(self, resolved: Path, loaded: tuple[list, list, list] | None) -> None:
        """Apply a circuit's read; give its claim back when a record of it
        could not be read now, so the next call reads the circuit again."""
        if loaded is None:
            return
        jobs, observations, unreadable = loaded
        self._apply_loaded_jobs(jobs, observations)
        if unreadable:
            self._loaded_circuits.discard(resolved)

    def _apply_loaded_jobs(
        self,
        experiment_jobs: list[ExperimentJob],
        observations: list[dict],
    ) -> None:
        """Registry-mutation half of the load — loop-only (mutates ``self.jobs``)."""
        for experiment in experiment_jobs:
            if experiment.job_id in self.jobs:
                continue
            self.jobs[experiment.job_id] = experiment
            restarted = experiment.restart_reconciled
            if experiment.status == "interrupted" or restarted:
                emit_job_event(
                    "interrupted_recovered",
                    experiment,
                    recovered_as=experiment.status,
                )
            if restarted:
                self.persist_job(experiment)
        # A circuit is read again while one of its records cannot be read
        # (``_apply_read``), so an observation already held is not added twice.
        held = {(item.get("code"), item.get("detail")) for item in self.observations}
        for observation in observations:
            key = (observation.get("code"), observation.get("detail"))
            if key not in held:
                self.observations.append(observation)
                held.add(key)

    async def preload_recent(self, max_circuits: int = 10) -> int:
        """Eager-load persisted jobs for the ``max_circuits`` most recently
        touched circuits so first-tool-call latency doesn't spike.

        Returns the number of circuits actually loaded. No-op when
        persistence is disabled or ``max_circuits`` is 0. Circuits whose
        files have disappeared are pruned from the recent index as a
        side-effect. Failures for any one circuit are swallowed and logged
        — the lazy ``ensure_loaded_for`` path remains as a fallback.

        It runs on the event loop at startup, so the recent index and each
        circuit's records are read in worker threads
        (``ensure_loaded_for_async``); only the registry is updated on the
        loop. Subsequent loads of the same paths are no-ops (deduped via
        ``_loaded_circuits``).
        """
        if not self.persist_enabled or max_circuits <= 0:
            return 0
        try:
            from ltspice_mcp.lib import recent

            entries = (await asyncio.to_thread(recent.load, prune_missing=True))[:max_circuits]
        except Exception as e:
            logger.debug("preload_recent: failed to read recent index: %s", e)
            return 0

        loaded = 0
        for entry in entries:
            raw_path = entry.get("path")
            if not isinstance(raw_path, str):
                continue
            try:
                await self.ensure_loaded_for_async(Path(raw_path))
                loaded += 1
            except Exception as e:
                logger.debug("preload_recent: skipped %s: %s", raw_path, e)
        logger.debug("preload_recent: loaded %d circuit(s) from recent index", loaded)
        return loaded

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def drain_pending(self) -> None:
        """Wait for the persistence writes outstanding now to complete.

        Only those: at shutdown a coordinator that declined to stop could
        keep scheduling writes, and the flush must still end.
        """
        if pending := self._pending_persist.pending():
            await asyncio.gather(*pending, return_exceptions=True)

    def pending_writes(self, job_id: str | None = None) -> list[asyncio.Task[Any]]:
        """The unfinished record writes and deletions, or only ``job_id``'s."""
        return self._pending_persist.pending(job_id)

    async def cancel_running(self, runners, session_state) -> None:
        """Stop the jobs this session runs (``owns``) that are still live.

        The session running them is stopping, so each ends as it would had the
        process been killed and its record read back afterwards: settled by
        ``LiveJob.stop_for_owner``, ``interrupted`` while runs were left, with
        its unfinished cases failed with ``OWNER_STOPPED``, which a resume
        retries by default. Nobody asked to cancel them, so none ends
        ``cancelled``. A job is settled once, whether its coordinator settles
        it, this pass does, or both do because the coordinator's last write
        outlasted the bound.

        Runners' ``cancel`` APIs take a SessionState for historical reasons;
        the caller passes it through rather than the registry reaching back
        for a circular reference.
        """
        # Snapshot before iterating: the awaits below suspend this coroutine,
        # and a concurrent registration would change the dict under us —
        # "dictionary changed size during iteration".
        #
        # Only THIS session's jobs are stopped: another server's live job also
        # sits in the registry as running (loaded from its record with the
        # owner still alive) and must not be killed or relabeled by our
        # shutdown, whatever pid its record names.
        experiments = [job for job in self.jobs.values() if self.owns(job)]
        await _issue_cancels(
            [
                runner.cancel(experiment, reason=OWNER_STOPPED)
                for experiment in experiments
                if (runner := runners.get_experiment_runner_for(experiment)) is not None
            ]
        )
        # No record is kept of which cancels succeeded, because a cancel that
        # RETURNED already left its job terminal — every return path of the
        # coordinator's cancel is behind the job's done event, and only a
        # terminal transition sets that. So the status guard below is the whole
        # test: a job still non-terminal here is one whose cancel timed out,
        # raised, or never existed, and this pass is the last thing that can
        # write it a terminal status before the process exits. Skipping it would
        # persist a sidecar reading "running" under a pid that no longer exists.
        #
        # Its coordinator may have settled it already and be inside the write
        # that comes before its status changes: settling again changes nothing,
        # and gives the status the coordinator chose, with the runs as the stop
        # found them.
        for experiment in experiments:
            if experiment.status not in NON_TERMINAL_LIVE_STATUSES:
                continue
            # Still live, so still here: eviction takes only finished jobs.
            live = self.live[experiment.job_id]
            live.transition(live.stop_for_owner())
            self.persist_job(experiment)

        # A job that finished during the cancels may have been evicted since.
        await _issue_cancels(
            _cancel_tasks(
                [self.live[job.job_id] for job in experiments if job.job_id in self.live]
            )
        )
