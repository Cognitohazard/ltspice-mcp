"""Durable coordinator for expanded experiment cases."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import copy
import functools
import hashlib
import json
import logging
import secrets
import shutil
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from ltspice_mcp.errors import JobRecordUnreadableError, ResultError, SimulationError
from ltspice_mcp.lib import experiment_store, now, services
from ltspice_mcp.lib.background import BackgroundTasks
from ltspice_mcp.lib.controlled_ngspice import (
    controlled_ngspice,
    verify_execution_policy,
    verify_seeded_driver,
)
from ltspice_mcp.lib.deck_staging import sha256_file, verify_staged_manifest
from ltspice_mcp.lib.device_names import naming_disagreement
from ltspice_mcp.lib.encoding import job_reading_observations
from ltspice_mcp.lib.experiment_inputs import (
    capture_produced_artifacts,
    verify_case_inputs,
    verify_startup,
)
from ltspice_mcp.lib.experiment_types import (
    ACTIVE_CASE_STATUSES,
    OWNER_STOPPED,
    PARTIAL_RAW_KEY,
    TERMINAL_CASE_STATUSES,
    AnalysisStage,
    Completeness,
    ExperimentCase,
    ExperimentJob,
    OwnerStopped,
    SourceRecord,
    failure_row,
    sample_index,
)
from ltspice_mcp.lib.filelock import async_file_lock, file_lock
from ltspice_mcp.lib.job_lifecycle import (
    OWNER_STOPPED_CASE_ERROR,
    VALID_EXPERIMENT_TRANSITIONS,
    InvalidTransitionError,
    LiveJob,
    finished,
    stop_analysis_for_owner,
)
from ltspice_mcp.lib.job_types import TERMINAL_STATUSES
from ltspice_mcp.lib.log_conditions import decoded_run_diagnostics
from ltspice_mcp.lib.log_types import run_measurement_facts
from ltspice_mcp.lib.native_execution import prepare_native_cases
from ltspice_mcp.lib.ngspice_driver import validate_seed
from ltspice_mcp.lib.parser_service import raw_limits
from ltspice_mcp.lib.pdk_native import (
    ArtifactDigest,
    NativeCaseError,
    NativeLaunchPolicy,
    verify_launch,
)
from ltspice_mcp.lib.raw_parser import (
    OTHER_RAW_KINDS,
    PartialRawProgress,
    cut_partial_raw,
    other_raw_path,
    points_reached,
    raw_writer_command,
    read_partial_raw_progress,
    result_digest,
)
from ltspice_mcp.lib.recovery_records import LaunchIntent, RecoveryError
from ltspice_mcp.lib.redirect import same_location
from ltspice_mcp.lib.result_observations import (
    Observation,
    deck_observation_inputs,
    subcircuit_nodes_not_saved,
)
from ltspice_mcp.lib.run_end import (
    RAW_LEFT_HOLDS_KEY,
    RAW_LEFT_KEY,
    raw_left_evidence,
    write_run_end,  # noqa: TID251 - the coordinator records a run it read as produced
)
from ltspice_mcp.lib.runner_base import (
    DEFAULT_MAX_PARALLEL,
    NativeLaunchContext,
    NativePrelaunchRefused,
    RunnerBase,
    RunOutcome,
    discard_generated_netlist,
    inject_logopinfo,
    inject_ngspice_control_write,
)
from ltspice_mcp.lib.sheet_results import not_placed_for_owner_stop, place_job_beside_sheets
from ltspice_mcp.lib.simulator import (
    dialect_for_simulator_name,
    is_ngspice,
    raw_extension_for,
    run_ngbehavior,
    simulator_selector,
)
from ltspice_mcp.lib.simulator_build import (
    Producer,
    SimulatorExecutable,
    describe_executable,
    same_executable,
)
from ltspice_mcp.lib.store import Store, run_dir_in, run_filename_in, validate_job_id
from ltspice_mcp.lib.sweep_utils import generate_id

if TYPE_CHECKING:
    from ltspice_mcp.lib.decoded_log import DecodedLog
    from ltspice_mcp.state import SessionState

logger = logging.getLogger(__name__)

CANONICALIZER_VERSION = experiment_store.CANONICALIZER_VERSION
DEFAULT_KILL_GRACE_S = 10.0

#: How far past a case's own run timeout and kill grace spicelib's subprocess
#: bound is set. The coordinator's timer is the one that decides a timeout, and
#: it starts a little after the process does, so spicelib's must not fire
#: first: a run it ends reports exit code -2 as an ordinary failure rather
#: than as ``run_timeout``. What it is for is the case the coordinator could
#: not finish: after a token-scoped kill nobody confirmed (a WSL interop query
#: alone may take 45s), it ends the process spicelib holds a handle to, so a
#: retained permit comes back through the late-exit path.
SPICELIB_TIMEOUT_MARGIN_S = 60.0

#: Scoped kills made for one stopped case, and the pause between them, all
#: inside its kill grace. One scan can miss: spicelib returns from a launch
#: before its worker thread has spawned the simulator, so a stop landing in
#: that gap finds no process yet.
KILL_MAX_PASSES = 5
KILL_RESCAN_INTERVAL_S = 0.5

RunTimeoutSource = Literal["request", "server_default"]
#: Why the coordinator stopped a job's cases: an explicit cancel, the job
#: deadline, the run timeout, or the shutdown of the process running the job
#: (``OWNER_STOPPED``, the code a crash leaves too).
StopReason = Literal["cancelled", "job_deadline", "run_timeout"] | OwnerStopped
#: The reasons a whole job is stopped for; the run timeout stops one case.
JobStopReason = Literal["cancelled", "job_deadline"] | OwnerStopped

AnalysisCallback = Callable[[ExperimentJob], Awaitable[dict[str, Any]]]

#: Stages one submission's decks, inside the request gate. It returns the cases
#: and sources the job is built from, so a submission that turns out to be a
#: replay never runs it at all.
StageDecks = Callable[[], Awaitable["StagedDecks"]]

# How long a submission waits for the request gate. Longer than the file-lock
# default because the gate is now held across staging: a duplicate carrying the
# same request_id waits for the first submission's deck copies, and a large
# matrix takes longer to stage than an index write.
REQUEST_GATE_TIMEOUT_S = 300.0

# How each staging-time drift observation reads when it blocks a replay
# instead of annotating a fresh stage.
_DRIFT_REASONS = {
    "source_modified_after_staging": "content changed",
    "source_unavailable_after_staging": "no longer readable",
}

_T = TypeVar("_T")

#: The threads that launch a case (``_submit_case_under_cancel_gate``). The rule
#: for every thread that waits on the event loop: it is never a thread of the
#: loop's default pool, because the loop answers it with work that runs on that
#: pool, and a pool whose every thread waited so would never run that work. A
#: recoverable case's launch waits on the loop for its launch record, a write
#: that runs on the default pool (``JobRegistry.persist_strict``), so launches
#: run here. The loop never needs one of these threads to finish anything, so a
#: launch past this many waits for a thread and nothing waits for ever.
_LAUNCH_THREADS = concurrent.futures.ThreadPoolExecutor(thread_name_prefix="experiment-launch")


async def _in_launch_thread(work: Callable[..., _T], *args: Any, claim: threading.Lock) -> _T:
    """``work(*args)`` on one of ``_LAUNCH_THREADS``, awaited.

    The thread takes ``claim`` as it begins. Whoever takes it first instead has
    withdrawn work still queued for a thread: it never runs, and this task may
    be cancelled without losing sight of a thread.
    """

    def begin() -> _T:
        if not claim.acquire(blocking=False):
            raise concurrent.futures.CancelledError
        return work(*args)

    loop = asyncio.get_running_loop()
    # As ``asyncio.to_thread`` does, so the launch sees this request's context.
    context = contextvars.copy_context()
    return await loop.run_in_executor(_LAUNCH_THREADS, functools.partial(context.run, begin))


def _launch_stopped(exc: BaseException) -> bool:
    """Whether ``exc`` is a launch refused because its job was stopped while
    the launch was being recorded (``ExperimentRunner._record_launch``)."""
    cause = exc.__cause__ if isinstance(exc, NativePrelaunchRefused) else exc
    return isinstance(cause, RecoveryError) and cause.code == "recovery_launch_cancelled"


def _retrieve(task: asyncio.Task[Any]) -> None:
    """Mark a finished task's outcome read, for a write or a launch nobody
    awaits any more."""
    if not task.cancelled():
        task.exception()


def cancel_receipt_row(
    case: ExperimentCase,
    prior_status: str,
    final_status: str,
) -> dict[str, Any]:
    """One row of a cancel receipt: which case, what it was doing, where it ended.

    Both cancel routes report the same four keys — this coordinator when it
    owns the job, and ``jobs(cancel)`` when the owner is another live process
    and the durable marker is all this one can write. One shape is what the
    receipt schema in ``tools/jobs.py`` describes.
    """
    return {
        "case_id": case.case_id,
        "run_index": case.run_index,
        "prior_status": prior_status,
        "status": final_status,
    }


class IdempotencyConflictError(SimulationError):
    """A request id was reused for a different canonical payload."""

    code = "idempotency_conflict"
    takes_family_hint = False


def payload_conflict(request_id: str, job_id: str | None) -> IdempotencyConflictError:
    """The refusal of ``request_id`` reused for a different request: it names
    the job the id already made, which is read by its job_id, and how to run
    this request instead."""
    made = (
        f", and made experiment {job_id}: read that job by its job_id (jobs, "
        "analyze_results), or submit this request under a new request_id"
        if job_id
        else "; submit this request under a new request_id"
    )
    return IdempotencyConflictError(
        f"request_id {request_id!r} was already used for a different request payload{made}"
    )


def refuse_another_request(
    index: Mapping[str, Any], request_id: str, fingerprint: str, canonicalizer_version: int
) -> None:
    """Refuse when ``index``, the record of what ``request_id`` was first used
    for, is not this request: one canonicalized another way, or another payload.
    Both the tool's lookup before the request gate and the gate itself ask it."""
    indexed_version = index.get("canonicalizer_version")
    if indexed_version != canonicalizer_version:
        raise IdempotencyConflictError(
            f"request_id {request_id!r} was stored with canonicalizer "
            f"version {indexed_version!r}, not {canonicalizer_version}"
        )
    if index.get("fingerprint") != fingerprint:
        raise payload_conflict(request_id, index.get("job_id"))


async def resolve_recorded_job(state: SessionState, job_id: str) -> ExperimentJob | None:
    """The job a recorded submission names, found as every read of a job id
    finds it (``services.resolve_job_async``); None when no record answers.

    The one route a replay takes to its job, whichever lookup found the
    submission: the tool's before it stages, the request gate's, or the
    recovery journal's, which a repeated resume reads too. The registry hands
    back this process's live job when it runs one, writes back what the store
    reconciled when the record's owner exited, and re-reads a job another
    process runs. Nothing registers the job as a new submission.

    A record that is there and cannot be read now raises
    (``JobRecordUnreadableError``): the job exists, so the request is neither
    answered as unrecorded nor submitted again.
    """
    try:
        return await services.resolve_job_async(job_id, state)
    except JobRecordUnreadableError:
        raise
    except ResultError:  # an unknown job (JobNotFoundError) among them
        return None


def refuse_inconsistent_record(
    job: ExperimentJob, request_id: str, fingerprint: str, canonicalizer_version: int
) -> None:
    """Refuse when ``job``, the record the request index names, is not this
    request's record: the two disagree about what the request was. Both the
    tool's lookup before the request gate and the gate itself ask it."""
    if (
        job.request_id != request_id
        or job.fingerprint != fingerprint
        or job.canonicalizer_version != canonicalizer_version
    ):
        raise IdempotencyConflictError(
            f"request_id {request_id!r} points to an inconsistent coordinator record"
        )


class RequestGateBusy(SimulationError):
    """Another submission held this request id's gate for the whole wait.

    Distinct from a plain lock timeout because of what it says about the
    durable state: the holder is the submission that claims this id, so
    whether a job now exists under it is exactly what this process could not
    find out.
    """

    code = "request_gate_busy"
    takes_family_hint = False


class SubmissionCommitted(SimulationError):
    """The submission is durable, and something after the claim failed.

    The request index and the coordinator record are both on disk under this
    request_id before anything this wraps can go wrong. A caller told nothing
    started resubmits, typically under a fresh id, and the same experiment
    runs twice.
    """

    code = "submission_committed"
    takes_family_hint = False

    def __init__(
        self,
        request_id: str,
        cause: BaseException,
        *,
        receipt: ExperimentReceipt | None = None,
    ) -> None:
        self.receipt = receipt
        super().__init__(
            f"The submission for request_id {request_id!r} is recorded, but the "
            f"call could not be completed: {cause}. Ask again with the same "
            "request_id to read back what was committed."
        )


class ExperimentCancellationError(SimulationError):
    """An experiment could not be cancelled by this coordinator."""

    code = "cancel_failed"
    takes_family_hint = False


@contextlib.asynccontextmanager
async def request_gate(gate: Path, request_id: str) -> AsyncIterator[None]:
    """Hold one request id's gate, naming a wait that ran out for what it means.

    Only the acquisition is translated. A timeout raised by the work inside
    the gate is that work's own, and answering it with "another submission
    holds this id" would be a guess.
    """
    stack = contextlib.AsyncExitStack()
    try:
        await stack.enter_async_context(
            async_file_lock(gate, acquire_timeout=REQUEST_GATE_TIMEOUT_S)
        )
    except TimeoutError as exc:
        raise RequestGateBusy(
            f"request_id {request_id!r} is held by another submission that did not "
            f"finish within {REQUEST_GATE_TIMEOUT_S:.0f}s. Whatever it committed is "
            "recorded under that id: ask again with the same request_id to replay it."
        ) from exc
    async with stack:
        yield


class CancelNotAuthorized(ExperimentCancellationError):
    """The caller holds neither ownership of the job nor its control token.

    A refusal to cancel is told from every other cancellation failure by this
    type. Reading it out of the message ("not authorized") tied a wire code to
    a sentence, so rewording the refusal — or any other cancellation failure
    borrowing those words — silently reclassified it.
    """

    code = "cancel_not_authorized"


def canonical_fingerprint(request_model: Any) -> str:
    """Hash the normalized, explicit-default JSON representation of a request.

    Fields the model declares as PRESENTATION_FIELDS are excluded: they choose
    how the receipt is rendered or how long the call dwells, not what runs.
    The declaration is a pydantic exclude object, so it can reach nested
    sub-fields (execution.wait_s — the response dwell). Hashing them would
    make asking for the same experiment at a different verbosity or dwell an
    idempotency CONFLICT — refusing to hand back a receipt precisely when the
    caller wants to read more of it.
    """
    if hasattr(request_model, "model_dump"):
        payload_builder = getattr(request_model, "canonical_fingerprint_payload", None)
        if callable(payload_builder):
            payload = payload_builder()
        else:
            excluded = getattr(type(request_model), "PRESENTATION_FIELDS", None)
            if isinstance(excluded, set | frozenset):
                excluded = set(excluded)
            payload = request_model.model_dump(mode="json", exclude_unset=False, exclude=excluded)
    else:
        payload = request_model
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_replay_sources(job: ExperimentJob, request_id: str) -> None:
    """Refuse to replay a receipt whose source decks have changed since it ran.

    The canonical fingerprint hashes the request arguments only, so nothing in
    it moves when a circuit is edited underneath a reused request_id — the
    replay would hand back the earlier run's numbers as a confirmed success for
    a circuit that no longer exists.

    Staging already reports exactly this drift through
    ``verify_staged_manifest``; replay is simply the path that never stages, so
    the check is lifted onto it rather than restated. Comparing against the
    manifest the coordinator persisted is what keeps the replay cheap: it needs
    the stored record, not a second staging pass.

    A changed deck raises the conflict a changed payload already raises: both
    are one request_id reused for a different experiment.

    A live include is refused for the same reason a record with no digests is:
    its content was never hashed, so nothing here can show it still holds what
    it held. ``allow_live_includes`` already says in as many words that the job
    cannot prove what those files contained; a replay is that claim made a
    second time, on evidence that has aged. The cost is a re-run of a job that
    opted out of provenance, which is the direction every other case here
    fails.
    """
    for source in job.sources:
        if not any(entry.staged and not entry.live for entry in source.manifest):
            raise IdempotencyConflictError(
                f"request_id {request_id!r} points to experiment {job.job_id}, whose "
                f"record carries no source digest for circuit {source.circuit!r}; its "
                "results cannot be shown to describe the current deck. Submit under a "
                "new request_id to run it again."
            )
        # Ahead of the drift check below: this one reads the record in memory,
        # while that one re-hashes every staged byte. A replay this rejects is
        # rejected either way, so paying for the closure hash first would be
        # work spent on an answer already known.
        live = [str(entry.path) for entry in source.manifest if entry.live]
        if live:
            raise IdempotencyConflictError(
                f"request_id {request_id!r} already ran circuit {source.circuit!r} "
                f"against file(s) read in place {', '.join(live)} (a live include, "
                "or a data file named by an absolute path), whose content was never "
                "digested; this receipt cannot be shown to describe them now. Submit "
                "under a new request_id to run it again."
            )
        drift = [
            # Fail closed on a code the table does not know: an unnamed drift
            # kind still blocks the replay, worded by its code verbatim.
            f"{item['evidence']['path']} ({_DRIFT_REASONS.get(item['code'], item['code'])})"
            for item in verify_staged_manifest(source.manifest)
        ]
        if drift:
            raise IdempotencyConflictError(
                f"request_id {request_id!r} already ran circuit {source.circuit!r}, "
                f"whose sources have changed since: {', '.join(drift)}. Submit under a "
                "new request_id to run the updated circuit."
            )


def verify_replay(
    job: ExperimentJob,
    request_id: str,
    executable: SimulatorExecutable | None,
) -> None:
    """Refuse to replay a recorded job the request would not reproduce now.

    The fingerprint covers the request. This covers the server state a request
    does not name, and is the one check both replay routes run: the tool's
    lookup before the request gate, and the coordinator's under it.

    First the decks (``verify_replay_sources``). Then the simulator build:
    swap the executable for another build (or change which simulator is the
    default) and restart, and a reused request_id would hand back the earlier
    build's numbers as the answer for this one. So the program recorded at the
    job's submission is compared with ``executable``, the one this request
    would launch now, and a different build is the same conflict a changed deck
    is. It is checked beside the fingerprint rather than hashed into it: it is
    the server's state, not the caller's request, and folding it in would
    report a changed executable as "a different request payload". A record
    that names no executable fails closed, as a record with no source digests
    does.

    Blocking (the deck check re-hashes staged files): call off the loop.
    """
    verify_replay_sources(job, request_id)
    if same_executable(job.simulator_executable, executable):
        return
    raise IdempotencyConflictError(
        f"request_id {request_id!r} already ran experiment {job.job_id} on "
        f"{describe_executable(job.simulator_executable)}; this request would now run "
        f"on {describe_executable(executable)}. Its results cannot be shown to come from "
        "the current build. Submit under a new request_id to run it on the current "
        "executable; jobs(action='status', job_id=...) still reads the recorded job."
    )


async def already_staged() -> StagedDecks:
    """Stand-in for a staging pass that has run.

    An execution keeps its request for the life of the job, and a real staging
    closure captures the whole submission — the validated arguments, the
    resolved circuits, the lint findings. Swapping it out once the barrier has
    called it lets that scope go.
    """
    raise RuntimeError("This request's decks were staged already")


@dataclass(frozen=True)
class ExperimentRunRequest:
    """One submission's input to the experiment coordinator.

    ``stage`` produces the staged decks the job runs. It is a callable rather
    than the decks themselves because staging copies files and must happen
    inside the request gate, after the coordinator knows this submission is not
    a replay of one already recorded — a caller holding decks already passes
    ``lambda: StagedDecks(cases, sources)``.
    """

    state: SessionState
    request_id: str
    fingerprint: str
    simulator: str
    stage: StageDecks
    job_id: str | None = None
    #: The program this request's cases will launch, identified before the
    #: request gate. Recorded on a new job and compared against a recorded one.
    simulator_executable: SimulatorExecutable | None = None
    #: The spelling the request's decks were read with (``ExperimentJob.deck_names_xvii``).
    deck_names_xvii: bool | None = None
    declared: int | None = None
    canonicalizer_version: int = CANONICALIZER_VERSION
    max_parallel: int | None = None
    run_timeout_s: float | None = None
    job_deadline_s: float | None = None
    kill_grace_s: float = DEFAULT_KILL_GRACE_S
    analysis_request: dict[str, Any] | None = None
    analysis_callback: AnalysisCallback | None = None
    recoverable: bool = False
    simulator_seed: int | None = None
    #: Keep a stopped case's raw, cut to the points a full read reaches, for
    #: reads of the case to take. Never set on a recoverable request.
    keep_partial_raw: bool = False
    #: Copy each sheet's results beside it once the runs are done
    #: (``sheet_results.place_job_beside_sheets``). Never set on a recoverable
    #: request, whose resumed runs would finish without it.
    results_beside_sheet: bool = False
    #: Job-level observations the submission found before the request gate
    #: (``job_simulator.build_change``), which a new job starts with. A replay
    #: returns the recorded job and drops them.
    observations: tuple[dict[str, Any], ...] = ()


def effective_run_timeout(
    request: ExperimentRunRequest,
) -> tuple[float | None, RunTimeoutSource | None]:
    """The per-case run timeout a request runs under, and where it came from.

    The request's own ``run_timeout_s`` when it sets one, else the server's
    ``[simulation] run_timeout``, else none: by default a case runs until it
    ends or is cancelled. A timeout destroys the partial result, and the agent
    watching the job sees each case's progress, so the bound is the caller's
    choice rather than a server guess. The source is part of the answer because
    the remedy differs: a request can raise its own value, while the server's
    is the operator's.
    """
    if request.run_timeout_s is not None:
        return request.run_timeout_s, "request"
    if request.state.config.run_timeout is not None:
        return request.state.config.run_timeout, "server_default"
    return None, None


@dataclass(frozen=True)
class ExperimentReceipt:
    """Durable submission receipt returned only by submit/replay."""

    job: ExperimentJob
    replayed: bool
    control_token: str


@dataclass(frozen=True)
class StagedDecks:
    """What a staging pass produced: the cases to run and the decks they ran,
    and what the run's checks found of each circuit with no staged deck."""

    cases: list[ExperimentCase]
    sources: list[SourceRecord]
    unstaged_checks: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class AdmissionResult:
    job: ExperimentJob
    replayed: bool
    start: bool | None = None


@dataclass(frozen=True)
class _IndexLookup:
    """What the request index said: the job to replay, or that it named none."""

    existing: ExperimentJob | None
    dangling: bool


@dataclass
class _Execution:
    request: ExperimentRunRequest
    live: LiveJob
    semaphore: asyncio.Semaphore
    capacity: int
    # ``effective_run_timeout``, resolved once so the timer, the message and the
    # evidence of one job all report the same bound.
    run_timeout_s: float | None = None
    run_timeout_source: RunTimeoutSource | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    # Orders a worker thread's launch against a stop requested on the loop.
    # Held for two attribute writes at a time, never across a launch.
    launch_lock: threading.Lock = field(default_factory=threading.Lock)
    stop_reason: JobStopReason | None = None
    slots_held: set[str] = field(default_factory=set)
    retained_slots: set[str] = field(default_factory=set)
    futures: dict[str, asyncio.Future[RunOutcome]] = field(default_factory=dict)
    case_tasks: dict[str, asyncio.Task[None]] = field(default_factory=dict)
    deadline_task: asyncio.Task[None] | None = None
    external_cancel_task: asyncio.Task[None] | None = None
    case_event_count: int = 0
    # Which cases a cancel has already reported stopping, and what they were
    # doing when it claimed them. A launched case stays non-terminal until its
    # kill lands, so two cancels arriving in that window would each take their
    # own snapshot and each report the same transition.
    claimed_cancel_priors: dict[str, str] = field(default_factory=dict)
    persistence_error: Exception | None = None
    #: The build an earlier run on this job's executable reported, read on the
    #: loop as the job starts: the first evidence of which LTspice it is
    #: (``simulator_build.which_ltspice``).
    reported_build: str | None = None

    @property
    def job(self) -> ExperimentJob:
        """The record of the job this execution runs."""
        return self.live.job


class ExperimentRunner(RunnerBase):
    """Coordinates case submission, cancellation, completeness, and analysis."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        simulator_class: type,
        output_folder: Path,
        max_parallel: int = DEFAULT_MAX_PARALLEL,
    ):
        super().__init__(loop, simulator_class, output_folder, max_parallel)
        self._executions: dict[str, _Execution] = {}
        # Submission pipelines, and the follow-ups a job leaves behind once its
        # coordinator has finished (keyed by job id).
        self._background = BackgroundTasks()

    def has_active_work(self) -> bool:
        """Whether a submission pipeline or execution still owns live work."""
        return bool(self._background or self._executions)

    def background_pending(self, job_id: str | None = None) -> list[asyncio.Task[Any]]:
        """The tasks this runner started and has not finished, or only
        ``job_id``'s."""
        return self._background.pending(job_id)

    async def settled(self, job: ExperimentJob) -> None:
        """Wait until the work this runner started for ``job`` has finished.

        That is the job's coordinator, each launch whose thread has not
        returned, which a stop of the job does not end (``_launch``), and the
        follow-ups the coordinator leaves behind, such as recording a simulator
        that exited after its kill grace. Nothing
        outside the process is waited on: a simulator that has not exited is
        not this runner's work until its exit is reported.
        """
        await self._background.settled(job.job_id)

    def holds_execution(self, job_id: str) -> bool:
        """Whether this runner holds a live execution of ``job_id``: its
        coordinator, or simulators its stop could not confirm gone.

        Which runner to ask to stop a job, and whether a job is already being
        run here. Whether this process runs a job at all is the registry's
        answer (``JobRegistry.owns``), which this is never asked in place of.
        """
        return job_id in self._executions

    def submit(
        self,
        request: ExperimentRunRequest,
    ) -> asyncio.Future[ExperimentReceipt]:
        """Start the detached durable-submission pipeline and return its receipt future.

        Callers await the returned future through ``asyncio.shield``. Cancelling
        that dwell cannot cancel this detached pipeline or the durable job.
        """
        receipt_ready: asyncio.Future[ExperimentReceipt] = self.loop.create_future()
        self._background.spawn(self._submission_pipeline(request, receipt_ready), loop=self.loop)
        return receipt_ready

    def _validate_request(self, request: ExperimentRunRequest) -> None:
        """Check what can be checked before a single deck is copied."""
        if request.simulator_seed is not None:
            try:
                validate_seed(request.simulator_seed)
            except ValueError as exc:
                raise RecoveryError("recovery_seed_unsupported", str(exc)) from exc
            if not request.recoverable or not is_ngspice(self.simulator_class):
                raise RecoveryError(
                    "recovery_seed_unsupported", "Explicit seed requires recoverable ngspice"
                )
        if not request.request_id:
            raise SimulationError("request_id is required for durable experiment submission")
        if request.canonicalizer_version != CANONICALIZER_VERSION:
            raise IdempotencyConflictError(
                "Unsupported request canonicalizer version "
                f"{request.canonicalizer_version}; this server uses {CANONICALIZER_VERSION}"
            )
        if self.case_capacity(request) < 1:
            raise SimulationError("max_parallel must be at least 1")

    def materialize_job(self, request: ExperimentRunRequest, staged: StagedDecks) -> ExperimentJob:
        job_id = request.job_id or generate_id("exp")
        validate_job_id(job_id)
        control_token = secrets.token_urlsafe(32)
        store_path = Store(request.state.working_dir).job_record(job_id)
        case_ids = [case.case_id for case in staged.cases]
        run_indices = [case.run_index for case in staged.cases]
        if any(not case_id for case_id in case_ids) or len(set(case_ids)) != len(case_ids):
            raise SimulationError("Experiment case_id values must be non-empty and unique")
        if any(run_index < 0 for run_index in run_indices) or len(set(run_indices)) != len(
            run_indices
        ):
            raise SimulationError("Experiment run_index values must be non-negative and unique")
        for case in staged.cases:
            case.run_token = f"{job_id}_case_{case.run_index}"
            if case.recovery is not None:
                case.recovery = replace(
                    case.recovery,
                    attempt=replace(
                        case.recovery.attempt,
                        execution_job_id=job_id,
                        run_token=case.run_token,
                    ),
                )
        completeness = Completeness(
            declared=request.declared if request.declared is not None else len(staged.cases),
            expanded=len(staged.cases),
        )
        completeness.recount(staged.cases)
        failures = [
            failure_row(case)
            for case in staged.cases
            if case.status in {"failed", "cancelled", "skipped"}
        ]
        analysis = AnalysisStage(
            status=(
                "pending"
                if request.analysis_callback is not None or request.analysis_request is not None
                else "not_requested"
            ),
            request=request.analysis_request,
        )
        return ExperimentJob(
            job_id=job_id,
            request_id=request.request_id,
            fingerprint=request.fingerprint,
            canonicalizer_version=request.canonicalizer_version,
            control_token=control_token,
            store_path=store_path,
            cases=staged.cases,
            sources=staged.sources,
            unstaged_checks=staged.unstaged_checks,
            simulator=request.simulator,
            simulator_executable=request.simulator_executable,
            # The selector of the class this runner launches: the one the
            # request resolved to, or the default's when it named none.
            simulator_selector=simulator_selector(
                self.simulator_class, request.state.offered_simulators
            ),
            deck_names_xvii=request.deck_names_xvii,
            completeness=completeness,
            # The job's own directory inside the runner's stable output folder,
            # not the folder itself: everything this job wrote is under it, and
            # the reconciliation that re-finds a case's artifacts after a crash
            # reconstructs them from here.
            output_folder=run_dir_in(self.output_folder, job_id),
            failures=failures,
            observations=[
                *(copy.deepcopy(note) for note in request.observations),
                *job_reading_observations(),
            ],
            analysis=analysis,
        )

    async def _submission_pipeline(
        self,
        request: ExperimentRunRequest,
        receipt_ready: asyncio.Future[ExperimentReceipt],
    ) -> None:
        try:
            if (
                not request.state.config.persist_jobs
                or not request.state.job_registry.persist_enabled
            ):
                raise SimulationError(
                    "run_experiments requires durable job persistence; set "
                    "[state] persist_jobs = true and restart the server"
                )
            self._validate_request(request)
            barrier = await self._durable_barrier(request)
            try:
                await self.start_committed(request, barrier, receipt_ready)
            except JobRecordUnreadableError:
                # A replay whose job's record could not be read: answered as
                # every replay that meets it is (``resolve_recorded_job``).
                raise
            except Exception as exc:
                raise SubmissionCommitted(
                    request.request_id,
                    exc,
                    receipt=ExperimentReceipt(
                        barrier.job, barrier.replayed, barrier.job.control_token
                    ),
                ) from exc
        except Exception as exc:
            if not receipt_ready.done():
                receipt_ready.set_exception(exc)

    async def start_committed(
        self,
        request: ExperimentRunRequest,
        barrier: AdmissionResult,
        receipt_ready: asyncio.Future[ExperimentReceipt],
    ) -> None:
        """Register the durable job and start it, or answer a replay from it.

        Split out so the caller can wrap it whole: past the barrier the job
        exists on disk, and every failure from here has to say so.
        """
        should_start = not barrier.replayed if barrier.start is None else barrier.start
        if not should_start:
            # A replay, from the request gate or a recovery journal, answers
            # from the job its id resolves to (``resolve_recorded_job``): the
            # live job when this process runs it, else the record, with what
            # the store reconciled written back. It is not a submission, so it
            # is not registered as one. When no record answers (a journal's
            # prepared attempt not written yet, or persistence off), it answers
            # from the barrier's copy, adopted so the id it gives resolves.
            job = await resolve_recorded_job(
                request.state, barrier.job.job_id
            ) or request.state.job_registry.adopt(barrier.job)
            if not receipt_ready.done():
                receipt_ready.set_result(
                    ExperimentReceipt(
                        job=job, replayed=barrier.replayed, control_token=job.control_token
                    )
                )
            return
        # Registration and execution-task creation intentionally have no
        # await between them. A replay racing the original barrier can
        # therefore never observe a durable job that this process has not
        # either registered or recognized as already registered.
        registry = request.state.job_registry
        registered = request.state.all_jobs.get(barrier.job.job_id)
        running = registry.live.get(barrier.job.job_id)
        coordinating = running is not None and running.coordinator is not None
        if registered is not barrier.job and (
            self.holds_execution(barrier.job.job_id) or coordinating
        ):
            raise RecoveryError("recovery_owner_active", "A live coordinator owns this attempt")
        # Reserved by this admission, or an attempt taken over from an owner
        # that exited: either way this process starts it now.
        job = barrier.job
        request.state.add_experiment_job(job, already_persisted=True)
        execution = None
        if not self.holds_execution(job.job_id) and not coordinating:
            execution = self._new_execution(request, registry.reserve(job))
            self._executions[job.job_id] = execution
        receipt = ExperimentReceipt(
            job=job,
            replayed=barrier.replayed,
            control_token=job.control_token,
        )
        if not receipt_ready.done():
            receipt_ready.set_result(receipt)
        if execution is not None:
            execution.live.task = self._background.spawn(
                self._run_job(execution), key=job.job_id, loop=self.loop
            )

    async def _durable_barrier(self, request: ExperimentRunRequest) -> AdmissionResult:
        """Claim the request id first, then stage under it.

        The gate is one file lock per ``request_id``, so holding it across
        staging delays exactly one thing: another submission carrying the same
        id. That is the submission that should wait — it finds the index on the
        way in and replays the recorded job instead of copying a second deck
        set no record would ever claim. Every blocking step inside runs off the
        event loop; the staging pass is itself a coroutine that offloads its
        own file work.

        A crash while the gate is held releases the file lock with the process
        and leaves no index entry behind, so the next submission carrying that
        id stages afresh; whatever the dead process had copied under
        ``runs/{job_id}/`` is a crash residual that no record names.
        """
        if request.recoverable:
            from ltspice_mcp.lib.experiment_resume import admit_initial

            return await admit_initial(self, request)
        working_dir = request.state.working_dir
        gate = Store(working_dir).request_lock(request.request_id)
        async with request_gate(gate, request.request_id):
            lookup = await self.read_request_index(request)
            if lookup.existing is not None:
                return AdmissionResult(lookup.existing, replayed=True)
            try:
                staged = await request.stage()
                candidate = self.materialize_job(request, staged)
                if any(case.native_statistics is not None for case in candidate.cases):
                    await asyncio.to_thread(
                        prepare_native_cases, candidate, working_dir, self.simulator_class
                    )
                if lookup.dangling:
                    candidate.observations.append(
                        {
                            "code": "dangling_request_index_replaced",
                            "kind": "persistence",
                            "detail": (
                                "The request index named a missing coordinator record; "
                                "the durable submission was recreated."
                            ),
                        }
                    )
                # Reserved before the claim makes the id findable on disk, so a
                # replay that finds it gets this job rather than a copy of it.
                request.state.job_registry.reserve(candidate)
                try:
                    await asyncio.to_thread(self._claim_request_id, request, candidate)
                except BaseException:
                    request.state.job_registry.release(candidate)
                    raise
            except Exception:
                # Staged, then refused. The decks are already copied and the
                # claim never landed, so this is the one window in which a run
                # tree exists that no record will ever name.
                await asyncio.to_thread(self.discard_staged_run_dir, request, working_dir)
                raise
        # Outside the gate: the per-circuit index is discovery, not identity,
        # so a slow directory here holds up nothing but this submission.
        try:
            noted = await asyncio.to_thread(self._register_circuits, candidate, working_dir)
            if noted:
                await self._record_index_note(request, candidate)
        except Exception as exc:
            raise SubmissionCommitted(request.request_id, exc) from exc
        return AdmissionResult(candidate, replayed=False)

    @staticmethod
    async def _record_index_note(request: ExperimentRunRequest, candidate: ExperimentJob) -> None:
        """Write the note that the circuit index failed onto the job's record.

        Through the registry's writes, which write a job's record one at a
        time, in the order asked for (``JobRegistry._persist_locks``), so the
        record has one writer and this write cannot land on top of a newer one.
        Admission runs only with persistence on (``_submission_pipeline``).
        Waited for, so the record carries the note when the submission
        answers. A failure is logged by the registry: losing a note is no
        reason to fail a job that exists and can run, and the note still
        reaches this submission's receipt.
        """
        registry = request.state.job_registry
        before = set(registry.pending_writes(candidate.job_id))
        registry.persist_job(candidate)
        # ``wait``, not ``gather``: a cancelled waiter must not cancel the
        # registry's own write, which holds the job's write lock.
        if note := set(registry.pending_writes(candidate.job_id)) - before:
            await asyncio.wait(note)

    def discard_staged_run_dir(self, request: ExperimentRunRequest, working_dir: Path) -> None:
        """Remove the run tree of a submission that staged and then failed.

        Called only from inside the request gate, only for a job id this
        submission minted, and only while no record claims it. Provenance comes
        from the record that claims an artifact, so a tree nothing claims in
        the box-wide runs root is what a later inventory of that folder
        mistakes for its own work.

        The record check is the refusal: a claimed tree belongs to its job,
        even when this submission failed under the same id. A failure here is
        logged, not raised — leaving a directory behind must not replace the
        error the caller came for.
        """
        job_id = request.job_id
        if not job_id or Store(working_dir).job_record(job_id).exists():
            return
        run_dir = run_dir_in(self.output_folder, job_id)
        try:
            shutil.rmtree(run_dir)
        except FileNotFoundError:
            return
        except OSError as exc:
            logger.warning("could not discard the unclaimed run directory %s: %s", run_dir, exc)

    @staticmethod
    def _load_request_index(request: ExperimentRunRequest) -> Mapping[str, Any] | None:
        """What ``request_id`` was first used for, refused if it was another request.

        Blocking: call off the loop.
        """
        from ltspice_mcp.lib.experiment_resume import refuse_reserved_request

        refuse_reserved_request(request)
        index = experiment_store.load_request_index(request.request_id, request.state.working_dir)
        if index is not None:
            refuse_another_request(
                index, request.request_id, request.fingerprint, request.canonicalizer_version
            )
        return index

    @staticmethod
    async def read_request_index(request: ExperimentRunRequest) -> _IndexLookup:
        """The gate's lookup half: a replay, a conflict, or nothing recorded yet.

        The job the index names is found as every replay finds it
        (``resolve_recorded_job``), so it is checked as the replay answers it.
        """
        index = await asyncio.to_thread(ExperimentRunner._load_request_index, request)
        if index is None:
            return _IndexLookup(existing=None, dangling=False)
        existing = await resolve_recorded_job(request.state, str(index.get("job_id", "")))
        if existing is None:
            # The index names a record that is gone; this submission recreates it.
            return _IndexLookup(existing=None, dangling=True)
        refuse_inconsistent_record(
            existing, request.request_id, request.fingerprint, request.canonicalizer_version
        )
        # The cheap pre-staging replay check the caller may have run cannot see
        # a record written after it looked, so the same drift is re-checked
        # here, under the gate.
        await asyncio.to_thread(
            verify_replay, existing, request.request_id, request.simulator_executable
        )
        return _IndexLookup(existing=existing, dangling=False)

    @staticmethod
    def _claim_request_id(
        request: ExperimentRunRequest,
        candidate: ExperimentJob,
    ) -> None:
        """The gate's write half: the request index, then the coordinator record."""
        # The request is the single source of the idempotency identity: stamping
        # it here means no caller can persist a coordinator record whose identity
        # disagrees with its own request index.
        candidate.request_id = request.request_id
        candidate.fingerprint = request.fingerprint
        candidate.canonicalizer_version = request.canonicalizer_version
        experiment_store.save_request_index(
            request_id=request.request_id,
            fingerprint=request.fingerprint,
            canonicalizer_version=request.canonicalizer_version,
            job_id=candidate.job_id,
            working_dir=request.state.working_dir,
        )
        experiment_store.save_job(candidate)

    @staticmethod
    def _register_circuits(candidate: ExperimentJob, working_dir: Path) -> bool:
        """Index the job under every circuit it ran; whether it failed, and so
        added a note to the job that its record should carry
        (``_record_index_note``)."""
        try:
            experiment_store.register_circuits(candidate, working_dir)
        except OSError as exc:
            candidate.observations.append(
                {
                    "code": "experiment_index_write_failed",
                    "kind": "persistence",
                    "detail": (
                        "The coordinator is durable, but one or more circuit "
                        f"index entries could not be written: {exc}"
                    ),
                }
            )
            return True
        return False

    def case_capacity(self, request: ExperimentRunRequest) -> int:
        """One job's share of the runner's cap.

        A request's own ``max_parallel`` divides that share; it can never raise
        it, because the runner's permits are what the machine is protected by
        and every other job in this process is drawing on the same pool.
        """
        requested = request.max_parallel if request.max_parallel is not None else self.max_parallel
        return min(requested, self.max_parallel)

    def _new_execution(
        self,
        request: ExperimentRunRequest,
        live: LiveJob,
    ) -> _Execution:
        job = live.job
        capacity = self.case_capacity(request)
        run_timeout_s, run_timeout_source = effective_run_timeout(request)
        if job.recovery is not None:
            recorded = job.recovery.execution
            capacity = recorded.max_parallel
            run_timeout_s = recorded.run_timeout_s
            if recorded.timeout_source in {"request", "server_default"}:
                run_timeout_source = (
                    "request" if recorded.timeout_source == "request" else "server_default"
                )
            elif recorded.timeout_source == "unbounded":
                run_timeout_source = None
            else:
                raise RecoveryError("recovery_execution_invalid", "Unsupported timeout source")
            request = replace(
                request,
                kill_grace_s=recorded.kill_grace_s,
                job_deadline_s=recorded.job_deadline_s,
                simulator_seed=recorded.simulator_seed,
            )
        from ltspice_mcp.lib.services import reported_build_of

        return _Execution(
            # Without the staging closure: this execution outlives the
            # submission call, and the closure holds that whole scope.
            request=replace(request, stage=already_staged),
            live=live,
            semaphore=asyncio.Semaphore(capacity),
            capacity=capacity,
            run_timeout_s=run_timeout_s,
            run_timeout_source=run_timeout_source,
            reported_build=reported_build_of(request.state, job.simulator_executable),
        )

    async def _run_job(self, execution: _Execution) -> None:
        job = execution.job
        request = execution.request
        try:
            execution.external_cancel_task = self.loop.create_task(
                self._external_cancel_watch(execution)
            )
            await self._transition_job(execution, "running", total_cases=len(job.cases))
            for case in job.cases:
                if case.status in TERMINAL_CASE_STATUSES:
                    continue
                task = self.loop.create_task(self._run_case(execution, case))
                execution.case_tasks[case.case_id] = task
            if request.job_deadline_s is not None:
                execution.deadline_task = self.loop.create_task(
                    self._deadline_watch(execution, request.job_deadline_s)
                )
            if execution.case_tasks:
                await asyncio.gather(*execution.case_tasks.values(), return_exceptions=True)
            self._reconcile_unfinished_cases(execution)
            job.completeness.validate_terminal()
            if request.results_beside_sheet and execution.stop_reason == OWNER_STOPPED:
                # Not copied while this process stops, even when every run had
                # finished: the receipt says so per sheet, with the action that
                # copies them (``not_placed_for_owner_stop``).
                job.observations.extend(not_placed_for_owner_stop(job))
            elif request.results_beside_sheet and execution.stop_reason != "cancelled":
                # Before this process counts the runs done and before the job's
                # final status, so a wait on either reads a receipt that says
                # where the results are.
                job.observations.extend(await place_job_beside_sheets(job))
            await self._persist_job(execution)
            execution.live.mark_runs_done()

            analysis_failed = False
            if execution.stop_reason is None:
                analysis_failed = await self._run_analysis(execution)
            await self._finish_job(execution, analysis_failed=analysis_failed)
        except Exception as exc:
            if job.status in TERMINAL_STATUSES:
                # The shutdown's bookkeeping finished the job while this
                # coordinator was inside a write, after the coordinator had
                # settled it (``JobRegistry.cancel_running``). That record is
                # the job's; a write that then failed is not the job's error.
                logger.exception(
                    "Experiment job %s: its coordinator failed after shutdown finished it",
                    job.job_id,
                )
                return
            logger.exception("Experiment job %s failed", job.job_id)
            job.error = str(exc)
            self._reconcile_unfinished_cases(execution)
            self._recount_completeness(job)
            execution.live.mark_runs_done()
            self._finish_unstarted_analysis(
                job,
                status="failed",
                error="Experiment coordination failed before attached analysis completed",
            )
            if job.status not in TERMINAL_STATUSES:
                try:
                    await self._transition_job(execution, "failed", error=job.error)
                except Exception as checkpoint_error:
                    # The committed identity remains replayable even when the
                    # storage device will not accept its failure checkpoint.
                    job.error += f"; failure checkpoint: {checkpoint_error}"
                    execution.live.transition("failed", error=job.error)
        finally:
            if execution.deadline_task is not None:
                execution.deadline_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await execution.deadline_task
            if execution.external_cancel_task is not None:
                execution.external_cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await execution.external_cancel_task
            if not execution.retained_slots:
                self._executions.pop(job.job_id, None)

    async def _finish_job(self, execution: _Execution, *, analysis_failed: bool) -> None:
        """Move the job to the terminal status its runs and its stop leave it in.

        A job whose process is stopping ends as any stopped owner leaves one
        (``LiveJob.stop_for_owner``); a cancel ends it ``cancelled``; the
        deadline and a fallen-short run or analysis end it
        ``completed_with_failures``.

        A job already terminal is left as it is: shutdown's own bookkeeping
        (``JobRegistry.cancel_running``) finishes a job whose stop outlasted
        its bound, and this coordinator may get here after it has. It may also
        finish one while this coordinator is inside the write below, having
        settled it already; settling it again there changes nothing.
        """
        job = execution.job
        if job.status in TERMINAL_STATUSES:
            return
        reason = execution.stop_reason
        if reason == OWNER_STOPPED:
            status = execution.live.stop_for_owner()
        elif reason == "cancelled":
            self._finish_unstarted_analysis(
                job,
                status="cancelled",
                error="Experiment cancelled before attached analysis started",
            )
            status = "cancelled"
        elif reason == "job_deadline":
            self._finish_unstarted_analysis(
                job,
                status="cancelled",
                error="Experiment deadline elapsed before attached analysis started",
            )
            status = "completed_with_failures"
        elif analysis_failed or job.completeness.fell_short:
            status = "completed_with_failures"
        else:
            status = "completed"
        await self._transition_job(execution, status)

    async def _external_cancel_watch(self, execution: _Execution) -> None:
        """Observe durable cancellation requests made by another server process."""
        while not execution.live.done:
            requested = await asyncio.to_thread(
                experiment_store.cancellation_requested,
                execution.job.job_id,
                execution.request.state.working_dir,
            )
            if requested:
                execution.job.observations.append(
                    {
                        "code": "external_cancellation_requested",
                        "kind": "execution",
                        "detail": (
                            "A server process holding the experiment control token "
                            "requested cancellation through the durable job store."
                        ),
                    }
                )
                self._request_stop(execution, "cancelled")
                await self._persist_job(execution)
                return
            await asyncio.sleep(experiment_store.FOREIGN_RECORD_POLL_S)

    async def _deadline_watch(self, execution: _Execution, deadline_s: float) -> None:
        if deadline_s <= 0:
            await asyncio.sleep(0)
        else:
            await asyncio.sleep(deadline_s)
        if execution.live.done:
            return
        execution.job.observations.append(
            {
                "code": "job_deadline",
                "kind": "execution",
                "detail": f"The experiment deadline of {deadline_s:g}s elapsed.",
            }
        )
        self._request_stop(execution, "job_deadline")

    async def _persist_job(self, execution: _Execution, job: ExperimentJob | None = None) -> None:
        """Await recovery checkpoints in the registry's existing per-job order."""
        if execution.job.recovery is None:
            execution.request.state.persist_job(execution.job)
            return
        try:
            await execution.request.state.job_registry.persist_strict(job or execution.job)
        except Exception as exc:
            execution.persistence_error = exc
            raise

    async def _transition_job(self, execution: _Execution, status: str, **extra: Any) -> None:
        """Publish terminal recovery state only after its durable checkpoint."""
        job = execution.job
        if job.recovery is None:
            execution.live.transition(status, state=execution.request.state, **extra)
            return
        if status in TERMINAL_STATUSES:
            if status not in VALID_EXPERIMENT_TRANSITIONS.get(job.status, frozenset()):
                raise InvalidTransitionError(
                    f"Illegal recovery transition {job.status} to {status}"
                )
            snapshot = replace(job, status=status, completed_at=now())
            await self._persist_job(execution, snapshot)
            execution.live.transition(status, **extra)
            job.completed_at = snapshot.completed_at
        else:
            execution.live.transition(status, **extra)
            await self._persist_job(execution)

    def _verify_recovery_case(self, execution: _Execution, case: ExperimentCase) -> Path:
        """Check frozen policy and bytes at staging and again immediately before spawn."""
        if execution.persistence_error is not None:
            raise RecoveryError("recovery_persistence_failed", "A durable checkpoint failed")
        job = execution.job
        recovery = job.recovery
        if recovery is None or case.recovery is None or job.output_folder is None:
            raise RecoveryError("recovery_record_invalid", "Recovery launch facts are missing")
        recorded = recovery.execution
        root = Store(execution.request.state.working_dir).lineage_run_dir(
            recovery.root_job_id, job.output_folder, self.simulator_class
        )
        # By location, not spelling: the recorded root was spelled when the
        # case was frozen, possibly by another process (``same_location``).
        if not same_location(case.recovery.inputs.lineage_root, root):
            raise RecoveryError("recovery_path_escape", "Case inputs name a different lineage")
        verify_execution_policy(recorded, self.simulator_class)
        verify_case_inputs(
            case.recovery.inputs,
            native=case.native_statistics is not None,
            seeded=recorded.simulator_seed is not None,
            dialect=dialect_for_simulator_name(self.simulator_class.__name__),
        )
        verify_seeded_driver(case, recorded, root)
        verify_startup(recorded.startup, root)
        return root

    def _record_launch_intent(
        self, execution: _Execution, case: ExperimentCase, copied: Path
    ) -> None:
        """Spicelib has copied the deck but has not constructed a RunTask yet."""
        root = self._verify_recovery_case(execution, case)
        assert case.recovery is not None
        attempt = case.recovery.attempt
        if (
            attempt.launch is not None
            or attempt.execution_job_id != execution.job.job_id
            or attempt.reused
        ):
            raise RecoveryError("recovery_attempt_invalid", "An attempt cannot be launched twice")
        copied = copied.resolve(strict=True)
        if not copied.is_relative_to(root):
            raise RecoveryError("recovery_path_escape", "Executed copy is outside its lineage")
        copied_digest = sha256_file(copied)
        adaptation: Literal["identity", "logopinfo", "native_driver", "seeded_driver"]
        if case.native_statistics is not None:
            adaptation = "native_driver"
        elif attempt.seeded_driver is not None:
            if copied_digest != attempt.seeded_driver.sha256:
                raise RecoveryError("recovery_input_drift", "Executed seeded driver bytes changed")
            adaptation = "seeded_driver"
        elif copied_digest == case.recovery.inputs.electrical.sha256:
            adaptation = "identity"
        else:
            if is_ngspice(self.simulator_class):
                raise RecoveryError(
                    "recovery_input_drift",
                    "Executed copy differs from the frozen electrical input",
                )
            adaptation = "logopinfo"
        intent = LaunchIntent(
            now(),
            case.recovery.inputs.electrical.sha256,
            ArtifactDigest(copied, copied_digest),
            adaptation,
        )
        case.recovery = replace(case.recovery, attempt=replace(attempt, launch=intent))
        # Only this launch thread waits; the loop stays free for a cancel and the
        # ordered registry lock. Never hold launch_lock across this wait. This is a
        # thread of ``_LAUNCH_THREADS``, never of the default pool the write runs
        # on (see there), and a stop of the job ends the wait (``_record_launch``).
        asyncio.run_coroutine_threadsafe(self._record_launch(execution), self.loop).result()
        self._verify_executed_copy(execution, case)
        if execution.cancel_event.is_set():
            raise RecoveryError("recovery_launch_cancelled", "Cancelled before simulator spawn")

    async def _record_launch(self, execution: _Execution) -> None:
        """Write the record of a launch that a launch thread waits for, unless
        the job is stopped first.

        Every stop of a job (a cancel, its deadline, the process stopping) sets
        ``cancel_event`` through ``_request_stop``, so a stop ends the launch's
        wait even while the write cannot get a thread. The write itself goes on
        under the registry's per-job order and is this runner's to settle. A
        launch that stops here was refused before spicelib created its run, so
        no simulator starts, and the record it may leave (a launch intent with
        no outputs) is the one a crash between the record and the start leaves.
        """
        job_id = execution.job.job_id
        write = self._background.spawn(self._persist_job(execution), key=job_id)
        stopped = self.loop.create_task(execution.cancel_event.wait())
        try:
            await asyncio.wait({write, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopped.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stopped
            if not write.done():
                # ``_persist_job`` keeps a failure as ``persistence_error``;
                # nobody else awaits this write now.
                write.add_done_callback(_retrieve)
        if write.done():
            write.result()
            return
        raise RecoveryError("recovery_launch_cancelled", "Cancelled before simulator spawn")

    def _verify_executed_copy(self, execution: _Execution, case: ExperimentCase) -> None:
        root = self._verify_recovery_case(execution, case)
        assert case.recovery is not None
        intent = case.recovery.attempt.launch
        if intent is None or sha256_file(intent.executed.path) != intent.executed.sha256:
            raise RecoveryError("recovery_input_drift", "Executed copy changed before launch")
        assert execution.job.recovery is not None
        recorded = execution.job.recovery.execution
        if recorded.startup.ini_template is not None:
            from ltspice_mcp.lib.controlled_ltspice import verify_attempt_ini

            ini = Store(execution.request.state.working_dir).recovery_ini(
                execution.job.recovery.root_job_id, case.run_token, self.simulator_class
            )
            verify_attempt_ini(recorded.startup.ini_template, ini, root)
        if execution.job.recovery.execution.simulator_seed is not None and any(
            path.exists() or path.is_symlink()
            for path in (root / (case.run_token + ".raw"), root / (case.run_token + ".log"))
        ):
            raise RecoveryError(
                "recovery_input_drift", "Refusing to overwrite previous seeded outputs"
            )

    def _submit_case_under_cancel_gate(
        self,
        execution: _Execution,
        case: ExperimentCase,
        suffix: str,
    ) -> bool:
        """Submit only if no cancellation won the gate, recording the launch first.

        The submitted stamp goes on here, in the worker thread and before the
        launch, so "a simulator may now exist under this run token" and "the
        record says so" cannot be observed out of order. Stamping afterwards --
        or back on the event loop once this thread returns -- leaves a window
        where a cancel reads the case as never submitted: it then reports a run
        that did start as pre-submission, counts it out of ``submitted``, and
        skips the token-scoped kill, so the simulator runs to completion into an
        artifact no record claims. The lock is what makes the gate and the stamp
        one decision against a stop requested on the loop; it is released before
        the launch so the loop never waits on a simulator.
        """
        working_dir = execution.request.state.working_dir
        job_id = execution.job.job_id
        recovery = execution.job.recovery
        recoverable = recovery is not None
        lineage_id = recovery.root_job_id if recovery is not None else job_id
        run_dir = (
            self._verify_recovery_case(execution, case)
            if recoverable
            else run_dir_in(self.output_folder, job_id)
        )
        native = None
        prepared = case.native_statistics.prepared if case.native_statistics else None
        if case.native_statistics is not None:
            if prepared is None:
                raise NativeCaseError("preparation", "native setup was not prepared")
            if recovery is not None and prepared.policy != recovery.execution.native_policy:
                raise RecoveryError("recovery_execution_changed", "Native launch policy changed")
            verify_launch(prepared)
            native = NativeLaunchContext(
                input_deck=Path(prepared.paths.electrical_input),
                cwd=Path(prepared.paths.cwd),
                verify_execution=lambda: verify_launch(prepared, executed_copy=True),
                policy=prepared.policy,
            )
            suffix = ".cir"
        if prepared is not None:
            run_deck = Path(prepared.paths.prepared_driver)
        elif recovery is not None and recovery.execution.simulator_seed is not None:
            assert case.recovery is not None and case.recovery.attempt.seeded_driver is not None
            run_deck = case.recovery.attempt.seeded_driver.path
            native = NativeLaunchContext(
                input_deck=case.recovery.inputs.electrical.path,
                cwd=run_dir,
                policy=NativeLaunchPolicy(
                    ngbehavior=recovery.execution.ngbehavior or "", ng_nomodcheck=False
                ),
            )
            suffix = ".cir"
        else:
            # On LTspice .op cases, hand the simulator a sibling copy carrying
            # '.options logopinfo' — without it the log has no per-device
            # small-signal block and analysis reads back no gm/vth/vdsat. Injecting
            # here rather than at staging is what keeps the staged deck and the
            # deck_sha256 the record pins byte-identical: those are what a replay
            # and every provenance check compare against. No-op for ngspice and for
            # decks with no .op. The run_token stamp keeps concurrent cases sharing
            # one staged deck from clobbering each other's copy.
            run_deck = inject_logopinfo(
                case.staged_deck,
                self.simulator_class,
                case.run_token,
                reported=execution.reported_build,
                observations=case.observations,
            )
            # On ngspice, a `.control` script replaces the raw the simulator would
            # otherwise write, so a scripted deck that never calls write/wrdata
            # produces no rawfile at all and every recipe over the case reads
            # nothing. Give it one at the path this case's artifacts already use.
            # Mutually exclusive with the LTspice injection above by simulator, so
            # chaining on run_deck is safe. The injection is a fact about the run,
            # not about the deck the record pins: the staged deck and its digest
            # stay byte-identical either way.
            run_dir.mkdir(parents=True, exist_ok=True)
            scripted_deck = inject_ngspice_control_write(
                run_deck, self.simulator_class, case.run_token, run_dir
            )
            if scripted_deck != run_deck:
                run_deck = scripted_deck
                case.observations.append(
                    {
                        "code": "control_write_injected",
                        "kind": "execution",
                        "detail": (
                            "The deck's .control script wrote no rawfile of its own, so a "
                            "'write <this case's raw path>' was added before .endc for this "
                            "run. A script that runs several analyses, or writes per "
                            "iteration, still needs its own writes: 'write' captures the "
                            "current plot only."
                        ),
                    }
                )
        native_args: dict[str, Any] = {"native": native} if native is not None else {}
        if recoverable:
            assert execution.job.recovery is not None
            recorded = execution.job.recovery.execution

            def verify_copy() -> None:
                self._verify_executed_copy(execution, case)

            if recorded.startup.ini_template is not None:
                from ltspice_mcp.lib.controlled_ltspice import controlled_ltspice

                ini = Store(working_dir).recovery_ini(
                    lineage_id, case.run_token, self.simulator_class
                )
                adapter = controlled_ltspice(recorded, ini, verify_copy)
            else:
                adapter = controlled_ngspice(recorded, verify_copy)
            native_args.update(
                simulator_class=adapter,
                prelaunch_check=lambda copied: self._record_launch_intent(execution, case, copied),
            )
        run_timeout = execution.run_timeout_s

        def completion_logs(raw: Path | None, log: Path | None) -> DecodedLog:
            from ltspice_mcp.lib.services import AnalysisSource, load_logs_sync

            source = AnalysisSource(
                raw=raw,
                log=log,
                console=log.with_suffix(".exe.log") if log is not None else None,
                netlist=native.input_deck if native is not None else run_deck,
                dialect=dialect_for_simulator_name(self.simulator_class.__name__),
                identity=None,
                trusted_job_artifact=True,
            )
            return load_logs_sync(source, execution.request.state)

        try:
            # The gate: the decision and the stamp, and nothing that waits on a
            # write or on the loop (``tests/test_loop_waits.py``). A cancel from
            # another process writes its marker under this lock, so it either
            # comes first and this case never passes, or comes after and finds
            # the case stamped: its owner reads the marker and stops the job;
            # a recoverable case is refused at its launch record, and a case
            # whose simulator started is killed, as for a cancel made in this
            # process. Held across the launch, the
            # lock made every other launch of the job, and every cancel, wait
            # for this launch's record write.
            with file_lock(Store(working_dir).cancellation_lock(job_id)):
                if experiment_store.cancellation_requested(job_id, working_dir):
                    return False
                with execution.launch_lock:
                    if execution.cancel_event.is_set():
                        return False
                    case.status = "submitted"
                    case.submitted_at = now()
            self.submit_netlist(
                run_deck,
                # A sub-path, not a bare name: the simulator layer joins it onto
                # the runner's output folder, so this is what lands the run's
                # deck copy, raw and log in the job's own directory without the
                # runner (and its shared concurrency semaphore) ever moving.
                run_filename_in(lineage_id, f"{case.run_token}{suffix}"),
                lambda outcome: self._handle_case_completion(
                    execution.job.job_id,
                    case.case_id,
                    outcome,
                ),
                timeout_s=(
                    run_timeout + execution.request.kill_grace_s + SPICELIB_TIMEOUT_MARGIN_S
                    if run_timeout is not None
                    else None
                ),
                completion_logs=completion_logs,
                **native_args,
            )
        except NativePrelaunchRefused:
            # The stamp guarded cancellation while launch was in progress, but
            # this refusal happened before spicelib could create a RunTask.
            if not recoverable:
                with execution.launch_lock:
                    case.submitted_at = None
            raise
        finally:
            # spicelib stages the deck synchronously inside run(), so the copy
            # has done its job by the time submit returns — and on a submit that
            # raised, nothing will ever read it. The marker guard inside the
            # helper makes this incapable of touching the staged deck itself.
            if native is None and not recoverable:
                discard_generated_netlist(run_deck)
        return True

    async def _launch(self, execution: _Execution, case: ExperimentCase, suffix: str) -> bool:
        """Launch ``case`` on a launch thread; False when a stop refused it.

        A stop cancels the case's task, which ends this wait but not the
        thread, so the launch is a task of its own: this runner's work until
        the thread has returned, whoever still waits for it (``settled``). One
        still queued for a thread is withdrawn, so a stopped job never waits
        for the launches of others.
        """
        claim = threading.Lock()
        launch = self._background.spawn(
            _in_launch_thread(
                self._submit_case_under_cancel_gate, execution, case, suffix, claim=claim
            ),
            key=execution.job.job_id,
        )
        # Nobody else reads how the launch ended once this wait is cancelled.
        launch.add_done_callback(_retrieve)
        try:
            # Unlike awaiting the task, this leaves it running when cancelled.
            await asyncio.wait({launch})
        except asyncio.CancelledError:
            if claim.acquire(blocking=False):
                launch.cancel()
            raise
        return launch.result()

    async def _run_case(self, execution: _Execution, case: ExperimentCase) -> None:
        try:
            # Two layers, innermost last: the job's own share of the cap, then
            # the runner-wide permit every launch in this process competes for.
            await execution.semaphore.acquire()
            try:
                await self.acquire_launch_slot()
            except BaseException:
                execution.semaphore.release()
                raise
            execution.slots_held.add(case.case_id)
            if case.status != "queued" or execution.cancel_event.is_set():
                if case.status == "queued":
                    self._terminalize_stopped_case(execution, case)
                return

            future: asyncio.Future[RunOutcome] = self.loop.create_future()
            execution.futures[case.case_id] = future
            suffix = case.staged_deck.suffix or ".net"
            try:
                if execution.job.recovery is not None:
                    from ltspice_mcp.lib.experiment_resume import mark_attempt_launched

                    try:
                        await mark_attempt_launched(execution.job, execution.request.state)
                    except Exception as exc:
                        execution.persistence_error = exc
                        raise
                submitted = await self._launch(execution, case, suffix)
                if not submitted:
                    self._request_stop(
                        execution,
                        "cancelled",
                        exclude_case_id=case.case_id,
                    )
                    return
                # Stamped in the worker thread next to the launch; persist that
                # transition now that we are back on the loop.
                self._checkpoint_case_transition(execution)
                case.status = "running"
                self._checkpoint_case_transition(execution)
            except Exception as exc:
                # No simulator started, so none will report an end.
                future.cancel()
                if _launch_stopped(exc):
                    # A stop of the job refused the launch before its simulator
                    # started: the case is stopped, as one still queued is.
                    self._terminalize_stopped_case(execution, case)
                else:
                    # A failed launch record is a failed submission even when a
                    # stop lands at the same moment: the write's error wins.
                    self._mark_case(
                        execution,
                        case,
                        "failed",
                        code="submission_failed",
                        error=f"Submission failed: {exc}",
                    )
                return

            outcome, stop_reason = await self._await_case(execution, future)
            if stop_reason is not None:
                await self._stop_active_case(execution, case, future, stop_reason)
            elif outcome is not None:
                if outcome.error is None and execution.job.recovery is None:
                    await self._record_run_end(execution, case, outcome)
                # The simulator has exited: its permit goes to the next case
                # before the log is read, which waits on the one parser.
                self._release_slot(execution, case)
                outcome = await self._end_of_run(execution, case, outcome, kept=True)
                if (
                    outcome.error is None
                    and case.raw_file is not None
                    and sample_index(case) is not None
                ):
                    config = execution.request.state.config
                    case.result_digest = await asyncio.to_thread(
                        result_digest,
                        case.raw_file,
                        dialect_for_simulator_name(execution.job.simulator),
                        limits=raw_limits(config.max_raw_mb),
                        deadline=time.monotonic() + config.analysis_budget_s,
                    )
                if outcome.error is None:
                    if execution.job.recovery is not None:
                        assert case.recovery is not None
                        if case.raw_file is None or case.log_file is None:
                            raise RecoveryError(
                                "recovery_artifact_missing", "Completed run lacks raw/log pair"
                            )
                        outputs = await asyncio.to_thread(
                            capture_produced_artifacts,
                            case.raw_file,
                            case.log_file,
                            lineage_root=case.recovery.inputs.lineage_root,
                        )
                        produced = replace(
                            case,
                            status="produced",
                            completed_at=now(),
                            recovery=replace(
                                case.recovery,
                                attempt=replace(case.recovery.attempt, outputs=outputs),
                            ),
                        )
                        checkpoint = replace(
                            execution.job,
                            cases=[
                                produced if item is case else item for item in execution.job.cases
                            ],
                            completeness=replace(execution.job.completeness),
                        )
                        self._recount_completeness(checkpoint)
                        await self._persist_job(execution, checkpoint)
                        case.recovery = produced.recovery
                        self._mark_case(execution, case, "produced")
                        case.completed_at = produced.completed_at
                    else:
                        self._mark_case(execution, case, "produced")
                else:
                    self._mark_case(
                        execution,
                        case,
                        "failed",
                        code=outcome.failure_code or "execution_failed",
                        error=outcome.error,
                        evidence=outcome.failure_evidence,
                    )
        except Exception as exc:
            if execution.job.recovery is None:
                raise
            self._mark_case(
                execution,
                case,
                "failed",
                code="recovery_persistence_failed"
                if execution.persistence_error is not None
                else "recovery_artifact_invalid",
                error=str(exc),
            )
        finally:
            self._release_slot(execution, case)

    @staticmethod
    async def _record_run_end(
        execution: _Execution, case: ExperimentCase, outcome: RunOutcome
    ) -> None:
        """Record that ``case``'s run ended by itself with the files ``outcome``
        names, before any other end-of-run work, so a process that stops from
        here on still counts the case as produced (``run_end``). A recoverable
        job keeps its own checkpoint instead. A write that fails leaves the
        end unproven; the case still produces."""
        run_dir = execution.job.output_folder
        if run_dir is None:
            return
        try:
            await asyncio.to_thread(write_run_end, run_dir, case.run_token, outcome)
        except Exception:
            logger.warning(
                "Experiment job %s: the end of case %s was not recorded",
                execution.job.job_id,
                case.case_id,
                exc_info=True,
            )

    async def _await_case(
        self,
        execution: _Execution,
        future: asyncio.Future[RunOutcome],
    ) -> tuple[RunOutcome | None, StopReason | None]:
        stop_wait = self.loop.create_task(execution.cancel_event.wait())
        completion_wait = asyncio.shield(future)
        try:
            done, _ = await asyncio.wait(
                {completion_wait, stop_wait},
                timeout=execution.run_timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if completion_wait in done:
                return future.result(), None
            if stop_wait in done:
                return None, execution.stop_reason or "cancelled"
            return None, "run_timeout"
        finally:
            stop_wait.cancel()
            completion_wait.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_wait

    async def _stop_active_case(
        self,
        execution: _Execution,
        case: ExperimentCase,
        future: asyncio.Future[RunOutcome],
        reason: StopReason,
    ) -> None:
        cause, limits = _stop_bound(execution, reason)
        outcome = await self._kill_until_exit(case, future, execution.request.kill_grace_s)
        if outcome is None:
            terminal_status = "cancelled" if reason == "cancelled" else "failed"
            self._mark_case(
                execution,
                case,
                terminal_status,
                code="kill_unconfirmed",
                error=(
                    f"Case stopped because {cause}; simulator exit was not confirmed "
                    f"within {execution.request.kill_grace_s:g}s"
                ),
                evidence={
                    "stop_reason": reason,
                    **limits,
                    "kill_grace_s": execution.request.kill_grace_s,
                },
            )
            case.observations.append(
                {
                    "code": "kill_unconfirmed",
                    "kind": "execution",
                    "detail": (
                        "The simulator did not report exit within the bounded kill "
                        "grace period; its concurrency permit remains reserved."
                    ),
                }
            )
            execution.retained_slots.add(case.case_id)
            await self._persist_job(execution)
            self._fail_if_capacity_retained(execution)
            return

        # Read before the stopped case's artifacts are removed below.
        outcome = await self._end_of_run(
            execution, case, outcome, kept=_keeps_stopped_artifacts(execution.job)
        )
        kept = await self._record_progress_then_remove(execution, case)
        terminal_status = "cancelled" if reason == "cancelled" else "failed"
        self._mark_case(
            execution,
            case,
            terminal_status,
            code=reason,
            # A case its stopping process killed says what one a crash left
            # says; what the kill read off the run is its evidence.
            error=(
                OWNER_STOPPED_CASE_ERROR
                if reason == OWNER_STOPPED
                else f"Case stopped because {cause}"
            ),
            evidence=await _with_raw_left(
                execution.job,
                case,
                _with_partial_raw(_stopped_run_evidence(limits, outcome), kept),
            ),
        )

    async def _kill_until_exit(
        self,
        case: ExperimentCase,
        future: asyncio.Future[RunOutcome],
        grace_s: float,
    ) -> RunOutcome | None:
        """Kill the case's simulator until it reports exit; None if it never does.

        The grace period starts once the first kill has returned (on WSL that
        kill is itself a Windows process query that can take many seconds), and
        up to ``KILL_MAX_PASSES`` kills are made inside it,
        ``KILL_RESCAN_INTERVAL_S`` apart. A failing kill is recorded once.
        """
        failure_noted = False

        async def kill() -> None:
            nonlocal failure_noted
            try:
                await self._kill_case(case.run_token)
            except Exception as exc:
                if not failure_noted:
                    failure_noted = True
                    case.observations.append(
                        {
                            "code": "kill_attempt_failed",
                            "kind": "execution",
                            "detail": f"Scoped simulator termination raised an error: {exc}",
                        }
                    )

        await kill()
        deadline = self.loop.time() + grace_s
        for kill_pass in range(1, KILL_MAX_PASSES + 1):
            remaining = max(0.0, deadline - self.loop.time())
            last = kill_pass == KILL_MAX_PASSES or remaining <= KILL_RESCAN_INTERVAL_S
            try:
                return await asyncio.wait_for(
                    asyncio.shield(future), remaining if last else KILL_RESCAN_INTERVAL_S
                )
            except TimeoutError:
                # The wait to the deadline ends the grace, not a clock read after
                # it: asyncio fires a timer up to one clock resolution early
                # (15.6 ms on Windows), so the clock can still read short.
                if last:
                    return None
            await kill()
        return None

    def _handle_case_completion(
        self,
        job_id: str,
        case_id: str,
        outcome: RunOutcome,
    ) -> None:
        execution = self._executions.get(job_id)
        if execution is None:
            return
        future = execution.futures.get(case_id)
        if case_id not in execution.retained_slots:
            if future is not None and not future.done():
                future.set_result(outcome)
            return
        if future is not None and not future.done():
            future.set_result(outcome)
        case = next((item for item in execution.job.cases if item.case_id == case_id), None)
        if case is None:
            return
        # Its artifacts and log are read off the loop, by the end-of-run
        # checks every ending makes (``_retire_late_exit``).
        case.observations.append(
            {
                "code": "late_simulator_exit",
                "kind": "execution",
                "detail": (
                    "The simulator reported exit after its kill grace period; "
                    "final artifact facts were recorded."
                ),
                "evidence": {
                    "reported_raw": outcome.raw_file or None,
                    "raw_size": outcome.raw_size,
                    "exit_error": outcome.error,
                },
            }
        )
        # The permit is free once the process is gone. Read progress off-loop,
        # preserve recovery artifacts, and save the final facts.
        self._background.spawn(
            self._retire_late_exit(execution, case, outcome), key=job_id, loop=self.loop
        )
        self._release_slot(execution, case)
        if execution.live.done and not execution.retained_slots:
            self._executions.pop(job_id, None)

    async def _retire_late_exit(
        self, execution: _Execution, case: ExperimentCase, outcome: RunOutcome
    ) -> None:
        """Record late-exit progress and persist final artifact facts."""
        try:
            await self._end_of_run(
                execution, case, outcome, kept=_keeps_stopped_artifacts(execution.job)
            )
            kept = await self._record_progress_then_remove(execution, case)
            case.failure_evidence = await _with_raw_left(
                execution.job, case, _with_partial_raw(case.failure_evidence, kept)
            )
        finally:
            await self._persist_job(execution)

    async def _record_progress_then_remove(
        self, execution: _Execution, case: ExperimentCase
    ) -> PartialRawProgress | None:
        """Record how far a stopped case's simulator got, then remove its heavy
        artifacts. Returns what the raw kept for reads (``keep_partial_raw``)
        holds, cut to the points a full read reaches, or None.

        In that order, because the partial raw is among what is removed:
        reading it is the last moment anything can say how far the run got.
        The observation is recorded on the loop before the removal starts, so
        nothing that sees the artifacts gone can see the case without it.
        """
        job = execution.job
        raw = experiment_store.case_raw_path(job, case)
        kept: PartialRawProgress | None = None
        try:
            progress, kept = await asyncio.to_thread(
                self._read_progress, job, case, raw, keep=execution.request.keep_partial_raw
            )
            if progress is not None:
                case.observations.append(progress)
        finally:
            await asyncio.to_thread(
                self._remove_case_artifacts, job, case, raw if kept is not None else None
            )
        if kept is not None:
            case.raw_file = raw
        return kept

    @staticmethod
    def _read_progress(
        job: ExperimentJob, case: ExperimentCase, raw: Path | None, *, keep: bool
    ) -> tuple[dict[str, Any] | None, PartialRawProgress | None]:
        """How far a stopped case's simulator got, read off its partial raw
        ``raw``, and, with ``keep``, what that raw holds once cut to the points
        a full read reaches.

        Neither simulator writes progress anywhere else a stopped run keeps:
        LTspice's log carries only its preamble until the run ends, and ngspice
        prints its ``Reference value`` progress to stdout only when it has no
        ``-o`` log, which spicelib always passes — so the ``.log`` and
        ``.exe.log`` of a killed ngspice run hold none either (observed on
        ngspice 42 killed with SIGKILL, and on LTspice 26.1 killed the same way
        under Wine).
        """
        dialect = dialect_for_simulator_name(job.simulator)
        read = _read_raw_progress(case.case_id, raw, dialect)
        if read is None:
            return None, None
        fields, reached = read
        kept = (
            _cut_kept_raw(case.case_id, raw, dialect) if keep and fields["raw_present"] else None
        )
        fact = _progress_fact(
            case.case_id,
            case.run_index,
            fields,
            reached,
            code="partial_progress",
            raw_kept=_keeps_stopped_artifacts(job),
            kept=kept,
        )
        return fact, kept

    async def _end_of_run(
        self, execution: _Execution, case: ExperimentCase, outcome: RunOutcome, *, kept: bool
    ) -> RunOutcome:
        """Make the end-of-run checks on ``case``, whatever path ended its run:
        the one place they run, so a run that completed, one stopped that
        exited within its kill grace and one that exited after it are each
        checked alike. ``kept`` says the run's files stay (a completed run, or
        any run of a recoverable job): only then is the raw read, for its
        names and its subcircuit nodes. Returns ``outcome`` with its log facts.
        """
        outcome = await self._with_logs(execution, outcome)
        if kept:
            self._apply_outcome(execution.job, case, outcome)
        else:
            self._apply_stopped_outcome(execution.job, case, outcome)
        await self._read_measurements(execution.job, case, outcome)
        if kept:
            await self._read_steps(execution, case)
            await self._check_raw_names(execution, case)
            await self._check_subcircuit_nodes(execution, case, outcome.logs)
            await self._check_saves(execution, case)
        return outcome

    async def _read_steps(self, execution: _Execution, case: ExperimentCase) -> None:
        """Keep on ``case`` how its results are stepped (``services.read_steps``),
        unless the job is stopped first: a stop of the job (a cancel, its
        deadline, the process stopping) sets ``cancel_event``, which ends the
        read and its parse at once, and the case keeps its results with no
        steps recorded."""
        if execution.cancel_event.is_set():
            return
        read = self.loop.create_task(
            services.read_steps(execution.job, case, execution.request.state)
        )
        stopped = self.loop.create_task(execution.cancel_event.wait())
        try:
            await asyncio.wait({read, stopped}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopped.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stopped
            if not read.done():
                read.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await read
        if not read.cancelled():
            case.steps = read.result()

    @staticmethod
    async def _with_logs(execution: _Execution, outcome: RunOutcome) -> RunOutcome:
        """``outcome`` with its log facts, read here when its completion did not
        read them (a run that produced). Read after the run's time limit has
        stopped counting, and without the raw, which a log read does not need."""
        if outcome.logs is not None or outcome.logs_error is not None:
            return outcome
        if not outcome.log_file or outcome.log_file == ".":
            return outcome._replace(logs_error="The run left no log")
        from ltspice_mcp.lib.services import AnalysisSource, load_logs_sync

        log = Path(outcome.log_file)
        source = AnalysisSource(
            raw=None,
            log=log,
            console=log.with_suffix(".exe.log"),
            netlist=None,
            dialect=dialect_for_simulator_name(execution.job.simulator),
            identity=None,
            trusted_job_artifact=True,
        )
        try:
            logs = await asyncio.to_thread(load_logs_sync, source, execution.request.state)
        except Exception as exc:
            return outcome._replace(logs_error=f"{type(exc).__name__}: {exc}")
        return outcome._replace(logs=logs)

    @staticmethod
    def _classified(job: ExperimentJob, case: ExperimentCase, outcome: RunOutcome) -> dict:
        """What the simulator said about ``case``'s run, from ``outcome``'s log
        facts, classified with the build the run named (set on ``case`` first),
        so a later read of the same log (the summary recipe) chooses the same
        rules."""
        return dict(
            decoded_run_diagnostics(
                outcome.logs, services.run_producer(job, case), unread=outcome.logs is None
            )
        )

    @staticmethod
    async def _read_measurements(
        job: ExperimentJob, case: ExperimentCase, outcome: RunOutcome
    ) -> None:
        """Keep on ``case`` what its run's log says its measurements did not
        give (``log_types.run_measurement_facts``), read as every reader of a
        measurement reads it (``services.answer_measurements``), with the
        build the run named and the deck it ran; or that the log's
        measurements could not be read."""
        unread = services.measurements_unread(
            outcome.logs, dialect_for_simulator_name(job.simulator)
        )
        if unread is not None or outcome.logs is None:
            case.measurement_facts = {"coverage": unread or "log_unread"}
            return
        section = outcome.logs.section("measurements")
        requested, _ = await asyncio.to_thread(deck_observation_inputs, case.staged_deck)
        names = requested["meas"] if requested is not None else None
        if section["status"] != "parsed":
            # The log printed no measurement: each the deck requests gave none.
            case.measurement_facts = run_measurement_facts({}, names)
            return
        source = services.AnalysisSource(
            raw=None,
            log=case.log_file,
            console=None,
            netlist=case.staged_deck,
            dialect=dialect_for_simulator_name(job.simulator),
            identity=None,
            trusted_job_artifact=True,
        )
        table = await services.answer_measurements(
            source, section["value"], producer=services.run_producer(job, case)
        )
        case.measurement_facts = run_measurement_facts(table, names)

    async def _check_subcircuit_nodes(
        self, execution: _Execution, case: ExperimentCase, logs: DecodedLog | None
    ) -> None:
        """Say on ``case`` when its raw holds no node inside the deck's
        subcircuits (``result_observations.subcircuit_nodes_not_saved``), read
        off the raw's header, the deck as the run's simulator reads it, and
        what the run's log says of its ``.save``."""
        if case.raw_file is None:
            return
        found = await asyncio.to_thread(
            _subcircuit_nodes_observation,
            case.raw_file,
            case.staged_deck,
            _save_refused(logs),
            services.run_producer(execution.job, case),
            run_ngbehavior(self.simulator_class) if is_ngspice(self.simulator_class) else None,
            case.circuit,
        )
        if found is not None:
            case.observations.append(dict(found))

    async def _check_saves(self, execution: _Execution, case: ExperimentCase) -> None:
        """Say on ``case`` which entries of its deck's ``.save`` list its raw
        does not hold (``result_observations.saves_not_stored``), read as
        the lint reads them before the run."""
        if case.raw_file is None:
            return
        found = await asyncio.to_thread(
            _saves_observation,
            case.raw_file,
            case.staged_deck,
            services.run_producer(execution.job, case),
            run_ngbehavior(self.simulator_class) if is_ngspice(self.simulator_class) else None,
            case.circuit,
        )
        if found is not None:
            case.observations.append(dict(found))

    @staticmethod
    async def _check_raw_names(execution: _Execution, case: ExperimentCase) -> None:
        """Say on ``case`` when its raw names subcircuit members otherwise than
        the spelling its deck was read with at submission
        (``ExperimentJob.deck_names_xvii``), as an LTspice under another name,
        never run before, can."""
        expected = execution.job.deck_names_xvii
        if case.raw_file is None or expected is None:
            return
        command = await asyncio.to_thread(raw_writer_command, case.raw_file)
        disagreement = naming_disagreement(expected, command)
        if disagreement is not None:
            case.observations.append(
                {"code": "raw_names_disagree", "kind": "execution", "detail": disagreement}
            )

    @staticmethod
    def _apply_outcome(job: ExperimentJob, case: ExperimentCase, outcome: RunOutcome) -> None:
        case.raw_file = Path(outcome.raw_file) if outcome.raw_file else None
        case.log_file = Path(outcome.log_file) if outcome.log_file else None
        case.other_raws = list(outcome.other_raws)
        case.simulator_version = outcome.simulator_version
        case.log_diagnostics = ExperimentRunner._classified(job, case, outcome)
        if outcome.observations:
            case.observations.extend(outcome.observations)

    @staticmethod
    def _apply_stopped_outcome(
        job: ExperimentJob, case: ExperimentCase, outcome: RunOutcome
    ) -> None:
        """Keep post-kill diagnostics without advertising artifacts we remove."""
        ExperimentRunner._apply_outcome(job, case, outcome)
        case.raw_file = None
        case.other_raws = []

    def _mark_case(
        self,
        execution: _Execution,
        case: ExperimentCase,
        status: Literal["produced", "failed", "cancelled", "skipped"],
        *,
        code: str | None = None,
        error: str | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        if case.status in TERMINAL_CASE_STATUSES:
            return
        case.status = status
        case.failure_code = code
        case.failure_evidence = evidence
        case.error = error
        case.completed_at = now()
        if status in {"failed", "cancelled", "skipped"}:
            execution.job.failures.append(failure_row(case))
        self._checkpoint_case_transition(execution)

    def _checkpoint_case_transition(self, execution: _Execution) -> None:
        """Recount case state and sparsely persist case-level progress."""
        self._recount_completeness(execution.job)
        execution.case_event_count += 1
        total = len(execution.job.cases)
        step = max(1, total // 20) if total else 1
        if execution.job.recovery is None and execution.case_event_count % step == 0:
            execution.request.state.persist_job(execution.job)

    def _release_slot(self, execution: _Execution, case: ExperimentCase) -> None:
        """Give back the permits ``case`` holds, the job's and the runner's,
        unless its simulator may still be running. Call on the event loop.

        The one place that decides it: called when a run ends, when a case's
        task ends in whatever way, and when a simulator that outlived its kill
        exits. It may be called again for a case that holds nothing. Whether a
        simulator may be running is read off the launch, not off the case's
        status, which a stop sets to an end while the launch is still held: a
        case is stamped as its launch passes the gate, which none does after a
        stop, and its future is done once its run reported an end or its
        launch failed.
        """
        case_id = case.case_id
        if case_id not in execution.slots_held:
            return
        future = execution.futures.get(case_id)
        if case.submitted_at is not None and future is not None and not future.done():
            return
        execution.slots_held.discard(case_id)
        execution.retained_slots.discard(case_id)
        execution.semaphore.release()
        self.release_launch_slot()

    def _fail_if_capacity_retained(self, execution: _Execution) -> None:
        if len(execution.retained_slots) < execution.capacity:
            return
        for case in execution.job.cases:
            if case.status != "queued":
                continue
            self._mark_case(
                execution,
                case,
                "failed",
                code="kill_unconfirmed_capacity",
                error=(
                    "All experiment capacity is reserved by simulator processes "
                    "whose exit could not be confirmed"
                ),
            )
            task = execution.case_tasks.get(case.case_id)
            if task is not None:
                task.cancel()
        execution.job.observations.append(
            {
                "code": "kill_unconfirmed_capacity",
                "kind": "execution",
                "detail": (
                    "All concurrency permits remain reserved by unconfirmed "
                    "simulator exits; queued cases were failed without submission."
                ),
            }
        )
        if execution.job.recovery is None:
            execution.request.state.persist_job(execution.job)

    def _request_stop(
        self,
        execution: _Execution,
        reason: JobStopReason,
        *,
        exclude_case_id: str | None = None,
    ) -> None:
        if execution.stop_reason is None:
            execution.stop_reason = reason
            if reason == OWNER_STOPPED:
                # Before any run is stopped below: the one moment both this
                # coordinator and the shutdown's bookkeeping read the runs at.
                execution.live.runs_done_at_owner_stop()
        # A case mid-launch either stamped itself submitted before this point --
        # and is stopped through the kill path, which can actually reach its
        # simulator -- or sees the flag and never launches. Reading the statuses
        # under the same lock is what leaves no third answer.
        with execution.launch_lock:
            execution.cancel_event.set()
            unstarted = [case for case in execution.job.cases if case.status == "queued"]
        for case in unstarted:
            self._terminalize_stopped_case(execution, case)
            task = execution.case_tasks.get(case.case_id)
            if task is not None and case.case_id != exclude_case_id:
                task.cancel()

    def _terminalize_stopped_case(
        self,
        execution: _Execution,
        case: ExperimentCase,
    ) -> None:
        # Reachable for a launched case only through end-of-job reconciliation,
        # which is guarded on "not terminal" alone. Say which one happened
        # rather than assume the case never started: an accounting message that
        # can be false is how a completed run gets read as one that never ran.
        # A case still ``submitted`` was stamped but its launch never returned:
        # a recoverable launch a stop refused while its record was written. It
        # keeps its stamp (the record may hold its launch intent), and it counts
        # as submitted, but no simulator started. A case whose launch returned
        # is ``running`` by the time anything can stop it.
        if case.submitted_at is None:
            stage = "unsubmitted"
        elif case.status == "submitted":
            stage = "launching"
        else:
            stage = "launched"
        if execution.stop_reason == OWNER_STOPPED:
            # The words a reader of the record writes when the process died
            # (``stop_for_owner``), which cannot tell a launched case from one
            # whose launch the record never caught.
            self._mark_case(
                execution, case, "failed", code=OWNER_STOPPED, error=OWNER_STOPPED_CASE_ERROR
            )
        elif execution.stop_reason == "job_deadline":
            self._mark_case(
                execution,
                case,
                "failed",
                code="job_deadline",
                error={
                    "launched": "The experiment deadline elapsed while this case was running",
                    "launching": (
                        "The experiment deadline elapsed while this case's launch was "
                        "being recorded; its simulator was not started"
                    ),
                    "unsubmitted": "The experiment deadline elapsed before this case was submitted",
                }[stage],
            )
        else:
            self._mark_case(
                execution,
                case,
                "cancelled",
                code="cancelled",
                error={
                    "launched": "Cancelled after the simulator was launched",
                    "launching": (
                        "Cancelled while its launch was being recorded; its simulator "
                        "was not started"
                    ),
                    "unsubmitted": "Cancelled before submission",
                }[stage],
            )

    def _reconcile_unfinished_cases(self, execution: _Execution) -> None:
        for case in execution.job.cases:
            if case.status in TERMINAL_CASE_STATUSES:
                continue
            if execution.stop_reason is not None:
                self._terminalize_stopped_case(execution, case)
            else:
                self._mark_case(
                    execution,
                    case,
                    "failed",
                    code="recovery_persistence_failed"
                    if execution.persistence_error is not None
                    else "missing_completion",
                    error=f"Durable checkpoint failed: {execution.persistence_error}"
                    if execution.persistence_error is not None
                    else "The case task ended without a terminal result",
                )

    @staticmethod
    def _recount_completeness(job: ExperimentJob) -> None:
        job.completeness.recount(job.cases, execution_job_id=job.job_id)

    @staticmethod
    def _finish_unstarted_analysis(
        job: ExperimentJob,
        *,
        status: Literal["failed", "cancelled"],
        error: str,
    ) -> None:
        if job.analysis.status not in {"pending", "running"}:
            return
        job.analysis.status = status
        job.analysis.error = error
        job.analysis.completed_at = now()

    async def _run_analysis(self, execution: _Execution) -> bool:
        job = execution.job
        request = execution.request
        if job.analysis.status == "not_requested":
            return False
        if request.analysis_callback is None:
            job.analysis.status = "failed"
            job.analysis.error = (
                "Attached analysis was requested but no analysis callback is wired"
            )
            job.analysis.completed_at = now()
            await self._persist_job(execution)
            return True

        await self._transition_job(execution, "analyzing")
        job.analysis.status = "running"
        job.analysis.started_at = now()
        await self._persist_job(execution)
        try:
            analysis_task = asyncio.ensure_future(request.analysis_callback(job))
            stop_wait = self.loop.create_task(execution.cancel_event.wait())
            done, _ = await asyncio.wait(
                {analysis_task, stop_wait},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_wait in done:
                analysis_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await analysis_task
                if execution.stop_reason == OWNER_STOPPED:
                    stop_analysis_for_owner(job)
                else:
                    job.analysis.status = "cancelled"
                    job.analysis.error = "Attached analysis cancelled"
                return True
            stop_wait.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stop_wait
            result = analysis_task.result()
            job.analysis.result = result
            job.analysis.status = "completed"
            return False
        except Exception as exc:
            job.analysis.status = "failed"
            job.analysis.error = str(exc)
            job.analysis.observations.append(
                {
                    "code": "analysis_failed",
                    "kind": "analysis",
                    "detail": str(exc),
                }
            )
            return True
        finally:
            job.analysis.completed_at = now()
            await self._persist_job(execution)

    async def cancel(
        self,
        job: ExperimentJob,
        *,
        control_token: str | None = None,
        reason: Literal["cancelled"] | OwnerStopped = "cancelled",
    ) -> list[dict[str, Any]]:
        """Stop further submissions and kill active cases when authorized.

        ``reason`` is what the stopped cases record: an explicit cancel, or
        ``OWNER_STOPPED`` when this process is shutting down, which a resume
        retries by default as it does a case a crash left.

        Without the job's token, only the session that runs the job may stop
        it, which its registry answers (``JobRegistry.owns``); the execution
        this runner holds is what reaches that registry.
        """
        execution = self._executions.get(job.job_id)
        owned = execution is not None and execution.request.state.job_registry.owns(job)
        if not experiment_store.control_authorized(job, control_token, owned=owned):
            raise CancelNotAuthorized(
                f"Cancellation is not authorized for experiment job {job.job_id}"
            )
        if execution is None:
            if finished(job):
                return []
            raise ExperimentCancellationError(
                f"Experiment job {job.job_id} is not owned by a live coordinator in this process"
            )
        # The record this execution runs, whichever copy the caller resolved.
        job = execution.job
        if execution.live.done:
            retained = [
                case.run_token for case in job.cases if case.case_id in execution.retained_slots
            ]
            if retained:
                await asyncio.gather(
                    *(self._kill_case(token) for token in retained),
                    return_exceptions=True,
                )
            return []
        # Claim the transitions before anything can suspend this coroutine.
        # Cancels of one job run on the one loop that owns its coordinator, so
        # the read and the claim below are indivisible with respect to every
        # other cancel of it — which is what makes "one transition, one
        # acknowledgement" hold for a case that is still running.
        before = {
            case.case_id: case.status
            for case in job.cases
            if case.status not in TERMINAL_CASE_STATUSES
            and case.case_id not in execution.claimed_cancel_priors
        }
        execution.claimed_cancel_priors.update(before)
        self._request_stop(execution, reason)
        await execution.live.wait()
        return [
            cancel_receipt_row(case, before[case.case_id], case.status)
            for case in job.cases
            if case.case_id in before
        ]

    async def _kill_case(self, token: str) -> None:
        await asyncio.to_thread(self._kill_by_token, token, "experiment case")

    def _remove_case_artifacts(
        self, job: ExperimentJob, case: ExperimentCase, kept: Path | None = None
    ) -> None:
        """Best-effort removal of a killed case's exact heavy-artifact paths,
        all but the raw ``kept`` for reads."""
        if _keeps_stopped_artifacts(job):
            return
        raw_extension = raw_extension_for(self.simulator_class)
        run_suffix = ".cir" if case.native_statistics else case.staged_deck.suffix or ".net"
        # The job's own run directory, which is also what the record persists —
        # the same reconstruction the crash reconciliation uses to FIND these.
        run_dir = job.output_folder or run_dir_in(self.output_folder, job.job_id)
        run_netlist = run_dir / f"{case.run_token}{run_suffix}"
        raw = run_netlist.with_suffix(raw_extension)
        paths = {run_netlist, raw, *(other_raw_path(raw, kind) for kind in OTHER_RAW_KINDS)}
        if case.raw_file is not None:
            paths.add(case.raw_file)
        if case.log_file is not None:
            paths.add(case.log_file.with_suffix(raw_extension))
        paths.discard(kept)
        for path in paths:
            with contextlib.suppress(OSError):
                path.unlink()


def _keeps_stopped_artifacts(job: ExperimentJob) -> bool:
    """Whether a stopped case's run files stay on disk: a recoverable job's do."""
    return job.recovery is not None


def _with_partial_raw(
    evidence: dict[str, Any] | None, kept: PartialRawProgress | None
) -> dict[str, Any] | None:
    """A stopped case's evidence, with what the raw it kept for reads holds."""
    if kept is None:
        return evidence
    held = {"points": kept.points, "axis": kept.axis, "last_axis_value": kept.last_axis_value}
    return {**(evidence or {}), PARTIAL_RAW_KEY: held}


async def _with_raw_left(
    job: ExperimentJob, case: ExperimentCase, evidence: dict[str, Any] | None
) -> dict[str, Any] | None:
    """A stopped case's evidence, with the raw its run left where the job
    keeps one: only a recoverable job does, so no other names a file that was
    removed."""
    if not _keeps_stopped_artifacts(job):
        return evidence
    named = await asyncio.to_thread(raw_left_evidence, experiment_store.case_raw_path(job, case))
    return {**(evidence or {}), **named} or None


def _stop_bound(execution: _Execution, reason: StopReason) -> tuple[str, dict[str, Any]]:
    """Why the coordinator stopped a case, and the bound behind it as evidence."""
    if reason == "run_timeout":
        origin = (
            " (the server default)" if execution.run_timeout_source == "server_default" else ""
        )
        return f"the run timeout of {execution.run_timeout_s:g}s{origin} elapsed", {
            "run_timeout_s": execution.run_timeout_s,
            "run_timeout_source": execution.run_timeout_source,
        }
    if reason == "job_deadline":
        deadline = execution.request.job_deadline_s
        return f"the job deadline of {deadline:g}s elapsed", {"job_deadline_s": deadline}
    if reason == OWNER_STOPPED:
        return "the process running the job stopped", {}
    return "the job was cancelled", {}


def _stopped_run_evidence(limits: dict[str, Any], outcome: RunOutcome) -> dict[str, Any] | None:
    """What a stopped case keeps from the run the coordinator killed.

    The limit that applied, then whatever the outcome collector read off the
    killed run: its exit code, a cause the log names (``log_failure_code``,
    omitted when the collector fell back to ``execution_failed`` because the
    log named nothing), that cause's own evidence, and the log excerpt. The
    collector's ``error`` text is not kept: it describes a run that ended on
    its own, which a killed run did not. Nor is what it says the run left
    (``run_end.RunLeft``): ``partial_progress`` says how far a stopped run got
    and whether its raw is kept.
    """
    read = {
        key: value
        for key, value in (outcome.failure_evidence or {}).items()
        if key not in (RAW_LEFT_KEY, RAW_LEFT_HOLDS_KEY)
    }
    evidence: dict[str, Any] = {**limits, **read}
    if outcome.failure_code and outcome.failure_code != "execution_failed":
        evidence["log_failure_code"] = outcome.failure_code
    if outcome.log_excerpt:
        evidence["log_excerpt"] = outcome.log_excerpt
    return evidence or None


def _cut_kept_raw(
    case_id: str, raw: Path | None, dialect: str | None
) -> PartialRawProgress | None:
    """``raw`` cut to the points a full read reaches; None, the raw left to be
    removed, when it holds none or cannot be cut."""
    if raw is None:
        return None
    try:
        return cut_partial_raw(raw, dialect)
    except OSError:
        logger.warning("could not cut the raw of case %s", case_id, exc_info=True)
        return None


def _raw_progress(raw: Path | None, dialect: str | None) -> tuple[dict[str, Any], str]:
    """How far a case's raw has got, as evidence fields and a phrase for a detail."""
    try:
        progress = read_partial_raw_progress(raw, dialect) if raw is not None else None
        present = raw is not None
    except FileNotFoundError:
        progress, present = None, False
    if progress is None:
        fields: dict[str, Any] = {
            "raw_present": present,
            "points": None if present else 0,
            "last_axis_value": None,
        }
        phrase = "a file at its raw path that is not a readable raw" if present else "no raw file"
        return fields, phrase
    fields = {
        "raw_present": True,
        "raw_bytes": progress.raw_bytes,
        "header_complete": progress.header_complete,
        "plot": progress.plot,
        "axis": progress.axis,
        "points": progress.points,
        "last_axis_value": progress.last_axis_value,
    }
    if progress.stepped:
        fields["stepped"] = True
    phrase = points_reached(progress.points, progress.axis, progress.last_axis_value)
    if progress.stepped and progress.axis is not None and progress.last_axis_value is not None:
        phrase += " within the current .step"
    if progress.plot:
        phrase += f" of its {progress.plot}"
    return fields, phrase


def _read_raw_progress(
    case_id: str, raw: Path | None, dialect: str | None
) -> tuple[dict[str, Any], str] | None:
    """``_raw_progress`` of a case's raw, or None when the read fails, which is
    logged: neither a case's outcome nor a status call may depend on it."""
    try:
        return _raw_progress(raw, dialect)
    except Exception:
        logger.warning("could not read the raw of case %s", case_id, exc_info=True)
        return None


def _progress_fact(
    case_id: str,
    run_index: int,
    fields: dict[str, Any],
    reached: str,
    *,
    code: Literal["partial_progress", "run_progress"],
    running_s: float | None = None,
    raw_kept: bool = False,
    kept: PartialRawProgress | None = None,
) -> dict[str, Any]:
    """One case's progress fact, from its raw's ``_raw_progress``.

    ``partial_progress`` for a case that was stopped, which also carries
    ``raw_kept``, whether that raw stays on disk once the case's run files are
    removed: a recoverable job's does, and so does one ``kept`` for reads, cut
    to the points a full read reaches. ``run_progress`` for one still running,
    which also carries ``running_s``. A case with no raw on disk says so rather
    than going quiet, and the detail names the case because a receipt merges
    every case's observations into one job-level list.
    """
    evidence: dict[str, Any] = {"case_id": case_id, "run_index": run_index}
    if code == "partial_progress":
        detail = f"Case {case_id} was stopped after its simulator wrote {reached}."
        raw_kept = (raw_kept or kept is not None) and fields["raw_present"]
        if kept is not None:
            held = points_reached(kept.points, kept.axis, kept.last_axis_value)
            detail += (
                f" The raw is kept with its first {held}, as far as a full read reaches, "
                "and reads of this case take it."
            )
        elif fields["raw_present"]:
            detail += (
                " The raw is kept, because the job is recoverable."
                if raw_kept
                else " The raw is removed with the case's other run files."
            )
        evidence["raw_kept"] = raw_kept
    else:
        elapsed = (
            f"has been running for {running_s:.0f}s" if running_s is not None else "is running"
        )
        detail = f"Case {case_id} {elapsed}; its simulator has written {reached} so far."
        evidence["running_s"] = round(running_s, 1) if running_s is not None else None
    return {
        "code": code,
        "kind": "execution",
        "detail": detail,
        "evidence": {**evidence, **fields},
    }


async def live_run_progress(
    job: ExperimentJob, *, case_ids: Collection[str] | None = None
) -> dict[str, dict[str, Any]]:
    """A ``run_progress`` observation for each case of ``job`` still running,
    or with ``case_ids``, for each of those cases still running (the refusal of
    a read of one, ``services.case_refusal``).

    Keyed by case id, for a receipt to attach to the cases that are still
    running when it is built. Read when someone asks for the job, never on a
    timer, so a job nobody watches costs nothing; each read is one raw's header
    and last record (the tail, for an ASCII raw), off the loop, for at most as
    many cases as the job has in flight. The raw's path comes from the record,
    so a job another process owns reads the same way.

    With no default run timeout this is what shows a stuck case: its point
    count stops moving from one read to the next while ``running_s`` grows.
    """
    moment = now()
    targets = [
        (
            case.case_id,
            case.run_index,
            experiment_store.case_raw_path(job, case),
            (moment - case.submitted_at).total_seconds() if case.submitted_at else None,
        )
        for case in job.cases
        if case.status in ACTIVE_CASE_STATUSES and (case_ids is None or case.case_id in case_ids)
    ]
    if not targets:
        return {}
    return await asyncio.to_thread(
        _read_live_progress, targets, dialect_for_simulator_name(job.simulator)
    )


def _read_live_progress(
    targets: list[tuple[str, int, Path | None, float | None]],
    dialect: str | None,
) -> dict[str, dict[str, Any]]:
    observations: dict[str, dict[str, Any]] = {}
    for case_id, run_index, raw, running_s in targets:
        read = _read_raw_progress(case_id, raw, dialect)
        if read is not None:
            observations[case_id] = _progress_fact(
                case_id, run_index, *read, code="run_progress", running_s=running_s
            )
    return observations


def _saves_observation(
    raw: Path, deck: Path, producer: Producer, ngbehavior: str | None, circuit: str
) -> Observation | None:
    """``saves_not_stored`` for a run: its deck's ``.save`` list as the lint
    reads it for ``producer`` (``lint_rules.save_list``), against the traces
    its raw's header holds. None for a deck with no ``.save`` list, and where
    the raw or the deck cannot be read, which other observations report."""
    from ltspice_mcp.lib.device_names import naming_for
    from ltspice_mcp.lib.encoding import read_spice_text
    from ltspice_mcp.lib.lint_rules import save_list
    from ltspice_mcp.lib.raw_parser import first_plot_traces
    from ltspice_mcp.lib.result_observations import saves_not_stored

    traces = first_plot_traces(raw)
    if traces is None:
        return None
    try:
        text = read_spice_text(deck)
    except OSError:
        return None
    saves = save_list(text, deck, producer, ngbehavior=ngbehavior)
    if saves is None:
        return None
    return saves_not_stored(saves, traces, naming_for(producer), circuit=circuit)


def _save_refused(logs: DecodedLog | None) -> bool | None:
    """Whether a run's log says LTspice refused a ``.save`` of its deck
    (``log_conditions.save_refused``), or None where the log was not read."""
    if logs is None or "log" in logs.captured.absent:
        return None
    found = logs.section("diagnostics")["value"]
    return None if found is None else found.get("save_refused", False)


def _subcircuit_nodes_observation(
    raw: Path,
    deck: Path,
    save_refused: bool | None,
    producer: Producer,
    ngbehavior: str | None,
    circuit: str,
) -> Observation | None:
    """``subcircuit_nodes_not_saved`` for a run: the traces its raw's header
    holds, and the deck flattened as ``producer`` reads it, with how many
    ``.save`` cards it and its includes have and whether the run's log refused one. None for a
    run on another family, and where the raw or the deck cannot be read, which
    other observations report."""
    from ltspice_mcp.errors import NetlistError
    from ltspice_mcp.lib.hierarchy import SUPPORTED_FAMILIES, SemanticProfile
    from ltspice_mcp.lib.netlist_graph import (
        NetlistGraphError,
        flatten_graph,
        parse_netlist_graph,
    )
    from ltspice_mcp.lib.raw_parser import first_plot_traces
    from ltspice_mcp.lib.spice_lex import SpiceLexError

    if producer.family not in SUPPORTED_FAMILIES:
        return None
    traces = first_plot_traces(raw)
    if traces is None:
        return None
    try:
        profile = SemanticProfile.of(producer, ngbehavior)
        graph = parse_netlist_graph(deck, reader=profile)
        flat = flatten_graph(graph)
    except (NetlistError, NetlistGraphError, SpiceLexError, OSError, ValueError):
        return None
    return subcircuit_nodes_not_saved(
        flat, traces, profile.names, saves=graph.saves, save_refused=save_refused, circuit=circuit
    )
