"""Reading and writing the experiment job record.

The record's shape lives here; where it lives on disk is ``lib/store.py``, and
every path below comes from a :class:`~ltspice_mcp.lib.store.Store`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import secrets
import sys
from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ltspice_mcp.errors import JobRecordUnreadableError
from ltspice_mcp.lib import now, parse_iso_datetime, read_text_file
from ltspice_mcp.lib.experiment_types import (
    AnalysisStage,
    CaseSteps,
    Completeness,
    ExperimentCase,
    ExperimentJob,
    ManifestEntry,
    SourceRecord,
)
from ltspice_mcp.lib.filelock import file_lock
from ltspice_mcp.lib.job_lifecycle import (
    RUNS_RECOVERED,
    fail_as_owner_stopped,
    finished,
    reconcile_experiment_restart,
    stop_for_owner,  # noqa: TID251 - a record whose owner died has no live job
)
from ltspice_mcp.lib.job_types import NON_TERMINAL_LIVE_STATUSES, TERMINAL_STATUSES
from ltspice_mcp.lib.native_records import NativeCaseRecord
from ltspice_mcp.lib.recovery_records import CaseRecovery, JobRecovery, RecoveryError
from ltspice_mcp.lib.redirect import canonical, redirect_below, same_location
from ltspice_mcp.lib.simulator import raw_extension_for
from ltspice_mcp.lib.simulator_build import SimulatorExecutable
from ltspice_mcp.lib.store import (
    KIND_CANCELLATION,
    KIND_CIRCUIT_INDEX,
    KIND_EXPERIMENT,
    KIND_REQUEST_INDEX,
    OwnerLiveness,
    Store,
    accept,
    atomic_write_json,
    envelope,
    owner_liveness,
    owner_start_of,
    owner_start_record,
    owner_unknown_observation,
    pid_of,
    validate_job_id,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# The record's observations list
# ---------------------------------------------------------------------------
#
# ``observations`` is a plain ``list[dict]`` with no schema, so every scan of it
# has to decide the same two things: how an entry's code is spelled, and what to
# do with an entry that is not a mapping at all (a record written by an older
# build can carry anything JSON allows). ``replace_code`` answers both once,
# beside ``owner_unknown_observation`` and the other named observation
# constructors.


def replace_code(observations: list[Any], code: str, observation: dict[str, Any]) -> None:
    """Drop every entry carrying ``code`` and append ``observation`` instead.

    For a fact that supersedes another rather than sitting beside it.
    """
    observations[:] = [
        item
        for item in observations
        if not (isinstance(item, Mapping) and item.get("code") == code)
    ]
    observations.append(observation)


CANONICALIZER_VERSION = 6
# How a request's identity was computed — NOT a storage schema version. It says
# which fields the canonical fingerprint covers, so a reused ``request_id``
# whose record was hashed under an older definition raises the loud idempotency
# conflict instead of silently mis-comparing fingerprints.
#   2: execution.wait_s left the fingerprint (the dwell bounds only the
#      response, so a different dwell is the same experiment).
#   3: the measurements recipe gained histogram_bins, which participates
#      (asking for bins computes something new), so a request carrying that
#      recipe hashes different bytes than it did before the field existed.
#   4: .step selection moved off the recipes onto the attached analyze block,
#      which now carries step/all_steps of its own — so every attached request
#      hashes two more keys than it did before the move.
#   5: assignment variations include an instances list, and mismatch rules
#      carry an optional exact instance selector in their normalized payload.
#   6: attached analysis includes plot_index and dialect, which select the
#      result data and participate even when normalized to their defaults.

FOREIGN_RECORD_POLL_S = 0.5
"""How often a server re-reads a record another server process writes: the
owner looking for a cancellation request, and a waiter looking for the owner's
progress. Processes share no event, so the record on disk is polled."""


def cancellation_requested(job_id: str, working_dir: Path) -> bool:
    """Whether an authorized durable cancellation marker exists."""
    return Store(working_dir).cancellation(job_id).is_file()


def holds_control_token(job: ExperimentJob, control_token: str | None) -> bool:
    """Whether ``control_token`` is ``job``'s control token: the capability by
    which a caller other than the job's owning process cancels or resumes it."""
    return (
        control_token is not None
        and bool(job.control_token)
        and secrets.compare_digest(control_token, job.control_token)
    )


def control_authorized(job: ExperimentJob, control_token: str | None, *, owned: bool) -> bool:
    """Whether a caller may cancel or resume ``job``: the session that runs it
    (``owned``, which its registry answers, ``JobRegistry.owns``) or a holder
    of its control token.

    The process identity a record names never answers it, this process's
    included: another session in this process does not run the job, and a
    dead server's record can name this process's pid once the pid is reused.
    That identity only answers whether another process that owns the job is
    still alive (``store.owner_liveness``).
    """
    return owned or holds_control_token(job, control_token)


def request_cancellation(
    job_id: str,
    working_dir: Path,
    control_token: str,
) -> ExperimentJob | None:
    """Authorize and durably request cancellation under the submission gate.

    The marker contains no authority token. The latest persisted coordinator
    record is re-read while the cross-process gate is held so a stale in-memory
    view cannot authorize cancellation.

    The gate's promise: once this returns, no case of the job passes the gate
    (``ExperimentRunner._submit_case_under_cancel_gate``), and every case that
    passed it before and is still running when the job's owner reads the
    marker is stopped by it, before its simulator starts or by killing it. A launch holds the gate only
    for its decision, so this waits on no launch, no record write and no event
    loop (``tests/test_loop_waits.py``): at most the lock's own timeout behind
    another decision or cancel.
    """
    store = Store(working_dir)
    with file_lock(store.cancellation_lock(job_id)):
        job = load_job(job_id, working_dir)
        if job is None:
            return None
        # Only for a job this process does not run: the token is the authority.
        if not control_authorized(job, control_token, owned=False):
            raise PermissionError(f"Cancellation is not authorized for experiment job {job_id}")
        store.ensure_root()
        atomic_write_json(
            store.cancellation(job_id),
            envelope(
                KIND_CANCELLATION,
                job_id=job_id,
                requested_at=now().isoformat(),
            ),
        )
        return job


def _path_or_none(value: Any) -> Path | None:
    if value is None or str(value) in ("", "."):
        return None
    return Path(str(value))


def serialize_job(job: ExperimentJob) -> dict[str, Any]:
    """Return the durable JSON shape for an experiment coordinator."""
    _validate_recovery_job(job)
    cases: list[dict[str, Any]] = []
    for case in job.cases:
        cases.append(
            {
                "case_id": case.case_id,
                "run_index": case.run_index,
                "circuit": case.circuit,
                "circuit_path": str(case.circuit_path),
                "staged_deck": str(case.staged_deck),
                "deck_sha256": case.deck_sha256,
                "assignments": case.assignments,
                "status": case.status,
                "raw_file": str(case.raw_file) if case.raw_file else None,
                "log_file": str(case.log_file) if case.log_file else None,
                "other_raws": case.other_raws,
                "error": case.error,
                "failure_code": case.failure_code,
                "failure_evidence": case.failure_evidence,
                "observations": case.observations,
                "submitted_at": case.submitted_at.isoformat() if case.submitted_at else None,
                "completed_at": case.completed_at.isoformat() if case.completed_at else None,
                "run_token": case.run_token,
                **(case.legacy_step_fields or {}),
                **({"steps": case.steps.to_record()} if case.steps is not None else {}),
                "native_statistics": (
                    case.native_statistics.to_record() if case.native_statistics else None
                ),
                "simulator_version": case.simulator_version,
                # Left out when empty, so a record written before they existed
                # reads back to the bytes it was written as.
                **({"result_digest": case.result_digest} if case.result_digest else {}),
                **({"assigned": case.assigned} if case.assigned else {}),
                **(
                    {"log_diagnostics": case.log_diagnostics}
                    if case.log_diagnostics is not None
                    else {}
                ),
                **(
                    {"measurement_facts": case.measurement_facts}
                    if case.measurement_facts is not None
                    else {}
                ),
                "recovery": case.recovery.to_record() if case.recovery is not None else None,
            }
        )

    sources: list[dict[str, Any]] = []
    for source in job.sources:
        sources.append(
            {
                "circuit": source.circuit,
                "path": str(source.path),
                "sha256": source.sha256,
                "staged_deck": str(source.staged_deck),
                "manifest": [asdict(entry) for entry in source.manifest],
                "linter_version": source.linter_version,
                "simulator": source.simulator,
                "dialect": source.dialect,
                "lint_findings": source.lint_findings,
                # Written only when recorded, as simulator_selector is.
                **({"checks": source.checks} if source.checks is not None else {}),
            }
        )

    analysis = {
        "status": job.analysis.status,
        "request": job.analysis.request,
        "result": job.analysis.result,
        "error": job.analysis.error,
        "started_at": job.analysis.started_at.isoformat() if job.analysis.started_at else None,
        "completed_at": (
            job.analysis.completed_at.isoformat() if job.analysis.completed_at else None
        ),
        "observations": job.analysis.observations,
    }
    return envelope(
        KIND_EXPERIMENT,
        job_id=job.job_id,
        request_id=job.request_id,
        fingerprint=job.fingerprint,
        canonicalizer_version=job.canonicalizer_version,
        control_token=job.control_token,
        pid=job.owner_pid,
        owner_start=owner_start_record(job.owner_pid, job.owner_start),
        simulator=job.simulator,
        # Written only when recorded: a record from before the field, a
        # recovery candidate among them, re-serializes to its own keys.
        **({"simulator_selector": job.simulator_selector} if job.simulator_selector else {}),
        status=job.status,
        started_at=job.started_at.isoformat(),
        completed_at=job.completed_at.isoformat() if job.completed_at else None,
        error=job.error,
        output_folder=str(job.output_folder) if job.output_folder else None,
        simulator_executable=(
            job.simulator_executable.to_record() if job.simulator_executable else None
        ),
        # Left out only for a record read without it, and for a resumed
        # attempt made from one: a record written before the field
        # re-serializes to its own keys. A job submitted by this release and
        # a record that held the key, null included, keep it.
        **({} if job.deck_names_xvii_unrecorded else {"deck_names_xvii": job.deck_names_xvii}),
        completeness=asdict(job.completeness),
        cases=cases,
        sources=sources,
        failures=job.failures,
        observations=job.observations,
        artifacts=job.artifacts,
        analysis=analysis,
        recovery=job.recovery.to_record() if job.recovery is not None else None,
        **({"unstaged_checks": job.unstaged_checks} if job.unstaged_checks else {}),
    )


def save_job(job: ExperimentJob) -> Path:
    """Persist an experiment at its validated working-store path."""
    validate_job_id(job.job_id)
    root = canonical(job.store_path.parent)
    expected = root / f"{job.job_id}.json"
    # Whether the record redirects is answered from what is on disk: a writer
    # of the same job may create or replace the file at this moment, which on
    # Windows can leave a resolved path's text with the ``\\?\`` prefix on.
    if job.store_path.name != expected.name or redirect_below(expected, root) is not None:
        raise ValueError(f"Experiment store path is not contained: {job.store_path}")
    job.store_path = expected
    atomic_write_json(expected, serialize_job(job))
    logger.debug("Persisted experiment job %s to %s", job.job_id, expected)
    return expected


def save_request_index(
    *,
    request_id: str,
    fingerprint: str,
    canonicalizer_version: int,
    job_id: str,
    working_dir: Path,
) -> Path:
    """Write the durable request-id mapping."""
    validate_job_id(job_id)
    store = Store(working_dir)
    store.ensure_root()
    path = store.request_index(request_id)
    atomic_write_json(
        path,
        envelope(
            KIND_REQUEST_INDEX,
            request_id=request_id,
            fingerprint=fingerprint,
            canonicalizer_version=canonicalizer_version,
            job_id=job_id,
            created_at=now().isoformat(),
        ),
    )
    return path


def load_request_index(request_id: str, working_dir: Path) -> dict[str, Any] | None:
    """Load the exact request-id index entry, rejecting hash collisions."""
    path = Store(working_dir).request_index(request_id)
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable experiment request index %s: %s", path, exc)
        return None
    if not accept(data, path, kind=KIND_REQUEST_INDEX, log=logger):
        return None
    if data.get("request_id") != request_id:
        logger.warning("Ignoring mismatched experiment request index %s", path)
        return None
    return data


def register_circuits(job: ExperimentJob, working_dir: Path) -> list[Path]:
    """Index this job under every distinct circuit it ran, in the working store.

    This replaces the pointer file that used to be written next to each source
    circuit and named an absolute path back into the store. That path had to be
    re-validated on every read (a tampered one could name a record outside the
    store), and it could only ever resolve for the session whose working
    directory it happened to name — so a pointer beside a circuit was already
    unusable from anywhere else. An index inside the store carries a job id and
    nothing else: there is no path to validate, and discovery is scoped to the
    store that owns the records, which is where it always actually was.
    """
    store = Store(working_dir)
    store.ensure_root()
    saved: list[Path] = []
    seen: set[Path] = set()
    for source in job.sources:
        try:
            circuit = source.path.resolve()
        except OSError:
            circuit = source.path
        if circuit in seen:
            continue
        seen.add(circuit)
        path = store.circuit_index(circuit, job.job_id)
        atomic_write_json(
            path,
            envelope(
                KIND_CIRCUIT_INDEX,
                job_id=job.job_id,
                circuit=str(circuit),
                created_at=now().isoformat(),
            ),
        )
        saved.append(path)
    return saved


def _manifest_entry(data: dict[str, Any]) -> ManifestEntry:
    return ManifestEntry(
        path=Path(str(data.get("path", ""))),
        sha256=str(data.get("sha256", "")),
        staged=bool(data.get("staged", False)),
        live=bool(data.get("live", False)),
        staged_path=_path_or_none(data.get("staged_path")),
        reason=data.get("reason"),
        section=data.get("section"),
    )


def _source_record(data: dict[str, Any]) -> SourceRecord:
    return SourceRecord(
        circuit=str(data.get("circuit", "")),
        path=Path(str(data.get("path", ""))),
        sha256=str(data.get("sha256", "")),
        staged_deck=Path(str(data.get("staged_deck", ""))),
        manifest=[
            _manifest_entry(item) for item in data.get("manifest", []) if isinstance(item, dict)
        ],
        linter_version=str(data.get("linter_version", "")),
        simulator=str(data.get("simulator", "")),
        dialect=data.get("dialect"),
        lint_findings=list(data.get("lint_findings") or []),
        checks=checks if isinstance(checks := data.get("checks"), dict) else None,
    )


def _case_record(data: dict[str, Any]) -> ExperimentCase:
    return ExperimentCase(
        case_id=str(data.get("case_id", "")),
        run_index=int(data.get("run_index", 0)),
        circuit=str(data.get("circuit", "")),
        circuit_path=Path(str(data.get("circuit_path", ""))),
        staged_deck=Path(str(data.get("staged_deck", ""))),
        deck_sha256=str(data.get("deck_sha256", "")),
        assignments=dict(data.get("assignments") or {}),
        status=str(data.get("status", "queued")),  # type: ignore[arg-type]
        raw_file=_path_or_none(data.get("raw_file")),
        log_file=_path_or_none(data.get("log_file")),
        other_raws=[str(kind) for kind in data.get("other_raws") or []],
        error=data.get("error"),
        failure_code=data.get("failure_code"),
        failure_evidence=data.get("failure_evidence"),
        observations=list(data.get("observations") or []),
        submitted_at=parse_iso_datetime(data.get("submitted_at")),
        completed_at=parse_iso_datetime(data.get("completed_at")),
        run_token=str(data.get("run_token", "")),
        steps=(
            CaseSteps.from_record(data["steps"]) if isinstance(data.get("steps"), dict) else None
        ),
        legacy_step_fields=(
            {key: data[key] for key in ("step_index", "step_values") if key in data} or None
        ),
        native_statistics=(
            NativeCaseRecord.from_record(data["native_statistics"])
            if data.get("native_statistics") is not None
            else None
        ),
        simulator_version=_optional_str(data.get("simulator_version")),
        result_digest=_optional_str(data.get("result_digest")),
        assigned=dict(data.get("assigned") or {}),
        log_diagnostics=(
            dict(data["log_diagnostics"])
            if isinstance(data.get("log_diagnostics"), dict)
            else None
        ),
        measurement_facts=(
            dict(data["measurement_facts"])
            if isinstance(data.get("measurement_facts"), dict)
            else None
        ),
        recovery=(
            CaseRecovery.from_record(data["recovery"])
            if data.get("recovery") is not None
            else None
        ),
    )


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _analysis_stage(data: dict[str, Any] | None) -> AnalysisStage:
    raw = data or {}
    return AnalysisStage(
        status=str(raw.get("status", "not_requested")),  # type: ignore[arg-type]
        request=raw.get("request"),
        result=raw.get("result"),
        error=raw.get("error"),
        started_at=parse_iso_datetime(raw.get("started_at")),
        completed_at=parse_iso_datetime(raw.get("completed_at")),
        observations=list(raw.get("observations") or []),
    )


def case_raw_path(job: ExperimentJob, case: ExperimentCase) -> Path | None:
    """Where a case's raw is, or is being written: as recorded, else by its run token.

    The runner names every artifact ``{run_token}.{ext}`` inside the job's
    output folder, the raw with the simulator class's ``raw_extension``
    (``simulator.raw_extension_for``). None for a record written before that
    folder was persisted.
    """
    if job.output_folder is None or not case.run_token:
        return None
    extension = raw_extension_for(job.simulator)
    return case.raw_file or job.output_folder / f"{case.run_token}{extension}"


def case_at_path(job: ExperimentJob, path: Path) -> ExperimentCase | None:
    """The case of ``job`` whose run wrote the file at ``path``, or None.

    A file is a case's only where the runner put it: in the job's output
    folder (the same place, however each is spelled), named for the case's
    run token (``{run_token}.raw``, ``{run_token}.log``,
    ``{run_token}.op.raw``). The same name in any other folder is not the
    job's. Only ``services.result_run_end`` asks this, which answers a read
    of a job's file by its path with the job's own answer. Blocking: it
    compares folders on disk."""
    folder = job.output_folder
    if folder is None or not same_location(folder, path.parent):
        return None
    token = path.name.partition(".")[0]
    return next((case for case in job.cases if case.run_token == token), None)


#: The observation a job records when it withdraws the produced cases an
#: earlier release counted from their files alone (``_withdraw_unproven_runs``).
RUNS_WITHDRAWN = "recovered_runs_withdrawn"


def _withdraw_unproven_runs(job: ExperimentJob) -> None:
    """Fail the cases an earlier release counted as produced without a record
    that their runs ended.

    Releases before the server recorded the end of a run promoted a case,
    after the process running its job died, on a raw with a valid header and
    a log, which ngspice and LTspice write when a run starts: a killed run
    read as one that ended (``run_end``). Their observation carries no
    ``run_end``. Each case it names that is still produced is asked again of
    ``run_end.recorded_run_end``; one with no record fails as a case the
    stopped process left, and the observation is replaced by one naming the
    cases withdrawn. The record is written back once (``restart_reconciled``),
    after which it carries no such observation. A recoverable job never had
    that rescue.
    """
    from ltspice_mcp.lib.run_end import (
        RunEnded,
        recorded_run_end,  # noqa: TID251 - withdraws a rescue made without a record
    )

    if job.recovery is not None or job.status not in TERMINAL_STATUSES:
        return
    unproven = [
        item
        for item in job.observations
        if isinstance(item, Mapping)
        and item.get("code") == RUNS_RECOVERED
        and not (isinstance(item.get("evidence"), Mapping) and "run_end" in item["evidence"])
    ]
    if not unproven:
        return
    named = {
        str(case_id)
        for item in unproven
        if isinstance(item.get("evidence"), Mapping)
        for case_id in item["evidence"].get("case_ids") or ()
    }
    withdrawn: list[ExperimentCase] = []
    for case in job.cases:
        if case.case_id not in named or case.status != "produced":
            continue
        ended = recorded_run_end(job, case)
        if isinstance(ended, RunEnded):
            continue
        case.failure_evidence = ended.evidence()
        case.raw_file = None
        case.log_file = None
        case.other_raws = []
        case.result_digest = None
        withdrawn.append(case)
    if not withdrawn:
        return
    # Each keeps its end and build: the earlier release read both off the run.
    fail_as_owner_stopped(job, withdrawn, stopped_at=None)
    job.observations[:] = [item for item in job.observations if item not in unproven]
    job.observations.append(
        {
            "code": RUNS_WITHDRAWN,
            "kind": "reconciliation",
            "detail": (
                f"{len(withdrawn)} case(s) an earlier release counted as produced after "
                "the process running the job stopped had no record that their runs "
                "ended, so they count as failed; submit their circuits again to run them."
            ),
            "evidence": {"case_ids": [case.case_id for case in withdrawn]},
        }
    )
    job.restart_reconciled = True


def _reconcile_restart(job: ExperimentJob, *, liveness: OwnerLiveness) -> None:
    if job.status not in NON_TERMINAL_LIVE_STATUSES:
        _withdraw_unproven_runs(job)
        return
    if liveness is OwnerLiveness.UNKNOWN:
        # Not an answer, so not grounds to take a peer's live experiment away
        # from it. Keep the recorded status and say why it was not checked.
        job.observations.append(owner_unknown_observation(job.owner_pid))
        return
    if not liveness.is_dead:
        return
    # Say so on the job itself. Whoever loaded this record has to write the
    # reconciliation back, and that decision is this function's answer to give
    # rather than something each caller re-derives from the report channel.
    job.restart_reconciled = True
    runs_were_finished = finished(job, "runs")
    # A stored record, read off the loop and saved only every few case events:
    # every unfinished case is asked whether its run ended (not ``live``).
    reconcile_experiment_restart(
        job, stop_for_owner(job, runs_were_finished=runs_were_finished, live=False)
    )


def deserialize_job(
    data: dict[str, Any],
    store_path: Path,
    *,
    liveness: OwnerLiveness,
) -> ExperimentJob:
    has_recovery = data.get("recovery") is not None or any(
        isinstance(case, dict) and case.get("recovery") is not None
        for case in data.get("cases", [])
    )
    if has_recovery and data.get("store_version") != 4:
        raise RecoveryError("recovery_record_invalid", "Legacy records cannot claim recovery")
    status = data.get("status", "interrupted")
    if status not in TERMINAL_STATUSES | NON_TERMINAL_LIVE_STATUSES:
        # A status no writer of this vocabulary produces (a hand-edited or
        # foreign record) is neither live nor terminal, so a wait, a receipt
        # and a reconciliation would each read it their own way. Refused.
        raise ValueError(f"unknown experiment status {status!r}")
    started_at = parse_iso_datetime(data.get("started_at")) or now()
    completeness_data = data.get("completeness") or {}
    completeness = Completeness(
        declared=int(completeness_data.get("declared", 0)),
        expanded=int(completeness_data.get("expanded", 0)),
        submitted=int(completeness_data.get("submitted", 0)),
        produced=int(completeness_data.get("produced", 0)),
        failed=int(completeness_data.get("failed", 0)),
        cancelled=int(completeness_data.get("cancelled", 0)),
        skipped=int(completeness_data.get("skipped", 0)),
        reused=int(completeness_data.get("reused", 0)),
    )
    job = ExperimentJob(
        job_id=str(data["job_id"]),
        request_id=str(data.get("request_id", "")),
        fingerprint=str(data.get("fingerprint", "")),
        canonicalizer_version=int(data.get("canonicalizer_version", 0)),
        control_token=str(data.get("control_token", "")),
        store_path=store_path,
        cases=[_case_record(item) for item in data.get("cases", []) if isinstance(item, dict)],
        sources=[
            _source_record(item) for item in data.get("sources", []) if isinstance(item, dict)
        ],
        simulator=str(data.get("simulator", "")),
        completeness=completeness,
        status=status,
        started_at=started_at,
        completed_at=parse_iso_datetime(data.get("completed_at")),
        error=data.get("error"),
        output_folder=_path_or_none(data.get("output_folder")),
        simulator_executable=SimulatorExecutable.from_record(data.get("simulator_executable")),
        simulator_selector=_optional_str(data.get("simulator_selector")),
        deck_names_xvii=(
            data.get("deck_names_xvii") if isinstance(data.get("deck_names_xvii"), bool) else None
        ),
        deck_names_xvii_unrecorded="deck_names_xvii" not in data,
        failures=list(data.get("failures") or []),
        observations=list(data.get("observations") or []),
        artifacts=list(data.get("artifacts") or []),
        analysis=_analysis_stage(data.get("analysis")),
        owner_pid=pid_of(data) or 0,
        owner_start=owner_start_of(data),
        recovery=(
            JobRecovery.from_record(data["recovery"]) if data.get("recovery") is not None else None
        ),
        unstaged_checks=(
            dict(unstaged) if isinstance(unstaged := data.get("unstaged_checks"), dict) else {}
        ),
    )
    _validate_recovery_job(job)
    _reconcile_restart(job, liveness=liveness)
    return job


def _validate_recovery_job(job: ExperimentJob) -> None:
    """Keep case execution paths and identity bound to their frozen records."""
    lineage = job.recovery
    if lineage is None:
        if any(case.recovery is not None for case in job.cases):
            raise RecoveryError("recovery_record_invalid", "Case recovery has no lineage record")
        return
    if job.owner_pid != lineage.owner.pid:
        raise RecoveryError("recovery_record_invalid", "Recovery owner identities disagree")
    if lineage.parent_job_id is None and (
        lineage.root_job_id != job.job_id or lineage.root_request_id != job.request_id
    ):
        raise RecoveryError("recovery_record_invalid", "Recovery root identity disagrees")
    for case in job.cases:
        record = case.recovery
        if record is None:
            raise RecoveryError("recovery_record_invalid", "Recoverable job has unfrozen cases")
        inputs, attempt = record.inputs, record.attempt
        if (
            job.output_folder != inputs.lineage_root
            or case.staged_deck != inputs.electrical.path
            or case.deck_sha256 != inputs.electrical.sha256
            or case.run_token != attempt.run_token
        ):
            raise RecoveryError(
                "recovery_record_invalid", "Case paths or bytes disagree with frozen input"
            )
        if attempt.attempt_index > lineage.attempt_index or (
            attempt.execution_job_id == job.job_id
            and attempt.attempt_index != lineage.attempt_index
        ):
            raise RecoveryError(
                "recovery_record_invalid", "Case attempt identity disagrees with lineage"
            )
        if case.status == "produced" and (
            attempt.outputs is None
            or case.raw_file != attempt.outputs.raw.path
            or case.log_file != attempt.outputs.log.path
        ):
            raise RecoveryError(
                "recovery_record_invalid", "Produced case is missing its exact artifact snapshot"
            )


def _record_owner(data: Mapping[str, Any]) -> tuple[int | None, str | None]:
    """The owning process a record names: its pid, and the start marker that
    tells it from a later process with the same pid where the record has one.
    A recoverable record names its owner in its recovery lineage."""
    recovery_data = data.get("recovery")
    if recovery_data is not None:
        identity = JobRecovery.from_record(recovery_data).owner
        return identity.pid, identity.start_marker
    start = owner_start_of(data)
    return pid_of(data), start[1] if start is not None else None


def load_job_from_path(path: Path, working_dir: Path) -> ExperimentJob | None:
    """Load one coordinator record after validating store-root containment.

    None when no record is there. A record that is there and cannot be read
    now, or is not valid JSON, raises ``JobRecordUnreadableError``
    (``_read_job_record``): it is never answered as absent.
    """
    store = Store(working_dir)
    resolved = store.experiments_dir / path.name
    if (
        not same_location(canonical(path.parent), store.experiments_dir)
        or redirect_below(resolved, store.experiments_dir) is not None
    ):
        raise ValueError(f"Experiment record is outside the working store: {path}")
    validate_job_id(resolved.stem)
    data = _read_job_record(resolved)
    if data is None:
        return None
    try:
        liveness = OwnerLiveness.UNKNOWN
        if data.get("status") in NON_TERMINAL_LIVE_STATUSES:
            owner = _record_owner(data)
            pid, start_marker = owner
            liveness = owner_liveness(pid, start_marker=start_marker)
            if liveness.is_dead:
                # The owner may have saved its final state and exited after
                # our first read. Reconcile only a snapshot read after death.
                data = _read_job_record(resolved)
                if data is None:
                    return None
                if _record_owner(data) != owner:
                    liveness = OwnerLiveness.UNKNOWN
        return deserialize_job(data, resolved, liveness=liveness)
    except JobRecordUnreadableError:
        raise
    except Exception as exc:
        # A record that parses and that this build refuses as a job (a claim
        # its version cannot make, a field out of range) is skipped as before.
        logger.warning("Skipping malformed experiment job %s: %s", resolved, exc)
        return None


def _unreadable(path: Path, reason: str, *, transient: bool = False) -> JobRecordUnreadableError:
    # Debug: the reason reaches the caller, and a wait re-reads the record.
    logger.debug("Experiment record %s could not be read: %s", path, reason)
    return JobRecordUnreadableError(path.stem, reason, transient=transient)


def _read_job_record(path: Path) -> dict[str, Any] | None:
    """The record at ``path``: None when there is none, its data when it reads.

    The one answer to "what state is this job's record in" for every reader:
    a record that is there and cannot be read now (held open by another
    process past ``read_text_file``'s retries) or is not JSON text raises
    ``JobRecordUnreadableError`` with the reason, so no caller can report it
    as a job that does not exist.
    """
    try:
        text = read_text_file(path)
    except FileNotFoundError:
        return None
    except PermissionError as exc:
        if sys.platform == "win32":
            # What Windows gives while another process holds the file without
            # read sharing; the retries above outlast only a brief hold.
            raise _unreadable(path, "it is in use by another process", transient=True) from exc
        # Elsewhere access denied is the file's permissions, which asking
        # again does not change.
        raise _unreadable(path, f"opening it was refused ({exc.strerror or exc})") from exc
    except OSError as exc:
        raise _unreadable(path, f"opening it failed ({exc})") from exc
    except UnicodeDecodeError as exc:
        raise _unreadable(path, f"it is not UTF-8 text ({exc})") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _unreadable(path, f"it is not valid JSON ({exc})") from exc
    # A document that reads and is not this build's record of this job (an
    # unread store version, another kind, another job's id) is not this job's
    # record, as before: it is skipped, and ``accept`` logs why.
    if not accept(data, path, kind=KIND_EXPERIMENT, log=logger):
        return None
    if data.get("job_id") != path.stem:
        logger.warning("Skipping experiment record %s: job id does not match filename", path)
        return None
    return data


def load_job(job_id: str, working_dir: Path) -> ExperimentJob | None:
    """Load a coordinator directly by validated job id."""
    return load_job_from_path(Store(working_dir).job_record(job_id), working_dir)


def load_jobs_for_circuit(
    circuit_path: Path,
    working_dir: Path,
    prefer: Mapping[str, ExperimentJob] | None = None,
) -> tuple[list[ExperimentJob], list[dict[str, Any]], list[dict[str, Any]]]:
    """Every experiment in this store that ran ``circuit_path``: the jobs, the
    observations on index entries, and each job whose record is there and
    could not be read (``{"job_id", "reason"}``, ``_read_job_record``).

    ``prefer`` maps job ids to live registry instances (snapshotted on the
    event loop by the caller): a job this process owns is returned from
    there instead of disk, because its most recent transitions may still be
    in a pending fire-and-forget persist.

    An index entry whose record has gone (evicted, or deleted by hand) is not
    an anomaly and is skipped in silence; only an entry this build cannot read
    at all becomes an observation.
    """
    store = Store(working_dir)
    jobs: list[ExperimentJob] = []
    observations: list[dict[str, Any]] = []
    unreadable: list[dict[str, Any]] = []
    index_dir = store.circuit_index_dir(circuit_path)
    if not index_dir.is_dir():
        return jobs, observations, unreadable
    for path in sorted(index_dir.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not accept(data, path, kind=KIND_CIRCUIT_INDEX, log=logger):
                raise ValueError("unsupported experiment index record")
            job_id = validate_job_id(str(data.get("job_id", "")))
            live = prefer.get(job_id) if prefer else None
            if live is not None:
                jobs.append(live)
                continue
            job = load_job_from_path(store.job_record(job_id), working_dir)
            if job is not None:
                jobs.append(job)
        except JobRecordUnreadableError as exc:
            # The job exists: it is named, not skipped and not counted absent.
            unreadable.append({"job_id": exc.job_id, "reason": exc.reason})
        except Exception as exc:
            observation = {
                "code": "experiment_index_invalid",
                "kind": "discovery",
                "detail": f"Skipped experiment index entry {path}: {exc}",
                "evidence": {"entry": str(path)},
            }
            observations.append(observation)
            # Debug, not warning: the fact still reaches whoever asked — the
            # registry accumulates these and the jobs listing returns them —
            # so nothing is lost by keeping it out of a library's boot output.
            logger.debug(observation["detail"])
    return jobs, observations, unreadable


def last_job_on(circuit_path: Path, working_dir: Path) -> ExperimentJob | None:
    """The last job in this store that ran ``circuit_path``: the entry of the
    circuit's index with the latest ``created_at``, read as a datetime (two
    entries written either side of a change of UTC offset order by the
    instant, not by the text), whose job record loads. None when no entry's
    record loads. Blocking: reads the index entries and one record.

    An entry that cannot be read, or whose record is gone or cannot be read,
    is passed over for the next newest, as ``load_jobs_for_circuit`` skips it.
    """
    store = Store(working_dir)
    index_dir = store.circuit_index_dir(circuit_path)
    if not index_dir.is_dir():
        return None
    entries: list[tuple[datetime, str]] = []
    for path in index_dir.glob("*.json"):
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not accept(data, path, kind=KIND_CIRCUIT_INDEX, log=logger):
                continue
            created = parse_iso_datetime(data.get("created_at"))
            if created is None:
                continue
            # A stamp without an offset is the machine's local time.
            entries.append((created.astimezone(), validate_job_id(str(data.get("job_id", "")))))
        except (OSError, ValueError, OverflowError) as exc:
            logger.debug("Passing over experiment index entry %s: %s", path, exc)
    for _created, job_id in sorted(entries, reverse=True):
        try:
            job = load_job_from_path(store.job_record(job_id), working_dir)
        except JobRecordUnreadableError:
            continue
        if job is not None:
            return job
    return None


def guard_recovery_retention(job: ExperimentJob, working_dir: Path) -> None:
    """Refuse deletion before indexes, results or retained inputs are mutated.

    Missing/corrupt journals cannot license deletion of their recoverable
    records. Releasing lineage retention requires a separate explicit policy.
    Callers removing result sets must invoke this guard before invalidation.
    """
    if job.recovery is not None or any(case.recovery is not None for case in job.cases):
        raise RecoveryError(
            "recovery_retained",
            "Recoverable lineage records and artifacts are retained",
            evidence={"job_id": job.job_id},
        )
    # Check disk too: a stale legacy object cannot delete a newly retained job.
    store = Store(working_dir)
    if store.recovery_journal(job.request_id).exists():
        raise RecoveryError("recovery_retained", "Authoritative recovery admission is retained")
    record = _read_job_record(store.job_record(job.job_id))
    if record is not None and (
        record.get("recovery") is not None
        or any(
            isinstance(case, dict) and case.get("recovery") is not None
            for case in record.get("cases", [])
        )
    ):
        raise RecoveryError("recovery_retained", "Recoverable lineage record is retained")


def delete_job(job: ExperimentJob, working_dir: Path) -> None:
    """Delete a coordinator, its circuit index entries, and its request index."""
    store = Store(working_dir)
    root_request_id = job.recovery.root_request_id if job.recovery else job.request_id
    with file_lock(store.recovery_lock(root_request_id)):
        guard_recovery_retention(job, working_dir)
        _delete_unretained_job(job, working_dir, store)


def _delete_unretained_job(job: ExperimentJob, working_dir: Path, store: Store) -> None:
    for source in job.sources:
        try:
            store.circuit_index(source.path, job.job_id).unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.debug("Could not remove experiment index entry for %s: %s", job.job_id, exc)

    with file_lock(store.request_lock(job.request_id)):
        index_path = store.request_index(job.request_id)
        index = load_request_index(job.request_id, working_dir)
        if index is not None and index.get("job_id") == job.job_id:
            with contextlib.suppress(FileNotFoundError):
                index_path.unlink()
        with file_lock(store.cancellation_lock(job.job_id)):
            with contextlib.suppress(FileNotFoundError):
                job.store_path.unlink()
            with contextlib.suppress(FileNotFoundError):
                store.cancellation(job.job_id).unlink()
