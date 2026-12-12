"""Spawning and talking to a per-job detached owner.

The caller's half of `api.run_experiments(wait=False, detach=True)`. It writes the
request, starts `python -m ltspice_mcp.detached_owner` in its own session, and
blocks until that process reports a durable receipt — or dies, or runs out of
time trying.

Nothing here writes a job record. The owner does, so the record's `owner_pid`
names a live supervising process from its first byte (`docs/design/python_api.md`
§11).
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import signal
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from ltspice_mcp.api._exceptions import ApiCallError, ApiInternalError, ApiValidationError
from ltspice_mcp.errors import reply_error_code
from ltspice_mcp.lib import atomic_write_json
from ltspice_mcp.lib.experiment_runner import REQUEST_GATE_TIMEOUT_S
from ltspice_mcp.lib.proc_kill import child_start_marker, kill_process_group
from ltspice_mcp.lib.store import (
    KIND_DETACHED_RECEIPT,
    KIND_DETACHED_REQUEST,
    accept,
    envelope,
)
from ltspice_mcp.lib.windows_job import detached_creation_flags, python_launch
from ltspice_mcp.state import SessionState

#: What the owner gets on top of its own longest legitimate wait: a cold
#: interpreter start, the session bootstrap, argument validation, and staging a
#: large include closure on a slow filesystem.
_OWNER_BOOT_ALLOWANCE_S = 60.0

#: How long the owner gets to boot, stage its decks and submit before the
#: caller stops waiting. Strictly longer than the owner's own wait for the
#: request gate, and derived from that constant rather than restating it: an
#: owner blocked on the gate is doing exactly the right thing — waiting to
#: replay whatever holds that request_id — and a parent deadline that expired
#: first would kill it and report a timeout for the one case the caller most
#: needs an answer to.
HANDSHAKE_TIMEOUT_S = REQUEST_GATE_TIMEOUT_S + _OWNER_BOOT_ALLOWANCE_S

#: How often the receipt file is looked for. Small: the whole point of
#: detaching is to get the handle back and move on.
HANDSHAKE_POLL_S = 0.02

#: How much of the owner's log an error message carries back.
_LOG_TAIL_BYTES = 2000

#: How many finished calls' hand-off logs the directory keeps. Every call now
#: writes its own, so without a bound a script detaching in a loop leaves one
#: file per run behind for good. Pruning is by modification time, newest kept,
#: so a live owner's log — always among the newest — is not the one dropped.
_KEPT_HANDOFF_LOGS = 50

#: How far past the cap the directory is allowed to run before a prune. The
#: prune globs and stats the whole directory, so pruning at exactly the cap
#: pays for that on every detached submit to delete, on average, one file.
_HANDOFF_LOG_SLACK = 25


@dataclass(frozen=True)
class DetachedBoot:
    """The `Api` constructor arguments an owner has to reproduce.

    Recorded as the caller wrote them, plus the directory they were interpreted
    in, so `working_dir=None` — which means "this process's cwd" — resolves to
    the same place in the owner as it did here.
    """

    working_dir: str | None = None
    config_path: str | None = None
    overrides: Mapping[str, Any] = field(default_factory=dict)
    cwd: str = field(default_factory=os.getcwd)


@dataclass(frozen=True)
class DetachedHandoff:
    """What an owner reported back once its submission was durable."""

    receipt: dict[str, Any]
    supervisor_pid: int
    log_file: Path


def boot_spec(
    working_dir: str | os.PathLike[str] | None,
    config_path: str | os.PathLike[str] | None,
    overrides: Mapping[str, object],
) -> DetachedBoot:
    """Record one `Api`'s constructor arguments in a form an owner can be given."""
    return DetachedBoot(
        working_dir=None if working_dir is None else str(working_dir),
        config_path=None if config_path is None else str(config_path),
        # Kept as given and converted at spawn time: an override this module
        # cannot serialize must fail the detached call, not the constructor of
        # every session that never detaches anything.
        overrides=dict(overrides),
    )


def _owner_default(value: Any) -> Any:
    """What may cross into the owner process, for anything JSON refuses itself.

    One answer for both halves of the hand-off — the call's arguments and the
    session's configuration overrides — because a type that is legal in one and
    refused in the other is a difference nothing explains. Deliberately narrow:
    paths become strings and models their JSON form, and anything else is
    refused by name. A silently dropped or stringified value would give the
    owner a different call, or a different session, than the caller has. The
    refusal is an ``ApiValidationError``, as any argument an ``Api`` call
    cannot use is; ``json.dumps`` passes it on as raised.
    """
    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    raise ApiValidationError(f"A detached owner cannot be given a {type(value).__name__}")


def _refuse_unsendable(value: Any, holders: frozenset[int] = frozenset()) -> None:
    """Refuse what JSON would not hand the owner as the caller gave it.

    ``json.dumps`` writes a dict key that is a number, a bool or None as a
    string, giving the owner a key the caller never wrote and a call the same
    call in this process refuses; it raises ``TypeError`` for any other key
    that is not a string, and ``ValueError`` for a value that holds itself,
    before ``_owner_default`` is asked. Each is refused here, as an
    ``ApiValidationError``. ``holders`` are the dicts, lists and tuples that
    hold ``value``.
    """
    if isinstance(value, dict):
        children: Any = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        return
    if id(value) in holders:
        raise ApiValidationError("A detached owner cannot be given a value that holds itself")
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str):
                raise ApiValidationError(
                    f"A detached owner cannot be given the {type(key).__name__} key {key!r}: "
                    "every key it is handed is a string"
                )
    holders = holders | {id(value)}
    for child in children:
        _refuse_unsendable(child, holders)


def _jsonable(value: Any) -> Any:
    """One value in the form the owner's request file carries it, or an
    ``ApiValidationError`` for one it cannot carry as given
    (``_refuse_unsendable``, ``_owner_default``)."""
    _refuse_unsendable(value)
    return json.loads(json.dumps(value, default=_owner_default))


def request_arguments(arguments: Mapping[str, Any], operation: str) -> dict[str, Any]:
    """The call's arguments as the owner will receive them; a value it cannot
    carry is an argument refusal of ``operation``, hinted with its reference.

    Round-tripped through JSON here rather than at spawn time so the caller
    validates exactly the payload the owner will validate — the fingerprint
    behind idempotent replay is computed from it, and a value that only
    survives in this process would fork the two.
    """
    try:
        return _jsonable(dict(arguments))
    except ApiValidationError as exc:
        raise ApiValidationError(str(exc), tool=operation) from None


def _log_tail(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - _LOG_TAIL_BYTES))
            return handle.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""


def _failure(
    request_id: str,
    code: str,
    message: str,
    log_file: Path,
    *,
    resume_arguments: Mapping[str, Any] | None = None,
) -> ApiCallError:
    """A pre-submission failure, shaped like every other one this tool returns."""
    from ltspice_mcp.tools import experiments

    detail = f"{message} The detached owner's log is at {log_file}."
    tail = _log_tail(log_file)
    if tail:
        detail = f"{detail} Its last output was:\n{tail}"
    if resume_arguments is not None:
        from ltspice_mcp.lib.recovery_records import RecoveryError
        from ltspice_mcp.tools import jobs

        args = jobs.JobsResumeInput.model_validate(resume_arguments)
        evaluation = jobs.failed_jobs_evaluation(args, RecoveryError(code, detail), None)
        assert evaluation.error is not None
        evaluation = replace(
            evaluation,
            error=replace(evaluation.error, retryable=True, commit_state="unknown"),
        )
        return ApiCallError(detail, payload=jobs.complete_jobs_data(evaluation))
    payload = experiments.submission_error_payload(
        request_id,
        code=code,
        message=detail,
        stage="submission",
        retryable=True,
        # The owner is the only process that knows whether it got as far as
        # submitting, and it died without saying. Claiming not_started here
        # would tell the caller a job that may exist does not.
        commit_state="unknown",
        # The owner's failure is no kind the hint table names; the message says
        # where its log is, and for a timeout how to replay the request.
        hint=None,
    )
    return ApiCallError(detail, payload=payload)


def _read_report(path: Path) -> dict[str, Any] | None:
    """The owner's report, or None while it has not written one yet."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not accept(data, path, kind=KIND_DETACHED_RECEIPT):
        return None
    return data


def prune(children: list[subprocess.Popen[bytes]]) -> None:
    """Reap the owners that have already exited, and keep the rest.

    A caller that detaches repeatedly would otherwise leave one zombie per
    finished owner behind it. Owners still running are deliberately not waited
    on — outliving this process is what they are for.
    """
    children[:] = [child for child in children if child.poll() is None]


def submit(
    state: SessionState,
    boot: DetachedBoot,
    arguments: Mapping[str, Any],
    request_id: str,
    children: list[subprocess.Popen[bytes]],
    *,
    operation: Literal["run_experiments", "resume"] = "run_experiments",
) -> DetachedHandoff:
    """Spawn one owner for this request and return the receipt it reports."""
    store = state.store
    resume_arguments = arguments if operation == "resume" else None
    store.ensure_root()
    store.detached_dir.mkdir(parents=True, exist_ok=True)
    # This call's own hand-off, not this request id's. Two scripts in one
    # working directory replaying the same request_id — the advertised use —
    # would otherwise unlink each other's report, read each other's receipt,
    # and append to one log; the report path is what the owner is told to
    # write, so a name only this call knows is what makes "a report exists"
    # mean "the owner this call spawned wrote one".
    nonce = secrets.token_hex(8)
    request_path = store.detached_request(request_id, nonce)
    report_path = store.detached_receipt(request_id, nonce)
    log_path = store.detached_log(request_id, nonce)
    _prune_handoff_logs(store.detached_dir)

    atomic_write_json(
        request_path,
        envelope(
            KIND_DETACHED_REQUEST,
            receipt_file=str(report_path),
            working_dir=boot.working_dir,
            config_path=boot.config_path,
            overrides=_jsonable(dict(boot.overrides)),
            arguments=dict(arguments),
            operation=operation,
        ),
    )

    prune(children)
    executable, env = python_launch()
    try:
        with log_path.open("ab") as log:
            # Fixed argv, no shell: the only caller-derived element is the
            # request path this module just wrote.
            process = subprocess.Popen(
                [executable, "-m", "ltspice_mcp.detached_owner", str(request_path)],
                env=env,
                cwd=boot.cwd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                # Its own session, so the caller's terminal signals — the Ctrl-C
                # that ends the script — do not reach the process the script
                # detached precisely so it would survive.
                start_new_session=True,
                creationflags=detached_creation_flags(),
            )
    except OSError as exc:
        request_path.unlink(missing_ok=True)
        raise _failure(
            request_id,
            "detached_owner_not_started",
            f"The detached owner process could not be started: {exc}",
            log_path,
            resume_arguments=resume_arguments,
        ) from exc
    children.append(process)

    try:
        report = _await_report(
            process,
            report_path,
            request_id,
            log_path,
            timeout_s=HANDSHAKE_TIMEOUT_S
            + (float(arguments.get("wait_s", 0)) if operation == "resume" else 0),
            resume_arguments=resume_arguments,
        )
    finally:
        # The caller is the only reader, and it has read. Leaving the file
        # behind would accumulate one per call for the life of the directory.
        report_path.unlink(missing_ok=True)
    if not report.get("ok"):
        error = report.get("error")
        message = error.get("message") if isinstance(error, Mapping) else None
        code = error.get("code") if isinstance(error, Mapping) else None
        payload = error.get("payload") if isinstance(error, Mapping) else None
        if isinstance(payload, Mapping):
            if reply_error_code(payload) is not None:
                raise ApiCallError.from_reply(payload)
            # A failure after the submission: the payload is the job's
            # receipt, and the owner says the code, the step and that the job
            # was recorded.
            hint = error.get("hint") if isinstance(error, Mapping) else None
            commit_state = error.get("commit_state") if isinstance(error, Mapping) else None
            raise ApiCallError(
                str(message or "The detached operation failed"),
                payload=payload,
                code=str(code or "detached_submission_failed"),
                hint=hint if isinstance(hint, str) else "",
                commit_state=commit_state if isinstance(commit_state, str) else None,
            )
        raise _failure(
            request_id,
            str(code or "detached_submission_failed"),
            str(message or "The detached owner reported a failure with no message."),
            log_path,
            resume_arguments=resume_arguments,
        )

    receipt = report.get("receipt")
    if not isinstance(receipt, dict):
        raise ApiInternalError("The detached owner reported a submission with no receipt")
    supervisor_pid = report.get("supervisor_pid")
    return DetachedHandoff(
        receipt=receipt,
        supervisor_pid=supervisor_pid if isinstance(supervisor_pid, int) else process.pid,
        log_file=log_path,
    )


def _stop_owner(process: subprocess.Popen[bytes]) -> None:
    """Stop one owner and the simulators it started.

    POSIX owners lead their own process group. Windows uses a PID-scoped tree
    kill; terminating the owner alone is the fallback if that command fails.
    """
    if os.name == "nt":
        if process.poll() is not None:
            return
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError):
            if process.poll() is not None:
                return
            # Closing the real owner's self-owned Job Object also stops its
            # children. Preserve the tree-kill error for the caller's report.
            process.terminate()
            raise
        return
    if kill_process_group(process.pid, child_start_marker(process), signal.SIGTERM):
        return
    # The owner was reaped or its group is gone: a terminate through the
    # handle signals only an owner not yet reaped.
    process.terminate()


def _prune_handoff_logs(detached_dir: Path) -> None:
    """Keep the newest hand-off logs and drop the rest, once there are enough.

    Nothing is stat'ed until the directory is past the cap by ``_HANDOFF_LOG_SLACK``,
    so a submit pays for a prune roughly once every slack calls rather than
    every time. Best-effort housekeeping, never a reason to fail a call: a
    directory that cannot be listed or a file another process removed first is
    ignored.
    """
    try:
        paths = list(detached_dir.glob("*.log"))
        if len(paths) <= _KEPT_HANDOFF_LOGS + _HANDOFF_LOG_SLACK:
            return
        logs = sorted(paths, key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return
    for stale in logs[_KEPT_HANDOFF_LOGS:]:
        with contextlib.suppress(OSError):
            stale.unlink()


def _await_report(
    process: subprocess.Popen[bytes],
    report_path: Path,
    request_id: str,
    log_path: Path,
    *,
    timeout_s: float | None = None,
    resume_arguments: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    timeout_s = HANDSHAKE_TIMEOUT_S if timeout_s is None else timeout_s
    deadline = time.monotonic() + timeout_s
    while True:
        report = _read_report(report_path)
        if report is not None:
            return report
        exited = process.poll()
        if exited is not None:
            # Looked again after the exit, not instead of it: the owner writes
            # its report and then exits, so a poll that wins that race would
            # call a completed submission a dead process.
            report = _read_report(report_path)
            if report is not None:
                return report
            raise _failure(
                request_id,
                "detached_owner_exited",
                (f"The detached owner exited with status {exited} before reporting a submission."),
                log_path,
                resume_arguments=resume_arguments,
            )
        if time.monotonic() >= deadline:
            try:
                _stop_owner(process)
                process.wait(timeout=10)
                cleanup = "It and the processes it started were stopped."
            except (OSError, subprocess.SubprocessError) as exc:
                cleanup = (
                    f"Stopping its process tree failed: {exc}. Processes may still be running."
                )
            raise _failure(
                request_id,
                "detached_owner_timeout",
                (
                    f"The detached owner did not report a submission within "
                    f"{timeout_s:.0f}s. {cleanup} If it had already submitted, request_id "
                    f"{request_id!r} still names that job: ask for it again to "
                    "replay it."
                ),
                log_path,
                resume_arguments=resume_arguments,
            )
        time.sleep(HANDSHAKE_POLL_S)
