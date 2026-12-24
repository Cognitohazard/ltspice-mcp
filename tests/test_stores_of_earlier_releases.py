"""Jobs stored by an earlier release are read, replayed and resumed as stored.

``tests/fixtures/store_of_0_8_jobs`` is a working folder as the 0.8.0 code left
it (its README says how it was written): a completed job, a job whose case
failed, a recoverable job that completed and a recoverable job that the server
stopped before its case was launched, with its candidate in the recovery
journal. ``tests/fixtures/store_of_a_0_9_development_build`` holds one such
interrupted job written by a development build before 0.9.0, whose records
carry ``"deck_names_xvii": null``.

A recovery journal accepts a candidate only if it re-serializes to its own
JSON, so every key a later writer adds unconditionally breaks the older
records it reads. Each reader is driven here: status, wait, a replay by
``request_id``, resume and ``analyze_results`` by ``job_id``, at the tool call,
in the Python API and from a second process; and every record a reader wrote
back keeps the keys it was stored with.

Every job ran on ngspice, so the records name its build and absolute paths
below the folder they were written in. A test copies a store into its own
folder and moves those values to it and to the ngspice this host runs
(``_relocated``), changing no key. A recoverable job's record also names the
platform it ran on, which resume holds it to, so resume runs on Linux only.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import Api
from ltspice_mcp.config import SIM_PATH_ENV, ServerConfig
from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.controlled_ngspice import simulator_command
from ltspice_mcp.lib.experiment_types import ExperimentJob
from ltspice_mcp.lib.recovery_journal import candidate_job, load_journal
from ltspice_mcp.lib.recovery_records import RecoveryError
from ltspice_mcp.lib.simulator import NGspiceSimulator
from ltspice_mcp.lib.simulator_build import executable_identity
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from tests.conftest import (
    CONTROLLED_STARTUP_REFUSED,
    FIXTURES_DIR,
    LIVENESS_S,
    SyncApi,
    dispatched,
    needs_controlled_startup,
    patch_stub_bootstrap,
)

STORE_0_8 = FIXTURES_DIR / "store_of_0_8_jobs"
STORE_DEV = FIXTURES_DIR / "store_of_a_0_9_development_build"
#: The folder each store was written in: its records name paths below it.
WRITTEN_IN = {STORE_0_8: "/tmp/store-of-0.8", STORE_DEV: "/tmp/store-of-a-dev-build"}

#: Each job of the 0.8 store: the request that wrote it, its stored status.
COMPLETED = ("exp_divider_1797131208_17826445", "old-completed", "completed")
CASE_FAILED = ("exp_broken_1797131208_f53e39a5", "old-failed", "completed_with_failures")
RECOVERABLE_DONE = ("exp_divider_1797131208_81e9ec85", "old-recoverable-done", "completed")
INTERRUPTED = ("exp_slow_1797131209_e4b42cc9", "old-interrupted", "cancelled")
JOBS_0_8 = (COMPLETED, CASE_FAILED, RECOVERABLE_DONE, INTERRUPTED)
INTERRUPTED_DEV = ("exp_slow_1797131283_d8af0ff9", "dev-interrupted", "cancelled")

#: The arguments of each call that wrote a job, sent again to replay it.
REQUESTS: dict[str, dict[str, Any]] = {
    "old-completed": {
        "circuits": [{"path": "divider.cir"}],
        "execution": {"simulator": "ngspice"},
        "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
        "analyze": {"recipes": [{"key": "vout", "metric": "value", "expr": "V(out)"}]},
    },
    "old-failed": {"circuits": [{"path": "broken.cir"}], "execution": {"simulator": "ngspice"}},
    "old-recoverable-done": {
        "circuits": [{"path": "divider.cir"}],
        "execution": {"simulator": "ngspice", "recoverable": True},
    },
    "old-interrupted": {
        "circuits": [{"path": "slow.cir"}],
        "execution": {"simulator": "ngspice", "recoverable": True},
    },
    "dev-interrupted": {
        "circuits": [{"path": "slow.cir"}],
        "execution": {"simulator": "ngspice", "recoverable": True},
    },
}
#: V(out) of the 1 V divider R1 / 1k: 1k/(R1 + 1k), for R1 = 1k and 2k.
DIVIDER_VOUT = [0.5, 1 / 3]

_NGSPICE = shutil.which("ngspice")
_LIVE = pytest.mark.skipif(_NGSPICE is None, reason="the stored jobs ran on ngspice")
_RESUMES_HERE = pytest.mark.skipif(
    sys.platform != "linux",
    reason="a recoverable job resumes only on the platform its record names (linux)",
)


def _simulator() -> type:
    assert _NGSPICE is not None
    return NGspiceSimulator.create_from(_NGSPICE)


def _relocated(store: Path, work_dir: Path, *, build: bool = True) -> None:
    """Copy ``store`` into ``work_dir``, moving its paths and build to this host.

    A path below the folder the store was written in becomes the same path
    below ``work_dir`` (a POSIX path is not absolute on Windows, where the
    journal refuses it); with ``build``, an executable identity and a command
    line become the ngspice this host runs. No key is added or removed.
    """
    shutil.copytree(store, work_dir, dirs_exist_ok=True)
    host = None
    if build:
        simulator = _simulator()
        identity = executable_identity(simulator)
        assert identity is not None
        host = (simulator, identity)
    recorded_root = WRITTEN_IN[store]

    def moved(value: Any, key: str | None = None) -> Any:
        if host is not None and key in ("executable", "simulator_executable"):
            assert isinstance(value, dict) and value.keys() == host[1].to_record().keys()
            return host[1].to_record()
        if host is not None and key == "simulator_argv":
            return list(simulator_command(*host))
        if isinstance(value, dict):
            return {name: moved(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [moved(item) for item in value]
        if value == recorded_root:
            return str(work_dir)
        if isinstance(value, str) and value.startswith(recorded_root + "/"):
            return str(work_dir.joinpath(*value[len(recorded_root) + 1 :].split("/")))
        return value

    for record in (work_dir / ".ltspice-mcp").rglob("*.json"):
        data = json.loads(record.read_text(encoding="utf-8"))
        record.write_text(json.dumps(moved(data), indent=2), encoding="utf-8")


def _state(work_dir: Path) -> SessionState:
    return SessionState.create(
        ServerConfig(working_dir=work_dir, allowed_paths=[work_dir], simulator="ngspice"),
        available={"ngspice": _simulator()},
    )


def _stored_keys(work_dir: Path) -> dict[str, Any]:
    """The keys of every experiment record and journal candidate in a store:
    the record's own, each case's and each source's."""

    def keys_of(record: dict[str, Any]) -> dict[str, Any]:
        return {
            "record": sorted(record),
            "cases": [sorted(case) for case in record.get("cases", [])],
            "sources": [sorted(source) for source in record.get("sources", [])],
        }

    found: dict[str, Any] = {}
    experiments = work_dir / ".ltspice-mcp" / "experiments"
    for record in sorted(experiments.glob("exp_*.json")):
        found[record.name] = keys_of(json.loads(record.read_text(encoding="utf-8")))
    for journal in sorted((experiments / "recovery").glob("*.json")):
        data = json.loads(journal.read_text(encoding="utf-8"))
        for name, entry in [("root", data["root"]), *data["resumes"].items()]:
            if entry["candidate"] is not None:
                found[f"{journal.name}:{name}"] = keys_of(entry["candidate"])
    return found


def _vout(reply: dict[str, Any]) -> list[float]:
    rows = reply["results"]["vout"]["values"]
    return sorted((row["value"]["value"] for row in rows), reverse=True)


def _readers(job: tuple[str, str, str]) -> tuple[str, ...]:
    """What reads a stored job without running it: a replay of a recoverable
    request whose case never launched launches it (see the resume test)."""
    return ("status", "wait") if job == INTERRUPTED else ("status", "wait", "replay")


async def _read_each_way_in(state: SessionState, route: str) -> dict[str, dict[str, Any]]:
    """Every reader of every stored job, and an analysis of the completed
    one, through ``route``: the tool call or the Python API."""
    api = SyncApi(state)
    replies: dict[str, dict[str, Any]] = {}
    for job in JOBS_0_8:
        job_id, request_id, _ = job
        for reader in _readers(job):
            if reader == "status":
                arguments: dict[str, Any] = {"action": "status", "job_id": job_id}
            elif reader == "wait":
                arguments = {"action": "wait", "job_id": job_id, "wait_s": 0}
            else:
                arguments = {"request_id": request_id, **REQUESTS[request_id]}
            tool = "run_experiments" if reader == "replay" else "jobs"
            replies[f"{reader} {request_id}"] = (
                await dispatched(state, tool, **arguments)
                if route == "tool"
                else await asyncio.to_thread(getattr(api, tool), **arguments)
            )
    analysis: dict[str, Any] = {
        "sources": [{"label": "stored", "job_id": COMPLETED[0]}],
        "recipes": [{"key": "vout", "metric": "value", "expr": "V(out)"}],
    }
    replies["analysis"] = (
        await dispatched(state, "analyze_results", **analysis)
        if route == "tool"
        else await asyncio.to_thread(lambda: api.analyze_results(**analysis))
    )
    return replies


def _check_reads(replies: dict[str, dict[str, Any]], route: str) -> None:
    for job in JOBS_0_8:
        job_id, request_id, status = job
        for reader in _readers(job):
            reply = replies[f"{reader} {request_id}"]
            assert reply["job_id"] == job_id, (route, reader, request_id, reply)
            assert reply["status"] == status, (route, reader, request_id, reply)
            if reader == "replay":
                assert reply["replayed"] is True, (route, request_id, reply)
    assert _vout(replies["analysis"]) == pytest.approx(DIVIDER_VOUT), route


@_LIVE
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["tool", "python"])
async def test_every_reader_reads_the_jobs_of_0_8_and_writes_back_their_keys(
    work_dir: Path, route: str
) -> None:
    _relocated(STORE_0_8, work_dir)
    stored = _stored_keys(work_dir)
    state = _state(work_dir)

    _check_reads(await _read_each_way_in(state, route), route)
    # A read of a job whose owner is gone writes the job back.
    await state.settled()
    assert _stored_keys(work_dir) == stored


def _stored_job(job_id: str, work_dir: Path) -> ExperimentJob:
    job = experiment_store.load_job(job_id, work_dir)
    assert job is not None, job_id
    return job


def _resume_or_replay(
    work_dir: Path, first: str, job: tuple[str, str, str]
) -> list[tuple[str, dict[str, Any]]]:
    """The two calls of the resume test: the first that runs the stored job,
    by its control token or by a replay of its request, then the replay.
    Each waits for the job to end."""
    job_id, request_id, _ = job
    replay = {"request_id": request_id, **copy.deepcopy(REQUESTS[request_id])}
    replay["execution"]["wait_s"] = LIVENESS_S
    if first == "replay":
        return [("run_experiments", replay), ("run_experiments", replay)]
    resume = {
        "action": "resume",
        "job_id": job_id,
        "control_token": _stored_job(job_id, work_dir).control_token,
        "resume_request_id": "resume-stored",
        "wait_s": LIVENESS_S,
    }
    return [("jobs", resume), ("run_experiments", replay)]


def _check_resumed(ran: dict[str, Any], replayed: dict[str, Any], first: str, job_id: str) -> None:
    if first == "resume":
        assert ran["resumed"] is True, ran
    else:
        assert ran["job_id"] == job_id, ran
    assert ran["status"] == "completed", ran
    assert ran["completeness"]["produced"] == 1, ran
    assert replayed["job_id"] == job_id and replayed["replayed"] is True, replayed
    assert replayed["status"] == "completed", replayed


_RECOVERABLE = pytest.mark.parametrize(
    ("store", "job"),
    [(STORE_0_8, INTERRUPTED), (STORE_DEV, INTERRUPTED_DEV)],
    ids=["written by 0.8", "written with a null deck_names_xvii"],
)


@_LIVE
@_RESUMES_HERE
@needs_controlled_startup
@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["resume", "replay"])
@_RECOVERABLE
async def test_a_stored_recoverable_job_resumes_and_its_request_replays(
    work_dir: Path, first: str, store: Path, job: tuple[str, str, str]
) -> None:
    """Resumed by its control token, or launched by a replay of its request
    (its one case never launched): the job's case runs and the replay answers
    with the job."""
    _relocated(store, work_dir)
    state = _state(work_dir)
    (tool, arguments), (_, replay) = _resume_or_replay(work_dir, first, job)

    ran = await dispatched(state, tool, **arguments)
    replayed = await dispatched(state, "run_experiments", **replay)

    _check_resumed(ran, replayed, first, job[0])


@_LIVE
@_RESUMES_HERE
@needs_controlled_startup
@pytest.mark.parametrize("first", ["resume", "replay"])
@_RECOVERABLE
def test_a_stored_recoverable_job_resumes_and_its_request_replays_in_python(
    work_dir: Path,
    first: str,
    store: Path,
    job: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same through ``ltspice_mcp.api.Api``, whose own loop runs the job."""
    _relocated(store, work_dir)
    patch_stub_bootstrap(monkeypatch, _state(work_dir))
    (method, arguments), (_, replay) = _resume_or_replay(work_dir, first, job)

    with Api(working_dir=work_dir) as api:
        ran = getattr(api, method)(**arguments)
        replayed = api.run_experiments(**replay)

    _check_resumed(ran, replayed, first, job[0])


#: Sent to a second process: each call through ``Api``, its reply printed.
_SECOND_PROCESS = """
import json, sys
from ltspice_mcp.api import Api
out = {}
with Api(working_dir=sys.argv[1]) as api:
    for name, method, kwargs in json.loads(sys.argv[2]):
        out[name] = json.loads(json.dumps(getattr(api, method)(**kwargs), default=str))
print(json.dumps(out))
"""


@_LIVE
def test_a_second_process_reads_replays_and_resumes_the_jobs_of_0_8(work_dir: Path) -> None:
    _relocated(STORE_0_8, work_dir)
    stored = _stored_keys(work_dir)
    calls: list[tuple[str, str, dict[str, Any]]] = []
    for job in JOBS_0_8:
        job_id, request_id, _ = job
        arguments = {
            "status": ("jobs", {"action": "status", "job_id": job_id}),
            "wait": ("wait", {"job_id": job_id, "wait_s": 0}),
            "replay": ("run_experiments", {"request_id": request_id, **REQUESTS[request_id]}),
        }
        calls += [(f"{reader} {request_id}", *arguments[reader]) for reader in _readers(job)]
    calls.append(
        (
            "analysis",
            "analyze_results",
            {
                "sources": [{"label": "stored", "job_id": COMPLETED[0]}],
                "recipes": [{"key": "vout", "metric": "value", "expr": "V(out)"}],
            },
        )
    )
    resumes = sys.platform == "linux" and not CONTROLLED_STARTUP_REFUSED
    if resumes:
        (_, resume), (_, replay) = _resume_or_replay(work_dir, "resume", INTERRUPTED)
        calls += [("resume", "jobs", resume), ("replay after resume", "run_experiments", replay)]
    env = {
        **os.environ,
        "LTSPICE_MCP_WRITE_CONFIG": "false",
        "LTSPICE_MCP_SIMULATOR": "ngspice",
        SIM_PATH_ENV: str(_NGSPICE),
    }
    done = subprocess.run(
        [sys.executable, "-c", _SECOND_PROCESS, str(work_dir), json.dumps(calls)],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=LIVENESS_S * 4,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    replies = json.loads(done.stdout.strip().splitlines()[-1])

    _check_reads(replies, "second process")
    if resumes:
        _check_resumed(replies["resume"], replies["replay after resume"], "resume", INTERRUPTED[0])
    # Each stored job record a reader only read keeps its keys. A resumed job
    # ran: its case gains the result keys written once there are results.
    after = _stored_keys(work_dir)
    kept = [
        f"{job_id}.json" for job_id, _, _ in JOBS_0_8 if not (resumes and job_id == INTERRUPTED[0])
    ]
    assert {name: after[name] for name in kept} == {name: stored[name] for name in kept}


def _journal(work_dir: Path) -> Path:
    """The journal of the store's job that never launched: it holds a candidate."""
    (journal,) = (
        path
        for path in (work_dir / ".ltspice-mcp" / "experiments" / "recovery").glob("*.json")
        if json.loads(path.read_text(encoding="utf-8"))["root"]["candidate"] is not None
    )
    return journal


def _with_candidate(work_dir: Path, store: Path, change) -> str:
    """Copy ``store`` with its prepared candidate changed by ``change``; return its root request."""
    _relocated(store, work_dir, build=False)
    journal = _journal(work_dir)
    data = json.loads(journal.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(data["root"]["candidate"])
    change(candidate)
    data["root"]["candidate"] = candidate
    journal.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data["root_request_id"]


def _set(key: str, value: Any):
    return lambda candidate: candidate.__setitem__(key, value)


def _drop(key: str):
    return lambda candidate: candidate.pop(key)


def _case(key: str, value: Any):
    return lambda candidate: candidate["cases"][0].__setitem__(key, value)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_drop("error"), id="a key every record holds is missing, read as null"),
        pytest.param(_drop("analysis"), id="a missing section is read as its defaults"),
        pytest.param(_set("unknown_field", 1), id="a key no reader keeps is dropped"),
        pytest.param(
            _set("deck_names_xvii", "yes"), id="deck_names_xvii not a bool reads as null"
        ),
        pytest.param(_set("canonicalizer_version", "6"), id="a number written as text is coerced"),
        pytest.param(_case("other_raws", None), id="a case's null list is read as empty"),
    ],
)
@pytest.mark.parametrize("store", [STORE_0_8, STORE_DEV], ids=["0.8", "null deck_names_xvii"])
def test_a_candidate_that_lost_a_field_is_still_refused(
    work_dir: Path, store: Path, change
) -> None:
    request_id = _with_candidate(work_dir, store, change)

    with pytest.raises(
        RecoveryError, match="Candidate must decode without dropped, defaulted or coerced fields"
    ) as refused:
        load_journal(Store(work_dir), request_id)
    assert refused.value.code == "recovery_journal_invalid"


@pytest.mark.parametrize(
    ("store", "change", "kept"),
    [
        pytest.param(STORE_0_8, lambda candidate: None, None, id="absent, as 0.8 wrote it"),
        pytest.param(STORE_DEV, lambda candidate: None, None, id="null"),
        pytest.param(STORE_DEV, _set("deck_names_xvii", True), True, id="XVII names"),
    ],
)
def test_a_candidate_reads_deck_names_xvii_as_stored_and_writes_it_back(
    work_dir: Path, store: Path, change, kept: bool | None
) -> None:
    """What resume reads of a candidate (``candidate_job``) keeps the spelling
    its decks were read with, and writes the key back as it was stored, absent
    included: a writer that always wrote the key, or wrote it only with a
    value, would refuse one of these candidates or lose the spelling."""
    request_id = _with_candidate(work_dir, store, change)
    stored = json.loads(_journal(work_dir).read_text(encoding="utf-8"))["root"]["candidate"]

    journal = load_journal(Store(work_dir), request_id)

    assert journal is not None
    job = candidate_job(journal.root, Store(work_dir))
    assert job.deck_names_xvii is kept
    written = experiment_store.serialize_job(job)
    assert ("deck_names_xvii" in written) == ("deck_names_xvii" in stored)
    assert written.get("deck_names_xvii") == stored.get("deck_names_xvii")


@_LIVE
@_RESUMES_HERE
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_resumed_job_keeps_the_xvii_spelling_of_its_decks(work_dir: Path) -> None:
    """A job whose decks were read with LTspice XVII's names is resumed as one:
    the attempt the resume writes records the same spelling."""
    _relocated(STORE_DEV, work_dir)
    job_id = INTERRUPTED_DEV[0]
    journal = _journal(work_dir)
    data = json.loads(journal.read_text(encoding="utf-8"))
    data["root"]["candidate"]["deck_names_xvii"] = True
    journal.write_text(json.dumps(data, indent=2), encoding="utf-8")
    record = Store(work_dir).job_record(job_id)
    stored = json.loads(record.read_text(encoding="utf-8"))
    stored["deck_names_xvii"] = True
    record.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    (tool, arguments), _ = _resume_or_replay(work_dir, "resume", INTERRUPTED_DEV)

    ran = await dispatched(_state(work_dir), tool, **arguments)

    assert ran["resumed"] is True and ran["status"] == "completed", ran
    assert ran["job_id"] != job_id, ran
    attempt = _stored_job(ran["job_id"], work_dir)
    assert attempt.deck_names_xvii is True
    assert experiment_store.serialize_job(attempt)["deck_names_xvii"] is True
