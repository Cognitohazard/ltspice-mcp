"""Loading a job record after its owner stopped reads no result data.

A server that starts after it, or the machine, stopped while a job ran finds
the runs that wrote their results but never recorded them, and promotes them.
That promotion takes what the record and the file names say and reads no
result data: a recovered sample keeps no digest of what it computed, and the
receipt says it was not compared. Startup reads the recent index and the job
records on worker threads, never on the event loop.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
from pathlib import Path

import pytest

import ltspice_mcp.engine as engine
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store, now, recent
from ltspice_mcp.lib.experiment_types import ExperimentJob
from ltspice_mcp.lib.run_end import write_run_end
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.lib.store import Store
from ltspice_mcp.tools.jobs import handle_jobs
from tests.conftest import FIXTURES_DIR, exited_pid
from tests.test_jobs_tool import _args, _assert_jobs_schema, _circuit, _experiment

_JOB_ID = "exp_restart_sample"
_NOT_COMPARED = (
    "1 produced sample carries no digest of what it computed (a job recorded "
    "before samples were compared, a sample whose results were recovered after "
    "the process running it stopped, or a raw the reader cannot walk to its end "
    "within the limits it reads with), so whether it differs from the other "
    "samples at the same assign point was not checked."
)


def _detect_without_simulators(config: ServerConfig, diagnostics: list[str]) -> dict[str, type]:
    del config, diagnostics
    return {}


def _stage_stopped_sample_job(work_dir: Path) -> tuple[Path, ExperimentJob]:
    """Two samples of one point, recorded by a process that has since exited:
    the first ran and was recorded with its digest; the second was launched,
    its run ended and the server recorded that end, and the case itself was
    never recorded."""
    circuit = _circuit(work_dir)
    job = _experiment(
        work_dir, circuit, job_id=_JOB_ID, count=2, status="running", case_status="produced"
    )
    output = work_dir / "runs"
    output.mkdir()
    job.output_folder = output
    for index, case in enumerate(job.cases):
        case.assignments = {"_random_run": index}
    job.cases[0].result_digest = "d" * 64
    unrecorded = job.cases[1]
    unrecorded.status = "running"
    unrecorded.raw_file = unrecorded.log_file = None
    unrecorded.run_token = f"{job.job_id}_case_1"
    unrecorded.submitted_at = now()
    raw = output / f"{unrecorded.run_token}.raw"
    log = output / f"{unrecorded.run_token}.log"
    shutil.copy(FIXTURES_DIR / "ltspice_tran_rc.raw", raw)
    shutil.copy(FIXTURES_DIR / "ltspice_tran_rc.log", log)
    write_run_end(output, unrecorded.run_token, RunOutcome(str(raw), str(log), raw.stat().st_size, None))
    job.completeness.recount(job.cases)
    job.owner_pid = exited_pid()
    experiment_store.save_job(job)
    experiment_store.register_circuits(job, work_dir)
    return circuit, job


def _boot_environment(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = work_dir / "state-home"
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(home))
    monkeypatch.delenv("LTSPICE_MCP_STORE_DIR", raising=False)
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(engine, "detect_simulators", _detect_without_simulators)
    monkeypatch.setattr("ltspice_mcp.lib.wsl.is_wsl", lambda: False)
    return home


def test_a_sample_recovered_from_a_stopped_owner_keeps_no_digest(work_dir: Path):
    """The store promotes the unrecorded sample from its files on disk and
    does not read its raw to digest it; the recorded sample keeps its own."""
    _, job = _stage_stopped_sample_job(work_dir)

    loaded = experiment_store.load_job(job.job_id, work_dir)

    assert loaded is not None
    assert [case.status for case in loaded.cases] == ["produced", "produced"]
    assert [case.result_digest for case in loaded.cases] == ["d" * 64, None]


@pytest.mark.asyncio
async def test_startup_recovers_a_stopped_sample_without_a_digest(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """At startup the preload adopts the record, promotes the sample and
    writes the reconciled record back, with no digest for the sample."""
    _boot_environment(work_dir, monkeypatch)
    circuit, job = _stage_stopped_sample_job(work_dir)
    recent.touch(circuit)

    boot = await engine.bootstrap_library_engine(
        working_dir=work_dir, persist_jobs=True, preload_recent_count=10
    )
    try:
        await boot.state.settled()
        assert boot.preloaded_circuits == 1
        adopted = boot.state.all_jobs[job.job_id]
        assert adopted.status == "interrupted"
        assert [case.result_digest for case in adopted.cases] == ["d" * 64, None]
        record = json.loads(job.store_path.read_text(encoding="utf-8"))
        assert record["status"] == "interrupted"
        assert [case["status"] for case in record["cases"]] == ["produced", "produced"]
        assert "result_digest" not in record["cases"][1]
    finally:
        await boot.state.shutdown()


@pytest.mark.asyncio
async def test_startup_opens_no_stored_file_on_the_event_loop(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Every file under the store and the state home that startup reads, the
    recent index, job records and the recovered raw among them, is opened on a
    worker thread, so a slow disk cannot hold the loop every request runs on."""
    home = _boot_environment(work_dir, monkeypatch)
    circuit, job = _stage_stopped_sample_job(work_dir)
    recent.touch(circuit)
    watched = (Store(work_dir).root.resolve(), home.resolve(), (work_dir / "runs").resolve())
    loop_thread = threading.get_ident()
    opened_on_loop: list[str] = []
    recording = threading.Event()

    def audit(event: str, args: tuple) -> None:
        if event != "open" or not recording.is_set() or threading.get_ident() != loop_thread:
            return
        target = args[0]
        if not isinstance(target, (str, bytes, Path)):
            return
        path = Path(target.decode() if isinstance(target, bytes) else target)
        resolved = path if path.is_absolute() else work_dir / path
        if any(resolved.is_relative_to(root) for root in watched):
            opened_on_loop.append(str(resolved))

    # An audit hook cannot be removed, so it records only while this test sets
    # the event, and ignores every other thread and path.
    sys.addaudithook(audit)
    recording.set()
    try:
        boot = await engine.bootstrap_library_engine(
            working_dir=work_dir, persist_jobs=True, preload_recent_count=10
        )
    finally:
        recording.clear()
    try:
        await boot.state.settled()
        assert boot.preloaded_circuits == 1
        assert job.job_id in boot.state.all_jobs
        assert opened_on_loop == []
    finally:
        await boot.state.shutdown()


@pytest.mark.asyncio
async def test_a_sample_recovered_at_startup_is_reported_as_not_compared(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    _boot_environment(work_dir, monkeypatch)
    circuit, job = _stage_stopped_sample_job(work_dir)
    recent.touch(circuit)

    boot = await engine.bootstrap_library_engine(
        working_dir=work_dir, persist_jobs=True, preload_recent_count=10
    )
    try:
        await boot.state.settled()
        adopted = boot.state.all_jobs[job.job_id]
        assert adopted.status == "interrupted"
        assert [case.status for case in adopted.cases] == ["produced", "produced"]
        status = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), boot.state)
        )
        observations = status["observations"]
        (observation,) = [o for o in observations if o["code"] == "samples_not_compared"]
        assert observation["evidence"] == {"count": 1}
        assert observation["detail"] == _NOT_COMPARED
    finally:
        await boot.state.shutdown()


@pytest.mark.asyncio
async def test_a_stopped_sample_found_on_first_use_keeps_no_digest(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """With no preload, a listing of the circuit is the first load of the
    record, and that load reads no raw either."""
    _boot_environment(work_dir, monkeypatch)
    circuit, job = _stage_stopped_sample_job(work_dir)

    boot = await engine.bootstrap_library_engine(
        working_dir=work_dir, persist_jobs=True, preload_recent_count=0
    )
    try:
        assert boot.preloaded_circuits == 0
        listing = _assert_jobs_schema(
            await handle_jobs(_args("list", circuit=str(circuit)), boot.state)
        )
        (group,) = listing["circuits"]["items"]
        (listed,) = group["recent_jobs"]
        assert (listed["job_id"], listed["status"]) == (job.job_id, "interrupted")
        record = json.loads(job.store_path.read_text(encoding="utf-8"))
        assert "result_digest" not in record["cases"][1]
        await boot.state.settled()
        jobs, _, _ = experiment_store.load_jobs_for_circuit(circuit.resolve(), work_dir)
        (reloaded,) = [item for item in jobs if item.job_id == job.job_id]
        assert [case.result_digest for case in reloaded.cases] == ["d" * 64, None]
    finally:
        await boot.state.shutdown()
