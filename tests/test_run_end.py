"""A case counts as produced only when the server recorded that its run ended.

When the process running a job stops while a case runs, the case's files are
on disk: ngspice and LTspice write the raw's header and the log as a run
starts, and a killed LTspice 26 run leaves a raw whose header declares the
points it holds (``raw/tran_killed``). None of that tells a killed run from one
that ended. The coordinator records the end of each run its completion read as
produced (``run_end.write_run_end``), and every route that settles a job whose
process stopped (a reader after a death, the clean shutdown) asks that record
(``run_end.recorded_run_end``) through ``job_lifecycle.stop_for_owner``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import experiment_store, now
from ltspice_mcp.lib.experiment_types import (
    Completeness,
    ExperimentCase,
    ExperimentJob,
    SourceRecord,
)
from ltspice_mcp.lib.job_lifecycle import LiveJob
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.run_end import write_run_end
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    dispatched,
    exited_pid,
    needs_controlled_startup,
)

#: The killed run each build left: the raw and the log, with the class name
#: a job of that build records.
_KILLED: dict[str, tuple[Path, Path, str]] = {
    "ltspice26": (
        rec.recorded("ltspice26", "raw/tran_killed.raw"),
        rec.recorded("ltspice26", "raw/tran_killed.log"),
        "LTspice",
    ),
    "ltspice17": (
        rec.recorded("ltspice17", "raw/tran_killed.raw"),
        rec.recorded("ltspice17", "raw/tran_killed.log"),
        "LTspice",
    ),
    "ngspice": (
        FIXTURES_DIR / "ngspice_runs" / "tran_killed.raw",
        FIXTURES_DIR / "ngspice_runs" / "tran_killed.log",
        "NGspiceSimulator",
    ),
}


def _case(deck: Path, index: int, job_id: str, status: str, *, launched: bool) -> ExperimentCase:
    return ExperimentCase(
        case_id=f"case_{index}",
        run_index=index,
        circuit="deck",
        circuit_path=deck,
        staged_deck=deck,
        deck_sha256="a" * 64,
        assignments={},
        status=status,  # type: ignore[arg-type]
        run_token=f"{job_id}_case_{index}",
        submitted_at=now() if launched else None,
    )


def _stopped_job(
    working_dir: Path, job_id: str, simulator: str, statuses: list[str]
) -> ExperimentJob:
    """A job not submitted as recoverable, whose process has exited while it
    ran: one case per status in ``statuses``, every one but a queued one
    launched."""
    deck = working_dir / "deck.cir"
    deck.write_text("* deck\n.op\n.end\n", encoding="utf-8")
    runs = Store(working_dir).run_dir(job_id)
    runs.mkdir(parents=True, exist_ok=True)
    cases = [
        _case(deck, index, job_id, status, launched=status != "queued")
        for index, status in enumerate(statuses)
    ]
    job = ExperimentJob(
        job_id=job_id,
        request_id=f"request-{job_id}",
        fingerprint="f" * 64,
        canonicalizer_version=experiment_store.CANONICALIZER_VERSION,
        control_token="control-secret",
        store_path=Store(working_dir).job_record(job_id),
        cases=cases,
        sources=[
            SourceRecord(
                circuit="deck", path=deck, sha256="a" * 64, staged_deck=deck, simulator="ngspice"
            )
        ],
        simulator=simulator,
        completeness=Completeness(declared=len(cases), expanded=len(cases)),
        status="running",
        output_folder=runs,
    )
    job.completeness.recount(job.cases)
    job.owner_pid = exited_pid()
    return job


def _files_of(job: ExperimentJob, case: ExperimentCase, raw: Path, log: Path) -> tuple[Path, Path]:
    """``raw`` and ``log`` copied to the paths the runner names ``case``'s files."""
    assert job.output_folder is not None
    raw_at = job.output_folder / f"{case.run_token}.raw"
    log_at = job.output_folder / f"{case.run_token}.log"
    shutil.copyfile(raw, raw_at)
    shutil.copyfile(log, log_at)
    return raw_at, log_at


def _ended(job: ExperimentJob, case: ExperimentCase) -> tuple[Path, Path]:
    """A run of ``case`` that ended with the recorded LTspice transient, and
    the end the coordinator records for it."""
    assert job.output_folder is not None
    raw, log = _files_of(
        job, case, FIXTURES_DIR / "ltspice_tran_rc.raw", FIXTURES_DIR / "ltspice_tran_rc.log"
    )
    outcome = RunOutcome(
        str(raw), str(log), raw.stat().st_size, None, simulator_version="LTspice 26.1.1"
    )
    write_run_end(job.output_folder, case.run_token, outcome)
    return raw, log


def _reloaded(job: ExperimentJob, working_dir: Path | None = None) -> ExperimentJob:
    """``job`` saved and read back by a reader that does not run it."""
    experiment_store.save_job(job)
    loaded = experiment_store.load_job(job.job_id, working_dir or _working_dir_of(job))
    assert loaded is not None
    return loaded


def _working_dir_of(job: ExperimentJob) -> Path:
    return job.sources[0].path.parent


def _codes(job: ExperimentJob) -> list[str]:
    return [item["code"] for item in job.observations]


@pytest.mark.parametrize("build", sorted(_KILLED))
async def test_a_run_killed_mid_run_is_not_counted_as_produced(
    build: str, state_no_sim: SessionState
):
    """A raw and a log a killed run left at the case's paths, and no record
    of an end: the case fails, says why and names the raw it left, at the
    tool and in the record."""
    killed_raw, killed_log, simulator = _KILLED[build]
    job = _stopped_job(state_no_sim.working_dir, "exp_killed", simulator, ["running"])
    raw, _ = _files_of(job, job.cases[0], killed_raw, killed_log)
    experiment_store.save_job(job)

    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job.job_id)

    assert status["status"] == "interrupted"
    assert status["completeness"]["produced"] == 0
    assert status["completeness"]["failed"] == 1
    (failure,) = status["failures"]
    assert failure["code"] == "server_restarted"
    assert failure["evidence"] == {"run_end": "not_recorded", "raw_left": str(raw)}
    codes = [item["code"] for item in status.get("observations", [])]
    assert "unpersisted_runs_recovered" not in codes
    assert say("server_restarted", job_id=job.job_id) in status["hint"]
    (row,) = status["runs"]["items"]
    assert row["status"] == "failed"
    assert "raw" not in row and "log" not in row


async def test_the_failure_of_a_killed_run_says_the_same_to_analyze_results(
    state_no_sim: SessionState,
):
    """``analyze_results`` over the job lists the case as missing, with its
    failure, instead of reading the raw the killed run left."""
    killed_raw, killed_log, simulator = _KILLED["ltspice26"]
    job = _stopped_job(state_no_sim.working_dir, "exp_killed_read", simulator, ["running"])
    _files_of(job, job.cases[0], killed_raw, killed_log)
    experiment_store.save_job(job)

    read = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": job.job_id}],
        recipes=[{"key": "summary", "metric": "summary"}],
    )

    assert read["coverage"]["runs_analyzed"] == 0
    (missing,) = read["coverage"]["missing_cases"]["items"]
    assert (missing["case_id"], missing["code"]) == ("case_0", "raw_not_produced")
    assert "(server_restarted)" in missing["detail"]


def test_a_finished_run_whose_case_was_not_recorded_is_produced_from_its_end_mark(
    work_dir: Path,
):
    """The case's end was recorded and its files are as recorded: it counts as
    produced with the files and build the record names, and the observation
    says what it relied on."""
    job = _stopped_job(work_dir, "exp_ended", "LTspice", ["running"])
    raw, log = _ended(job, job.cases[0])

    loaded = _reloaded(job)

    case = loaded.cases[0]
    assert case.status == "produced"
    assert (case.raw_file, case.log_file) == (raw, log)
    assert case.simulator_version == "LTspice 26.1.1"
    assert case.result_digest is None
    assert loaded.failures == []
    (observation,) = [o for o in loaded.observations if o["code"] == "unpersisted_runs_recovered"]
    assert observation["evidence"] == {"case_ids": ["case_0"], "run_end": "recorded"}
    assert "verified" not in observation["detail"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("raw_deleted", "files_changed"),
        ("raw_grown", "files_changed"),
        ("mark_empty", "not_recorded"),
    ],
)
def test_a_run_whose_files_changed_after_its_end_is_not_produced(
    work_dir: Path, change: str, reason: str
):
    job = _stopped_job(work_dir, "exp_changed", "LTspice", ["running"])
    case = job.cases[0]
    raw, _ = _ended(job, case)
    assert job.output_folder is not None
    if change == "raw_deleted":
        raw.unlink()
    elif change == "raw_grown":
        with raw.open("ab") as handle:
            handle.write(b"\0" * 8)
    else:
        Store.run_end_mark(job.output_folder, case.run_token).write_bytes(b"")

    loaded = _reloaded(job)

    assert loaded.cases[0].status == "failed"
    assert loaded.cases[0].failure_code == "server_restarted"
    expected: dict[str, Any] = {"run_end": reason}
    if change != "raw_deleted":
        expected["raw_left"] = str(raw)
    assert loaded.cases[0].failure_evidence == expected
    assert "unpersisted_runs_recovered" not in _codes(loaded)


def test_a_job_reads_the_same_after_a_shutdown_and_after_a_crash(work_dir: Path):
    """Three cases at the moment the process stops: one whose run ended and
    whose end was recorded (it is in its end-of-run checks), one still
    running, one queued. Settled as a clean stop settles them
    (``LiveJob.stop_for_owner``, which ``JobRegistry.cancel_running`` and the
    coordinator's finish both call) and read back after a death, the job says
    the same. A run the clean stop kills itself is the coordinator's, and its
    failure carries what the kill read instead."""

    def staged(job_id: str) -> ExperimentJob:
        job = _stopped_job(work_dir, job_id, "LTspice", ["running", "running", "queued"])
        _ended(job, job.cases[0])
        killed_raw, killed_log, _ = _KILLED["ltspice26"]
        _files_of(job, job.cases[1], killed_raw, killed_log)
        return job

    def reading(job: ExperimentJob, status: str) -> dict[str, Any]:
        token = job.job_id
        return json.loads(
            json.dumps(
                {
                    "status": status,
                    "cases": [
                        (c.status, c.failure_code, c.failure_evidence, c.raw_file, c.log_file)
                        for c in job.cases
                    ],
                    "failures": job.failures,
                    "codes": sorted(_codes(job)),
                    "produced": job.completeness.produced,
                    "failed": job.completeness.failed,
                },
                default=str,
            ).replace(token, "<job>")
        )

    stopped = staged("exp_stop")
    after_stop = reading(stopped, LiveJob(stopped).stop_for_owner())
    crashed = _reloaded(staged("exp_crash"))
    after_crash = reading(crashed, crashed.status)

    assert after_stop == after_crash
    assert [case[0] for case in after_crash["cases"]] == ["produced", "failed", "failed"]
    assert after_crash["cases"][2][2] is None  # a queued case never ran


def test_a_recoverable_case_is_never_promoted_from_an_end_mark(tmp_path: Path):
    """A guard: a recoverable case counts as produced only with the digests of
    its files, which a resume checks; an end mark beside it changes nothing,
    and its record gains no key. Fails if the settling of a stopped job reads
    a mark without asking whether the job is recoverable."""
    from tests.test_recovery_records import recovery_job

    job = recovery_job(tmp_path)
    assert job.output_folder is not None
    job.status = "running"
    case = job.cases[0]
    case.status = "running"
    case.submitted_at = now()
    _ended(job, case)

    loaded = _reloaded(job, tmp_path)

    assert loaded.cases[0].status == "failed"
    assert loaded.cases[0].failure_code == "server_restarted"
    assert loaded.cases[0].failure_evidence is None
    assert "unpersisted_runs_recovered" not in _codes(loaded)


def test_an_unproven_rescue_of_an_earlier_release_is_withdrawn_once(work_dir: Path):
    """A job an earlier release reconciled by counting a killed run's files as
    its result reads as failed, with the cases withdrawn named, and is written
    back once: a second read changes nothing."""
    job = _stopped_job(work_dir, "exp_rescued", "LTspice", ["running"])
    raw, log = _files_of(job, job.cases[0], *_KILLED["ltspice26"][:2])
    case = job.cases[0]
    case.status = "produced"
    case.raw_file, case.log_file = raw, log
    job.status = "interrupted"
    job.completed_at = now()
    job.observations = [
        {"code": "server_restarted", "kind": "lifecycle", "detail": "stopped"},
        {
            "code": "unpersisted_runs_recovered",
            "kind": "reconciliation",
            "detail": "1 case(s) had written their results",
            "evidence": {"case_ids": ["case_0"]},
        },
    ]
    job.completeness.recount(job.cases)
    experiment_store.save_job(job)

    first = experiment_store.load_job(job.job_id, work_dir)
    assert first is not None
    assert first.restart_reconciled
    experiment_store.save_job(first)
    written = job.store_path.read_bytes()
    second = experiment_store.load_job(job.job_id, work_dir)

    assert second is not None
    assert not second.restart_reconciled
    assert job.store_path.read_bytes() == written
    assert second.status == "interrupted"
    assert second.cases[0].status == "failed"
    assert second.cases[0].failure_code == "server_restarted"
    assert second.cases[0].failure_evidence == {"run_end": "not_recorded", "raw_left": str(raw)}
    assert second.cases[0].raw_file is None
    assert (second.completeness.produced, second.completeness.failed) == (0, 1)
    (withdrawn,) = [o for o in second.observations if o["code"] == "recovered_runs_withdrawn"]
    assert withdrawn["evidence"] == {"case_ids": ["case_0"]}
    assert "unpersisted_runs_recovered" not in _codes(second)


def test_a_rescue_this_release_made_is_never_withdrawn(work_dir: Path):
    """A guard: a job settled from a recorded end reads back unchanged, twice.
    Fails if the withdrawal of an earlier release's rescue takes the
    observation this release writes for one."""
    job = _stopped_job(work_dir, "exp_kept", "LTspice", ["running"])
    _ended(job, job.cases[0])
    settled = _reloaded(job)
    experiment_store.save_job(settled)
    written = job.store_path.read_bytes()

    again = experiment_store.load_job(job.job_id, work_dir)

    assert again is not None
    assert not again.restart_reconciled
    assert again.cases[0].status == "produced"
    assert job.store_path.read_bytes() == written


def test_the_way_on_from_a_stopped_process_depends_on_the_job():
    """A job not submitted as recoverable is told to submit its circuits
    again, never to resume; a recoverable one is told to resume."""
    plain = say(
        "server_restarted", job_id="exp_x", recoverable=False, simulator="NGspiceSimulator"
    )
    assert 'action="resume"' not in plain
    assert "run_experiments(" in plain and "request_id" in plain
    recoverable = say(
        "server_restarted", job_id="exp_x", recoverable=True, simulator="NGspiceSimulator"
    )
    assert "run_experiments(" not in recoverable
    from ltspice_mcp.lib.experiment_inputs import startup_refusal

    if startup_refusal("NGspiceSimulator") is None:
        assert 'action="resume"' in recoverable
    else:
        assert "jobs(" not in recoverable


def test_a_case_queued_when_the_process_stopped_gets_no_end_evidence(work_dir: Path):
    """A guard: a case that never launched has no run to have ended, and no
    end or raw on disk, so its failure carries no ``run_end``. Fails if the
    settling gives evidence to a case that never ran."""
    job = _stopped_job(work_dir, "exp_queued", "LTspice", ["queued"])

    loaded = _reloaded(job)

    assert loaded.cases[0].failure_code == "server_restarted"
    assert loaded.cases[0].failure_evidence is None


@pytest.mark.parametrize("ended", [True, False])
def test_a_case_whose_launch_was_never_saved_is_read_from_its_run(work_dir: Path, ended: bool):
    """Progress is saved every few case events, so the record can still hold a
    case as queued whose run launched, and ended or was killed, before the
    next save. Its recorded end counts it as produced; with none, its failure
    names the raw its run left."""
    job = _stopped_job(work_dir, "exp_unsaved", "LTspice", ["queued"])
    case = job.cases[0]
    raw, log = _ended(job, case) if ended else _files_of(job, case, *_KILLED["ltspice26"][:2])

    loaded = _reloaded(job)

    if ended:
        assert loaded.cases[0].status == "produced"
        assert (loaded.cases[0].raw_file, loaded.cases[0].log_file) == (raw, log)
    else:
        assert loaded.cases[0].failure_code == "server_restarted"
        assert loaded.cases[0].failure_evidence == {
            "run_end": "not_recorded",
            "raw_left": str(raw),
        }


def test_a_mark_of_another_case_does_not_count(work_dir: Path):
    """Each case reads its own mark: the end of one case's run says nothing
    of another's."""
    job = _stopped_job(work_dir, "exp_two", "LTspice", ["running", "running"])
    _ended(job, job.cases[0])
    killed_raw, killed_log, _ = _KILLED["ltspice26"]
    _files_of(job, job.cases[1], killed_raw, killed_log)

    loaded = _reloaded(job)

    assert [case.status for case in loaded.cases] == ["produced", "failed"]


def test_a_mark_naming_another_cases_files_does_not_count(work_dir: Path):
    """A mark counts only when every file it names is the case's own: one at
    a case's mark name that names another case's files, whose sizes still
    match, says nothing of this case's run. The case fails as not recorded
    and names the raw its own run left."""
    job = _stopped_job(work_dir, "exp_copied", "LTspice", ["running", "running"])
    assert job.output_folder is not None
    first, second = job.cases
    _ended(job, first)
    killed_raw, killed_log, _ = _KILLED["ltspice26"]
    raw, _ = _files_of(job, second, killed_raw, killed_log)
    shutil.copyfile(
        Store.run_end_mark(job.output_folder, first.run_token),
        Store.run_end_mark(job.output_folder, second.run_token),
    )

    loaded = _reloaded(job)

    assert [case.status for case in loaded.cases] == ["produced", "failed"]
    assert loaded.cases[1].failure_code == "server_restarted"
    assert loaded.cases[1].failure_evidence == {"run_end": "not_recorded", "raw_left": str(raw)}


def test_a_case_never_launched_is_asked_after_a_restart_but_not_when_a_live_job_settles(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Settling a live job runs on the event loop, and its coordinator's
    launches are in memory: a case it never launched has no run, and the
    settling asks the filesystem nothing about it. A stored record read at a
    restart is saved only every few case events, so there the same case is
    asked, and its recorded end counts it as produced."""
    from ltspice_mcp.lib import run_end

    asked: list[str] = []
    reader = run_end.recorded_run_end

    def recorded(job: ExperimentJob, case: ExperimentCase) -> Any:
        asked.append(case.case_id)
        return reader(job, case)

    monkeypatch.setattr(run_end, "recorded_run_end", recorded)

    live = _stopped_job(work_dir, "exp_live_queued", "LTspice", ["queued"])
    _ended(live, live.cases[0])
    assert LiveJob(live).stop_for_owner() == "interrupted"
    assert asked == []
    assert live.cases[0].failure_code == "server_restarted"
    assert live.cases[0].failure_evidence is None

    stored = _stopped_job(work_dir, "exp_stored_queued", "LTspice", ["queued"])
    raw, log = _ended(stored, stored.cases[0])
    loaded = _reloaded(stored)
    assert asked == ["case_0"]
    assert loaded.cases[0].status == "produced"
    assert (loaded.cases[0].raw_file, loaded.cases[0].log_file) == (raw, log)


@pytest.mark.parametrize("route", ["tool", "python"])
async def test_a_failure_row_naming_a_raw_left_is_its_own_cases_row(
    state_no_sim: SessionState, route: str
):
    """Two killed runs fail with the same code and message, and each names the
    raw it left: each keeps its own row, so no case is shown evidence it does
    not have. The cases that never launched carry none and fold into one
    counted row."""
    import asyncio

    from tests.conftest import SyncApi

    killed_raw, killed_log, simulator = _KILLED["ltspice26"]
    job = _stopped_job(
        state_no_sim.working_dir, "exp_rows", simulator, ["running", "running", "queued", "queued"]
    )
    left = [_files_of(job, case, killed_raw, killed_log)[0] for case in job.cases[:2]]
    experiment_store.save_job(job)

    if route == "tool":
        status = await dispatched(state_no_sim, "jobs", action="status", job_id=job.job_id)
    else:
        api = SyncApi(state_no_sim)
        status = await asyncio.to_thread(
            lambda: dict(api.jobs(action="status", job_id=job.job_id))
        )

    rows = status["failures"]
    assert [row["code"] for row in rows] == ["server_restarted"] * 3
    killed = [row for row in rows if "evidence" in row]
    assert sorted((row["case_id"], row["evidence"]["raw_left"]) for row in killed) == [
        ("case_0", str(left[0])),
        ("case_1", str(left[1])),
    ]
    assert all("count" not in row and "case_ids" not in row for row in killed)
    (queued,) = [row for row in rows if "evidence" not in row]
    assert (queued["count"], queued["case_ids"]) == (2, ["case_2", "case_3"])


# ---------------------------------------------------------------------------
# The coordinator's record of a run's end, on live ngspice runs
# ---------------------------------------------------------------------------

_LIVE = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
_DIVIDER = "* divider\nV1 in 0 1\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"
#: 10^8 steps: still solving when it is stopped.
_SLOW = "* slow rc\nV1 in 0 SIN(0 1 1k)\nR1 in out 1k\nC1 out 0 1u\n.tran 10n 1 0 10n\n.end\n"
_BROKEN = "* unknown model\nV1 in 0 1\nD1 in 0 NOSUCHMODEL\n.op\n.end\n"


def _ngspice_state(work_dir: Path) -> SessionState:
    from ltspice_mcp.config import ServerConfig
    from ltspice_mcp.lib.simulator import detect_simulators

    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    available = detect_simulators(config)
    assert "ngspice" in available
    return SessionState.create(config, available=available)


def _marks(work_dir: Path, job_id: str) -> list[Path]:
    return sorted(Store(work_dir).run_dir(job_id).glob("*.end.json"))


@_LIVE
async def test_a_finished_run_leaves_an_end_mark_naming_the_case_files(work_dir: Path):
    from tests.conftest import terminal_experiment

    state = _ngspice_state(work_dir)
    (work_dir / "divider.cir").write_text(_DIVIDER, encoding="utf-8")
    receipt = await terminal_experiment(
        state, {"request_id": "ended", "circuits": [{"path": "divider.cir"}], "lint": "off"}
    )
    assert receipt["status"] == "completed", receipt
    job = state.all_jobs[receipt["job_id"]]
    case = job.cases[0]
    assert job.output_folder is not None and case.raw_file and case.log_file

    (mark,) = _marks(work_dir, job.job_id)
    assert mark == Store.run_end_mark(job.output_folder, case.run_token)
    data = json.loads(mark.read_text(encoding="utf-8"))
    assert data["raw"] == {"name": case.raw_file.name, "size": case.raw_file.stat().st_size}
    assert data["log"] == {"name": case.log_file.name, "size": case.log_file.stat().st_size}
    assert data["simulator_version"] == case.simulator_version


@_LIVE
@pytest.mark.parametrize("stop", ["cancel", "run_timeout"])
async def test_a_stopped_run_leaves_no_end_mark(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch, stop: str
):
    """A guard: a run the server stopped did not end by itself, so its end is
    never recorded, and a later stop of the process never counts it. Fails if
    the end is recorded on a path every ending takes (the end-of-run checks)."""
    from ltspice_mcp.lib.experiment_runner import ExperimentRunner, live_run_progress
    from tests.conftest import await_until, start_when, terminal_experiment

    async def progressing(*_: Any) -> bool:
        (job,) = state.all_jobs.values()
        live = await live_run_progress(job)
        return any((item["evidence"]["points"] or 0) > 0 for item in live.values())

    state = _ngspice_state(work_dir)
    (work_dir / "slow.cir").write_text(_SLOW, encoding="utf-8")
    payload: dict[str, Any] = {"request_id": stop, "circuits": [{"path": "slow.cir"}]}
    if stop == "run_timeout":
        start_when(monkeypatch, ExperimentRunner, "_await_case", progressing, what="points")
        # timing: the run timeout under test; it starts once there are points
        payload["execution"] = {"run_timeout_s": 0.2}
        receipt = await terminal_experiment(state, payload)
    else:
        payload["execution"] = {"wait_s": 0}
        submitted = await dispatched(state, "run_experiments", **payload)
        await await_until(progressing, what="ngspice to write its first points")
        await dispatched(
            state,
            "jobs",
            action="cancel",
            job_id=submitted["job_id"],
            control_token=submitted["control_token"],
        )
        receipt = await dispatched(
            state, "jobs", action="wait", job_id=submitted["job_id"], wait_s=60
        )
    (failure,) = receipt["failures"]
    assert failure["code"] == ("cancelled" if stop == "cancel" else "run_timeout")
    assert _marks(work_dir, receipt["job_id"]) == []


@_LIVE
async def test_a_failed_run_leaves_no_end_mark(work_dir: Path):
    """A guard: a run that ended with an error did not produce, so its end is
    not recorded. Fails if the end is recorded without asking the completion's
    answer."""
    from tests.conftest import terminal_experiment

    state = _ngspice_state(work_dir)
    (work_dir / "broken.cir").write_text(_BROKEN, encoding="utf-8")
    receipt = await terminal_experiment(
        state, {"request_id": "broken", "circuits": [{"path": "broken.cir"}], "lint": "off"}
    )
    (failure,) = receipt["failures"]
    assert failure["code"] != "server_restarted"
    assert _marks(work_dir, receipt["job_id"]) == []


@needs_controlled_startup
@_LIVE
async def test_a_recoverable_run_that_ends_leaves_no_end_mark(work_dir: Path):
    """A guard: a recoverable case counts as produced only through the digests
    of its files, so the coordinator records no end for it, even for a run
    that ended by itself and produced. Fails if the end is recorded without
    asking whether the job is recoverable."""
    state = _ngspice_state(work_dir)
    (work_dir / "divider.cir").write_text(_DIVIDER, encoding="utf-8")
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id="recoverable-ended",
        circuits=[{"path": "divider.cir"}],
        execution={"recoverable": True, "wait_s": LIVENESS_S},
        lint="off",
    )
    assert receipt["status"] == "completed", receipt
    job = state.all_jobs[receipt["job_id"]]
    (case,) = job.cases
    assert job.recovery is not None and case.status == "produced" and case.raw_file
    folder = case.raw_file.parent
    assert sorted(path.name for path in folder.iterdir() if path.name.endswith(".end.json")) == []
    assert case.raw_file.is_file()
