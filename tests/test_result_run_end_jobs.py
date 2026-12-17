"""A file at the path of a case its job did not count as produced says what
its job's record and its own files show, in one order
(``services.result_run_end``):

1. a run the record shows did not end by itself (stopped by its job, or
   still running) did not end (``run_not_ended``);
2. a run whose log holds a line after which LTspice wrote no later point of
   an analysis was stopped on that failure (``run_stopped_on_failure``),
   quoted with the job's facts;
3. a run whose files show no end did not end (``run_not_ended``);
4. any other is the job's unproduced case (``case_not_produced``), of whose
   run's end nothing is said.

Each case is staged as the runner records it: a run of the real runner on a
simulator class that writes the files LTspice or ngspice wrote for a
recording and exits with the status the recording kept, so spicelib's run
task and the server's completion classify it; or a job whose process went
away, settled by the store's own reader. Each is read by its path through
every route (``analyze_results``, ``inspect``, ``plot_waveform`` and the
Python API's ``load_raw``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ltspice_simulator import LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.experiment_types import ExperimentJob
from ltspice_mcp.lib.run_end import write_run_end
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    dispatched,
    fake_artifact_paths,
    needs_controlled_startup,
    replaying_simulator,
)
from tests.ltspice_recorder import INPUTS
from tests.test_result_run_end import _api, _each_says, _routes, _run_end
from tests.test_run_end import _files_of, _stopped_job

_NGSPICE_RUNS = FIXTURES_DIR / "ngspice_runs"


@dataclasses.dataclass
class _Hold:
    """A replayed run that has written its files (``written``) and waits to
    be let go (``release``)."""

    written: threading.Event = dataclasses.field(default_factory=threading.Event)
    release: threading.Event = dataclasses.field(default_factory=threading.Event)


def _recording(build: str, case: str) -> tuple[Path, int]:
    """The raw ``build`` wrote for ``case`` (its log beside it), and the
    status the simulator exited with (``manifest.json``)."""
    if build == "ngspice":
        return _NGSPICE_RUNS / f"{case}.raw", 0
    return rec.recorded(build, f"{case}.raw"), rec.entry(build, case)["exit_code"]


def _replaying(build: str, case: str, *, hold: _Hold | None = None) -> type:
    """A simulator class whose every run writes the files ``build`` wrote for
    ``case`` beside its deck, as the simulator writes them, and exits with
    the status the recording kept; with ``hold``, it says it wrote them and
    waits to be let go, as a run still going on. spicelib's run task and the
    server's completion read the run as they read the simulator's."""
    raw, exit_code = _recording(build, case)

    def run(cls, netlist_file, cmd_line_switches=None, timeout=None, stdout=None,
            stderr=None, exe_log=False, cwd=None):  # fmt: skip
        deck = Path(netlist_file)
        shutil.copyfile(raw, deck.with_suffix(".raw"))
        shutil.copyfile(raw.with_suffix(".log"), deck.with_suffix(".log"))
        if hold is not None:
            hold.written.set()
            assert hold.release.wait(LIVENESS_S)
        return exit_code

    if build == "ngspice":
        # The mode the server passes, which the recording's log does not name:
        # it was run in kiltpsa ("ps lt ki a").
        attributes = {"spice_exe": [shutil.which("ngspice") or "ngspice"],
                      "_compatibility_mode": "hsa"}  # fmt: skip
        return type("NGspiceSimulator", (NGspiceSimulator,), {**attributes, "run": classmethod(run)})
    attributes = {"spice_exe": ["/recorded/LTspice.exe"], "run": classmethod(run)}
    return type("LTspice", (LTspice,), attributes)


async def _run(
    config: ServerConfig,
    work_dir: Path,
    build: str,
    case: str,
    *,
    hold: _Hold | None = None,
) -> tuple[SessionState, ExperimentJob]:
    """A session whose simulator replays ``case`` of ``build``, and the job
    of one run of ``case``'s deck on it (still running with ``hold``)."""
    family = "ngspice" if build == "ngspice" else "ltspice"
    state = SessionState.create(config, available={family: _replaying(build, case, hold=hold)})
    deck = work_dir / f"{Path(case).name}.cir"
    source = _NGSPICE_RUNS / f"{case}.cir" if build == "ngspice" else INPUTS / f"{case}.cir"
    shutil.copyfile(source, deck)
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id=f"replay-{Path(case).name}",
        circuits=[{"path": str(deck), "id": deck.stem}],
        execution={"wait_s": 0 if hold is not None else LIVENESS_S},
        lint="off",
    )
    return state, state.all_jobs[receipt["job_id"]]


def _job_facts(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: entry["evidence"].get(key) for key in ("job_id", "case_id", "reason")}


def _without_job(entry: dict[str, Any]) -> dict[str, Any]:
    """An entry's evidence without the facts of the job it names."""
    keys = ("job_id", "case_id", "reason", "run_end")
    return {key: value for key, value in entry["evidence"].items() if key not in keys}


def _of_a_copy(entry: dict[str, Any]) -> dict[str, Any]:
    """The evidence of an entry of a copy of a case's files, as the entry at
    the case's path states it: the reason its files give is
    ``file_reason`` there, as ``reason`` names the case's failure."""
    return {
        ("file_reason" if key == "reason" else key): value
        for key, value in entry["evidence"].items()
    }


# --------------------------------------------------------------------------
# 2. A run LTspice stopped on a failure
# --------------------------------------------------------------------------

_STOPPED = [
    ("ltspice26", "log/timestep_collapse_mid"),
    ("ltspice26", "log/cond_grid_step_timestep_collapse"),
    ("ltspice17", "log/timestep_collapse_mid"),
]


@pytest.mark.parametrize(("build", "case"), _STOPPED)
async def test_a_run_ltspice_stopped_on_a_failure_at_its_cases_path_quotes_its_line_with_its_job(
    config: ServerConfig, work_dir: Path, build: str, case: str
):
    """LTspice exits with a failure: spicelib renames its log ``.fail`` and
    the runner fails the case (convergence_failed), leaving the raw. Read by
    its path, the raw is quoted with the line of the case's own log, the
    job's refusal as a fact and its status call; analyze_results relays the
    line once."""
    state, job = await _run(config, work_dir, build, case)
    (run,) = job.cases
    assert (run.status, run.failure_code) == ("failed", "convergence_failed")
    assert run.log_file is not None and run.log_file.suffix == ".fail"
    raw = experiment_store.case_raw_path(job, run)
    assert raw is not None and raw.is_file()
    log_text = rec.recorded(build, f"{case}.log").read_bytes()

    found = await _routes(state, "V(a)", path=raw)
    if case == "log/cond_grid_step_timestep_collapse":
        # A stepped raw takes where each step starts from its log, which the
        # failed run left under another name: the chart refuses it, as it
        # refuses a stepped raw read by its path with no log beside it.
        refusal = found.pop("plot_waveform")
        assert isinstance(refusal, str) and "Step boundaries are unresolved" in refusal
    for route, entry in _each_says(found, "run_stopped_on_failure").items():
        assert _job_facts(entry) == {
            "job_id": job.job_id,
            "case_id": run.case_id,
            "reason": "convergence_failed",
        }, (route, entry)
        line = entry["evidence"]["log"]
        encoded = line.encode("utf-16-le") if build == "ltspice17" else line.encode()
        assert encoded in log_text, (route, line)
        assert f"'{line}'" in entry["detail"], route
        assert f'jobs(action="status", job_id="{job.job_id}")' in entry["detail"], route
        assert "did not count them as produced (convergence_failed)" in entry["detail"], route
        assert "stopped, failed or is still running" not in entry["detail"], route

    analyzed = await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (stop,) = _run_end(analyzed["observations"])
    relayed = [
        item["evidence"]["log"]
        for item in analyzed["observations"]
        if item["code"] == "solve_failure"
    ]
    assert stop["evidence"]["log"] not in relayed, analyzed["observations"]


async def test_a_run_stopped_on_a_failure_says_the_same_stop_read_by_its_job_and_by_its_path(
    config: ServerConfig, work_dir: Path
):
    """The failed case its runner records, read by its job: analyze_results
    reads its summary, as it reads why a run ended, from the case's own log,
    and says the stop with the same line and facts of the job as a read of
    its raw by its path, without what the raw holds, which it did not read."""
    state, job = await _run(config, work_dir, "ltspice26", "log/timestep_collapse_mid")
    (run,) = job.cases
    by_job = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": job.job_id, "label": "run", "runs": {"case_ids": [run.case_id]}}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (job_entry,) = _run_end(by_job["observations"])
    loaded = await _api(state, "load_raw", str(experiment_store.case_raw_path(job, run)))
    (path_entry,) = _run_end(loaded.observations)
    assert job_entry["code"] == path_entry["code"] == "run_stopped_on_failure"
    assert job_entry["evidence"]["log"] == path_entry["evidence"]["log"]
    assert _job_facts(job_entry) == _job_facts(path_entry)
    assert "points" not in job_entry["evidence"]
    assert path_entry["evidence"]["points"] == 550


@pytest.mark.parametrize(
    ("build", "case"),
    [
        ("ltspice26", "log/timestep_collapse_mid"),
        ("ltspice17", "log/timestep_collapse_mid"),
        ("ltspice26", "raw/tran"),
    ],
)
async def test_a_jobs_file_read_at_its_cases_path_and_copied_out_of_its_folder_state_the_same_run_end_facts(
    config: ServerConfig, work_dir: Path, build: str, case: str
):
    """The raw and the case's own log, copied out of the job's folder: the
    copy says what the file at the case's path says of the run's end, and
    only the job's refusal differs. A run that ended, whose job counted it
    produced, says nothing either way."""
    state, job = await _run(config, work_dir, build, case)
    (run,) = job.cases
    raw = experiment_store.case_raw_path(job, run)
    assert raw is not None and run.log_file is not None
    out = work_dir / "copied"
    out.mkdir()
    shutil.copyfile(raw, out / "run.raw")
    shutil.copyfile(run.log_file, out / "run.log")

    signal = "V(out)" if case == "raw/tran" else "V(a)"
    inside = await _routes(state, signal, path=raw)
    outside = await _routes(state, signal, path=out / "run.raw")
    for route in inside:
        assert isinstance(inside[route], list), (route, inside[route])
        assert isinstance(outside[route], list), (route, outside[route])
        within = _run_end(inside[route])  # type: ignore[arg-type]
        copied = _run_end(outside[route])  # type: ignore[arg-type]
        if run.failure_code is None:
            assert (within, copied) == ([], []), route
            continue
        ((at_case,), (out_of_job,)) = (within, copied)
        assert at_case["code"] == out_of_job["code"], route
        assert _without_job(at_case) == _of_a_copy(out_of_job), route
        # The copy's detail is the case's, up to the job's refusal.
        assert at_case["detail"].startswith(out_of_job["detail"].split(";")[0]), route


# --------------------------------------------------------------------------
# 4. A run whose job did not count it produced, its files showing an end
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "case", "signal"),
    [("ltspice26", "deck/save_omits_meas", "V(in)"), ("ltspice17", "deck/card_grid_form_feed", None)],
)
async def test_a_run_ltspice_ran_to_its_end_with_a_failure_its_log_names_is_produced(
    config: ServerConfig, work_dir: Path, build: str, case: str, signal: str | None
):
    """LTspice exits with status 0, its log has the end line and names an
    error ('Voltage not found', 'Unknown parameter'): the runner counts the
    run produced, so a read of its raw by path says nothing of its end."""
    state, job = await _run(config, work_dir, build, case)
    (run,) = job.cases
    assert (run.status, run.failure_code) == ("produced", None)
    loaded = await _api(state, "load_raw", str(experiment_store.case_raw_path(job, run)))
    assert not _run_end(loaded.observations)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="needs ngspice to ask its mode flags")
async def test_an_ngspice_run_read_in_another_mode_at_its_cases_path_is_a_case_not_produced(
    config: ServerConfig, work_dir: Path
):
    """ngspice read the deck in another mode than the server passed: the
    runner fails the case (ngspice_mode_mismatch) and keeps its raw, whose
    plot declares its point. Read by its path, it is the job's unproduced
    case, and nothing is said of its run's end."""
    state, job = await _run(config, work_dir, "ngspice", "op_device_params")
    (run,) = job.cases
    assert (run.status, run.failure_code) == ("failed", "ngspice_mode_mismatch")
    raw = experiment_store.case_raw_path(job, run)
    found = await _routes(state, "V(x)", path=raw)
    for route, observations in found.items():
        if isinstance(observations, str):
            # A route that refuses the file says why, as it did before.
            continue
        (entry,) = _run_end(observations)
        assert entry["code"] == "case_not_produced", (route, entry)
        assert _job_facts(entry)["reason"] == "ngspice_mode_mismatch", route
        assert entry["kind"] == "coverage", route


def _owner_died(
    state: SessionState, job_id: str, recording: str, *, mark: bool = False, changed: bool = False
) -> tuple[ExperimentJob, Path]:
    """A job whose process died while its case ran, the files of LTspice 26's
    ``recording`` at the case's path; with ``mark``, the end the coordinator
    records for a run that ended, and with ``changed``, the log changed after
    it. The store's reader settles the case."""
    job = _stopped_job(state.working_dir, job_id, "LTspice", ["running"])
    run = job.cases[0]
    raw, log = _files_of(
        job, run, rec.recorded("ltspice26", f"{recording}.raw"),
        rec.recorded("ltspice26", f"{recording}.log"),
    )  # fmt: skip
    if mark:
        assert job.output_folder is not None
        outcome = RunOutcome(
            str(raw), str(log), raw.stat().st_size, None, simulator_version="LTspice 26.1.1"
        )
        write_run_end(job.output_folder, run.run_token, outcome)
    if changed:
        with log.open("ab") as handle:
            handle.write(b"\n")
    experiment_store.save_job(job)
    return job, raw


@pytest.mark.parametrize(
    ("mark", "changed", "run_end"), [(False, False, "not_recorded"), (True, True, "files_changed")]
)
async def test_a_run_its_process_left_with_its_end_line_is_a_case_not_produced(
    state_no_sim: SessionState, mark: bool, changed: bool, run_end: str
):
    """The process running the job died: the case fails (server_restarted)
    with the run's end not recorded, or its files changed after the end was
    recorded. Its log has the end line, so it is the job's unproduced case,
    with the run_end the job holds, and nothing is said of its end."""
    job, raw = _owner_died(state_no_sim, f"exp_left_{run_end}", "raw/tran", mark=mark,
                           changed=changed)  # fmt: skip
    found = await _routes(state_no_sim, "V(out)", path=raw)
    for route, entry in _each_says(found, "case_not_produced").items():
        assert entry["evidence"]["reason"] == "server_restarted", (route, entry)
        assert entry["evidence"]["run_end"] == run_end, (route, entry)
        assert f"(server_restarted, run_end {run_end})" in entry["detail"], route
        # It says nothing of the run's end.
        assert "stopped" not in entry["detail"], route
        assert "LTspice" not in entry["detail"] and "elapsed" not in entry["detail"], route
        assert f'jobs(action="status", job_id="{job.job_id}")' in entry["detail"], route


async def test_a_run_its_process_left_without_its_end_line_did_not_end(
    state_no_sim: SessionState,
):
    """The killed run's files at the case's path of a job whose process
    died: its log has no end line, so its run did not end."""
    _, raw = _owner_died(state_no_sim, "exp_left_killed", "raw/tran_killed")
    found = await _routes(state_no_sim, "V(n40)", path=raw)
    for route, entry in _each_says(found, "run_not_ended").items():
        assert entry["evidence"]["reason"] == "server_restarted", (route, entry)
        assert entry["evidence"]["file_reason"] == "log_has_no_end", (route, entry)
        assert entry["evidence"]["log_file"] == raw.with_suffix(".log").name, route
        assert "has no line 'Total elapsed time'" in entry["detail"], route


async def test_a_killed_runs_files_at_its_cases_path_and_copied_out_state_the_same_run_end_facts(
    state_no_sim: SessionState,
):
    """The killed run's files at the case's path of a job whose process died,
    and copied out of the job's folder under the same names: the copy says
    what the files at the case's path say of the run's end, and only the
    job's facts differ."""
    _, raw = _owner_died(state_no_sim, "exp_left_copied", "raw/tran_killed")
    out = state_no_sim.working_dir / "copied"
    out.mkdir()
    copied = out / raw.name
    shutil.copyfile(raw, copied)
    shutil.copyfile(raw.with_suffix(".log"), copied.with_suffix(".log"))
    inside = _each_says(await _routes(state_no_sim, "V(n40)", path=raw), "run_not_ended")
    outside = _each_says(await _routes(state_no_sim, "V(n40)", path=copied), "run_not_ended")
    assert inside.keys() == outside.keys()
    for route, at_case in inside.items():
        out_of_job = outside[route]
        assert _without_job(at_case) == _of_a_copy(out_of_job), route
        assert at_case["detail"].startswith(out_of_job["detail"]), route


# --------------------------------------------------------------------------
# 1. A run the record shows is still going on
# --------------------------------------------------------------------------


async def test_a_run_still_going_on_at_its_cases_path_did_not_end(
    config: ServerConfig, work_dir: Path
):
    """The simulator has written its files and not exited: the case is
    running, and its raw read by its path did not end, whatever its log
    holds (here the end line)."""
    hold = _Hold()
    state, job = await _run(config, work_dir, "ltspice26", "raw/tran", hold=hold)
    (run,) = job.cases
    raw = experiment_store.case_raw_path(job, run)
    try:
        assert await asyncio.to_thread(hold.written.wait, LIVENESS_S)
        loaded = await _api(state, "load_raw", str(raw))
        (entry,) = _run_end(loaded.observations)
        assert entry["code"] == "run_not_ended"
        assert entry["evidence"]["reason"] == "run_not_finished"
        assert "Its run stopped, failed or is still running" in entry["detail"]
    finally:
        hold.release.set()
    await state.settled()
    assert job.cases[0].status == "produced"


# --------------------------------------------------------------------------
# A case of an attempt that resumed its job
# --------------------------------------------------------------------------


@needs_controlled_startup
@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
async def test_a_retried_cases_file_read_by_its_path_gets_its_attempts_answer(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A resume retries a failed case under a job of its own, whose runs are
    written in the first job's folder. The retry fails again and leaves its
    files: read by its path, the file is that attempt's case, not counted
    produced, as a read of the first job's own case's file is."""
    from ltspice_mcp.lib.experiment_runner import ExperimentRunner
    from ltspice_mcp.tools.jobs import JOBS_OUTPUT_SCHEMA, JobsInput, handle_jobs
    from tests.test_resume_surface import _DECK, _data, _state, _submit

    (work_dir / "divider.cir").write_text(_DECK)
    state = _state(work_dir)
    replaying_simulator(monkeypatch, rec.recorded("ltspice26", "raw/tran.raw"),
                        rec.recorded("ltspice26", "raw/tran.log"))  # fmt: skip
    replayed = ExperimentRunner.submit_netlist

    def submit(self, netlist, run_filename, callback, **kwargs):
        if not Path(run_filename).stem.endswith("_case_1"):
            return replayed(self, netlist, run_filename, callback, **kwargs)
        # Case 1 fails on every attempt, after its simulator wrote its files.
        raw_out, log_out = fake_artifact_paths(self.output_folder, run_filename)
        shutil.copyfile(rec.recorded("ltspice26", "raw/tran.raw"), raw_out)
        shutil.copyfile(rec.recorded("ltspice26", "raw/tran.log"), log_out)
        outcome = RunOutcome("", "", 0, "Simulator failed", failure_code="simulation_failed")
        self.loop.call_soon_threadsafe(callback, outcome)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
    root = await _submit(state, variations=[{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}])
    first = state.all_jobs[root["job_id"]]
    failed = first.cases[1]
    child = _data(
        await handle_jobs(
            JobsInput.model_validate(
                {
                    "action": "resume",
                    "job_id": root["job_id"],
                    "resume_request_id": "retry",
                    "retry_failed": True,
                    "wait_s": LIVENESS_S,
                    "control_token": root["control_token"],
                    "case_ids": [failed.case_id],
                }
            ),
            state,
        ),
        JOBS_OUTPUT_SCHEMA,
    )
    attempt = state.all_jobs[child["job_id"]]
    retried = attempt.cases[1]
    assert retried.failure_code == "simulation_failed"
    assert attempt.output_folder == first.output_folder
    assert attempt.job_id != first.job_id

    for job, case in ((first, failed), (attempt, retried)):
        raw = experiment_store.case_raw_path(job, case)
        assert raw is not None and raw.parent.name == first.job_id and raw.is_file()
        loaded = await _api(state, "load_raw", str(raw))
        (entry,) = _run_end(loaded.observations)
        assert entry["code"] == "case_not_produced", (job.job_id, entry)
        assert (entry["evidence"]["job_id"], entry["evidence"]["case_id"]) == (
            job.job_id,
            case.case_id,
        )
    await state.job_registry.drain_pending()


async def test_an_xvii_fail_log_read_alone_at_a_case_that_recorded_no_build_quotes_its_stop(
    state_no_sim: SessionState,
):
    """XVII's log names no build, and a run LTspice ended with a failure
    leaves it as ``.fail``, which no raw pairs with by its name: the case's
    raw, which the record names, gives the build, so a read of that log by
    its path alone quotes the line that stopped the run."""
    job = _stopped_job(state_no_sim.working_dir, "exp_fail_log", "LTspice", ["running"])
    run = job.cases[0]
    _, log = _files_of(
        job, run, rec.recorded("ltspice17", "log/timestep_collapse_mid.raw"),
        rec.recorded("ltspice17", "log/timestep_collapse_mid.log"),
    )  # fmt: skip
    fail = log.rename(log.with_suffix(".fail"))
    run.log_file = fail
    experiment_store.save_job(job)
    measured = await _api(state_no_sim, "measurements", str(fail))
    (entry,) = _run_end(measured.observations)
    assert entry["code"] == "run_stopped_on_failure", entry
    assert entry["evidence"]["job_id"] == "exp_fail_log"
    assert "Time step too small" in entry["evidence"]["log"]
