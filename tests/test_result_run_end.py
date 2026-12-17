"""A result file read by its path says whether the run that wrote it ended.

A run that was killed, failed or is still running leaves a raw that reads as a
whole, shorter run: LTspice 26 declares the points it holds
(``raw/tran_killed``, 3073 points, the last at 3.04475 ms of a 100 s
transient). Nothing the raw holds tells it apart. The log does: every
recorded LTspice log of a run that ended by itself has the line ``Total
elapsed time:``, and the logs of the two killed runs have none. A run the
simulator stopped on a failure says so in its log
(``log/timestep_collapse_mid``: the time step collapses at 5 us of 10 us).

``services.result_run_end`` decides it for every read: a job's file gets its
job's answer (``run_end.recorded_run_end`` through the case), any other file
its log's (``run_end.logged_run_end``). Each case here is read through every
route that reads the file: ``analyze_results``, ``inspect``, ``plot_waveform``
and the Python API.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.experiment_types import ExperimentJob
from ltspice_mcp.lib.run_end import write_run_end
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import FIXTURES_DIR, SyncApi, dispatched
from tests.test_run_end import _files_of, _stopped_job

#: The last time the killed LTspice 26 run's raw holds (``raw/tran_killed``,
#: its 3073rd point), and the last time of LTspice 26's
#: ``log/timestep_collapse_mid``, whose time step collapsed at 5 us (its 550th).
_KILLED_26_LAST = 0.0030447506786606426
_COLLAPSE_26_LAST = 4.999999999999868e-06

#: The codes this rule adds.
_RUN_END_CODES = ("run_not_ended", "run_end_unknown", "run_stopped_on_failure")


def _stage(work_dir: Path, build: str, case: str, *, log: bool = True, name: str = "x") -> Path:
    """The recording ``case`` of ``build`` copied to ``<name>.raw`` (and its log
    to ``<name>.log``) in a folder of its own under ``work_dir``."""
    folder = work_dir / f"{name}_{build}_{case.replace('/', '_')}"
    folder.mkdir()
    raw = folder / f"{name}.raw"
    shutil.copyfile(rec.recorded(build, f"{case}.raw"), raw)
    if log:
        shutil.copyfile(rec.recorded(build, f"{case}.log"), raw.with_suffix(".log"))
    return raw


def _by_code(observations: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["code"]: item for item in observations}


def _run_end(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The observations of whether the run ended, in order."""
    return [item for item in observations if item["code"] in _RUN_END_CODES]


def _one_run(item: dict[str, Any]) -> dict[str, Any]:
    """An observation of ``analyze_results`` over the one run labelled
    ``run``, without the run list it carries, as another route says it."""
    if item["code"] not in _RUN_END_CODES:
        return item
    evidence = dict(item["evidence"])
    assert (evidence.pop("runs"), evidence.pop("run_count")) == (["run"], 1), item
    return {**item, "evidence": evidence}


async def _routes(
    state: SessionState,
    signal: str,
    *,
    path: Path | None = None,
    job_id: str | None = None,
    case_id: str | None = None,
) -> dict[str, list[dict[str, Any]] | str]:
    """What each route that reads the file says of it: its observations, or
    the text of its refusal."""
    if path is not None:
        where: dict[str, Any] = {"path": str(path)}
        source: dict[str, Any] = {"path": str(path), "label": "run"}
    else:
        where = {"job_id": job_id, "case_id": case_id}
        source = {"job_id": job_id, "label": "run", "runs": {"case_ids": [case_id]}}
    found: dict[str, list[dict[str, Any]] | str] = {}

    analyzed = await dispatched(
        state, "analyze_results", sources=[source], recipes=[{"key": "s", "metric": "summary"}]
    )
    found["analyze_results"] = [_one_run(item) for item in analyzed.get("observations", [])]

    inspected = await dispatched(
        state, "inspect", queries=[{"kind": "results", "view": "signals", **where}]
    )
    (entry,) = inspected["results"]
    found["inspect"] = (
        entry["data"].get("observations", []) if "data" in entry else json.dumps(entry)
    )

    plotted = await dispatched(state, "plot_waveform", signals=[signal], **where)
    found["plot_waveform"] = (
        plotted.get("observations", []) if "error" not in plotted else json.dumps(plotted)
    )

    try:
        if path is not None:
            loaded = await _api(state, "load_raw", str(path))
        else:
            loaded = await _api(state, "load_raw", job_id=job_id, case_id=case_id)
    except Exception as exc:
        found["load_raw"] = f"{type(exc).__name__}: {exc}"
    else:
        found["load_raw"] = loaded.observations
    return found


async def _api(state: SessionState, method: str, *args: Any, **kwargs: Any) -> Any:
    """``method`` of the Python API, called off the loop as a script calls it."""
    return await asyncio.to_thread(getattr(SyncApi(state), method), *args, **kwargs)


def _each_says(found: dict[str, Any], code: str) -> dict[str, dict[str, Any]]:
    """The one run-end observation each route says, which is ``code``."""
    said = {}
    for route, observations in found.items():
        assert isinstance(observations, list), (route, observations)
        (entry,) = _run_end(observations)
        assert entry["code"] == code, (route, entry)
        said[route] = entry
    return said


# --------------------------------------------------------------------------
# A killed run, read by its path
# --------------------------------------------------------------------------


async def test_a_killed_ltspice_26_raw_by_path_says_its_run_did_not_end_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    """The log beside it has no end line: every route says so, with the last
    time the file holds, and still reads its values."""
    raw = _stage(work_dir, "ltspice26", "raw/tran_killed")
    found = await _routes(state_no_sim, "V(n40)", path=raw)
    said = _each_says(found, "run_not_ended")
    for route, entry in said.items():
        assert entry["kind"] == "coverage", route
        assert entry["evidence"]["reason"] == "log_has_no_end", (route, entry)
        assert entry["evidence"]["log"] == "x.log", (route, entry)
        assert entry["evidence"]["last_axis_value"] == pytest.approx(_KILLED_26_LAST), route
        assert "stopped, failed or is still running" in entry["detail"], route
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    assert len(loaded.trace("V(n40)")) == 3073


async def test_a_killed_ltspice_26_raw_with_no_log_says_whether_it_ended_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage(work_dir, "ltspice26", "raw/tran_killed", log=False)
    found = await _routes(state_no_sim, "V(n40)", path=raw)
    for route, entry in _each_says(found, "run_end_unknown").items():
        assert entry["evidence"] == {"reason": "no_log"}, (route, entry)


async def test_a_killed_ltspice_26_log_read_alone_says_its_run_did_not_end(
    state_no_sim: SessionState, work_dir: Path
):
    """A log read alone takes the same rule, with no value of a raw."""
    raw = _stage(work_dir, "ltspice26", "raw/tran_killed")
    log = raw.with_suffix(".log")
    measured = await _api(state_no_sim, "measurements", str(log))
    (entry,) = _run_end(measured.observations)
    assert entry["code"] == "run_not_ended"
    assert entry["evidence"] == {"log": "x.log", "reason": "log_has_no_end"}

    inspected = await dispatched(
        state_no_sim,
        "inspect",
        queries=[{"kind": "results", "view": "measurements", "path": str(log)}],
    )
    (result,) = inspected["results"]
    (entry,) = _run_end(result["data"]["observations"])
    assert entry["code"] == "run_not_ended"

    devices = await _api(state_no_sim, "device_op_points", str(log))
    (entry,) = _run_end(devices.observations)
    assert entry["code"] == "run_not_ended"


async def test_a_cut_reply_still_says_its_run_did_not_end(
    state_no_sim: SessionState, work_dir: Path
):
    """``observations`` is never cut: a reply of twelve runs of the killed
    file, cut to a small budget, keeps it, for all twelve."""
    raw = _stage(work_dir, "ltspice26", "raw/tran_killed")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": f"run{index}"} for index in range(12)],
        recipes=[{"key": "s", "metric": "summary"}],
        budget=500,
    )
    assert reply["cut"]["/results/s/values"]["returned"] < 12, reply["cut"]
    (entry,) = _run_end(reply["observations"])
    assert entry["code"] == "run_not_ended"
    assert entry["evidence"]["run_count"] == 12


# --------------------------------------------------------------------------
# A job's file, read by its path
# --------------------------------------------------------------------------


async def test_a_killed_file_at_a_job_cases_path_gets_its_jobs_answer_on_every_route(
    state_no_sim: SessionState,
):
    """The process running the job died while the case ran: the job settles
    the case as failed (server_restarted, run_end not_recorded), and a read
    of its raw by path says the same, naming the job's own read."""
    killed_raw = rec.recorded("ltspice26", "raw/tran_killed.raw")
    killed_log = rec.recorded("ltspice26", "raw/tran_killed.log")
    job = _stopped_job(state_no_sim.working_dir, "exp_killed_path", "LTspice", ["running"])
    raw, _ = _files_of(job, job.cases[0], killed_raw, killed_log)
    experiment_store.save_job(job)

    found = await _routes(state_no_sim, "V(n40)", path=raw)
    for route, entry in _each_says(found, "run_not_ended").items():
        assert entry["evidence"] == {
            "job_id": "exp_killed_path",
            "case_id": "case_0",
            "reason": "server_restarted",
            "run_end": "not_recorded",
        }, (route, entry)
        assert 'jobs(action="status", job_id="exp_killed_path")' in entry["detail"], route

    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job.job_id)
    (failure,) = status["failures"]
    assert failure["code"] == "server_restarted"

    by_job = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": job.job_id, "label": "run", "runs": {"case_ids": ["case_0"]}}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    # Read by its job, the case is not read: the reply names it missing
    # with the same failure, so it says no run-end observation of it.
    (missing,) = by_job["coverage"]["missing_cases"]["items"]
    assert missing["case_id"] == "case_0"
    assert "server_restarted" in missing["detail"]
    assert not _run_end(by_job.get("observations", []))


async def test_a_file_of_the_same_name_in_another_folder_is_not_the_jobs(
    state_no_sim: SessionState, work_dir: Path
):
    """Only a file in the job's own run folder is the job's: the same name
    elsewhere is read by its log."""
    killed_raw = rec.recorded("ltspice26", "raw/tran_killed.raw")
    killed_log = rec.recorded("ltspice26", "raw/tran_killed.log")
    job = _stopped_job(state_no_sim.working_dir, "exp_elsewhere", "LTspice", ["running"])
    raw, log = _files_of(job, job.cases[0], killed_raw, killed_log)
    experiment_store.save_job(job)
    other = work_dir / "elsewhere" / "exp_elsewhere"
    other.mkdir(parents=True)
    copied = other / raw.name
    shutil.copyfile(raw, copied)
    shutil.copyfile(log, other / log.name)

    loaded = await _api(state_no_sim, "load_raw", str(copied))
    (entry,) = _run_end(loaded.observations)
    assert entry["evidence"]["reason"] == "log_has_no_end", entry


def _kept_partial_raw(state: SessionState) -> tuple[ExperimentJob, Path]:
    """A job whose case was stopped by its run timeout and kept the raw its
    run left (``execution.keep_partial_raw``): the killed LTspice 26 run."""
    job = _stopped_job(state.working_dir, "exp_kept", "LTspice", ["running"])
    case = job.cases[0]
    raw, log = _files_of(
        job,
        case,
        rec.recorded("ltspice26", "raw/tran_killed.raw"),
        rec.recorded("ltspice26", "raw/tran_killed.log"),
    )
    case.status = "failed"
    case.failure_code = "run_timeout"
    case.raw_file, case.log_file = raw, log
    case.failure_evidence = {
        "partial_raw": {"points": 3073, "axis": "time", "last_axis_value": _KILLED_26_LAST}
    }
    job.status = "failed"
    job.completeness.recount(job.cases)
    experiment_store.save_job(job)
    return job, raw


async def test_a_kept_partial_raw_by_path_says_what_its_job_says(state_no_sim: SessionState):
    job, raw = _kept_partial_raw(state_no_sim)
    by_path = await _routes(state_no_sim, "V(n40)", path=raw)
    by_job = await _routes(state_no_sim, "V(n40)", job_id=job.job_id, case_id="case_0")
    for route in by_path:
        assert isinstance(by_path[route], list), (route, by_path[route])
        assert isinstance(by_job[route], list), (route, by_job[route])
        assert not _run_end(by_path[route]), (route, by_path[route])  # type: ignore[arg-type]
        assert not _run_end(by_job[route]), (route, by_job[route])  # type: ignore[arg-type]
        path_partial = _by_code(by_path[route])["partial_raw"]  # type: ignore[arg-type]
        job_partial = _by_code(by_job[route])["partial_raw"]  # type: ignore[arg-type]
        assert path_partial == job_partial, route


# --------------------------------------------------------------------------
# Files whose run ended: nothing is added
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "case", "signal"),
    [
        ("ltspice26", "raw/tran", "V(out)"),
        ("ltspice17", "raw/tran", "V(out)"),
        ("ltspice26", "raw/ac", "V(out)"),
        ("ltspice26", "log/tran_convergence_recovers", "V(out)"),
    ],
)
async def test_a_finished_run_by_path_says_nothing_of_its_end(
    state_no_sim: SessionState, work_dir: Path, build: str, case: str, signal: str
):
    """Guards the end line: a rule that missed it would call every finished
    run not ended. Whatever else a route says of these files is unchanged."""
    raw = _stage(work_dir, build, case)
    found = await _routes(state_no_sim, signal, path=raw)
    for route, observations in found.items():
        assert isinstance(observations, list), (route, observations)
        assert not _run_end(observations), (route, observations)
    codes = {item["code"] for item in found["load_raw"]}  # type: ignore[union-attr]
    assert codes == ({"compressed_transient"} if build == "ltspice17" else set()), found
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    assert "completeness" not in loaded.descriptor


async def test_a_killed_ngspice_raw_by_path_is_refused_as_before_and_says_nothing_of_its_end(
    state_no_sim: SessionState, work_dir: Path
):
    """A guard: ngspice writes the point count when a plot ends, and the
    killed run's raw declares 0, which the reads refuse or report as before."""
    folder = work_dir / "ng"
    folder.mkdir()
    raw = folder / "tran_killed.raw"
    shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "tran_killed.raw", raw)
    shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "tran_killed.log", raw.with_suffix(".log"))
    summary = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run", "dialect": "ngspice"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    assert "results_hold_no_point" in json.dumps(summary), summary
    assert not _run_end(summary.get("observations", []))
    with pytest.raises(Exception, match="declares no point"):
        await _api(state_no_sim, "load_raw", str(raw), dialect="ngspice")


@pytest.mark.parametrize("with_log", [False, True])
async def test_an_ngspice_raw_that_ended_says_nothing_with_or_without_its_log(
    state_no_sim: SessionState, work_dir: Path, with_log: bool
):
    """A guard: ngspice's count above 0 is its end; its log is not read for
    it."""
    folder = work_dir / "ng"
    folder.mkdir()
    raw = folder / "op_device_params.raw"
    shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "op_device_params.raw", raw)
    if with_log:
        shutil.copyfile(
            FIXTURES_DIR / "ngspice_runs" / "op_device_params.log", raw.with_suffix(".log")
        )
    loaded = await _api(state_no_sim, "load_raw", str(raw), dialect="ngspice")
    assert not _run_end(loaded.observations)


async def test_a_qspice_raw_says_whether_it_ended_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    """No QSPICE run is recorded, so its end is not read from anything."""
    raw = work_dir / "q.raw"
    raw.write_bytes(
        b"Title: * qspice deck\nDate: Tue Sep 29 19:37:23 2026\nPlotname: Transient Analysis\n"
        b"Flags: real\nNo. Variables: 2\nNo. Points: 2\nCommand: QSPICE64\nVariables:\n"
        b"\t0\ttime\ttime\n\t1\tV(a)\tvoltage\nValues:\n0\t0.0\n\t0.5\n1\t1e-3\n\t0.6\n"
    )
    raw.with_suffix(".log").write_text("Circuit: * qspice deck\n", encoding="ascii")
    loaded = await _api(state_no_sim, "load_raw", str(raw), dialect="qspice")
    (entry,) = _run_end(loaded.observations)
    assert entry["code"] == "run_end_unknown"
    assert entry["evidence"] == {"reason": "simulator_not_covered"}


def test_a_killed_ltspice_xvii_raw_by_path_is_refused_as_before(
    state_no_sim: SessionState, work_dir: Path
):
    """Pins the refusal of the killed XVII file, which this change leaves."""
    raw = _stage(work_dir, "ltspice17", "raw/tran_killed")
    with pytest.raises(Exception, match="missing Title"):
        SyncApi(state_no_sim).load_raw(str(raw))


# --------------------------------------------------------------------------
# A run the simulator stopped on a failure
# --------------------------------------------------------------------------

_COLLAPSE_LINE_26 = (
    "Convergence Failure:  Time step too small; time = 5e-06, timestep = 1.25e-19: "
    'trouble with node "a"'
)
_COLLAPSE_LINE_17 = (
    "Fatal Error: Analysis:  Time step too small; time = 5e-006, timestep = 1.25e-019: "
    'trouble with node "a"'
)


@pytest.mark.parametrize(
    ("build", "case", "line", "steps"),
    [
        ("ltspice26", "log/timestep_collapse_mid", _COLLAPSE_LINE_26, None),
        ("ltspice17", "log/timestep_collapse_mid", _COLLAPSE_LINE_17, None),
        ("ltspice26", "log/cond_grid_step_timestep_collapse", _COLLAPSE_LINE_26, 1),
    ],
)
async def test_a_run_the_simulator_stopped_on_a_failure_quotes_its_line_on_every_route(
    state_no_sim: SessionState,
    work_dir: Path,
    build: str,
    case: str,
    line: str,
    steps: int | None,
):
    """Its log holds a line that ends an analysis: every route quotes it, with
    the last time the file holds, in place of ``run_not_ended`` (XVII writes
    no end line after it)."""
    raw = _stage(work_dir, build, case)
    found = await _routes(state_no_sim, "V(a)", path=raw)
    for route, entry in _each_says(found, "run_stopped_on_failure").items():
        assert entry["kind"] == "relay", route
        assert entry["evidence"]["log"] == line, (route, entry)
        assert entry["evidence"]["last_axis_value"] == pytest.approx(5e-6, rel=1e-6), route
        assert entry["evidence"].get("steps") == steps, (route, entry)
        assert line in entry["detail"], route


@pytest.mark.parametrize(
    ("build", "line", "kept"),
    [
        ("ltspice26", _COLLAPSE_LINE_26, ["Simulation Failed: Iteration limit reached"]),
        ("ltspice17", _COLLAPSE_LINE_17, []),
    ],
)
async def test_analyze_results_relays_every_solve_failure_but_the_line_the_stop_quotes(
    state_no_sim: SessionState, work_dir: Path, build: str, line: str, kept: list[str]
):
    """The collapse: the line ``run_stopped_on_failure`` quotes is not relayed
    again as ``solve_failure`` (on XVII the only one); LTspice 26's
    ``Iteration limit reached`` line still is."""
    raw = _stage(work_dir, build, "log/timestep_collapse_mid")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observations = reply["observations"]
    relayed = [item["evidence"]["log"] for item in observations if item["code"] == "solve_failure"]
    assert relayed == kept, observations
    (entry,) = _run_end(observations)
    assert entry["evidence"]["log"] == line
    assert entry["evidence"]["runs"] == ["run"]
    assert entry["evidence"]["last_axis_value"] == pytest.approx(5e-6, rel=1e-6)


async def test_runs_stopped_on_different_lines_each_quote_their_own(
    state_no_sim: SessionState, work_dir: Path
):
    """Two runs one analyze_results call reads, stopped on different lines
    with different facts, get one entry each; neither line is relayed again,
    and a killed run beside them says its own last time."""
    first = _stage(work_dir, "ltspice26", "log/timestep_collapse_mid", name="a")
    second = _stage(work_dir, "ltspice17", "log/timestep_collapse_mid", name="b")
    killed = _stage(work_dir, "ltspice26", "raw/tran_killed", name="c")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[
            {"path": str(first), "label": "a"},
            {"path": str(second), "label": "b"},
            {"path": str(killed), "label": "c"},
        ],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observations = reply["observations"]
    stops = {
        tuple(item["evidence"]["runs"]): item["evidence"]["log"]
        for item in _run_end(observations)
        if item["code"] == "run_stopped_on_failure"
    }
    assert stops == {("a",): _COLLAPSE_LINE_26, ("b",): _COLLAPSE_LINE_17}
    (not_ended,) = [item for item in _run_end(observations) if item["code"] == "run_not_ended"]
    assert not_ended["evidence"]["runs"] == ["c"]
    assert not_ended["evidence"]["last_axis_value"] == pytest.approx(_KILLED_26_LAST)
    relayed = [item["evidence"]["log"] for item in observations if item["code"] == "solve_failure"]
    assert relayed == ["Simulation Failed: Iteration limit reached"], observations


async def test_runs_stopped_by_one_cause_share_an_entry_with_what_each_holds(
    state_no_sim: SessionState, work_dir: Path
):
    """A sweep whose runs collapse alike: one entry quoting the first run's
    line, naming both runs, with what each run's file holds beside its label
    (the stepped one holds one step) and no one run's facts in the detail."""
    first = _stage(work_dir, "ltspice26", "log/timestep_collapse_mid", name="a")
    second = _stage(work_dir, "ltspice26", "log/cond_grid_step_timestep_collapse", name="b")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(first), "label": "a"}, {"path": str(second), "label": "b"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (entry,) = _run_end(reply["observations"])
    assert entry["code"] == "run_stopped_on_failure"
    evidence = entry["evidence"]
    assert (evidence["runs"], evidence["run_count"]) == (["a", "b"], 2)
    assert evidence["log"] == _COLLAPSE_LINE_26
    held = {item["run"]: item for item in evidence["held"]}
    assert held["a"]["last_axis_value"] == pytest.approx(_COLLAPSE_26_LAST)
    assert "steps" not in held["a"]
    assert held["b"]["steps"] == 1
    assert "results file holds" not in entry["detail"]
    assert "a.log" not in entry["detail"] and "the first run's log says" in entry["detail"]
    assert (held["a"]["log"], held["b"]["log"]) == ("a.log", "b.log")


async def test_a_stop_line_written_more_than_once_is_not_relayed_again(
    state_no_sim: SessionState, work_dir: Path
):
    """The log's error list counts a line written twice (``(repeated 2
    times)``); the quoted line is still the one it names. The second copy is
    the recorded line written again, as a stepped run whose steps collapse
    alike writes it."""
    raw = _stage(work_dir, "ltspice17", "log/timestep_collapse_mid")
    log = raw.with_suffix(".log")
    # XVII writes its log in UTF-16 LE with no byte-order mark.
    text = log.read_bytes().decode("utf-16-le")
    newline = "\r\n" if "\r\n" in text else "\n"
    assert text.count(_COLLAPSE_LINE_17) == 1
    log.write_bytes(
        text.replace(_COLLAPSE_LINE_17, f"{_COLLAPSE_LINE_17}{newline}{_COLLAPSE_LINE_17}").encode(
            "utf-16-le"
        )
    )
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observations = reply["observations"]
    assert [item["evidence"]["log"] for item in _run_end(observations)] == [_COLLAPSE_LINE_17]
    assert not [item for item in observations if item["code"] == "solve_failure"], observations


async def test_a_job_read_of_a_run_stopped_on_a_failure_says_what_a_read_by_path_says(
    state_no_sim: SessionState,
):
    """A case whose run ended with its end mark (produced), whose log holds
    the collapse: by job and by path the same entry."""
    job = _stopped_job(state_no_sim.working_dir, "exp_collapse", "LTspice", ["running"])
    case = job.cases[0]
    raw, log = _files_of(
        job,
        case,
        rec.recorded("ltspice26", "log/timestep_collapse_mid.raw"),
        rec.recorded("ltspice26", "log/timestep_collapse_mid.log"),
    )
    assert job.output_folder is not None
    write_run_end(
        job.output_folder,
        case.run_token,
        RunOutcome(
            str(raw), str(log), raw.stat().st_size, None, simulator_version="LTspice 26.1.1"
        ),
    )
    experiment_store.save_job(job)
    by_job = await _routes(state_no_sim, "V(a)", job_id=job.job_id, case_id="case_0")
    by_path = await _routes(state_no_sim, "V(a)", path=raw)
    for route in by_job:
        (job_entry,) = _run_end(by_job[route])  # type: ignore[arg-type]
        (path_entry,) = _run_end(by_path[route])  # type: ignore[arg-type]
        assert job_entry["code"] == "run_stopped_on_failure", (route, job_entry)
        assert job_entry["evidence"]["log"] == path_entry["evidence"]["log"], route
        assert job_entry["evidence"]["last_axis_value"] == pytest.approx(_COLLAPSE_26_LAST)


_GMIN_26 = (
    'Gmin stepping failed to find operating point. Use".option gminsteps=0" to skip all '
    "Gmin stepping."
)
_SOURCE_26 = (
    'Source stepping failed to find operating point. Use ".options srcsteps=0" to skip '
    "all source stepping."
)


@pytest.mark.parametrize(
    ("build", "line", "kept"),
    [
        (
            "ltspice26",
            'Convergence Failure:  Time step too small; initial timepoint: trouble with node "a"',
            [_GMIN_26, _SOURCE_26, "Simulation Failed: Iteration limit reached"],
        ),
        (
            "ltspice17",
            'Fatal Error: Analysis:  Time step too small; initial timepoint: trouble with node "a"',
            ["Gmin stepping failed", "Source stepping failed"],
        ),
    ],
)
async def test_a_run_stopped_before_its_first_point_keeps_its_other_solve_failures(
    state_no_sim: SessionState, work_dir: Path, build: str, line: str, kept: list[str]
):
    """``log/err_timestep`` holds no point: the raw reads refuse it as before,
    and analyze_results quotes the line that stopped it, without a value of
    the raw, and relays every other solve failure as before."""
    raw = _stage(work_dir, build, "log/err_timestep")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observations = reply["observations"]
    (entry,) = _run_end(observations)
    assert entry["code"] == "run_stopped_on_failure"
    assert entry["evidence"] == {"log": line, "runs": ["run"], "run_count": 1}
    relayed = [item["evidence"]["log"] for item in observations if item["code"] == "solve_failure"]
    assert relayed == kept, relayed
    with pytest.raises(Exception, match="declares no point"):
        await _api(state_no_sim, "load_raw", str(raw))


async def test_an_ngspice_run_that_finished_keeps_its_solve_failure(
    state_no_sim: SessionState, work_dir: Path
):
    """A guard: ``ngspice_runs/op_device_params`` finished after its gmin
    and source stepping failed; analyze_results relays those lines as
    before, and says nothing of its end."""
    folder = work_dir / "ng"
    folder.mkdir()
    raw = folder / "op_device_params.raw"
    shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "op_device_params.raw", raw)
    shutil.copyfile(
        FIXTURES_DIR / "ngspice_runs" / "op_device_params.log", raw.with_suffix(".log")
    )
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run", "dialect": "ngspice"}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    observations = reply.get("observations", [])
    relayed = [item["evidence"]["log"] for item in observations if item["code"] == "solve_failure"]
    assert relayed, observations
    assert all("stepping failed" in line for line in relayed), relayed
    assert not _run_end(observations), observations


# --------------------------------------------------------------------------
# The log facts the parser worker decodes
# --------------------------------------------------------------------------

#: The recorded runs with a raw whose log has no end line, each with why: it
#: was killed, LTspice XVII ended an analysis on a failure (26 writes the end
#: line after it), or the run failed.
_NO_END_LINE: dict[str, frozenset[str]] = {
    "ltspice26": frozenset({"raw/tran_killed", "export/hier_top_run"}),
    "ltspice17": frozenset(
        {
            "raw/tran_killed",
            "log/timestep_collapse_mid",
            "log/cond_grid_step_timestep_collapse",
            "log/err_timestep",
        }
    ),
}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_recorded_log_of_a_run_with_results_holds_its_end_line_but_those_that_did_not_end(
    build: str,
):
    """Guards the end line across every recording: a run that wrote results
    and ended has ``Total elapsed time``, and only the runs named here lack
    it. ``export/hier_top_run`` is a deck LTspice 26 refused, which left a
    raw. The XVII cells a grid refused (``refused_raws``) crashed."""
    from ltspice_mcp.lib.log_parser import extract_log_diagnostics

    root = rec.recorded(build, "")
    lacking = set()
    for log in sorted(root.rglob("*.log")):
        name = log.relative_to(root).with_suffix("").as_posix()
        if not log.with_suffix(".raw").exists() or name in rec.refused_raws(build):
            continue
        if not extract_log_diagnostics(log)["run_end_line"]:
            lacking.add(name)
    assert lacking == _NO_END_LINE[build]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_parser_worker_decodes_whether_a_log_holds_its_end_line(build: str, work_dir: Path):
    """Through the contained worker: the killed run's log has no end line,
    and a finished run's has."""
    killed = rec.decode_log(build, "raw/tran_killed", work_dir)
    finished = rec.decode_log(build, "raw/tran", work_dir)
    assert killed.section("diagnostics")["value"]["run_end_line"] is False
    assert finished.section("diagnostics")["value"]["run_end_line"] is True


def _rebannered(work_dir: Path, case: str, banner: str) -> Path:
    """LTspice 26's ``case`` with its log's banner naming ``banner``, a build
    no recording is of."""
    raw = _stage(work_dir, "ltspice26", case)
    log = raw.with_suffix(".log")
    text = log.read_text(encoding="utf-8")
    log.write_text(text.replace("LTspice 26.1.1 for Windows", banner, 1), encoding="utf-8")
    return raw


async def test_an_unrecorded_ltspice_build_without_the_end_line_says_its_end_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    """Only the recorded builds are known to write the end line on every run
    that ended: another build's log without it does not say the run did not
    end, and with it the run ended."""
    raw = _rebannered(work_dir, "raw/tran_killed", "LTspice 24.1.9 for Windows")
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    (entry,) = _run_end(loaded.observations)
    assert entry["code"] == "run_end_unknown"
    assert entry["evidence"] == {"reason": "build_unrecorded"}

    ended = _rebannered(work_dir, "raw/tran", "LTspice 24.1.9 for Windows")
    loaded = await _api(state_no_sim, "load_raw", str(ended))
    assert not _run_end(loaded.observations)
