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
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.experiment_types import ExperimentJob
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
_RUN_END_CODES = (
    "run_not_ended",
    "run_end_unknown",
    "run_stopped_on_failure",
    "case_not_produced",
)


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
        assert entry["evidence"]["log_file"] == "x.log", (route, entry)
        assert entry["evidence"]["last_axis_value"] == pytest.approx(_KILLED_26_LAST), route
        assert "a run LTspice refused, or that was killed or stopped" in entry["detail"], route
        assert "results" not in entry["detail"].split(".")[0], route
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
    assert entry["evidence"] == {"log_file": "x.log", "reason": "log_has_no_end"}
    # True of a log read alone: it speaks of the log, not of results.
    assert entry["detail"].startswith("The log x.log has no line 'Total elapsed time'.")
    assert "results" not in entry["detail"]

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


async def _log_routes(state: SessionState, log: Path) -> dict[str, list[dict[str, Any]]]:
    """The run-end entries of each read of ``log`` by its path alone."""
    measured = await _api(state, "measurements", str(log))
    devices = await _api(state, "device_op_points", str(log))
    inspected = await dispatched(
        state, "inspect", queries=[{"kind": "results", "view": "measurements", "path": str(log)}]
    )
    (result,) = inspected["results"]
    return {
        "measurements": _run_end(measured.observations),
        "device_op_points": _run_end(devices.observations),
        "inspect": _run_end(result["data"].get("observations", [])),
    }


@pytest.mark.parametrize(
    ("build", "case", "code"),
    [
        ("ltspice17", "raw/tran", None),
        ("ltspice17", "log/meas_trig", None),
        ("ltspice17", "deck/save_pattern_v", None),
        ("ltspice17", "raw/tran_killed", "run_not_ended"),
        ("ltspice26", "raw/tran", None),
        ("ltspice26", "raw/tran_killed", "run_not_ended"),
    ],
)
async def test_a_log_read_by_its_path_is_of_the_build_the_raw_it_pairs_with_names(
    state_no_sim: SessionState, work_dir: Path, build: str, case: str, code: str | None
):
    """XVII's log names no build; the raw beside it whose run's log it is
    (``run_raw_path``) does in its header. A log of a run that ended says
    nothing; the killed run's says it did not end, as LTspice 26's does."""
    log = _stage(work_dir, build, case).with_suffix(".log")
    for route, entries in (await _log_routes(state_no_sim, log)).items():
        assert [entry["code"] for entry in entries] == ([code] if code else []), (route, entries)


@pytest.mark.parametrize("case", ["raw/tran", "raw/tran_killed", "log/meas_trig"])
def test_a_log_read_alone_is_of_one_build_whether_its_log_was_decoded_or_not(
    work_dir: Path, case: str
):
    """Both answers ``source_reported_build`` gives for an XVII log read by
    its path, decoded (the run-end rule) or not (the summary's diagnostics),
    name the build of the raw it pairs with."""
    from ltspice_mcp.lib.services import AnalysisSource, source_reported_build

    log = _stage(work_dir, "ltspice17", case).with_suffix(".log")
    source = AnalysisSource(
        raw=None, log=log, netlist=None, dialect=None, identity=None, trusted_job_artifact=False
    )
    logs = rec.decode_log("ltspice17", case, work_dir)
    decoded = source_reported_build(source, logs, decoded=True)
    assert decoded is not None and "XVII" in decoded, decoded
    assert source_reported_build(source, logs) == decoded


async def test_an_xvii_log_with_no_raw_beside_it_says_its_end_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    """A deck XVII refused, which left a log and no raw: nothing names the
    simulator that wrote it, so the log without the end line does not say
    the run did not end."""
    folder = work_dir / "refused"
    folder.mkdir()
    log = folder / "x.log"
    shutil.copyfile(rec.recorded("ltspice17", "deck/ac_and_tran.log"), log)
    for route, entries in (await _log_routes(state_no_sim, log)).items():
        assert [entry["evidence"] for entry in entries] == [{"reason": "simulator_not_known"}], (
            route
        )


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
    of its raw by path says what its files say (its log has no end line)
    and the job's facts, naming the job's own read."""
    killed_raw = rec.recorded("ltspice26", "raw/tran_killed.raw")
    killed_log = rec.recorded("ltspice26", "raw/tran_killed.log")
    job = _stopped_job(state_no_sim.working_dir, "exp_killed_path", "LTspice", ["running"])
    raw, _ = _files_of(job, job.cases[0], killed_raw, killed_log)
    experiment_store.save_job(job)

    found = await _routes(state_no_sim, "V(n40)", path=raw)
    for route, entry in _each_says(found, "run_not_ended").items():
        evidence = dict(entry["evidence"])
        assert evidence.pop("last_axis_value") == pytest.approx(_KILLED_26_LAST), route
        assert evidence == {
            "job_id": "exp_killed_path",
            "case_id": "case_0",
            "reason": "server_restarted",
            "run_end": "not_recorded",
            "file_reason": "log_has_no_end",
            "log_file": raw.with_suffix(".log").name,
            "points": 3073,
            "axis": "time",
        }, (route, entry)
        assert "has no line 'Total elapsed time'" in entry["detail"], route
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


async def _grouped(state: SessionState, runs: dict[str, Path]) -> list[dict[str, Any]]:
    """The run-end entries of one analyze_results call over ``runs``, by label."""
    reply = await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(path), "label": label} for label, path in runs.items()],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    return _run_end(reply["observations"])


def _held(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """What each run of a grouped entry holds, by its label."""
    return {item["run"]: item for item in entry["evidence"]["held"]}


async def test_one_run_stopped_on_a_failure_has_its_line_and_file_at_the_top(
    state_no_sim: SessionState, work_dir: Path
):
    """One run: its log's name, its line and what its file holds are the
    entry's own, and no ``held`` list is added."""
    raw = _stage(work_dir, "ltspice26", "log/timestep_collapse_mid", name="a")
    (entry,) = await _grouped(state_no_sim, {"a": raw})
    assert entry["evidence"]["log"] == _COLLAPSE_LINE_26
    assert entry["evidence"]["last_axis_value"] == pytest.approx(_COLLAPSE_26_LAST)
    assert "held" not in entry["evidence"]
    assert "the log a.log says" in entry["detail"]


async def test_runs_stopped_on_the_same_line_share_it_at_the_top_and_each_holds_its_own(
    state_no_sim: SessionState, work_dir: Path
):
    """A sweep whose runs collapse on the same line, character for character
    (the plain and the stepped recording): one entry quoting it, naming both
    runs, each run's log, line and what its file holds (the stepped one holds
    one step) in ``held``, and no one run's log or file in the detail."""
    first = _stage(work_dir, "ltspice26", "log/timestep_collapse_mid", name="a")
    second = _stage(work_dir, "ltspice26", "log/cond_grid_step_timestep_collapse", name="b")
    (entry,) = await _grouped(state_no_sim, {"a": first, "b": second})
    assert entry["code"] == "run_stopped_on_failure"
    evidence = entry["evidence"]
    assert (evidence["runs"], evidence["run_count"]) == (["a", "b"], 2)
    assert evidence["log"] == _COLLAPSE_LINE_26
    held = _held(entry)
    assert held["a"]["last_axis_value"] == pytest.approx(_COLLAPSE_26_LAST)
    assert "steps" not in held["a"]
    assert held["b"]["steps"] == 1
    assert (held["a"]["log_file"], held["b"]["log_file"]) == ("a.log", "b.log")
    assert held["a"]["log"] == held["b"]["log"] == _COLLAPSE_LINE_26
    assert "results file holds" not in entry["detail"]
    assert "a.log" not in entry["detail"]
    assert f"each run's log says: '{_COLLAPSE_LINE_26}'" in entry["detail"]


async def test_runs_stopped_on_lines_that_differ_in_a_number_share_an_entry_quoting_none_as_all(
    state_no_sim: SessionState, work_dir: Path
):
    """The same collapse at another instant (a copy of LTspice 26's log with
    ``time = 6e-06, timestep = 3e-19``): one entry by cause, each run's own
    line in ``held``, and no line in the detail or at the top."""
    first = _stage(work_dir, "ltspice26", "log/timestep_collapse_mid", name="a")
    second = _stage(work_dir, "ltspice26", "log/timestep_collapse_mid", name="b")
    later = _COLLAPSE_LINE_26.replace("time = 5e-06, timestep = 1.25e-19",
                                      "time = 6e-06, timestep = 3e-19")  # fmt: skip
    log = second.with_suffix(".log")
    log.write_bytes(log.read_bytes().replace(_COLLAPSE_LINE_26.encode(), later.encode()))
    (entry,) = await _grouped(state_no_sim, {"a": first, "b": second})
    assert entry["code"] == "run_stopped_on_failure"
    assert "log" not in entry["evidence"]
    held = _held(entry)
    assert (held["a"]["log"], held["b"]["log"]) == (_COLLAPSE_LINE_26, later)
    assert "5e-06" not in entry["detail"] and "6e-06" not in entry["detail"]
    assert "the line each run's log says it with" in entry["detail"]


async def test_runs_whose_logs_have_no_end_line_share_an_entry_naming_each_log(
    state_no_sim: SessionState, work_dir: Path
):
    """Two copies of the killed run: one ``run_not_ended``, each run's log
    and what its file holds in ``held``, none at the top."""
    first = _stage(work_dir, "ltspice26", "raw/tran_killed", name="a")
    second = _stage(work_dir, "ltspice26", "raw/tran_killed", name="b")
    (entry,) = await _grouped(state_no_sim, {"a": first, "b": second})
    assert entry["code"] == "run_not_ended"
    assert "log_file" not in entry["evidence"] and "points" not in entry["evidence"]
    held = _held(entry)
    assert (held["a"]["log_file"], held["b"]["log_file"]) == ("a.log", "b.log")
    assert held["a"]["points"] == held["b"]["points"] == 3073
    assert entry["detail"].startswith("No run's log has the line 'Total elapsed time'.")


async def test_runs_whose_end_is_not_known_share_an_entry_by_reason(
    state_no_sim: SessionState, work_dir: Path
):
    """Two killed raws with no log beside them, and one with an unrecorded
    build's log without the end line: one entry for each reason."""
    first = _stage(work_dir, "ltspice26", "raw/tran_killed", name="a", log=False)
    second = _stage(work_dir, "ltspice26", "raw/tran_killed", name="b", log=False)
    other = _rebannered(work_dir, "raw/tran_killed", "LTspice 24.1.9 for Windows")
    entries = await _grouped(state_no_sim, {"a": first, "b": second, "c": other})
    by_reason = {entry["evidence"]["reason"]: entry for entry in entries}
    assert set(by_reason) == {"no_log", "build_unrecorded"}
    assert by_reason["no_log"]["evidence"]["runs"] == ["a", "b"]
    assert set(_held(by_reason["no_log"])) == {"a", "b"}
    assert by_reason["no_log"]["detail"].startswith(
        "Whether the runs that wrote these files ended is not known"
    )
    assert by_reason["build_unrecorded"]["evidence"]["runs"] == ["c"]


async def test_cases_one_job_did_not_count_as_produced_share_an_entry_naming_each_case(
    state_no_sim: SessionState,
):
    """Two cases of one job whose process died, each run with its end line,
    read by their paths: one ``case_not_produced`` naming the job, each run's
    case in ``held``; a case of another job has its own entry."""
    from tests.test_result_run_end_jobs import _owner_died

    job = _stopped_job(
        state_no_sim.working_dir, "exp_two_cases", "LTspice", ["running", "running"]
    )
    raws = {}
    for case in job.cases:
        raw, _ = _files_of(job, case, rec.recorded("ltspice26", "raw/tran.raw"),
                           rec.recorded("ltspice26", "raw/tran.log"))  # fmt: skip
        raws[case.case_id] = raw
    experiment_store.save_job(job)
    _, other = _owner_died(state_no_sim, "exp_other_job", "raw/tran")
    entries = await _grouped(state_no_sim, {**raws, "other": other})
    by_job = {entry["evidence"]["job_id"]: entry for entry in entries}
    assert {entry["code"] for entry in entries} == {"case_not_produced"}
    shared = by_job["exp_two_cases"]
    assert "case_id" not in shared["evidence"]
    assert {item["run"]: item["case_id"] for item in shared["evidence"]["held"]} == {
        "case_0": "case_0",
        "case_1": "case_1",
    }
    assert shared["detail"].startswith("These results are cases of job exp_two_cases")
    assert by_job["exp_other_job"]["evidence"]["case_id"] == "case_0"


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
async def test_err_timestep_stopped_before_its_first_point_keeps_run_stopped_on_failure_in_analyze(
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

#: What every recorded log of a build says of whether its run ended, read
#: alone as a read of a log by its path reads it, by kind: the runs that
#: ran their analyses to their end; the runs whose log has no end line,
#: killed (the manifest's ``kill`` cases) or refused (every other, each of
#: which LTspice exited from with a failure); the runs LTspice stopped on a
#: failure; and the logs whose end is not known. The counts of ``ended`` and
#: ``refused``, and the names of the rest.
_EVERY_LOG: dict[str, dict[str, Any]] = {
    "ltspice26": {
        "ended": 495,
        "refused": 39,
        "killed": {
            "raw/ac_killed",
            "raw/op_killed",
            "raw/tran_killed",
            "raw/tran_meas_killed",
            "raw/tran_step_killed",
        },
        "stopped": {
            "log/cond_grid_step_timestep_collapse",
            "log/err_timestep",
            "log/timestep_collapse_mid",
            "log/tran_step_collapse_second",
        },
        # A refused deck whose log LTspice 26 began with no banner, and which
        # left no raw, names no build.
        "not known": 55,
    },
    "ltspice17": {
        "ended": 509,
        # The log of raw/rerun_refused, which XVII refused, beside a raw that
        # names the build.
        "refused": 1,
        "killed": {
            "raw/ac_killed",
            "raw/tran_killed",
            "raw/tran_meas_killed",
            "raw/tran_step_killed",
        },
        "stopped": {
            "log/cond_grid_step_timestep_collapse",
            "log/err_timestep",
            "log/timestep_collapse_mid",
            "log/tran_step_collapse_second",
        },
        # XVII writes no banner: a log that has no raw beside it names no
        # build, nor do the four grid cells it refused (``refused_raws``),
        # whose raw header names none; a run without the end line of a build
        # not named is not said to have not ended. The empty log of the
        # killed raw/op_killed, which left no raw, is one of them.
        "not known": 77,
    },
}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_recorded_log_says_whether_its_run_ended_by_kind(build: str, work_dir: Path):
    """Every recorded log of both builds, with a raw beside it or none, read
    as a read of the log by its path reads it: decoded by the parser worker,
    the build its banner or the raw it pairs with names
    (``source_reported_build``), then ``logged_run_end``."""
    from ltspice_mcp.lib.run_end import logged_run_end
    from ltspice_mcp.lib.services import AnalysisSource, source_reported_build
    from ltspice_mcp.lib.simulator_build import Producer

    root = rec.recorded(build, "")
    kinds: dict[str, set[str]] = {kind: set() for kind in _EVERY_LOG[build]}
    for log in sorted(root.rglob("*.log")):
        name = log.relative_to(root).with_suffix("").as_posix()
        logs = rec.decode_log(build, name, work_dir)
        source = AnalysisSource(
            raw=None,
            log=log,
            netlist=None,
            dialect=None,
            identity=None,
            trusted_job_artifact=False,
        )
        reported = source_reported_build(source, logs, decoded=True)
        read = logged_run_end(logs, Producer("ltspice", reported, None), points=None)
        entry = rec.entry(build, name)
        if read.status == "ended":
            kinds["ended"].add(name)
        elif read.status == "stopped_on_failure":
            kinds["stopped"].add(name)
        elif read.status == "unknown":
            assert read.reason == "build_unrecorded", (name, read)
            kinds["not known"].add(name)
        else:
            assert read.reason == "log_has_no_end", (name, read)
            killed = entry["kind"] == "kill"
            assert killed or entry["exit_code"] != 0, (name, entry)
            kinds["killed" if killed else "refused"].add(name)
    found = {
        kind: len(names) if isinstance(_EVERY_LOG[build][kind], int) else names
        for kind, names in kinds.items()
    }
    assert found == _EVERY_LOG[build]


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


#: The 8-bit encoding each build writes a finished log in (``read_log_text``).
_FINISHED_LOG_ENCODING = {"ltspice26": "utf-8", "ltspice17": "cp1252"}


def _end_line_number_as(work_dir: Path, build: str, case: str, number: str) -> Path:
    """The recording ``case`` of ``build`` staged as :func:`_stage` does, with
    only the number of its log's end line written as ``number``, in the
    encoding the build writes a finished log in."""
    raw = _stage(work_dir, build, case)
    log = raw.with_suffix(".log")
    written, count = re.subn(
        rb"^(Total elapsed time: )[\d.]+( seconds\.)",
        lambda match: match[1] + number.encode(_FINISHED_LOG_ENCODING[build]) + match[2],
        log.read_bytes(),
        flags=re.MULTILINE,
    )
    assert count == 1, (build, case)
    log.write_bytes(written)
    return raw


@pytest.mark.parametrize(
    "number",
    [
        pytest.param("0,000", id="decimal_comma"),
        pytest.param("1 234,5", id="blank"),
        pytest.param("1\u00a0234,5", id="no_break_space"),
    ],
)
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_an_unrecorded_form_of_the_end_lines_number_still_ends_the_run(
    state_no_sim: SessionState, work_dir: Path, build: str, number: str
):
    """No recording shows the end line on a Windows whose regional format
    writes its number with a decimal comma, or groups its digits with a blank
    or a no-break space. Pins that the server says "has no line 'Total elapsed
    time'" only of a log that has no such line: a log whose end line writes
    its number in such a form is read, on every route and by
    ``logged_run_end``, as the unchanged recording is."""
    from ltspice_mcp.lib.log_parser import read_log_text
    from ltspice_mcp.lib.run_end import logged_run_end

    (work_dir / "changed").mkdir()
    (work_dir / "recorded").mkdir()
    changed = _end_line_number_as(work_dir / "changed", build, "raw/tran", number)
    recorded = _stage(work_dir / "recorded", build, "raw/tran")
    end_line = f"Total elapsed time: {number} seconds."
    assert end_line in read_log_text(changed.with_suffix(".log")).splitlines()

    found = await _routes(state_no_sim, "V(out)", path=changed)
    for route, observations in found.items():
        assert isinstance(observations, list), (route, observations)
        assert not _run_end(observations), (route, observations)
    assert found == await _routes(state_no_sim, "V(out)", path=recorded)

    for raw in (changed, recorded):
        decoded = rec.decode_file(raw, raw.parent.parent, log=raw.with_suffix(".log"))
        read = logged_run_end(decoded.logs, rec.producer(build), points=None)
        assert (read.status, read.reason) == ("ended", None), (raw, read)
