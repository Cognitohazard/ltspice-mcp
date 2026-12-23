"""What a failed run left, and what each reply says of it.

A simulator that ends an analysis on a failure exits with an error after it
wrote the points it reached. The server's runner then has no results file to
report, and the failure said "no output generated" over a file of 1037 points.
``run_end.left_by_run`` decides what the run left when the run ends; the
failure's text and evidence say it, with the call that reads it.

Two more questions are asked of the same files. Whether the run ended
(``run_end.logged_run_end``) is read from ngspice's own log line
``doAnalyses: …``, because ngspice 47 writes the point count of a transient
that failed as it does of one that finished. Which log belongs to a results
file (``raw_parser.run_log_path``) takes the ``.fail`` a failed run's log is
renamed to.

The runs are recorded ones (``fixtures/ngspice_runs``, ``ltspice_recorded``),
replayed through the server's runner by a simulator that writes the files the
real one wrote and exits as it did.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import dataclasses
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.experiment_types import ExperimentCase, ExperimentJob
from ltspice_mcp.lib.run_end import left_by_run
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._source_scan import modules
from tests.call_check import calls_named
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    dispatched,
    ngspice_binary_raw,
    terminal_experiment,
)
from tests.test_pointers_followed import _follow
from tests.test_result_run_end import _api, _each_says, _log_routes, _routes, _run_end
from tests.test_result_run_end_jobs import _run

RUNS = FIXTURES_DIR / "ngspice_runs"

#: The last time ngspice wrote before the time step collapsed at 1 ms, and the
#: last value of the sweep before the one it could not solve.
_TRAN_LAST = 0.0009999999999999974
_DC_LAST = 0.5

#: Each deck's signal, for the routes that chart one.
_SIGNAL = {"tranfail": "V(out)", "dcfail": "V(in)", "optran": "V(out)", "whole": "V(out)"}

#: The line on which each run's simulator ended its analysis.
_LINE = {
    "tranfail": "doAnalyses: TRAN:  Timestep too small",
    "dcfail": "doAnalyses: DC:  Timestep too small",
    "optran": "doAnalyses: TRAN:  Timestep too small",
    "retry": "doAnalyses: TRAN:  Timestep too small",
}

_SUMMARY = {"key": "s", "metric": "summary"}


def _recorded(version: int, name: str, form: str = "binary") -> Path:
    return RUNS / str(version) / f"{name}.{form}.raw"


def _replaying(
    raw: Path, *, exit_code: int = 1, cut_log: bool = False, no_raw_for: str | None = None
) -> type:
    """ngspice writing ``raw`` and its log at the deck's own names. With
    ``cut_log`` the log stops before ngspice says how the analysis ended, as a
    killed run's does. A deck that holds the text ``no_raw_for`` leaves a log
    alone."""

    def run(cls, netlist_file, cmd_line_switches=None, timeout=None, stdout=None,
            stderr=None, exe_log=False, cwd=None):  # fmt: skip
        deck = Path(netlist_file)
        if no_raw_for is None or no_raw_for not in deck.read_text(encoding="utf-8"):
            shutil.copyfile(raw, deck.with_suffix(".raw"))
        log = raw.with_suffix(".log").read_bytes()
        deck.with_suffix(".log").write_bytes(log.partition(b"doAnalyses")[0] if cut_log else log)
        return exit_code

    attributes = {"spice_exe": [shutil.which("ngspice") or "ngspice"], "run": classmethod(run)}
    return type("NGspiceSimulator", (NGspiceSimulator,), attributes)


@dataclasses.dataclass
class _Ran:
    state: SessionState
    job: ExperimentJob
    receipt: dict[str, Any]

    @property
    def case(self) -> ExperimentCase:
        return self.job.cases[0]

    @property
    def raw(self) -> Path:
        raw = experiment_store.case_raw_path(self.job, self.case)
        assert raw is not None
        return raw

    async def failure(self) -> dict[str, Any]:
        """The one failure row of the job's status, which its receipt gives too."""
        status = await dispatched(self.state, "jobs", action="status", job_id=self.job.job_id)
        (row,) = status["failures"]
        (at_first,) = self.receipt["failures"]
        assert row["message"] == at_first["message"]
        return row

    async def summary(self) -> dict[str, Any]:
        return await dispatched(
            self.state,
            "analyze_results",
            sources=[{"job_id": self.job.job_id, "label": "run"}],
            recipes=[_SUMMARY],
        )


async def replayed(
    work_dir: Path,
    version: int,
    name: str,
    form: str = "binary",
    *,
    cases: int = 1,
    exit_code: int = 1,
    cut_log: bool = False,
) -> _Ran:
    """The deck ``name`` run as a job on an ngspice that writes what
    ``version`` wrote for it."""
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    simulator = _replaying(_recorded(version, name, form), exit_code=exit_code, cut_log=cut_log)
    return await _submitted(SessionState.create(config, {"ngspice": simulator}), name, cases=cases)


async def _submitted(state: SessionState, name: str, *, cases: int = 1) -> _Ran:
    circuits = []
    for index in range(cases):
        deck = state.working_dir / f"{name}{index}.cir"
        shutil.copyfile(RUNS / f"{name}.cir", deck)
        circuits.append({"path": str(deck), "id": f"{name}{index}"})
    receipt = await terminal_experiment(
        state,
        {
            "request_id": f"left-{name}",
            "circuits": circuits,
            "execution": {"wait_s": LIVENESS_S},
            "lint": "off",
        },
    )
    return _Ran(state, state.all_jobs[receipt["job_id"]], receipt)


def _copied(work_dir: Path, version: int, name: str, form: str = "binary", *, log: bool = True):
    """The files of a run on their own in a folder, of which no job knows."""
    folder = work_dir / "copy"
    folder.mkdir()
    raw = folder / "x.raw"
    shutil.copyfile(_recorded(version, name, form), raw)
    if log:
        shutil.copyfile(_recorded(version, name, form).with_suffix(".log"), folder / "x.log")
    return raw


def _first_sentences(message: str) -> str:
    return message.split("\n\nLog excerpt:\n")[0]


def _points_call(raw: Path, dialect: str, plot_index: int = 0) -> str:
    later = f', "plot_index": {plot_index}' if plot_index else ""
    path = str(raw).replace("\\", "\\\\")
    return f'inspect(queries=[{{"kind": "results", "path": "{path}", "dialect": "{dialect}"{later}}}])'


def _says_points_read(
    message: str,
    raw: Path,
    read: str,
    dialect: str = "ngspice",
    plot_index: int = 0,
    when: str = "before its run ended",
) -> None:
    assert _first_sentences(message) == (
        f"Simulation failed {when}. The results file {raw} holds {read}. "
        f"Read them, with how the run ended: {_points_call(raw, dialect, plot_index)}."
    )


async def _follow_named(state: SessionState, message: str) -> dict[str, Any]:
    """The reply of the one call a failure's first sentences name, sent as
    they write it."""
    (call,) = calls_named(_first_sentences(message))
    return await _follow(state, call)


# --------------------------------------------------------------------------
# A failure whose results file holds points a read takes
# --------------------------------------------------------------------------

#: The version, deck and form of each such run: its points, how the failure
#: words how far it got, the axis, the last value on it and the plot.
_READ = {
    (42, "tranfail", "binary"): (1037, "time", _TRAN_LAST, 0),
    (47, "tranfail", "binary"): (1037, "time", _TRAN_LAST, 0),
    (47, "tranfail", "ascii"): (1037, "time", _TRAN_LAST, 0),
    (47, "optran", "binary"): (1037, "time", _TRAN_LAST, 1),
    (42, "dcfail", "binary"): (6, "v(v-sweep)", _DC_LAST, 0),
    (47, "dcfail", "binary"): (6, "v(v-sweep)", _DC_LAST, 0),
}
_WORDED = {_TRAN_LAST: "0.001", _DC_LAST: "0.5"}


@pytest.mark.parametrize(("version", "name", "form"), sorted(_READ))
async def test_a_failure_gives_the_points_its_run_left_and_the_call_that_reads_them(
    work_dir: Path, version: int, name: str, form: str
):
    """The failure names the file, how far it got and the call; the call,
    sent as written, reads as many points and says the run was stopped on a
    failure; the evidence holds the same figures."""
    points, axis, last, plot_index = _READ[version, name, form]
    ran = await replayed(work_dir, version, name, form)
    row = await ran.failure()
    _says_points_read(
        row["message"],
        ran.raw,
        f"{points} points, the last at {axis} = {_WORDED[last]}",
        plot_index=plot_index,
    )
    assert "no output generated" not in row["message"]
    assert row["evidence"]["raw_left"] == str(ran.raw)
    assert row["evidence"]["raw_left_holds"] == {
        "points": points,
        "axis": axis,
        "last_axis_value": pytest.approx(last),
    }

    (entry,) = (await _follow_named(ran.state, row["message"]))["results"]
    assert entry["ok"], entry
    (said,) = _run_end(entry["data"]["observations"])
    assert said["code"] == "run_stopped_on_failure", said
    assert (said["evidence"]["points"], said["evidence"]["axis"]) == (points, axis), said
    assert said["evidence"]["last_axis_value"] == pytest.approx(last)
    assert said["evidence"]["log"].startswith(_LINE[name]), said


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_the_failure_of_an_ltspice_run_names_the_points_a_read_by_path_finds(
    config: ServerConfig, work_dir: Path, build: str
):
    """LTspice's time step collapsed at 5 us of 10 us."""
    points, last = {"ltspice26": (550, "5e-06"), "ltspice17": (4, None)}[build]
    state, job = await _run(config, work_dir, build, "log/timestep_collapse_mid")
    (case,) = job.cases
    raw = experiment_store.case_raw_path(job, case)
    assert raw is not None
    ran = _Ran(state, job, await dispatched(state, "jobs", action="status", job_id=job.job_id))
    message = (await ran.failure())["message"]
    loaded = await _api(state, "load_raw", str(raw))
    axis_end = float(loaded.trace("time")[-1])
    assert len(loaded.trace("time")) == points
    _says_points_read(
        message,
        raw,
        f"{points} points, the last at time = {last or f'{axis_end:.4g}'}",
        dialect="ltspice",
    )
    (entry,) = (await _follow_named(state, message))["results"]
    (said,) = _run_end(entry["data"]["observations"])
    assert said["code"] == "run_stopped_on_failure"
    assert said["evidence"]["points"] == points


# --------------------------------------------------------------------------
# A failure whose results file gives a read nothing
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "name", "form", "read"),
    [
        (42, "tranfail", "ascii", "1037 points, the last at time = 0.001"),
        (42, "optran", "binary", "1037 points, the last at time = 0.001"),
        (42, "dcfail", "ascii", "6 points, the last at v(v-sweep) = 0.5"),
        (47, "dcfail", "ascii", "6 points, the last at v(v-sweep) = 0.5"),
    ],
)
async def test_a_failure_whose_points_no_read_takes_names_the_call_that_reads_its_log(
    work_dir: Path, version: int, name: str, form: str, read: str
):
    ran = await replayed(work_dir, version, name, form)
    row = await ran.failure()
    assert ran.case.log_file is not None and ran.case.log_file.suffix == ".fail"
    first = _first_sentences(row["message"])
    assert first.startswith(
        f"Simulation failed before its run ended. The results file {ran.raw} holds {read}, "
        "which the server does not read because the simulator did not write their count. "
        "Read what the log says: analyze_results("
    ), first
    assert row["evidence"]["raw_left"] == str(ran.raw)
    assert row["evidence"]["raw_left_holds"]["points"] == int(read.split()[0])

    reply = await _follow_named(ran.state, row["message"])
    (said,) = _run_end(reply["observations"])
    assert said["code"] == "run_stopped_on_failure", said
    assert said["evidence"]["log"].startswith(_LINE[name]), said


@pytest.mark.parametrize("version", [42, 47])
async def test_a_failure_whose_results_file_ends_in_a_plot_after_an_uncounted_one_counts_no_points(
    work_dir: Path, version: int
):
    """ngspice ran the ``.dc``, which failed at its 7th value, then the
    ``.tran``: the first plot declares no point and holds six, and nothing
    says where they end. No count of them is given."""
    ran = await replayed(work_dir, version, "dcthentran")
    row = await ran.failure()
    assert _first_sentences(row["message"]).startswith(
        f"Simulation failed. It left the results file {ran.raw}, whose points could not be "
        "counted. Read what the log says: analyze_results("
    ), row
    assert row["evidence"]["raw_left"] == str(ran.raw)
    assert "raw_left_holds" not in row["evidence"]
    reply = await _follow_named(ran.state, row["message"])
    (said,) = _run_end(reply["observations"])
    assert said["code"] == "run_stopped_on_failure", said
    assert said["evidence"]["log"].startswith("doAnalyses: TRAN:"), said

    # The summary by job claims no more: the case is missing, and not
    # summarised as one whose file holds no point.
    summary = await ran.summary()
    (missing,) = summary["coverage"]["missing_cases"]["items"]
    assert missing["code"] == "raw_not_produced", summary
    assert "whose points could not be counted" in missing["detail"], missing
    assert "results_hold_no_point" not in str(summary)

    # Nor does a read of the file by its path, at the job's path and as a copy.
    held = {"code": "raw_count_not_written", "bytes_after_header": ANY}
    for path in (ran.raw, _copied(work_dir, version, "dcthentran")):
        reply = await dispatched(
            ran.state,
            "analyze_results",
            sources=[{"path": str(path), "dialect": "ngspice"}],
            recipes=[_SUMMARY],
        )
        (row,) = reply["results"]["s"]["values"]
        assert row["value"]["results_not_read"] == held, reply
        assert row["value"]["results_not_read"]["bytes_after_header"] >= 6 * 4 * 8, reply
        assert "results_hold_no_point" not in str(reply), reply
        found = await _routes(ran.state, "V(in)", path=path, dialect="ngspice")
        for route in ("inspect", "plot_waveform", "load_raw"):
            assert "whose points could not be counted" in found[route], (route, found[route])
            assert "raw_holds_no_point" not in found[route], (route, found[route])


@pytest.mark.parametrize("version", [42, 47])
async def test_a_run_that_finished_and_then_exited_with_a_failure_is_not_said_cut_short(
    work_dir: Path, version: int
):
    """The script ends with ``quit 1`` once the results are written."""
    ran = await replayed(work_dir, version, "quit1")
    row = await ran.failure()
    _says_points_read(
        row["message"],
        ran.raw,
        "2008 points, the last at time = 0.002",
        when="after its simulator had written results",
    )
    assert row["evidence"]["exit_code"] == 1
    assert row["evidence"]["raw_left_holds"]["points"] == 2008
    reply = await _follow_named(ran.state, row["message"])
    said = _run_end(reply["results"][0]["data"].get("observations", []))
    assert [item["code"] for item in said] == ["case_not_produced"], said


@pytest.mark.parametrize("version", [42, 47])
async def test_a_transient_whose_operating_point_failed_says_it_failed_before_its_first_solution(
    work_dir: Path, version: int
):
    """Its results file holds no point, which the summary by job states as
    the summary by path does."""
    ran = await replayed(work_dir, version, "tranopfail")
    row = await ran.failure()
    assert _first_sentences(row["message"]) == (
        f"Simulation failed before its first solution: the results file {ran.raw} holds no point."
    )
    assert row["evidence"]["raw_left_holds"] == {"points": 0}
    by_path = await dispatched(
        ran.state,
        "analyze_results",
        sources=[{"path": str(ran.raw), "label": "run", "dialect": "ngspice"}],
        recipes=[_SUMMARY],
    )
    for reply in (await ran.summary(), by_path):
        (value,) = reply["results"]["s"]["values"]
        assert value["value"]["results_hold_no_point"] is True, reply
        assert [item["code"] for item in _run_end(reply["observations"])] == [
            "run_stopped_on_failure"
        ], reply


@pytest.mark.parametrize("form", ["binary", "ascii"])
async def test_a_simulator_killed_from_outside_names_the_points_it_left(work_dir: Path, form: str):
    """Its log has no line of a failure: the points are named as those of a
    run that failed, and a read by path still says only that it did not end."""
    ran = await replayed(work_dir, 42, "tranfail", form, cut_log=True)
    row = await ran.failure()
    held = f"{ran.raw} holds 1037 points, the last at time = 0.001"
    assert held in _first_sentences(row["message"])
    if form == "ascii":
        assert "which the server does not read" in row["message"]
        await _follow_named(ran.state, row["message"])
        return
    _says_points_read(row["message"], ran.raw, "1037 points, the last at time = 0.001")
    found = await _routes(ran.state, "V(out)", path=ran.raw, dialect="ngspice")
    for route, entry in _each_says(found, "run_not_ended").items():
        assert entry["evidence"]["points"] == 1037, (route, entry)


async def test_a_results_file_deleted_since_is_not_said_never_left(work_dir: Path):
    """The record names the file, so the entry that says how the run ended
    does not deny it."""
    ran = await replayed(work_dir, 42, "tranfail", cut_log=True)
    (said,) = _run_end((await ran.summary())["observations"])
    assert said["code"] == "case_not_produced"
    ran.raw.unlink()
    (after,) = _run_end((await ran.summary())["observations"])
    assert after == said


async def test_a_killed_ltspice_ac_sweep_holds_points_no_read_takes(work_dir: Path):
    """``raw/ac_killed`` declares no point; what its records are is not
    recorded, so the read by path refuses it and so does the failure."""
    for build in rec.BUILDS:
        raw = rec.recorded(build, "raw/ac_killed.raw")
        left = left_by_run(raw, raw.with_suffix(".log"), "ltspice")
        assert left.holds == "points_not_read", (build, left)
        assert "which the server does not read" in left.sentence()


async def test_an_unreadable_results_file_does_not_replace_the_failure(work_dir: Path):
    """The answer is asked while a failure is being reported: a file that is
    no results file at all gives a sentence, not an exception."""
    raw = work_dir / "x.raw"
    log = work_dir / "x.fail"
    log.write_text("said\n", encoding="utf-8")
    raw.write_bytes(b"not a results file\n" * 40)
    left = left_by_run(raw, log, "ngspice")
    assert left.sentence().startswith(
        f"Simulation failed. It left the results file {raw}, whose points could not be counted."
    )
    assert left.evidence() == {"raw_left": str(raw)}
    raw.write_bytes(b"")
    assert left_by_run(raw, log, "ngspice").holds == "no_point"
    raw.unlink()
    nothing = left_by_run(raw, log, "ngspice")
    assert (nothing.sentence(), nothing.evidence()) == (
        "Simulation failed (no output generated)",
        {},
    )


# --------------------------------------------------------------------------
# What is said to be read is what a read reads
# --------------------------------------------------------------------------


def _left_files() -> list[Any]:
    ngspice = [
        pytest.param(raw, "ngspice", id=f"{raw.parent.name}-{raw.stem}")
        for version in (42, 47)
        for raw in sorted((RUNS / str(version)).glob("*.raw"))
    ]
    ltspice = [
        pytest.param(rec.recorded(build, f"{case}.raw"), "ltspice", id=f"{build}-{case}")
        for build in rec.BUILDS
        for case in (
            "log/timestep_collapse_mid",
            "log/tran_step_collapse_second",
            "log/err_timestep",
            "raw/ac_killed",
            "raw/tran_killed",
            "raw/tran_step_killed",
        )
    ]
    return ngspice + ltspice


@pytest.mark.parametrize(("raw", "dialect"), _left_files())
async def test_a_failure_says_points_are_read_exactly_when_a_read_by_path_takes_them(
    state_no_sim: SessionState, work_dir: Path, raw: Path, dialect: str
):
    """One rule decides which points a read takes: the failure's answer and
    the read of the same plot agree on whether it answers, and on its points."""
    at = work_dir / "x.raw"
    shutil.copyfile(raw, at)
    # The log gives where each step of a stepped file starts.
    shutil.copyfile(raw.with_suffix(".log"), at.with_suffix(".log"))
    left = left_by_run(at, None, dialect)
    points = None
    with contextlib.suppress(ApiCallError):
        loaded = await _api(
            state_no_sim, "load_raw", str(at), dialect=dialect, plot_index=left.plot_index
        )
        points = sum(
            len(loaded.trace(loaded.signals[0], step=step)) for step in range(loaded.step_count)
        )
    assert points == (left.points if left.holds == "points_read" else None), left


@pytest.mark.parametrize(
    ("first", "then", "holds"),
    [
        # A first plot with no point, then one of 1037: ngspice goes on to the
        # next analysis after one it failed.
        ((47, "tranopfail", "binary"), (47, "tranfail", "binary"), "not_counted"),
        # Six points of text under a count of 0, then an empty plot, or one
        # of 1037 points.
        ((42, "dcfail", "ascii"), (42, "tranopfail", "binary"), "not_counted"),
        ((47, "dcfail", "ascii"), (47, "tranfail", "ascii"), "not_counted"),
        # As many variables in both, so the last lines read as the first's.
        ((42, "tranfail", "ascii"), (42, "tranfail", "ascii"), "not_counted"),
        # Two plots with no point.
        ((47, "tranopfail", "binary"), (47, "tranopfail", "binary"), "no_point"),
    ],
)
async def test_a_plot_with_no_count_before_another_makes_no_points_of_the_file(
    state_no_sim: SessionState,
    work_dir: Path,
    first: tuple[int, str, str],
    then: tuple[int, str, str],
    holds: str,
):
    """Two recorded plots one after the other, as ngspice writes the plots of
    a deck with two analyses. A read refuses the file, and the failure claims
    no points for it."""
    raw = work_dir / "x.raw"
    raw.write_bytes(_recorded(*first).read_bytes() + _recorded(*then).read_bytes())
    left = left_by_run(raw, None, "ngspice")
    assert left.holds == holds, left
    assert not left.points
    for plot_index in (0, 1):
        with pytest.raises(ApiCallError):
            await _api(
                state_no_sim, "load_raw", str(raw), dialect="ngspice", plot_index=plot_index
            )


def test_a_whole_header_with_no_point_before_a_counted_plot_makes_no_points_of_the_file(
    work_dir: Path,
):
    """The same with a first plot that names its variables and holds nothing."""
    names = ["time", "v(out)"]
    rows = [(0.0, 1.0), (1e-6, 2.0)]
    raw = work_dir / "x.raw"
    counted = ngspice_binary_raw(rows, names, declared=2)
    raw.write_bytes(counted + counted)
    assert left_by_run(raw, None, "ngspice").plot_index == 1
    raw.write_bytes(ngspice_binary_raw([], names) + counted)
    assert left_by_run(raw, None, "ngspice").holds == "not_counted"


# --------------------------------------------------------------------------
# How the run ended, on every route
# --------------------------------------------------------------------------

_BY_PATH = [
    (42, "tranfail", "binary", 1037),
    (47, "tranfail", "binary", 1037),
    (47, "tranfail", "ascii", 1037),
    (42, "dcfail", "binary", 6),
    (47, "dcfail", "binary", 6),
]


@pytest.mark.parametrize(("version", "name", "form", "points"), _BY_PATH)
async def test_an_ngspice_run_that_failed_is_said_stopped_on_its_line_at_its_jobs_path_and_as_a_copy(
    work_dir: Path, version: int, name: str, form: str, points: int
):
    ran = await replayed(work_dir, version, name, form)
    copy = _copied(work_dir, version, name, form)
    for path in (ran.raw, copy):
        found = await _routes(ran.state, _SIGNAL[name], path=path, dialect="ngspice")
        for route, entry in _each_says(found, "run_stopped_on_failure").items():
            assert entry["evidence"]["points"] == points, (route, entry)
            line = entry["evidence"]["log"]
            assert line.startswith(_LINE[name]), (route, entry)
            assert entry["detail"].startswith("ngspice ended an analysis of this run"), (
                route,
                entry,
            )
            assert f"'{line}'" in entry["detail"], (route, entry)
            assert "LTspice" not in entry["detail"], (route, entry)
        if name == "dcfail":
            assert "sweep_values_missing" not in str(found)


@pytest.mark.parametrize("version", [42, 47])
@pytest.mark.parametrize("name", ["tranfail", "dcfail"])
async def test_the_summary_by_job_of_a_failed_ngspice_run_says_how_it_ended(
    work_dir: Path, version: int, name: str
):
    """The case is missing, with a detail that says no read of the job takes
    its results and names what it left; the job's answer to how the run ended
    is the one a read by its path gives."""
    ran = await replayed(work_dir, version, name)
    reply = await ran.summary()
    (row,) = reply["coverage"]["missing_cases"]["items"]
    assert row["code"] == "raw_not_produced"
    opening = (
        f"Case {ran.case.case_id!r} of job {ran.job.job_id!r} did not count as produced, "
        "so no read of the job takes its results: "
    )
    assert f"The results file {ran.raw} holds" in row["detail"], row
    with pytest.raises(ApiCallError) as refused:
        await _api(ran.state, "load_raw", job_id=ran.job.job_id, case_id=ran.case.case_id)
    assert str(refused.value).startswith(opening)
    assert f"The results file {ran.raw} holds" in str(refused.value)
    (said,) = _run_end(reply["observations"])
    assert said["code"] == "run_stopped_on_failure", said
    assert said["evidence"]["log"].startswith(_LINE[name])
    assert "points" not in said["evidence"]


async def test_an_ngspice_47_transient_without_its_log_says_its_end_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    """It wrote the count of the failed transient: the file alone does not
    tell it from a finished one, which is why the finished one is said so too.
    A ``.dc`` that failed declares none and is still said not to have ended,
    and 42, which does not count a failed transient, is answered by its count."""
    raw = _copied(work_dir, 47, "tranfail", log=False)
    found = await _routes(state_no_sim, "V(out)", path=raw, dialect="ngspice")
    for route, entry in _each_says(found, "run_end_unknown").items():
        assert entry["evidence"] == {"reason": "no_log"}, (route, entry)
    assert len((await _api(state_no_sim, "load_raw", str(raw))).trace("time")) == 1037

    for version, name, code in [
        (47, "whole", ["run_end_unknown"]),
        (47, "dcfail", ["run_not_ended"]),
        (42, "whole", []),
        (42, "tranfail", ["run_not_ended"]),
    ]:
        shutil.copyfile(_recorded(version, name), raw)
        loaded = await _api(state_no_sim, "load_raw", str(raw), dialect="ngspice")
        assert [item["code"] for item in _run_end(loaded.observations)] == code, (version, name)


async def test_an_ngspice_47_transient_beside_another_runs_log_says_its_end_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _copied(work_dir, 47, "tranfail", log=False)
    shutil.copyfile(_recorded(47, "whole").with_suffix(".log"), raw.with_suffix(".log"))
    found = await _routes(state_no_sim, "V(out)", path=raw, dialect="ngspice")
    for route, entry in _each_says(found, "run_end_unknown").items():
        assert entry["evidence"]["reason"] == "log_of_another_run", (route, entry)


async def test_an_ngspice_47_plot_that_is_no_transient_ended_when_it_has_its_count(
    state_no_sim: SessionState, work_dir: Path
):
    """Of a run whose log is not there: ngspice 47 counts the points of a
    transient it ended on a failure, and of no other analysis it did."""
    raw = _copied(work_dir, 47, "optran", log=False)
    for plot_index, code in [(0, []), (1, ["run_end_unknown"])]:
        loaded = await _api(state_no_sim, "load_raw", str(raw), plot_index=plot_index)
        assert [item["code"] for item in _run_end(loaded.observations)] == code, plot_index


@pytest.mark.parametrize("version", [42, 47])
@pytest.mark.parametrize("name", ["whole", "retry", "failedlater"])
async def test_a_finished_ngspice_run_says_nothing_of_its_end(
    work_dir: Path, version: int, name: str
):
    """Nor does one whose log also holds a run of the deck that failed,
    before it (``retry``) or after (``failedlater``): the results are those of
    the run that logged as many points as they declare."""
    ran = await replayed(work_dir, version, name, exit_code=0)
    assert ran.case.status == "produced"
    assert "failures" not in ran.receipt
    copy = _copied(work_dir, version, name)
    by_job = await _routes(ran.state, "V(out)", job_id=ran.job.job_id, case_id=ran.case.case_id)
    for found in (
        by_job,
        await _routes(ran.state, "V(out)", path=ran.raw, dialect="ngspice"),
        await _routes(ran.state, "V(out)", path=copy, dialect="ngspice"),
    ):
        for route, observations in found.items():
            assert isinstance(observations, list), (route, observations)
            assert _run_end(observations) == [], (route, observations)
    assert _run_end((await ran.summary()).get("observations", [])) == []


_ROWS = b"No. of Data Rows : %d\n"


def _failure_first(log: bytes) -> bytes:
    """``log`` as a C library that buffers the standard output by the block
    leaves it: what was written of the failed run comes after its failure."""
    (failure,) = re.findall(rb"doAnalyses: .*\n", log)
    log = log.replace(failure, b"")
    if _ROWS % 1037 in log:
        return log.replace(_ROWS % 1037, failure + _ROWS % 1037)
    return failure + log


@pytest.mark.parametrize(
    ("version", "declared", "changed", "code", "reason"),
    [
        # The count the failed run logged, and one that no run did.
        (47, 1037, None, "run_stopped_on_failure", None),
        (42, 1037, None, "run_end_unknown", "analysis_not_told"),
        (47, 1000, None, "run_end_unknown", "analysis_not_told"),
        # Both logged the same count.
        (
            47,
            2008,
            lambda log: log.replace(_ROWS % 1037, _ROWS % 2008),
            "run_end_unknown",
            "analysis_not_told",
        ),
        (47, 2008, _failure_first, "run_end_unknown", "analysis_not_told"),
        # No count: the failed run's, but for a log whose last run was cut short.
        (42, 0, None, "run_stopped_on_failure", None),
        (
            42,
            0,
            lambda log: log[: log.rindex(b"No. of Data Rows")],
            "run_not_ended",
            "raw_declares_no_point",
        ),
    ],
)
async def test_a_log_of_a_failed_run_and_a_finished_one_is_said_of_the_run_that_wrote_the_file(
    state_no_sim: SessionState,
    work_dir: Path,
    version: int,
    declared: int,
    changed: Callable[[bytes], bytes] | None,
    code: str,
    reason: str | None,
):
    """The recorded retry, with the count its file declares or its log
    changed: where the log does not tell the runs apart, the end is not
    known, and it is never said that the run was stopped on the failure."""
    raw = _copied(work_dir, version, "retry")
    data = raw.read_bytes()
    count = b"No. Points: 2008"
    assert data.count(count) == 1
    raw.write_bytes(data.replace(count, b"No. Points: %-4d" % declared))
    log = raw.with_suffix(".log")
    if changed is not None:
        written = log.read_bytes()
        assert changed(written) != written
        log.write_bytes(changed(written))
    found = await _routes(state_no_sim, "V(out)", path=raw, dialect="ngspice")
    for route, entry in _each_says(found, code).items():
        assert entry["evidence"].get("reason") == reason, (route, entry)
        if code == "run_stopped_on_failure":
            assert entry["evidence"]["log"].startswith(_LINE["retry"]), (route, entry)


#: A script that runs several analyses, by its deck, and what every read says
#: of the run that wrote the file: the time its quoted line names, or None
#: where the log does not tell which run that was. 42 logs no count for a
#: transient that failed.
_AMONG_OTHERS = {
    (42, "opthenfail"): None,
    (47, "opthenfail"): "0.001",
    (42, "lastfails"): None,
    (47, "lastfails"): "0.0005",
    (42, "failthenac"): None,
    (47, "failthenac"): "0.001",
    # Both runs logged, or hold, as many points.
    (42, "failthenaslong"): None,
    (47, "failthenaslong"): None,
    # Every run failed, so this one did; the first line is quoted where the
    # log does not tell which.
    (42, "bothfail"): "0.001",
    (47, "bothfail"): "0.0005",
}


@pytest.mark.parametrize(("version", "name"), sorted(_AMONG_OTHERS))
async def test_a_job_and_a_path_say_the_same_of_a_failed_run_among_others(
    work_dir: Path, version: int, name: str
):
    """The script ends with ``quit 0``, so the job counts the case as
    produced: its reads answer from the log, as those of the file do."""
    at = _AMONG_OTHERS[version, name]
    code = "run_end_unknown" if at is None else "run_stopped_on_failure"
    ran = await replayed(work_dir, version, name, exit_code=0)
    assert ran.case.status == "produced"
    assert ran.case.log_file is not None
    job: dict[str, Any] = {"job_id": ran.job.job_id, "case_id": ran.case.case_id}
    copy = _copied(work_dir, version, name)
    measured = await _api(ran.state, "measurements", **job)
    for found in (
        await _routes(ran.state, "V(out)", **job),
        await _routes(ran.state, "V(out)", path=ran.raw, dialect="ngspice"),
        await _routes(ran.state, "V(out)", path=copy, dialect="ngspice"),
        # The log alone, whose job knows the results file it was written with.
        {"measurements": _run_end(measured.observations)},
        await _log_routes(ran.state, ran.case.log_file),
    ):
        for route, entry in _each_says(found, code).items():
            if at is None:
                assert entry["evidence"] == {"reason": "analysis_not_told"}, (route, entry)
            else:
                assert f"time = {at}," in entry["evidence"]["log"], (route, entry)


@pytest.mark.parametrize("version", [42, 47])
@pytest.mark.parametrize("exit_code", [0, 1])
async def test_a_run_that_left_no_point_after_another_analysis_is_summarised_as_one_alone_is(
    work_dir: Path, version: int, exit_code: int
):
    ran = await replayed(work_dir, version, "opthenempty", exit_code=exit_code)
    copy = _copied(work_dir, version, "opthenempty")
    by_path = await dispatched(
        ran.state,
        "analyze_results",
        sources=[{"path": str(copy), "dialect": "ngspice"}],
        recipes=[_SUMMARY],
    )
    for reply in (await ran.summary(), by_path):
        (value,) = reply["results"]["s"]["values"]
        assert value["value"]["results_hold_no_point"] is True, reply
        (said,) = _run_end(reply["observations"])
        assert said["code"] == "run_stopped_on_failure", said
        assert "initial timepoint" in said["evidence"]["log"], said


@pytest.mark.parametrize(
    ("version", "when", "code"),
    [
        (47, "before its run ended", "run_stopped_on_failure"),
        # Which run wrote the points is not known, so neither is its end.
        (42, "after its simulator had written results", "case_not_produced"),
    ],
)
async def test_the_failure_of_a_script_of_several_runs_says_what_its_log_tells(
    work_dir: Path, version: int, when: str, code: str
):
    ran = await replayed(work_dir, version, "opthenfail")
    row = await ran.failure()
    _says_points_read(row["message"], ran.raw, "1037 points, the last at time = 0.001", when=when)
    (said,) = _run_end((await ran.summary())["observations"])
    assert said["code"] == code, said


def _failure_before_its_run(log: bytes) -> bytes:
    """The failure of a log's second run before that run opens, after a line
    the script echoed."""
    (failure,) = re.findall(rb"doAnalyses: .*\n", log)
    head, opens, rest = log.replace(failure, b"").rpartition(b"Doing analysis at TEMP")
    return head + b"echoed\n" + failure + opens + rest


@pytest.mark.parametrize(
    ("version", "name", "changed", "code"),
    [
        # A failure before any run: 42 logs no count for it in any order.
        (42, "retry", _failure_first, "run_end_unknown"),
        # 47 logs one right before each failed transient's line.
        (47, "failedlater", _failure_before_its_run, "run_end_unknown"),
        # A transient that starts from its initial conditions says so instead.
        (
            42,
            "retry",
            lambda log: log.replace(
                b"Initial Transient Solution", b"Operating point simulation skipped by 'uic',"
            ),
            None,
        ),
    ],
)
async def test_a_log_whose_lines_are_out_of_order_does_not_tell_its_runs_apart(
    state_no_sim: SessionState,
    work_dir: Path,
    version: int,
    name: str,
    changed: Callable[[bytes], bytes],
    code: str | None,
):
    raw = _copied(work_dir, version, name)
    log = raw.with_suffix(".log")
    written = log.read_bytes()
    assert changed(written) != written
    log.write_bytes(changed(written))
    found = await _routes(state_no_sim, "V(out)", path=raw, dialect="ngspice")
    for route, observations in found.items():
        assert isinstance(observations, list), (route, observations)
        assert [item["code"] for item in _run_end(observations)] == ([code] if code else []), route


async def test_the_log_of_a_failed_run_and_a_finished_one_read_alone_does_not_say_which(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _copied(work_dir, 47, "retry")
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw.with_suffix(".log")), "dialect": "ngspice"}],
        recipes=[_SUMMARY],
    )
    (said,) = _run_end(reply["observations"])
    assert (said["code"], said["evidence"]["reason"]) == ("run_end_unknown", "raw_not_read"), said


# --------------------------------------------------------------------------
# The log a failed run left, beside its results
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_stepped_run_that_failed_is_read_by_its_path_with_the_log_it_left(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """The second of three steps collapsed at 5 us. The log, named ``.fail``,
    gives where each step starts: without it the file read as one series
    whose end was not known."""
    raw = work_dir / "x.raw"
    case = "log/tran_step_collapse_second"
    shutil.copyfile(rec.recorded(build, f"{case}.raw"), raw)
    shutil.copyfile(rec.recorded(build, f"{case}.log"), raw.with_suffix(".fail"))
    found = await _routes(state_no_sim, "V(a)", path=raw)
    for route, entry in _each_says(found, "run_stopped_on_failure").items():
        assert entry["evidence"]["last_axis_value"] == pytest.approx(5e-06), (route, entry)
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    assert loaded.step_count == 2
    assert float(loaded.trace("time", step=1)[-1]) == pytest.approx(5e-06)


async def test_the_log_a_failed_xvii_run_left_is_of_the_build_its_results_name(
    state_no_sim: SessionState, work_dir: Path
):
    """XVII's log names no build, and the results beside it do."""
    raw = work_dir / "x.raw"
    case = "log/tran_step_collapse_second"
    shutil.copyfile(rec.recorded("ltspice17", case + ".raw"), raw)
    log = raw.with_suffix(".fail")
    shutil.copyfile(rec.recorded("ltspice17", case + ".log"), log)
    for route, entries in (await _log_routes(state_no_sim, log)).items():
        assert [entry["code"] for entry in entries] == ["run_stopped_on_failure"], (route, entries)
    raw.unlink()
    for route, entries in (await _log_routes(state_no_sim, log)).items():
        (entry,) = entries
        assert entry["evidence"]["reason"] == "simulator_not_known", (route, entry)


def test_the_log_of_a_finished_run_is_taken_before_a_failed_ones(work_dir: Path):
    """A run repeated in one folder can leave both: ``.log`` is taken first,
    and a file with neither still names the ``.log`` it looked for."""
    from ltspice_mcp.lib.raw_parser import run_log_path

    raw = work_dir / "x.raw"
    raw.write_bytes(b"")
    assert run_log_path(raw) == raw.with_suffix(".log")
    raw.with_suffix(".fail").write_text("failed", encoding="utf-8")
    assert run_log_path(raw) == raw.with_suffix(".fail")
    raw.with_suffix(".log").write_text("finished", encoding="utf-8")
    assert run_log_path(raw) == raw.with_suffix(".log")


# --------------------------------------------------------------------------
# What a job's receipt and record hold
# --------------------------------------------------------------------------


async def test_two_cases_that_failed_alike_are_one_failure(work_dir: Path):
    """Each names its own results file and log, and nothing else differs."""
    ran = await replayed(work_dir, 42, "tranfail", cases=2)
    status = await dispatched(ran.state, "jobs", action="status", job_id=ran.job.job_id)
    (row,) = status["failures"]
    assert row["count"] == 2, row
    assert len({case.run_token for case in ran.job.cases}) == 2
    named = next(case for case in ran.job.cases if case.case_id == row["case_id"])
    assert row["evidence"]["raw_left"] == str(experiment_store.case_raw_path(ran.job, named))


async def test_a_case_that_left_a_file_is_not_said_with_one_that_left_none(work_dir: Path):
    """Two cases a kill ended, of which one left a results file: one job, one
    failure code, and nothing in either log."""
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    simulator = _replaying(_recorded(42, "tranfail"), cut_log=True, no_raw_for="* second")
    state = SessionState.create(config, {"ngspice": simulator})
    circuits = []
    for case in ("first", "second"):
        deck = work_dir / f"{case}.cir"
        text = (RUNS / "tranfail.cir").read_text(encoding="utf-8")
        deck.write_text(text + f"* {case}\n", encoding="utf-8")
        circuits.append({"path": str(deck), "id": case})
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "one-left-none",
            "circuits": circuits,
            "execution": {"wait_s": LIVENESS_S},
            "lint": "off",
        },
    )
    reply = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": receipt["job_id"], "label": "run"}],
        recipes=[_SUMMARY],
    )
    said = {item["evidence"]["case_id"]: item for item in _run_end(reply["observations"])}
    assert {item["code"] for item in said.values()} == {"case_not_produced"}, said
    assert {item["evidence"]["run_count"] for item in said.values()} == {1}, said
    first, second = (item["detail"] for _, item in sorted(said.items()))
    assert "left no results file" not in first
    assert "left no results file" in second


async def test_a_failure_an_earlier_release_recorded_keeps_its_text(work_dir: Path):
    ran = await replayed(work_dir, 42, "tranfail")
    await ran.state.settled()
    recorded = "Simulation failed (no output generated)\n\nLog excerpt:\nas it was"
    ran.case.error, ran.case.failure_evidence = recorded, None
    for failure in ran.job.failures:
        failure["message"] = recorded
        failure.pop("evidence", None)
    await asyncio.to_thread(experiment_store.save_job, ran.job)
    config = ServerConfig(working_dir=work_dir, allowed_paths=[work_dir])
    later = SessionState.create(config, available={})
    status = await dispatched(later, "jobs", action="status", job_id=ran.job.job_id)
    (row,) = status["failures"]
    assert row["message"] == recorded
    reply = await dispatched(
        later,
        "analyze_results",
        sources=[{"job_id": ran.job.job_id, "label": "run"}],
        recipes=[_SUMMARY],
    )
    assert "no output generated" in reply["coverage"]["missing_cases"]["items"][0]["detail"]


# --------------------------------------------------------------------------
# ngspice itself
# --------------------------------------------------------------------------


@pytest.fixture
def live(work_dir: Path) -> SessionState:
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is not on PATH")
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    return SessionState.create(config, available=detect_simulators(config))


@pytest.mark.parametrize("name", ["tranfail", "dcfail"])
async def test_the_installed_ngspice_leaves_what_its_failure_says(live: SessionState, name: str):
    """No version is assumed: whether the points are read turns on the count
    it wrote, and the call the failure names answers either way."""
    ran = await _submitted(live, name)
    row = await ran.failure()
    held = row["evidence"]["raw_left_holds"]
    assert held["points"] > 1
    assert held["last_axis_value"] == pytest.approx({"tranfail": 1e-3, "dcfail": 0.5}[name])
    assert f"The results file {ran.raw} holds {held['points']} points" in row["message"]
    reply = await _follow_named(live, row["message"])
    observations = (
        reply["results"][0]["data"]["observations"]
        if isinstance(reply["results"], list)
        else reply["observations"]
    )
    (said,) = _run_end(observations)
    assert said["code"] == "run_stopped_on_failure"
    assert said["evidence"]["log"].startswith(_LINE[name].split(":  ")[0]), said


async def test_the_installed_ngspice_says_a_failed_operating_point_left_no_point(
    live: SessionState,
):
    ran = await _submitted(live, "tranopfail")
    row = await ran.failure()
    assert "before its first solution" in row["message"], row
    (value,) = (await ran.summary())["results"]["s"]["values"]
    assert value["value"]["results_hold_no_point"] is True


async def test_the_installed_ngspice_running_a_deck_again_says_nothing_of_the_run_that_failed(
    live: SessionState,
):
    """By its job and by its path, where the platform kept the log's lines in
    order; any other log says the end is not known, both ways."""
    ran = await _submitted(live, "retry")
    assert ran.case.status == "produced", ran.receipt
    by_job = await _routes(live, "V(out)", job_id=ran.job.job_id, case_id=ran.case.case_id)
    raw = ran.raw.parent / "copy" / "x.raw"
    raw.parent.mkdir()
    shutil.copyfile(ran.raw, raw)
    assert ran.case.log_file is not None
    shutil.copyfile(ran.case.log_file, raw.with_suffix(".log"))
    by_path = await _routes(live, "V(out)", path=raw, dialect="ngspice")
    answers = []
    for route, observations in [*by_job.items(), *by_path.items()]:
        assert isinstance(observations, list), (route, observations)
        said = [(item["code"], item["evidence"]["reason"]) for item in _run_end(observations)]
        if os.name == "nt":
            assert said in ([], [("run_end_unknown", "analysis_not_told")]), (route, said)
        else:
            assert said == [], (route, said)
        answers.append(said)
    assert all(said == answers[0] for said in answers), answers


async def test_the_installed_ngspice_refusing_a_deck_leaves_no_results_file(
    live: SessionState, work_dir: Path
):
    """The deck names a model it does not define: the failure's words are
    those it had, and the summary says no results file was left."""
    from tests.test_summary_of_a_run_not_read import _REFUSED

    (work_dir / "refused.cir").write_text(_REFUSED, encoding="utf-8")
    receipt = await terminal_experiment(
        live,
        {
            "request_id": "refused",
            "circuits": [{"path": str(work_dir / "refused.cir"), "id": "dut"}],
            "execution": {"wait_s": LIVENESS_S},
            "lint": "off",
        },
    )
    ran = _Ran(live, live.all_jobs[receipt["job_id"]], receipt)
    row = await ran.failure()
    assert row["message"].startswith("Simulation failed (no output generated)\n\nLog excerpt:")
    assert "raw_left" not in row.get("evidence", {})
    (said,) = _run_end((await ran.summary())["observations"])
    assert said["code"] == "case_not_produced"
    assert said["detail"].startswith(
        f"Case {ran.case.case_id} of job {ran.job.job_id} left no results file and did not "
        "count as produced (execution_failed)."
    ), said


# --------------------------------------------------------------------------
# One place
# --------------------------------------------------------------------------


def test_one_place_writes_that_a_run_generated_no_output():
    """``RunLeft.sentence`` alone says it, after it looked for the file: a
    second text would be written without looking."""
    said = [
        name
        for name, tree in modules().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and re.search(r"no\s+output\s+generated", node.value, re.IGNORECASE)
    ]
    assert said == ["lib/run_end.py"]
