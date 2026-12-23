"""Whether a run ended, read from recordings of more kinds of run than one
killed transient.

Each build recorded (``cases.toml``):

- runs killed part way (``raw-partial``): a stepped transient in its second
  step (``raw/tran_step_killed``), an AC sweep (``raw/ac_killed``), a
  transient with ``.meas`` cards (``raw/tran_meas_killed``), and an operating
  point before it is found (``raw/op_killed``);
- a stepped transient whose second step collapses, after which neither build
  runs the third (``log/tran_step_collapse_second``,
  ``run-end-stepped-stop``);
- a DC sweep with no operating point past its middle, which both builds run
  to its end, writing the end line and no point for the values they could not
  solve (``log/dc_sweep_fails_part_way``, ``run-end-sweep-failure``);
- a deck that ran whole, run again in the same folder changed so the build
  refuses it: both builds leave the first run's raw beside the second run's
  log (``raw/rerun_refused``, ``run-end-rerun-refused``).

Each recording is read through every route that answers "did this run end":
``run_end.logged_run_end`` and ``services.result_run_end``, and the files by
their path through ``analyze_results``, ``inspect``, ``plot_waveform``, the
Python API and the reads of a log alone.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import dispatched
from tests.test_result_run_end import _api, _routes, _run_end

LT26, XVII = "ltspice26", "ltspice17"

#: The signal each case's routes plot.
_SIGNAL = {
    "raw/tran_step_killed": "V(n40)",
    "raw/ac_killed": "V(n40)",
    "raw/tran_meas_killed": "V(n40)",
    "raw/op_killed": "V(n40)",
    "raw/rerun_refused": "V(out)",
    "log/tran_step_collapse_second": "V(a)",
    "log/dc_sweep_fails_part_way": "V(a)",
}

_NOT_ENDED = ("run_not_ended", "log_has_no_end")
_ENDED = (None, None)

_COLLAPSE_26 = "Simulation Failed: Iteration limit reached"
_COLLAPSE_17 = (
    "Fatal Error: Analysis:  Time step too small; time = 5e-006, timestep = 1.25e-019: "
    'trouble with node "a"'
)

#: The routes that read a results file by its path, and those that read a
#: log alone.
_RAW_ROUTES = ("analyze_results", "inspect", "plot_waveform", "load_raw", "result_run_end")
_LOG_ROUTES = ("logged_run_end", "measurements", "device_op_points", "inspect_log")

#: The readers of a log given the results file's path: they read the log of its
#: run (``services.source_for_path``), and none decodes the raw.
_LOG_OF_RAW_ROUTES = (
    "measurements_of_raw",
    "device_op_points_of_raw",
    "inspect_log_of_raw",
    "inspect_native_tables_of_raw",
)

#: What the recording shows each route should say, by build and case: the
#: run-end code and its reason or quoted line; ``(None, None)`` for a run
#: that ended, of which a read says nothing; ``("refused", code)`` for a
#: route that refuses a file which gives it nothing to read, by the error
#: code of its refusal.
_SHOWN: dict[tuple[str, str], dict[str, tuple[str | None, str | None]]] = {
    # A killed transient's raw reads to the points its header declares.
    **{
        (build, case): {
            route: _NOT_ENDED for route in (*_RAW_ROUTES, *_LOG_ROUTES, *_LOG_OF_RAW_ROUTES)
        }
        for build in (LT26, XVII)
        for case in ("raw/tran_step_killed", "raw/tran_meas_killed")
    },
    # A killed AC sweep's raw declares no point, and what LTspice's own
    # reader reads of it is not recorded: the reads that need its points
    # refuse it as a count LTspice did not write, and the others read the log.
    **{
        (build, "raw/ac_killed"): {
            **{route: _NOT_ENDED for route in (*_RAW_ROUTES, *_LOG_ROUTES, *_LOG_OF_RAW_ROUTES)},
            **{
                route: ("refused", "raw_count_not_written")
                for route in ("inspect", "plot_waveform", "load_raw")
            },
        }
        for build in (LT26, XVII)
    },
    (LT26, "raw/op_killed"): {
        # The raw is empty, and holds no title to pair the log with.
        "analyze_results": ("run_end_unknown", "log_not_paired"),
        "result_run_end": ("run_end_unknown", "log_not_paired"),
        "inspect": ("refused", "raw_holds_no_point"),
        "plot_waveform": ("refused", "raw_holds_no_point"),
        "load_raw": ("refused", "raw_holds_no_point"),
        **{route: _NOT_ENDED for route in _LOG_ROUTES},
        **{route: ("run_end_unknown", "log_not_paired") for route in _LOG_OF_RAW_ROUTES},
    },
    (XVII, "raw/op_killed"): {
        # The log is empty and there is no raw: nothing names the build.
        "logged_run_end": ("run_end_unknown", "simulator_not_known"),
        "measurements": ("refused", "result_unreadable"),
        "device_op_points": ("run_end_unknown", "simulator_not_known"),
        "inspect_log": ("refused", "result_unreadable"),
        # The file named is not there, whatever log is.
        **{route: ("refused", "result_file_not_found") for route in _LOG_OF_RAW_ROUTES},
    },
    # The raw is the first run's, which ended; the log is the second run's,
    # which the build refused. Read with the raw, the log is another run's;
    # read alone, it is the refused run's, which did not end.
    **{
        (build, "raw/rerun_refused"): {
            **{route: ("run_end_unknown", "log_of_another_run") for route in _RAW_ROUTES},
            **{route: _NOT_ENDED for route in _LOG_ROUTES},
            # A log that is another run's gives a log reader nothing.
            **{route: ("refused", "result_unreadable") for route in _LOG_OF_RAW_ROUTES},
        }
        for build in (LT26, XVII)
    },
    **{
        (build, "log/tran_step_collapse_second"): {
            route: ("run_stopped_on_failure", line)
            for route in (*_RAW_ROUTES, *_LOG_ROUTES, *_LOG_OF_RAW_ROUTES)
        }
        for build, line in ((LT26, _COLLAPSE_26), (XVII, _COLLAPSE_17))
    },
    **{
        (build, "log/dc_sweep_fails_part_way"): {
            route: _ENDED for route in (*_RAW_ROUTES, *_LOG_ROUTES, *_LOG_OF_RAW_ROUTES)
        }
        for build in (LT26, XVII)
    },
}


def _stage(work_dir: Path, build: str, case: str) -> tuple[Path, Path]:
    """The recording's raw (when it wrote one) and log, as ``x.raw`` and
    ``x.log`` in a folder of their own."""
    folder = work_dir / f"{build}_{case.replace('/', '_')}"
    folder.mkdir()
    raw, log = folder / "x.raw", folder / "x.log"
    if rec.has(build, f"{case}.raw"):
        shutil.copyfile(rec.recorded(build, f"{case}.raw"), raw)
    shutil.copyfile(rec.recorded(build, f"{case}.log"), log)
    return raw, log


def _said(observations: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    """The one run-end observation of a route, as its code and its reason or
    quoted line; ``(None, None)`` when it says none."""
    entries = _run_end(observations)
    if not entries:
        return _ENDED
    (entry,) = entries
    evidence = entry.get("evidence", {})
    return entry["code"], evidence.get("reason") or evidence.get("log")


def _refusal(refused: str | Exception) -> tuple[str, str]:
    """A route's refusal, by its error code: the code of a reply's error, or
    of the Python API's exception."""
    if isinstance(refused, Exception):
        code = getattr(refused, "code", None)
    else:
        reply = json.loads(refused)
        error = reply.get("error")
        code = error.get("code") if isinstance(error, dict) else reply.get("code")
    assert isinstance(code, str), f"a refusal with no code: {refused}"
    return "refused", code


_READ: dict[str, Any] = {
    "ended": None,
    "not_ended": "run_not_ended",
    "stopped_on_failure": "run_stopped_on_failure",
    "unknown": "run_end_unknown",
}


async def _answer(state: SessionState, work_dir: Path, build: str, case: str, route: str):
    """What ``route`` says of the run of the recording ``case`` of ``build``."""
    from ltspice_mcp.errors import ResultHoldsNoPointError
    from ltspice_mcp.lib.run_end import logged_run_end
    from ltspice_mcp.lib.services import (
        AnalysisSource,
        load_artifacts,
        load_logs,
        result_run_end,
        select_raw,
        source_producer,
        source_reported_build,
    )

    raw, log = _stage(work_dir, build, case)
    if route == "logged_run_end":
        logs = rec.decode_log_file(log, work_dir)
        source = AnalysisSource(
            raw=None,
            log=log,
            netlist=None,
            dialect=None,
            identity=None,
            trusted_job_artifact=False,
        )
        reported = source_reported_build(source, logs, decoded=True)
        read = logged_run_end(
            logs, source_producer(source, reported=reported), declared_points=None
        )
        return _READ[read.status], read.reason or read.line
    if route == "result_run_end":
        source = AnalysisSource(
            raw=raw,
            log=log,
            netlist=None,
            dialect=None,
            identity=None,
            trusted_job_artifact=False,
        )
        # Decoded as a read by path decodes it: the raw with its log, or the
        # log alone where the raw is refused.
        try:
            artifacts = await load_artifacts(source, state, require_raw=True)
        except ResultHoldsNoPointError:
            logs, decoded_raw = await load_logs(source, state), None
        else:
            logs, decoded_raw = artifacts.logs, select_raw(artifacts, 0)
        read = await result_run_end(source, logs, state, raw=decoded_raw)
        return _READ[read.status], read.reason or read.line
    named = raw if route in _LOG_OF_RAW_ROUTES else log
    if route in ("inspect_log", "inspect_log_of_raw", "inspect_native_tables_of_raw"):
        view = "native_tables" if "native_tables" in route else "measurements"
        inspected = await dispatched(
            state,
            "inspect",
            queries=[{"kind": "results", "view": view, "path": str(named)}],
        )
        (entry,) = inspected["results"]
        if "data" not in entry:
            return _refusal(json.dumps(entry))
        return _said(entry["data"].get("observations", []))
    if named == raw or route in _LOG_ROUTES:
        try:
            read = await _api(state, route.removesuffix("_of_raw"), str(named))
        except Exception as exc:
            return _refusal(exc)
        return _said(read.observations)
    if route == "load_raw":
        try:
            loaded = await _api(state, "load_raw", str(raw))
        except Exception as exc:
            return _refusal(exc)
        return _said(loaded.observations)
    found = await _routes(state, _SIGNAL[case], path=raw)
    said = found[route]
    if isinstance(said, str):
        return _refusal(said)
    return _said(said)


def _params() -> list[Any]:
    return [
        pytest.param(build, case, route, id=f"{build}-{case}-{route}")
        for (build, case), routes in sorted(_SHOWN.items())
        for route in routes
    ]


@pytest.mark.parametrize(("build", "case", "route"), _params())
async def test_each_route_says_whether_the_recorded_run_ended_as_the_recording_shows(
    state_no_sim: SessionState, work_dir: Path, build: str, case: str, route: str
):
    assert await _answer(state_no_sim, work_dir, build, case, route) == _SHOWN[build, case][route]


def test_every_new_case_is_recorded_on_both_builds_as_the_tests_expect():
    """The facts the expected values rest on: how each run ended, and what
    stood in the folder after it."""
    for build in (LT26, XVII):
        for case in (
            "raw/tran_step_killed",
            "raw/ac_killed",
            "raw/tran_meas_killed",
            "raw/op_killed",
        ):
            entry = rec.entry(build, case)
            assert (entry["kind"], entry["stopped"]) == ("kill", True), (build, case)
        for case in ("log/tran_step_collapse_second", "raw/rerun_refused"):
            assert rec.entry(build, case)["exit_code"] == 1, (build, case)
        # The DC sweep that could not solve five of its values exits 0.
        assert rec.entry(build, "log/dc_sweep_fails_part_way")["exit_code"] == 0
        rerun = rec.entry(build, "raw/rerun_refused")
        assert rerun["first_run"] == {"exit_code": 0, "written": [".log", ".op.raw", ".raw"]}
        # The refused run leaves the first run's raw and .op.raw in the folder.
        assert rerun["written"] == [".log", ".op.raw", ".raw"]
    # LTspice 26 leaves an empty raw for the operating point it was killed
    # in; XVII leaves an empty log and no raw.
    assert rec.entry(LT26, "raw/op_killed")["outputs"]["raw/op_killed.raw"]["bytes"] == 0
    assert rec.entry(XVII, "raw/op_killed")["written"] == [".log"]
    assert rec.entry(XVII, "raw/op_killed")["outputs"]["raw/op_killed.log"]["bytes"] == 0


@pytest.mark.parametrize("build", [LT26, XVII])
def test_a_stepped_run_stops_at_the_step_that_collapses(build: str, work_dir: Path):
    """Neither build runs the third step after the second collapses: the raw
    holds the whole first step and the second to its collapse at 5 us, and
    the log names no third step."""
    decoded = rec.decode(build, "log/tran_step_collapse_second", work_dir)
    log = rec.recorded(build, "log/tran_step_collapse_second.log")
    text = read_spice_text(log)
    assert ".step k=1" in text
    assert ".step k=2" not in text
    # LTspice 26 still writes the end line after the step that collapsed;
    # XVII does not.
    assert ("Total elapsed time:" in text) == (build == LT26)
    time = decoded.raw.get_wave("time", 0)
    assert float(time[-1]) == pytest.approx(1e-5)
    assert float(abs(decoded.raw.get_wave("time", 1)[-1])) == pytest.approx(5e-6, rel=1e-6)
    assert decoded.raw.header.point_count == {LT26: 1569, XVII: 10}[build]


async def test_a_dc_sweep_that_ends_with_points_missing_relays_its_failures(
    state_no_sim: SessionState, work_dir: Path
):
    """Both builds write no point for the five values above 0.5 V and end the
    run with the end line: the raw holds 6 of the 11 values. The run ended,
    and analyze_results relays the two kinds of failure line, each counted
    five times."""
    for build, lines in (
        (
            LT26,
            [
                'Gmin stepping failed to find operating point. Use".option gminsteps=0" to skip '
                "all Gmin stepping. (repeated 5 times)",
                'Source stepping failed to find operating point. Use ".options srcsteps=0" to '
                "skip all source stepping. (repeated 5 times)",
            ],
        ),
        (
            XVII,
            [
                "Gmin stepping failed (repeated 5 times)",
                "Source stepping failed (repeated 5 times)",
            ],
        ),
    ):
        raw, _ = _stage(work_dir, build, "log/dc_sweep_fails_part_way")
        decoded = rec.decode_file(raw, raw.parent, log=raw.with_suffix(".log"))
        assert decoded.raw.header.point_count == 6
        assert float(decoded.raw.get_wave(decoded.raw.get_trace_names()[0], 0)[-1]) == 0.5
        found = await _routes(state_no_sim, "V(a)", path=raw)
        analyzed = found["analyze_results"]
        assert isinstance(analyzed, list)
        relayed = [item["evidence"]["log"] for item in analyzed if item["code"] == "solve_failure"]
        assert sorted(relayed) == sorted(lines), (build, json.dumps(analyzed))
