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
Python API and the reads of a log alone. Where a route's answer differs from
the recording, its test is a strict expected failure whose reason states what
the recording shows.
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

#: What the recording shows each route should say, by build and case: the
#: run-end code and its reason or quoted line; ``(None, None)`` for a run
#: that ended, of which a read says nothing; ``("refused", why)`` for a
#: route that refuses a file which gives it nothing to read.
_SHOWN: dict[tuple[str, str], dict[str, tuple[str | None, str | None]]] = {
    **{
        (build, case): {route: _NOT_ENDED for route in (*_RAW_ROUTES, *_LOG_ROUTES)}
        for build in (LT26, XVII)
        for case in ("raw/tran_step_killed", "raw/ac_killed", "raw/tran_meas_killed")
    },
    (LT26, "raw/op_killed"): {
        # The raw is empty, and holds no title to pair the log with.
        "analyze_results": ("run_end_unknown", "log_not_paired"),
        "inspect": ("refused", "raw_empty"),
        "plot_waveform": ("refused", "raw_empty"),
        "load_raw": ("refused", "raw_empty"),
        # Read with its log alone, as the raw gives nothing to decode.
        "result_run_end": _NOT_ENDED,
        **{route: _NOT_ENDED for route in _LOG_ROUTES},
    },
    (XVII, "raw/op_killed"): {
        # The log is empty and there is no raw: nothing names the build.
        "logged_run_end": ("run_end_unknown", "simulator_not_known"),
        "measurements": ("refused", "log_unread"),
        "device_op_points": ("run_end_unknown", "simulator_not_known"),
        "inspect_log": ("refused", "log_unread"),
    },
    # The raw is the first run's, which ended; the log is the second run's,
    # which the build refused.
    (LT26, "raw/rerun_refused"): {
        **{route: _ENDED for route in _RAW_ROUTES},
        **{route: _NOT_ENDED for route in _LOG_ROUTES},
    },
    (XVII, "raw/rerun_refused"): {
        **{route: ("run_end_unknown", "log_of_another_run") for route in _RAW_ROUTES},
        # Read alone, the log is the refused run's, which did not end.
        **{route: _NOT_ENDED for route in _LOG_ROUTES},
    },
    **{
        (build, "log/tran_step_collapse_second"): {
            route: ("run_stopped_on_failure", line) for route in (*_RAW_ROUTES, *_LOG_ROUTES)
        }
        for build, line in ((LT26, _COLLAPSE_26), (XVII, _COLLAPSE_17))
    },
    **{
        (build, "log/dc_sweep_fails_part_way"): {
            route: _ENDED for route in (*_RAW_ROUTES, *_LOG_ROUTES)
        }
        for build in (LT26, XVII)
    },
}

_KILLED_26_STEPPED = (
    "LTspice 26 was stopped in the second of three steps: the raw holds the whole "
    "first step (4029 points to 4 ms) and 2389 points of the second, past the 6077 its "
    "header declares, and the log has no end line"
)
_KILLED_17_STEPPED = (
    "XVII was stopped in the second of three steps: the raw declares 231 points, holds "
    "the first step compressed to 193 points to 4 ms and then the second step's "
    "samples, 645 of which go back in time, and the log has no end line"
)
_KILLED_AC = (
    "the killed AC sweep's raw declares no point and holds {held} points of the "
    "2000-point sweep, to {last} of 1 MHz, and the log has no end line"
)
_KILLED_26_MEAS = (
    "the killed transient's raw holds 3414 points to 3.39 ms, past the 3073 its header "
    "declares, and the log has no end line and no measurement"
)
_KILLED_17_MEAS = (
    "the killed transient's raw declares 627 points and holds 1626 samples, the last 658 "
    "going back in time, and the log has no end line and no measurement"
)
_RERUN_26 = (
    "the raw is the whole first run (exit 0, 1057 points to 20 us); the log beside it is "
    "the second run's, which LTspice 26 refused, under the same deck name"
)

#: The routes whose answer differs from the recording, and what it shows.
_DIFFERS: dict[tuple[str, str, str], str] = {
    **{
        (build, case, route): fact
        for (build, case), fact in (
            ((LT26, "raw/tran_step_killed"), _KILLED_26_STEPPED),
            ((XVII, "raw/tran_step_killed"), _KILLED_17_STEPPED),
            ((LT26, "raw/ac_killed"), _KILLED_AC.format(held=616, last="308 kHz")),
            ((XVII, "raw/ac_killed"), _KILLED_AC.format(held=620, last="310 kHz")),
            ((LT26, "raw/tran_meas_killed"), _KILLED_26_MEAS),
            ((XVII, "raw/tran_meas_killed"), _KILLED_17_MEAS),
        )
        # These raws are refused whole; analyze_results reads the log alone.
        for route in ("inspect", "plot_waveform", "load_raw")
    },
    **{(LT26, "raw/rerun_refused", route): _RERUN_26 for route in _RAW_ROUTES},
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


def _refusal(text: str) -> tuple[str, str]:
    """A route's refusal, by what it refuses."""
    for marker, why in (
        ("missing Title", "raw_header_refused"),
        ("declares no point", "raw_declares_no_point"),
        ("RAW input is empty", "raw_empty"),
        ("log_unread", "log_unread"),
    ):
        if marker in text:
            return "refused", why
    raise AssertionError(f"an unexpected refusal: {text}")


_READ: dict[str, Any] = {
    "ended": None,
    "not_ended": "run_not_ended",
    "stopped_on_failure": "run_stopped_on_failure",
    "unknown": "run_end_unknown",
}


async def _answer(state: SessionState, work_dir: Path, build: str, case: str, route: str):
    """What ``route`` says of the run of the recording ``case`` of ``build``."""
    from ltspice_mcp.lib.run_end import logged_run_end
    from ltspice_mcp.lib.services import (
        AnalysisSource,
        result_run_end,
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
        read = logged_run_end(logs, source_producer(source, reported=reported), points=None)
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
        try:
            decoded = rec.decode_file(raw, work_dir, log=log)
        except Exception:
            # A raw the decoder refuses is read as its log alone, as
            # analyze_results reads it.
            logs, decoded_raw = rec.decode_log_file(log, work_dir), None
        else:
            logs, decoded_raw = decoded.logs, decoded.raw
        read = await result_run_end(source, logs, state, raw=decoded_raw)
        return _READ[read.status], read.reason or read.line
    if route == "inspect_log":
        inspected = await dispatched(
            state,
            "inspect",
            queries=[{"kind": "results", "view": "measurements", "path": str(log)}],
        )
        (entry,) = inspected["results"]
        if "data" not in entry:
            return _refusal(json.dumps(entry))
        return _said(entry["data"].get("observations", []))
    if route in _LOG_ROUTES:
        try:
            read = await _api(state, route, str(log))
        except Exception as exc:
            return _refusal(str(exc))
        return _said(read.observations)
    found = await _routes(state, _SIGNAL[case], path=raw)
    said = found[route]
    if isinstance(said, str):
        return _refusal(said)
    return _said(said)


def _params() -> list[Any]:
    params = []
    for (build, case), routes in sorted(_SHOWN.items()):
        for route in routes:
            fact = _DIFFERS.get((build, case, route))
            marks = [pytest.mark.xfail(strict=True, reason=fact)] if fact else []
            params.append(
                pytest.param(build, case, route, id=f"{build}-{case}-{route}", marks=marks)
            )
    return params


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
