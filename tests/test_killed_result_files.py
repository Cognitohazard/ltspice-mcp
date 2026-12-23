"""The results file of a run that did not end, read by its path on every route.

LTspice rewrites a plot's point count only now and then while it runs, so a
run stopped part way leaves a file whose header declares fewer points than its
bytes hold (``raw/tran_step_killed``, ``raw/tran_meas_killed``, and XVII's
``raw/tran_killed``); LTspice XVII leaves stale records past the count, an
older copy of points before them. LTspice's own reader reads such a file as
far as its count (``ltspice_bridge_recorded``), and so does every read here:
``analyze_results``, ``inspect``, ``plot_waveform`` and the Python API read
the declared points, and say that the bytes after them were not read
(``results_tail_not_read``). ngspice writes its count only when a plot ends,
so its killed file declares 0 points: its whole records are read.

A plot that LTspice left with a count of 0 (the killed AC sweeps) is not read:
what LTspice's reader reads of it is not recorded.

A deck run again in the same folder and refused leaves the first run's raw
beside the refused run's log (``raw/rerun_refused``): that log is another
run's, on both builds, whether or not the two runs' names differ.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import FIXTURES_DIR, LIVENESS_S, dispatched
from tests.test_ltspice_reader_agreement import (
    at_the_precision_recorded,
    reader_reply,
    theirs,
)
from tests.test_result_run_end import _api, _run_end

LT26, XVII = "ltspice26", "ltspice17"
_ROUTES = ("analyze_results", "inspect", "plot_waveform", "load_raw")


def _stage(work_dir: Path, build: str, case: str) -> Path:
    """The recording's raw and log as ``x.raw`` and ``x.log`` in a folder of
    their own."""
    folder = work_dir / f"{build}_{case.replace('/', '_')}"
    folder.mkdir()
    raw = folder / "x.raw"
    shutil.copyfile(rec.recorded(build, f"{case}.raw"), raw)
    shutil.copyfile(rec.recorded(build, f"{case}.log"), raw.with_suffix(".log"))
    return raw


def _stage_ngspice(work_dir: Path) -> Path:
    folder = work_dir / "ng"
    folder.mkdir()
    raw = folder / "x.raw"
    shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "tran_killed.raw", raw)
    shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "tran_killed.log", raw.with_suffix(".log"))
    return raw


async def _read(
    state: SessionState,
    raw: Path,
    signal: str,
    *,
    dialect: str | None = None,
    window: tuple[float | None, float | None] | None = None,
    signals: list[str] | None = None,
) -> dict[str, list[dict[str, Any]] | str]:
    """What each route says of ``raw`` read by its path: its observations, or
    the text of its refusal."""
    extra: dict[str, Any] = {}
    if dialect is not None:
        extra["dialect"] = dialect
    found: dict[str, list[dict[str, Any]] | str] = {}

    analyzed = await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run", **extra}],
        recipes=[
            {
                "key": "w",
                "metric": "waveform",
                "signals": [signal],
                **(
                    {"window": {"start": window[0], "end": window[1]}}
                    if window is not None
                    else {}
                ),
            }
        ],
    )
    found["analyze_results"] = (
        analyzed["observations"] if "observations" in analyzed else json.dumps(analyzed)
    )

    # inspect reads the whole file: it takes no window and no signals.
    query: dict[str, Any] = {"kind": "results", "view": "signals", "path": str(raw), **extra}
    inspected = await dispatched(state, "inspect", queries=[query])
    (entry,) = inspected["results"]
    found["inspect"] = (
        entry["data"].get("observations", []) if "data" in entry else json.dumps(entry)
    )

    plotted = await dispatched(
        state,
        "plot_waveform",
        signals=[signal],
        path=str(raw),
        **extra,
        **({"t_start": str(window[0])} if window is not None and window[0] is not None else {}),
        **({"t_end": str(window[1])} if window is not None and window[1] is not None else {}),
    )
    found["plot_waveform"] = (
        plotted.get("observations", []) if "error" not in plotted else json.dumps(plotted)
    )

    try:
        loaded = await _api(
            state,
            "load_raw",
            str(raw),
            dialect=dialect,
            window=window,
            signals=signals,
        )
    except Exception as exc:
        found["load_raw"] = f"{type(exc).__name__} {getattr(exc, 'code', None)!r}: {exc}"
    else:
        found["load_raw"] = list(loaded.observations)
    return found


def _one(observations: Any, code: str) -> dict[str, Any] | None:
    assert isinstance(observations, list), observations
    entries = [item for item in observations if item["code"] == code]
    assert len(entries) <= 1, entries
    return entries[0] if entries else None


def _tail(observations: Any) -> dict[str, Any] | None:
    return _one(observations, "results_tail_not_read")


def _ended_as(observations: Any) -> tuple[str, str | None]:
    (entry,) = _run_end(observations)
    return entry["code"], entry["evidence"].get("reason")


# --------------------------------------------------------------------------
# LTspice: the declared points are read, and the bytes after them are not
# --------------------------------------------------------------------------

#: The killed LTspice transients, with what their bytes hold (counted from
#: the files): the points the header declares, the time of the last of them,
#: the bytes after them, and the steps those points hold.
_KILLED_TRANSIENTS = [
    pytest.param(LT26, "raw/tran_step_killed", 6077, 0.002022525519487701, 4096, 2, id="26-step"),
    pytest.param(
        LT26, "raw/tran_meas_killed", 3073, 0.0030447506786606426, 4096, None, id="26-meas"
    ),
    pytest.param(XVII, "raw/tran_killed", 652, 0.02658959581278482, 11988, None, id="17-tran"),
    pytest.param(XVII, "raw/tran_step_killed", 231, 0.000992200255294511, 11832, 2, id="17-step"),
    pytest.param(
        XVII, "raw/tran_meas_killed", 627, 0.025565595812783795, 11988, None, id="17-meas"
    ),
]


@pytest.mark.parametrize(("build", "case", "points", "last", "tail", "steps"), _KILLED_TRANSIENTS)
async def test_a_killed_ltspice_transient_is_read_to_its_declared_count_on_every_route(
    state_no_sim: SessionState,
    work_dir: Path,
    build: str,
    case: str,
    points: int,
    last: float,
    tail: int,
    steps: int | None,
):
    """Every route reads the points the header declares, says the run did
    not end (its log has no end line) with what the file holds, and says the
    bytes after the declared points were not read."""
    raw = _stage(work_dir, build, case)
    found = await _read(state_no_sim, raw, "V(n40)")
    for route in _ROUTES:
        observations = found[route]
        assert isinstance(observations, list), (route, observations)
        (entry,) = _run_end(observations)
        assert (entry["code"], entry["evidence"]["reason"]) == (
            "run_not_ended",
            "log_has_no_end",
        ), (route, entry)
        assert entry["evidence"]["last_axis_value"] == pytest.approx(last, rel=1e-12), route
        assert entry["evidence"].get("steps") == steps, (route, entry)
        if steps is None:
            assert entry["evidence"]["points"] == points, (route, entry)
        said = _tail(observations)
        assert said is not None, (route, observations)
        assert said["kind"] == "coverage"
        assert said["evidence"] == {"declared_points": points, "bytes_not_read": tail}, route
        assert said["detail"] == (
            f"x.raw's plot declares {points} points; they were read, "
            f"and the {tail} bytes after them were not."
        ), route
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    held = sum(len(loaded.trace("V(n40)", step=step)) for step in range(loaded.step_count))
    assert held == points
    final = np.abs(np.real(loaded.axis(step=loaded.step_count - 1)))
    assert final[-1] == pytest.approx(last, rel=1e-12)
    # No record past the count is read: the last step ends at the last
    # declared point, and no point of it is later.
    assert np.max(final) == pytest.approx(last, rel=1e-12)


def test_a_killed_xvii_transient_by_its_path_reads_the_samples_ltspices_reader_gives(
    work_dir: Path,
):
    """Read by its path, uncut, the file decodes to the samples LTspice's own
    reader gives for it, as the job's cut file does."""
    raw = _stage(work_dir, XVII, "raw/tran_killed")
    decoded = rec.decode_file(raw, work_dir, log=raw.with_suffix(".log")).raw
    read = reader_reply(LT26, XVII, "tran_killed")["read"]
    time = np.real(np.asarray(decoded.get_axis(0)))
    np.testing.assert_array_equal(time, np.abs(np.asarray(read["data"]["x"], dtype=np.float64)))
    for signal, columns in read["data"]["signals"].items():
        np.testing.assert_array_equal(
            at_the_precision_recorded(np.asarray(decoded.get_wave(signal, 0)), read["precision"]),
            at_the_precision_recorded(theirs(columns), read["precision"]),
            err_msg=signal,
        )


async def test_a_window_or_chosen_signals_still_say_the_bytes_not_read(
    state_no_sim: SessionState, work_dir: Path
):
    """The bytes not read are a fact of the file, not of the points a read
    keeps: a read of part of the axis, or of some signals, still says them,
    and keeps only declared points."""
    raw = _stage(work_dir, LT26, "raw/tran_step_killed")
    found = await _read(state_no_sim, raw, "V(n40)", window=(0.002, None), signals=["V(n40)"])
    for route in _ROUTES:
        said = _tail(found[route])
        assert said is not None, (route, found[route])
        assert said["evidence"] == {"declared_points": 6077, "bytes_not_read": 4096}, route
    loaded = await _api(state_no_sim, "load_raw", str(raw), window=(0.002, None))
    final = np.abs(np.real(loaded.axis(step=loaded.step_count - 1)))
    assert final[-1] == pytest.approx(0.002022525519487701, rel=1e-12)


async def test_a_killed_ltspice_26_transient_whose_count_meets_its_records_says_nothing_more(
    state_no_sim: SessionState, work_dir: Path
):
    """Guards the tail statement against a whole file: LTspice 26's killed
    ``raw/tran_killed`` holds exactly the 3073 points it declares."""
    raw = _stage(work_dir, LT26, "raw/tran_killed")
    found = await _read(state_no_sim, raw, "V(n40)")
    for route in _ROUTES:
        assert _tail(found[route]) is None, (route, found[route])
        assert _ended_as(found[route]) == ("run_not_ended", "log_has_no_end"), route


async def test_a_whole_file_with_bytes_appended_reads_its_points_and_says_the_bytes(
    state_no_sim: SessionState, work_dir: Path
):
    """A file of a run that ended, with one record's worth of bytes after its
    last point, reads as before and says the 12 bytes were not read; its
    log has the end line, so nothing is said of its end."""
    raw = _stage(work_dir, LT26, "raw/tran")
    with raw.open("ab") as handle:
        handle.write(b"\x00" * 12)
    found = await _read(state_no_sim, raw, "V(out)")
    for route in _ROUTES:
        assert not _run_end(found[route]), (route, found[route])  # type: ignore[arg-type]
        said = _tail(found[route])
        assert said is not None, (route, found[route])
        assert said["evidence"] == {"declared_points": 71, "bytes_not_read": 12}, route
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    assert len(loaded.trace("V(out)")) == 71


async def test_the_bytes_not_read_are_said_as_facts_of_the_file_only(
    state_no_sim: SessionState, work_dir: Path
):
    """The detail states what the file declares and holds, with the number
    word right, and no cause: a finished file with one byte appended says
    "1 byte", and nothing of how LTspice writes its count or what its own
    reader reads."""
    raw = _stage(work_dir, LT26, "raw/tran")
    with raw.open("ab") as handle:
        handle.write(b"\x00")
    found = await _read(state_no_sim, raw, "V(out)")
    for route in _ROUTES:
        said = _tail(found[route])
        assert said is not None, (route, found[route])
        assert said["detail"] == (
            "x.raw's plot declares 71 points; they were read, and the 1 byte after "
            "them was not."
        ), route


@pytest.mark.parametrize("build", [LT26, XVII])
def test_every_whole_recorded_raw_reads_its_declared_points_and_says_no_tail(build: str):
    """Guards the rule against a whole file: every recorded raw whose plots
    end where its bytes end reads its declared count, with nothing left
    unread. Fails if the rule counts a whole file's points or bytes wrong."""
    from ltspice_mcp.lib.raw_header import RawHeaderError, preflight_raw

    killed = {"raw/tran_step_killed", "raw/tran_meas_killed", "raw/ac_killed"}
    # The finished files that hold bytes past their declared points: XVII
    # writes a third record, all zero, after the 2 points a noise analysis
    # at one frequency stepped twice declares.
    tails = {(XVII, "raw/layout_grid_noise_one_model"): (2, 40)}
    if build == XVII:
        killed.add("raw/tran_killed")
    root = rec.recorded(build, "raw/tran.raw").parents[1]
    read = 0
    for path in sorted(root.rglob("*.raw")):
        case = path.relative_to(root).with_suffix("").as_posix()
        if case in killed:
            continue
        try:
            header = preflight_raw(path, limits=rec.RAW_LIMITS)
        except RawHeaderError:
            continue
        read += 1
        *before, last = header.plots
        for plot in before:
            assert (plot.declared_points, plot.bytes_not_read) == (None, 0), case
        expected = tails.get((build, case))
        if expected is None:
            assert (last.declared_points, last.bytes_not_read) == (None, 0), case
        else:
            assert (last.point_count, last.bytes_not_read) == expected, case
    assert read > 300


# --------------------------------------------------------------------------
# LTspice: a plot that declares no point is not read
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("build", "held"), [(LT26, 19736), (XVII, 19862)])
async def test_a_killed_ltspice_ac_sweep_is_refused_naming_the_bytes_it_holds_and_no_job(
    state_no_sim: SessionState, work_dir: Path, build: str, held: int
):
    """LTspice writes an AC plot's count when it ends; the killed sweep's
    file declares 0 and holds bytes after its header, of which LTspice's own
    reading is not recorded. The reads that need its points refuse it, saying
    what it holds and where to learn whether the run ended, and name no job;
    ``analyze_results`` reads its log."""
    raw = _stage(work_dir, build, "raw/ac_killed")
    found = await _read(state_no_sim, raw, "V(n40)")
    for route in ("inspect", "plot_waveform", "load_raw"):
        refusal = found[route]
        assert isinstance(refusal, str), (route, refusal)
        assert "declares no point (No. Points: 0)" in refusal, route
        assert f"holds {held} bytes after its header" in refusal, route
        assert "analyze_results with this path" in refusal, route
        assert "job_id" not in refusal, route
        assert refusal.count("says whether its files show the run ended") == 1, route
        assert "'raw_count_not_written'" in refusal or '"raw_count_not_written"' in refusal, route
    assert _ended_as(found["analyze_results"]) == ("run_not_ended", "log_has_no_end")


@pytest.mark.parametrize(("build", "held"), [(LT26, 19736), (XVII, 19862)])
async def test_the_summary_the_ac_refusal_names_says_the_points_were_not_read(
    state_no_sim: SessionState, work_dir: Path, build: str, held: int
):
    """The call the refusal names, sent exactly as its text names it, answers
    without contradicting it: its default row says the points were not read,
    with the refusal's code and the bytes the file holds after its header,
    and never that the results hold no point."""
    from tests.call_check import calls_named
    from tests.test_pointers_followed import _follow

    raw = _stage(work_dir, build, "raw/ac_killed")
    query = [{"kind": "results", "view": "signals", "path": str(raw)}]
    (entry,) = (await dispatched(state_no_sim, "inspect", queries=query))["results"]
    (call,) = calls_named(entry["error"]["message"])
    reply = await _follow(state_no_sim, call)
    (result,) = reply["results"].values()
    (row,) = result["values"]
    assert row["value"]["results_not_read"] == {
        "code": "raw_count_not_written",
        "bytes_after_header": held,
    }, row
    assert "results_hold_no_point" not in row["value"], row


@pytest.mark.parametrize(("build", "held"), [(LT26, 19736), (XVII, 19862)])
async def test_the_bytes_a_count_not_written_file_holds_cross_from_the_parser_as_a_field(
    state_no_sim: SessionState, work_dir: Path, build: str, held: int
):
    """The parser process reports the bytes after the header as a field of its
    refusal, so the number a summary gives does not depend on the message's
    wording."""
    from ltspice_mcp.errors import ResultCountNotWrittenError
    from ltspice_mcp.lib.parser_process import ParserProcessError
    from ltspice_mcp.lib.services import AnalysisSource, load_artifacts

    raw = _stage(work_dir, build, "raw/ac_killed")
    source = AnalysisSource(
        raw=raw,
        log=raw.with_suffix(".log"),
        netlist=None,
        dialect=None,
        identity=None,
        trusted_job_artifact=False,
    )
    with pytest.raises(ResultCountNotWrittenError) as refused:
        await load_artifacts(source, state_no_sim, require_raw=True)
    cause = refused.value.__cause__
    assert isinstance(cause, ParserProcessError), cause
    assert cause.facts == {"held_bytes": held}
    assert refused.value.held_bytes == held


def test_every_fact_a_parser_refusal_reports_is_one_the_worker_writes_and_the_server_reads(
    tmp_path: Path,
):
    """The worker and the server read one list of fact names, and each fact an
    error class reports is on it: a refusal written by the worker's own error
    writer is read back by the server's own reader with its facts, not
    turned into an invalid result."""
    from ltspice_mcp.lib import parser_bootstrap, parser_process
    from ltspice_mcp.lib.parser_process import ParserProcessError, ParserProcessLimits
    from ltspice_mcp.lib.raw_header import RawCountNotWrittenError

    assert parser_process.ERROR_FACTS is parser_bootstrap.ERROR_FACTS
    refusal = RawCountNotWrittenError("RAW plot 0, byte 502: holds 19736 bytes")
    refusal.held_bytes = 19736
    assert set(refusal.parser_facts) <= parser_bootstrap.ERROR_FACTS
    limits = ParserProcessLimits(
        memory_bytes=128 * 1024 * 1024,
        request_bytes=65536,
        metadata_bytes=4096,
        error_bytes=1024,
        cleanup_grace_s=LIVENESS_S,
    )
    parser_bootstrap._error(tmp_path, refusal, limits.error_bytes)
    with pytest.raises(ParserProcessError) as read:
        parser_process._call_result(tmp_path, limits, None, replied=True)
    assert (read.value.code, read.value.facts) == ("raw_count_not_written", {"held_bytes": 19736})


# --------------------------------------------------------------------------
# ngspice: a plot that declares no point did not end, and its records read
# --------------------------------------------------------------------------


async def test_a_killed_ngspice_transient_by_its_path_reads_its_whole_records_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    """ngspice writes the count when a plot ends, so its killed run's file
    declares 0: every route reads its 1280 whole records, as the job's cut
    keeps them, and says from the count that the run did not end."""
    raw = _stage_ngspice(work_dir)
    found = await _read(state_no_sim, raw, "v(n40)", dialect="ngspice")
    for route in _ROUTES:
        observations = found[route]
        assert isinstance(observations, list), (route, observations)
        (entry,) = _run_end(observations)
        assert (entry["code"], entry["evidence"]["reason"]) == (
            "run_not_ended",
            "raw_declares_no_point",
        ), (route, entry)
        assert entry["evidence"]["points"] == 1280, route
        assert entry["evidence"]["last_axis_value"] == pytest.approx(
            0.0012678713332117248, rel=1e-12
        ), route
        assert _tail(observations) is None, route
    loaded = await _api(state_no_sim, "load_raw", str(raw), dialect="ngspice")
    assert len(loaded.axis()) == 1280


async def test_a_killed_ngspice_transient_with_no_writer_named_is_refused_with_its_bytes(
    state_no_sim: SessionState, work_dir: Path
):
    """Read with no ``dialect``, nothing names the killed ngspice run's
    writer: its count of 0 with 20480 bytes after the header is refused as
    not named, saying the bytes and the ``dialect`` that reads it, and never
    as a file that holds no point."""
    raw = _stage_ngspice(work_dir)
    found = await _read(state_no_sim, raw, "v(n40)")
    for route in ("inspect", "plot_waveform", "load_raw"):
        refusal = found[route]
        assert isinstance(refusal, str), (route, refusal)
        assert "holds 20480 bytes after its header" in refusal, route
        assert "name it with `dialect`" in refusal.split("Nothing was read", 1)[1], route
        assert "raw_holds_no_point" not in refusal, route
        assert "nothing is left to read" not in refusal, route
        # That the header names no writer is said once, by the way on.
        assert refusal.count("does not name the simulator that wrote it") == 1, route
        assert "nothing names the simulator" not in refusal, route


async def test_a_killed_ngspice_raw_decoded_still_reads_as_not_ended(
    state_no_sim: SessionState, work_dir: Path
):
    """The answer reads the count the plot declares, not the points read:
    the decoded file holds 1280 points and declares none, so its run did not
    end."""
    from ltspice_mcp.lib.services import AnalysisSource, result_run_end

    raw = _stage_ngspice(work_dir)
    source = AnalysisSource(
        raw=raw,
        log=raw.with_suffix(".log"),
        netlist=None,
        dialect="ngspice",
        identity=None,
        trusted_job_artifact=False,
        explicit_dialect="ngspice",
    )
    decoded = rec.decode_file(raw, work_dir, log=raw.with_suffix(".log"), producing="ngspice")
    assert decoded.raw.header.point_count == 1280
    read = await result_run_end(source, decoded.logs, state_no_sim, raw=decoded.raw)
    assert (read.status, read.reason) == ("not_ended", "raw_declares_no_point")


# --------------------------------------------------------------------------
# A refused run's log beside the first run's raw
# --------------------------------------------------------------------------


def _another_run(observations: Any) -> dict[str, Any]:
    entry = _one(observations, "log_of_another_run")
    assert entry is not None, observations
    return entry


async def test_ltspice_26_s_refused_rerun_s_log_is_another_run_s_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    """LTspice 26 names both runs by the deck's path, so the names agree; the
    log holds none of the settings LTspice 26 writes once it has read a deck,
    which no recorded run that wrote a results file lacks. The log is
    another run's, and nothing is read from it."""
    raw = _stage(work_dir, LT26, "raw/rerun_refused")
    found = await _read(state_no_sim, raw, "V(out)")
    for route in _ROUTES:
        observations = found[route]
        entry = _another_run(observations)
        assert entry["evidence"]["reason"] == "log_run_wrote_no_results", (route, entry)
        assert "refused before it solved anything" in entry["detail"], route
        assert _ended_as(observations) == ("run_end_unknown", "log_of_another_run"), route
        assert _tail(observations) is None, route
    loaded = await _api(state_no_sim, "load_raw", str(raw))
    assert len(loaded.axis()) == 1057
    summary = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw)}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (unread,) = [o for o in summary["observations"] if o["code"] == "measurements_not_read"]
    assert "log_of_another_run" in json.dumps(unread)


async def test_a_log_a_later_refused_run_replaced_says_the_end_of_the_raw_s_run_is_not_known(
    state_no_sim: SessionState, work_dir: Path
):
    """The log beside LTspice 26's raw is a later run's that wrote no results
    file, under the raw's name: the log of the run that wrote the raw is not
    there to put beside it, so no reply says to put it there. Each says the
    later run's log replaced it and that how the raw's run ended is not
    known. A log whose run names another deck still says where to put the
    raw's own."""
    raw = _stage(work_dir, LT26, "raw/rerun_refused")
    found = await _read(state_no_sim, raw, "V(out)")
    for route in _ROUTES:
        entry = _another_run(found[route])
        assert "put this run's log beside" not in entry["detail"], (route, entry)
        assert "it replaced the log of the run that wrote the raw" in entry["detail"], route
        assert entry["detail"].endswith(
            ": how the run that wrote the raw ended is not known."
        ), (route, entry)
    summary = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw)}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    said = json.dumps(summary)
    assert "beside the raw" not in said, said
    assert "how the run that wrote the raw ended is not known" in said, said
    other = _stage(work_dir, XVII, "raw/rerun_refused")
    for route, observations in (await _read(state_no_sim, other, "V(out)")).items():
        entry = _another_run(observations)
        assert entry["detail"].endswith(
            ": put this run's log beside the raw, under the raw's name."
        ), (route, entry)


def _texts(value: Any) -> list[str]:
    """Every string a reply carries, wherever it lies."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _texts(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _texts(item)]
    return []


@pytest.mark.parametrize(
    ("build", "facts"),
    [
        (LT26, "it is the log of a later run that LTspice refused before it solved anything"),
        (XVII, "the raw names '* an rc transient that runs whole'"),
    ],
)
async def test_every_text_that_says_why_a_log_is_another_runs_says_it_true_and_once(
    state_no_sim: SessionState, work_dir: Path, build: str, facts: str
):
    """Every route that reads the recorded rerun's raw beside its log says why
    the log is another run's in the one wording (``LogPairing``), so no
    clause is false for the reason: LTspice 26's two runs name the same deck,
    so no text says the names differ, and none asks for a log that a later
    run replaced. No text says twice that the log is another run's."""
    raw = _stage(work_dir, build, "raw/rerun_refused")
    source = [{"path": str(raw)}]
    replies: dict[str, Any] = {
        metric: await dispatched(
            state_no_sim,
            "analyze_results",
            sources=source,
            recipes=[{"key": "k", "metric": metric}],
        )
        for metric in ("measurements", "summary")
    }
    replies.update(await _read(state_no_sim, raw, "V(out)"))
    said = [(route, text) for route, reply in replies.items() for text in _texts(reply)]
    why = [(route, text) for route, text in said if facts in text]
    assert {route for route, _ in why} >= {"measurements", "summary", *_ROUTES}, why
    for route, text in said:
        assert text.count("another run") <= 1, (route, text)
        if build == LT26:
            for false in ("name different", "names differ", "names another run", "beside the raw"):
                assert false not in text, (route, text)


@pytest.mark.parametrize("reason", ["names_differ", "log_run_wrote_no_results"])
def test_the_step_texts_of_a_raw_beside_another_runs_log_say_why_in_the_one_wording(
    reason: str,
):
    """Not recorded for a stepped run: the texts of a stepped plot beside
    another run's log take why, and the way on, from the pairing, and say
    them as two facts: the way on is a sentence of its own, never read as the
    cause of the clause before it."""
    from ltspice_mcp.lib.decoded_raw import unresolved_steps_reason
    from ltspice_mcp.lib.log_pairing import LogPairing

    pairing = LogPairing("other_run", reason, raw_names="a", log_names="b")  # type: ignore[arg-type]
    text = unresolved_steps_reason(None, other_run=pairing)
    assert f"({pairing.other_run_facts()})" in text
    way_on = pairing.other_run_way_on()
    assert text.endswith(f"inventory only. {way_on[0].upper()}{way_on[1:]}"), text
    assert f": {way_on}" not in text, text
    assert text.count("another run") == 1


async def test_xvii_s_refused_rerun_s_log_names_another_run(
    state_no_sim: SessionState, work_dir: Path
):
    """The recorder changed the deck's first line, which XVII names both
    runs by: the names differ."""
    raw = _stage(work_dir, XVII, "raw/rerun_refused")
    found = await _read(state_no_sim, raw, "V(out)")
    for route in _ROUTES:
        entry = _another_run(found[route])
        assert entry["evidence"]["reason"] == "names_differ", (route, entry)
        assert _ended_as(found[route]) == ("run_end_unknown", "log_of_another_run"), route


async def test_xvii_s_refused_rerun_under_the_same_first_line_built_not_recorded_is_another_runs(
    state_no_sim: SessionState, work_dir: Path
):
    """Built from the recorded files, not recorded: the refused run's log
    with its ``Circuit:`` line set to the raw's title, as a rerun of the same
    deck with a model changed would leave it. The names agree; the log holds
    a ``Fatal Error:`` refusal, which no recorded XVII run that wrote a
    results file has, so it is another run's."""
    raw = _stage(work_dir, XVII, "raw/rerun_refused")
    log = raw.with_suffix(".log")
    title = rec.header_fields(XVII, "raw/rerun_refused")["Title"][0]
    text = log.read_bytes()
    codec = "utf-16-le" if text[1:2] == b"\x00" else "cp1252"
    lines = text.decode(codec).splitlines(keepends=True)
    lines = [f"Circuit: {title}\r\n" if line.startswith("Circuit:") else line for line in lines]
    log.write_bytes("".join(lines).encode(codec))
    found = await _read(state_no_sim, raw, "V(out)")
    for route in _ROUTES:
        entry = _another_run(found[route])
        assert entry["evidence"]["reason"] == "log_run_wrote_no_results", (route, entry)
        assert _ended_as(found[route]) == ("run_end_unknown", "log_of_another_run"), route
