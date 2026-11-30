"""A log beside a results file is read as the raw's only when it names the same run.

A ``.raw`` read by path is paired with the ``.log`` of its name. Every fact
read from that log (the values of a stepped plot's steps, measurements,
conditions, errors, the build) is the raw's only if both come from one run.
Each file names its run: the raw's first plot after ``Title:``, the log after
``Circuit:`` (LTspice 26 the deck's path, LTspice XVII and ngspice the deck's
first line; recorded: ``raw/step_tran`` and ``raw/step_temp`` on both builds).
``log_pairing.pair_log`` decides, and every route reads its answer.

The pairs here are recordings copied side by side under one name, as a user
leaves them: the raw of one run with the log of another.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ltspice_simulator import LTspice

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import services, wsl
from ltspice_mcp.lib.log_pairing import PREFIX_AGREES_FROM, pair_log
from ltspice_mcp.lib.parser_capture import CapturedInputs, parser_cache_key
from ltspice_mcp.lib.parser_worker import parse_request
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import SyncApi, dispatched, stand_in_program, terminal_experiment

_V_OUT_AT_500U = [0.9934709072113037, 0.9187664985656738, 0.7147939801216125]
"""V(out) at 500 us in each of the three steps of LTspice 26's ``raw/step_tran``
(the raw's own samples, read with its own log)."""

_STEP_TRAN_26 = r"C:\recording\step_tran.cir"
_STEP_TEMP_26 = r"C:\recording\step_temp.cir"


def _stage(work_dir: Path, raw: tuple[str, str], log: tuple[str, str]) -> Path:
    """``x.raw`` holding the recording ``raw`` names and ``x.log`` the one
    ``log`` names, side by side in ``work_dir``."""
    target = work_dir / "x.raw"
    shutil.copyfile(rec.recorded(*raw), target)
    shutil.copyfile(rec.recorded(*log), target.with_suffix(".log"))
    return target


def _codes(reply: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A reply's observations by code."""
    return {o["code"]: o for o in reply.get("observations", [])}


def _off(config: ServerConfig) -> SessionState:
    return SessionState.create(dataclasses.replace(config, check_log_pairing=False), available={})


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------

_LONG = "D:\\designs\\shared\\archive\\projects\\filters\\second_order\\variants\\"


@pytest.mark.parametrize(
    ("raw_title", "circuit", "status"),
    [
        # Paths past the prefix length that differ only in the file name.
        (_LONG + "amp_v1.cir", _LONG + "amp_v2.cir", "other_run"),
        # One side cut a long title short: a whole prefix of 66 characters.
        ("a" * 4 + "b" * 66, "a" * 4 + "b" * 62, "agrees"),
        # The first 64 characters shared, then different.
        ("x" * 64 + "first deck", "x" * 64 + "second deck", "other_run"),
        # One side a prefix of the other, but shorter than the prefix length.
        ("* rc filter", "* rc filter with a load", "other_run"),
        # Case, runs of spaces and surrounding space are not a difference.
        ("*  RC   Filter ", "* rc filter", "agrees"),
    ],
)
def test_two_names_agree_when_equal_or_one_is_a_long_whole_prefix(
    raw_title: str, circuit: str, status: str
):
    assert len("a" * 4 + "b" * 62) >= PREFIX_AGREES_FROM
    assert pair_log(raw_title, "ltspice", f"Circuit: {circuit}\n", enabled=True).status == status


@pytest.mark.parametrize(
    ("raw_title", "log_text", "reason"),
    [
        ("", "Circuit: * rc filter\n", "raw_names_no_run"),
        (None, "Circuit: * rc filter\n", "raw_names_no_run"),
        ("* ?", "Circuit: * rc filter\n", "raw_names_no_run"),
        ("* 低通滤波器", "Circuit: * rc filter\n", "raw_names_no_run"),
        ("* rc filter", "Circuit: * 低通滤波器\n", "log_names_no_run"),
        ("* rc filter", "Circuit:\n", "log_names_no_run"),
        ("* rc filter", "LTspice 26.1.1 for Windows\n", "log_names_no_run"),
    ],
)
def test_a_side_that_names_too_little_is_not_checked(
    raw_title: str | None, log_text: str, reason: str
):
    """Fewer than three letters or digits name no run: the pairing is not
    checked, rather than called the same run or another."""
    pairing = pair_log(raw_title, "ltspice", log_text, enabled=True)
    assert (pairing.status, pairing.reason) == ("not_checked", reason)


def test_known_miss_titles_that_differ_only_outside_printable_ascii_agree():
    """A known miss, stated in the guide: a codec may write a non-ASCII
    character as ``?`` or drop it, so such characters are not compared."""
    pairing = pair_log("* filtre à 3 kHz", "ltspice", "Circuit: * filtre é 3 kHz\n", enabled=True)
    assert pairing.status == "agrees"


def test_a_log_that_names_several_runs_agrees_with_any_of_them():
    """A log that holds more than one ``Circuit:`` line agrees with a raw that
    any of them names, and otherwise names the first it gives."""
    log = "Circuit: * first deck\nstuff\nCircuit: * second deck\n"
    assert pair_log("* second deck", "ltspice", log, enabled=True).status == "agrees"
    other = pair_log("* third deck", "ltspice", log, enabled=True)
    assert (other.status, other.log_names) == ("other_run", "* first deck")


def test_whether_the_log_is_checked_is_part_of_the_parse_cache_key():
    """A capture parsed with the check on and with it off are two answers, so
    the cache never gives one for the other."""
    captured = CapturedInputs(files=(), absent=())
    keys = {
        parser_cache_key(
            captured, dialect=None, producing_dialect=None, limits={}, check_log_pairing=check
        )
        for check in (True, False)
    }
    assert len(keys) == 2


def test_the_check_off_and_a_simulator_outside_the_check_are_not_checked():
    names = ("* rc filter", "Circuit: * another deck\n")
    off = pair_log(*names[:1], "ltspice", names[1], enabled=False)
    qspice = pair_log(*names[:1], "qspice", names[1], enabled=True)
    assert (off.status, off.reason) == ("not_checked", "check_off")
    assert (qspice.status, qspice.reason) == ("not_checked", "simulator_not_covered")


# --------------------------------------------------------------------------
# A stepped raw beside another run's log
# --------------------------------------------------------------------------


async def _all_steps(state: SessionState, raw: Path) -> dict[str, Any]:
    return await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": 5e-4}],
        all_steps=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_stepped_raw_beside_another_runs_log_takes_no_step_values_from_it(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``raw/step_tran`` (three steps of r) beside the log of ``raw/step_temp``
    (three steps of temp): the steps were given temp = -40, 27 and 125. Each
    step keeps its values from the raw, with no step values, and the reply
    says whose log it is."""
    own = await _all_steps(state_no_sim, _stage(work_dir, (build, "raw/step_tran.raw"), (build, "raw/step_tran.log")))
    raw = _stage(work_dir, (build, "raw/step_tran.raw"), (build, "raw/step_temp.log"))
    reply = await _all_steps(state_no_sim, raw)

    rows = reply["results"]["v"]["values"]
    assert [row["step_index"] for row in rows] == [0, 1, 2]
    assert all("step_values" not in row for row in rows), rows
    values = [row["value"]["value"] for row in rows]
    assert values == [row["value"]["value"] for row in own["results"]["v"]["values"]]
    if build == "ltspice26":
        assert values == _V_OUT_AT_500U
    evidence = _codes(reply)["log_of_another_run"]["evidence"]
    assert evidence["log"] == "x.log"
    if build == "ltspice26":
        assert (evidence["raw_names"], evidence["log_names"]) == (_STEP_TRAN_26, _STEP_TEMP_26)
    else:
        assert evidence["raw_names"] != evidence["log_names"]


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [{"axis": "temp", "value": 27}, {"axis": "r", "value": 2000}])
async def test_a_step_named_by_value_is_refused_when_its_log_is_another_runs(
    step: dict[str, Any], state_no_sim: SessionState, work_dir: Path
):
    """By the wrong log's axis (temp) or the raw's own (r): no step carries a
    value, so neither names one. The refusal names both runs and the fix, on
    both routes that take a step by value."""
    raw = _stage(work_dir, ("ltspice26", "raw/step_tran.raw"), ("ltspice26", "raw/step_temp.log"))
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": 5e-4}],
        step=step,
    )
    assert reply["outcome"] == "failed", reply
    [failure] = reply["failures"]
    message = failure["message"]
    assert message.startswith(f"No step can be named by {step['axis']} = ")
    assert "step_tran.cir" in message and "step_temp.cir" in message
    assert "Put this run's log beside the raw" in message and "all_steps" in message

    plotted = await dispatched(
        state_no_sim, "plot_waveform", path=str(raw), signals=["V(out)"], step=step
    )
    text = json.dumps(plotted)
    assert "No step can be named by" in text and "step_temp.cir" in text, plotted


@pytest.mark.asyncio
async def test_inspect_results_says_the_log_is_another_runs(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage(work_dir, ("ltspice26", "raw/step_tran.raw"), ("ltspice26", "raw/step_temp.log"))
    reply = await dispatched(
        state_no_sim, "inspect", queries=[{"kind": "results", "view": "signals", "path": str(raw)}]
    )
    [result] = reply["results"]
    evidence = _codes(result["data"])["log_of_another_run"]["evidence"]
    assert (evidence["raw_names"], evidence["log_names"]) == (_STEP_TRAN_26, _STEP_TEMP_26)


def _without_last_step_row(work_dir: Path) -> Path:
    """``raw/step_tran`` beside its own LTspice 26 log with the last ``.step``
    row taken out: the same run, whose log gives one step fewer than the raw."""
    folder = work_dir / "short"
    folder.mkdir()
    raw = folder / "x.raw"
    shutil.copyfile(rec.recorded("ltspice26", "raw/step_tran.raw"), raw)
    text = rec.recorded("ltspice26", "raw/step_tran.log").read_bytes()
    assert text.count(b".step r=4000") == 1
    raw.with_suffix(".log").write_bytes(text.replace(b".step r=4000\r\n", b"").replace(b".step r=4000\n", b""))
    return raw


@pytest.mark.asyncio
async def test_the_api_gives_steps_without_values_as_for_a_log_short_of_a_step(
    state_no_sim: SessionState, work_dir: Path
):
    """``load_raw`` gives the steps of a raw beside another run's log as it
    gives those of its own log short of a step: three, without values."""
    api = SyncApi(state_no_sim)
    short = await asyncio.to_thread(api.load_raw, _without_last_step_row(work_dir))
    raw = _stage(work_dir, ("ltspice26", "raw/step_tran.raw"), ("ltspice26", "raw/step_temp.log"))
    other = await asyncio.to_thread(api.load_raw, raw)
    assert len(other.steps) == 3
    assert other.steps == short.steps
    assert "log_of_another_run" in {o["code"] for o in other.observations}


def test_a_log_short_of_a_step_is_still_a_count_mismatch(tmp_path: Path):
    """The guard: a raw's own log that lists one step fewer agrees with the
    raw, so its steps are a count mismatch as before, not another run's."""
    raw = _without_last_step_row(tmp_path)
    decoded = rec.decode_file(raw, tmp_path, log=raw.with_suffix(".log"))
    assert decoded.logs.pairing.status == "agrees"
    assert decoded.raw.descriptor.step_status == "mismatch"


@pytest.mark.asyncio
async def test_a_stepped_raw_beside_another_stepped_runs_log_of_a_decade_grid(
    state_no_sim: SessionState, work_dir: Path
):
    """``raw/step_tran`` beside the log of a run that stepped a parameter over
    a decade grid: no step values, and no measurement of that run."""
    raw = _stage(
        work_dir, ("ltspice26", "raw/step_tran.raw"), ("ltspice26", "raw/step_grid_decade_param.log")
    )
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": "run"}],
        recipes=[
            {"key": "v", "metric": "value", "expr": "V(out)", "at": 5e-4},
            {"key": "m", "metric": "measurements"},
        ],
        all_steps=True,
    )
    rows = reply["results"]["v"]["values"]
    assert [row["value"]["value"] for row in rows] == _V_OUT_AT_500U
    assert all("step_values" not in row for row in rows)
    assert "log_of_another_run" in _codes(reply)
    assert "values" not in reply["results"]["m"]
    [failure] = reply["failures"]
    assert failure["message"].startswith("The run's measurements were not read (log_of_another_run)")
    assert "step_grid_decade_param.cir" in failure["message"]


# --------------------------------------------------------------------------
# A stepped .op raw beside another run's measurements
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_stepped_op_keeps_its_steps_and_gives_no_measurement_of_another_run(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``raw/step_op`` (v = 1, 2, 3) beside the log of
    ``log/meas_grid_op_step_find`` (a stepped .op of two steps): the raw's
    three steps keep their values, and that run's measurements are not given
    as this one's: not LTspice 26's value printed once for two steps, not
    XVII's failed ``param_v``."""
    raw = _stage(work_dir, (build, "raw/step_op.raw"), (build, "log/meas_grid_op_step_find.log"))
    arguments = {
        "sources": [{"path": str(raw), "label": "run"}],
        "recipes": [{"key": "s", "metric": "summary"}],
        "all_steps": True,
    }
    api = SyncApi(state_no_sim)
    replies = {
        "tool": await dispatched(state_no_sim, "analyze_results", **arguments),
        "api": await asyncio.to_thread(lambda: api.analyze_results(**arguments)),
    }
    for route, reply in replies.items():
        rows = reply["results"]["s"]["values"]
        assert [row["step_values"] for row in rows] == [{"v": 1.0}, {"v": 2.0}, {"v": 3.0}], route
        assert {row["value"]["step_count"] for row in rows} == {3}, route
        codes = _codes(reply)
        assert codes["measurements_not_read"]["evidence"]["reason"] == "log_of_another_run"
        assert "log_of_another_run" in codes
        assert {row["value"]["diagnostics_coverage"] for row in rows} == {
            "log_of_another_run"
        }, route
        text = json.dumps(reply)
        assert "printed_once" not in text and "param_v" not in text, (route, text)

    steps = await asyncio.to_thread(api.load_raw, raw)
    assert [step.get("v") for step in steps.steps] == [1.0, 2.0, 3.0]


@pytest.mark.asyncio
async def test_a_log_read_alone_gives_its_measurements_whatever_lies_beside_it(
    state_no_sim: SessionState, work_dir: Path
):
    """The guard: a log read on its own is read as before, with nothing said
    about a pairing, though another run's raw lies beside it."""
    api = SyncApi(state_no_sim)
    alone = work_dir / "alone"
    alone.mkdir()
    shutil.copyfile(rec.recorded("ltspice26", "log/meas_grid_op_step_find.log"), alone / "x.log")
    expected = await asyncio.to_thread(api.measurements, alone / "x.log")
    raw = _stage(work_dir, ("ltspice26", "raw/step_op.raw"), ("ltspice26", "log/meas_grid_op_step_find.log"))
    beside = await asyncio.to_thread(api.measurements, raw.with_suffix(".log"))
    assert dict(beside) == dict(expected)
    assert dict(beside)["measurements"]["find_v"]["printed_once"]["step_count"] == 2
    assert not {o["code"] for o in beside.observations} & {"log_of_another_run", "log_pairing_not_checked"}


# --------------------------------------------------------------------------
# Every recorded pair
# --------------------------------------------------------------------------

#: The recorded raws whose first plot names no run (an empty title, or ``* t``).
_RAW_NAMES_NO_RUN = {
    "ltspice26:deck/element_grid_nothing_i",
    "ltspice26:deck/relative_wavefile_cwd_only",
    "ltspice26:export/hier_top_run",
    "ltspice26:log/cond_grid_step_source_loop",
    "ltspice26:log/err_inductor_loop",
    "ltspice26:log/err_source_loop",
    "ltspice26:log/err_zero_resistance",
    "ltspice17:raw/layout_grid_dc_one_model",
    "ltspice17:raw/layout_grid_dc_one_param",
    "ltspice17:raw/layout_grid_dc_one_source",
    "ltspice17:raw/layout_grid_dc_one_temp",
    "ltspice17:deck/byte_85_in_comment",
    "ltspice17:deck/bytes_in_node_names",
}


def _recorded_pairs() -> list[tuple[str, str, Path, Path]]:
    pairs = []
    for build in rec.BUILDS:
        root = rec.FIXTURES / build
        for raw in sorted(root.rglob("*.raw")):
            name = raw.relative_to(root).as_posix()[: -len(".raw")]
            log = root / f"{name}.log"
            if not log.is_file():
                log = root / f"{name.partition('.')[0]}.log"
            if log.is_file():
                pairs.append((build, name, raw, log))
    return pairs


def _decoded_logs(raw: Path, log: Path, *, check: bool) -> dict[str, Any]:
    request = rec.parser_request(raw, log)
    request["op"] = "load_logs"
    request["check_log_pairing"] = check
    directory = Path(tempfile.mkdtemp(dir=_decoded_logs.scratch))  # type: ignore[attr-defined]
    parse_request(request, directory)
    return json.loads((directory / "result.json").read_bytes())


def test_every_recorded_raw_agrees_with_its_own_log_and_reads_as_before(tmp_path: Path):
    """Every recorded raw with the log LTspice wrote beside it, on both builds:
    none is called another run's, the only ones not checked are the raws that
    name no run, and what is read from each log is what is read with the check
    off. Includes the titles with bytes outside cp1252 or a UTF-8 BOM, the
    second raw of a ``.fra`` run and a killed run."""
    _decoded_logs.scratch = tmp_path  # type: ignore[attr-defined]
    statuses: dict[str, str] = {}
    for build, name, raw, log in _recorded_pairs():
        on = _decoded_logs(raw, log, check=True)
        off = _decoded_logs(raw, log, check=False)
        pairing = on["logs"].pop("log_pairing")
        assert off["logs"].pop("log_pairing") == {"status": "not_checked", "reason": "check_off"}
        on.pop("cache_key")
        off.pop("cache_key")
        assert on == off, f"{build}:{name}"
        statuses[f"{build}:{name}"] = pairing["status"] + "/" + pairing.get("reason", "")

    assert len(statuses) > 700
    assert {key for key, status in statuses.items() if status != "agrees/"} == _RAW_NAMES_NO_RUN
    assert {statuses[key] for key in _RAW_NAMES_NO_RUN} == {"not_checked/raw_names_no_run"}
    for key in (
        "ltspice17:deck/bytes_outside_cp1252",
        "ltspice17:deck/micro_utf8_bom",
        "ltspice17:deck/number_grid_utf8_bom",
        "ltspice26:raw/fra_step.fra_1",
        "ltspice17:raw/layout_grid_tran_model.op",
        "ltspice26:raw/tran_killed",
        "ltspice17:raw/tran_killed",
    ):
        assert statuses[key] == "agrees/", key


# --------------------------------------------------------------------------
# A raw that names no run
# --------------------------------------------------------------------------


class _Recorded(LTspice):
    """An LTspice whose every run leaves the recording ``_CASE`` names."""

    spice_exe = []  # noqa: RUF012 - spicelib declares it unannotated
    _CASE: tuple[str, str] = ("", "")

    @classmethod
    def run(cls, netlist_file, cmd_line_switches=None, timeout=None, stdout=None,
            stderr=None, cwd=None, exe_log=False) -> int:
        netlist = Path(netlist_file)
        shutil.copy(rec.recorded(cls._CASE[0], f"{cls._CASE[1]}.log"), netlist.with_suffix(".log"))
        shutil.copy(rec.recorded(cls._CASE[0], f"{cls._CASE[1]}.raw"), netlist.with_suffix(".raw"))
        return 0

    @classmethod
    def valid_switch(cls, switch: str, path: str = "") -> list:
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", [("ltspice26", "log/err_source_loop"), ("ltspice17", "raw/layout_grid_dc_one_param")]
)
async def test_a_raw_that_names_no_run_says_its_log_was_not_checked_by_path_only(
    case: tuple[str, str], work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """By path, a raw whose title names no run says its log was not checked;
    a job's own files were written together, so its read says nothing."""
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    program = stand_in_program(work_dir / "sim" / "ltspice-wrapper", b"#!/bin/sh\nexec x.exe")
    simulator = type("LTspice", (_Recorded,), {"spice_exe": [str(program)], "_CASE": case})
    config = ServerConfig(working_dir=work_dir, allowed_paths=[work_dir], simulator="ltspice")
    state = SessionState.create(config, available={"ltspice": simulator})

    raw = _stage(work_dir, (case[0], f"{case[1]}.raw"), (case[0], f"{case[1]}.log"))
    summary = [{"key": "s", "metric": "summary"}]
    by_path = await dispatched(
        state, "analyze_results", sources=[{"path": str(raw), "label": "run"}], recipes=summary
    )
    assert _codes(by_path)["log_pairing_not_checked"]["evidence"] == {
        "log": "x.log", "reason": "raw_names_no_run"
    }

    deck = work_dir / "deck.cir"
    shutil.copyfile(rec.INPUTS / f"{case[1]}.cir", deck)
    receipt = await terminal_experiment(
        state,
        {"request_id": "own", "circuits": [{"path": str(deck), "id": "dut"}],
         "execution": {"wait_s": 30}, "lint": "off"},
    )
    by_job = await dispatched(
        state, "analyze_results", sources=[{"job_id": receipt["job_id"], "label": "run"}],
        recipes=summary,
    )
    assert "results" in by_job, by_job
    assert "log_pairing_not_checked" not in _codes(by_job)
    assert "log_of_another_run" not in _codes(by_job)


# --------------------------------------------------------------------------
# The build, and the check turned off
# --------------------------------------------------------------------------


def test_the_build_of_a_raw_beside_another_runs_log_is_the_raws(tmp_path: Path):
    """LTspice XVII's ``raw/step_tran`` beside LTspice 26's ``raw/step_tran``
    log: the log's first line names LTspice 26, but it is another run's log
    (XVII names the deck's first line, 26 its path), so the build is the one
    the raw's ``Command:`` names, and no build is read from the log's banner."""
    raw = _stage(tmp_path, ("ltspice17", "raw/step_tran.raw"), ("ltspice26", "raw/step_tran.log"))
    decoded = rec.decode_file(raw, tmp_path, log=raw.with_suffix(".log"))
    assert decoded.logs.pairing.status == "other_run"
    source = services.AnalysisSource(
        raw=raw, log=raw.with_suffix(".log"), netlist=None, dialect=None, identity=None,
        trusted_job_artifact=False,
    )
    build = services.source_reported_build(source, decoded.logs)
    assert build is not None and "XVII" in build and "26.1.1" not in build
    assert services.source_reported_build(source, decoded.logs, banner_only=True) is None


def test_ltspice26s_raw_beside_xviis_log_of_the_same_deck_is_another_run(tmp_path: Path):
    """The same deck run by both builds: LTspice 26's raw names the deck's
    path, XVII's log its first line, so the two files are not one run."""
    raw = _stage(tmp_path, ("ltspice26", "raw/step_tran.raw"), ("ltspice17", "raw/step_tran.log"))
    decoded = rec.decode_file(raw, tmp_path, log=raw.with_suffix(".log"))
    assert decoded.logs.pairing.other_run == (
        _STEP_TRAN_26, "* rc step response over three resistances"
    )


@pytest.mark.asyncio
async def test_with_the_check_off_another_runs_log_is_read_as_the_raws(
    config: ServerConfig, work_dir: Path
):
    """``check_log_pairing = false``: the steps take the other run's values as
    they did before the check, and the reply says the pairing was not checked;
    a plot of an unstepped raw, which takes nothing from its log, says nothing."""
    state = _off(config)
    raw = _stage(work_dir, ("ltspice26", "raw/step_tran.raw"), ("ltspice26", "raw/step_temp.log"))
    reply = await _all_steps(state, raw)
    rows = reply["results"]["v"]["values"]
    assert [row["step_values"] for row in rows] == [{"temp": -40.0}, {"temp": 27.0}, {"temp": 125.0}]
    assert [row["value"]["value"] for row in rows] == _V_OUT_AT_500U
    assert _codes(reply)["log_pairing_not_checked"]["evidence"] == {
        "log": "x.log", "reason": "check_off"
    }
    assert "log_of_another_run" not in _codes(reply)

    flat = work_dir / "flat"
    flat.mkdir()
    unstepped = _stage(flat, ("ltspice26", "raw/ac.raw"), ("ltspice26", "raw/step_temp.log"))
    plotted = await dispatched(state, "plot_waveform", path=str(unstepped), signals=["V(out)"])
    assert not {"log_pairing_not_checked", "log_of_another_run"} & set(_codes(plotted)), plotted


# --------------------------------------------------------------------------
# ngspice, live, and a simulator the check does not cover
# --------------------------------------------------------------------------

_NON_ASCII_DECK = "* café réseau diviseur\nV1 a 0 1\nR1 a out 1k\nR2 out 0 3k\n.op\n.end\n"


def _ngspice_run(directory: Path) -> Path:
    """The raw and log ngspice writes for a deck whose title is not ASCII."""
    executable = shutil.which("ngspice")
    if executable is None:
        pytest.skip("ngspice is not on PATH")
    import subprocess

    from tests.conftest import LIVENESS_S

    directory.mkdir(parents=True)
    (directory / "x.cir").write_bytes(_NON_ASCII_DECK.encode("utf-8"))
    subprocess.run(
        [executable, "-b", "-n", "-r", "x.raw", "-o", "x.log", "x.cir"],
        cwd=directory, capture_output=True, timeout=LIVENESS_S, check=False,
    )
    assert (directory / "x.raw").is_file() and (directory / "x.log").is_file()
    return directory / "x.raw"


def test_an_ngspice_run_agrees_with_its_log_and_not_with_an_ltspice_one(tmp_path: Path):
    raw = _ngspice_run(tmp_path / "own")
    own = rec.decode_file(raw, tmp_path / "a", producing="ngspice", log=raw.with_suffix(".log"))
    assert own.logs.pairing.status == "agrees"

    shutil.copyfile(rec.recorded("ltspice26", "raw/step_tran.log"), raw.with_suffix(".log"))
    other = rec.decode_file(raw, tmp_path / "b", producing="ngspice", log=raw.with_suffix(".log"))
    assert other.logs.pairing.status == "other_run"
    assert other.logs.pairing.log_names == _STEP_TRAN_26


def test_a_qspice_raw_is_not_checked(tmp_path: Path):
    """QSPICE's files are not recorded, so whether its log names its run is
    not known: the pairing is not checked, and says why."""
    raw = tmp_path / "x.raw"
    raw.write_bytes(
        b"Title: * qspice deck\nDate: Tue Sep 29 19:37:23 2026\nPlotname: Operating Point\n"
        b"Flags: real\nNo. Variables: 2\nNo. Points: 1\nCommand: QSPICE64\nVariables:\n"
        b"\t0\tV(a)\tvoltage\n\t1\tV(b)\tvoltage\nValues:\n0\t1.0\n\t0.5\n"
    )
    raw.with_suffix(".log").write_text("Circuit: * another deck\n", encoding="ascii")
    decoded = rec.decode_file(raw, tmp_path, producing="qspice", log=raw.with_suffix(".log"))
    pairing = decoded.logs.pairing
    assert (pairing.status, pairing.reason) == ("not_checked", "simulator_not_covered")
