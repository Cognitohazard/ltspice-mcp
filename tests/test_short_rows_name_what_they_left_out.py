"""A default row names the blocks of its value it left out, and the reply names
the call that returns them.

``summary`` keeps a value's scalar fields in its default row, so a Fourier
table or the run's measurements were left out with nothing said. Each reply
here is read from a recording, the call its hint writes is parsed out and sent
as written, and the blocks it returns are compared with those a read of the
whole value gives. The recordings are ``deck/directive_fourier`` and
``raw/ac`` of LTspice 26 and XVII.
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._source_scan import modules, scopes
from tests.call_check import _arguments, calls_named, calls_refused
from tests.conftest import LIVENESS_S, SyncApi, dispatched, replaying_simulator
from tests.ltspice_recorder import INPUTS

SUMMARY = {"key": "s", "metric": "summary"}


@pytest.fixture
def config(config: ServerConfig) -> ServerConfig:
    """The runs here replay a recorded log, whose log names another run."""
    return dataclasses.replace(config, check_log_pairing=False)


def _written(reply: dict[str, Any]) -> dict[str, Any]:
    """The arguments of the call the reply's hint writes for the blocks."""
    (call,) = [c for c in calls_named(reply["hint"]) if "value." in c]
    assert calls_refused(call) == []
    assert "..." not in call
    return _arguments(call.partition("(")[2][:-1]).arguments


def _rows(reply: dict[str, Any], key: str = "s") -> list[dict[str, Any]]:
    entry = reply["results"][key]
    return entry["per_run"]["items"] if "per_run" in entry else entry["values"]


async def _run(state: SessionState, case: str, directory: Path, **extra: Any) -> dict[str, Any]:
    deck = directory / f"{Path(case).name}.cir"
    shutil.copyfile(INPUTS / f"{case}.cir", deck)
    reply = await dispatched(
        state,
        "run_experiments",
        request_id="left-out",
        circuits=[{"path": str(deck), "id": "dut"}],
        execution={"wait_s": LIVENESS_S},
        lint="off",
        **extra,
    )
    assert reply["status"] == "completed", reply
    return reply


# What each recording's summary holds beside its scalar fields. ``raw/ac`` has
# no bandwidth to give for the input trace its AC block reads, so that block
# holds nothing.
_HELD = {
    "deck/directive_fourier": ["fourier", "range", "signals"],
    "raw/ac": ["measurements", "range", "signals"],
}


@pytest.mark.parametrize("read", ["path", "job"])
@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case", _HELD)
async def test_a_summary_row_names_its_blocks_and_the_call_returns_them(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    build: str,
    case: str,
    read: str,
):
    raw = rec.stage_run(build, case, work_dir / "recorded")
    source: dict[str, Any] = {"path": str(raw)}
    if read == "job":
        replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
        source = {"job_id": (await _run(state_with_sim, case, work_dir))["job_id"]}
    request = {"sources": [source], "recipes": [SUMMARY]}
    reply = await dispatched(state_with_sim, "analyze_results", **request)

    (row,) = _rows(reply)
    assert sorted(row["blocks_left_out"]) == _HELD[case]
    assert not set(row["value"]) & set(row["blocks_left_out"])

    whole = await dispatched(
        state_with_sim, "analyze_results", **request, include={"fields": ["value"]}
    )
    (held,) = _rows(whole)
    (answered,) = _rows(await dispatched(state_with_sim, "analyze_results", **_written(reply)))
    assert {name: answered["value"][name] for name in row["blocks_left_out"]} == {
        name: held["value"][name] for name in row["blocks_left_out"]
    }
    if case == "deck/directive_fourier":
        (table,) = answered["value"]["fourier"]
        assert (table["signal"], table["harmonics"][0]["magnitude"]) == ("V(a)", 1.0)


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case", _HELD)
def test_the_python_api_names_the_same_blocks_and_takes_the_same_call(
    state_no_sim: SessionState, work_dir: Path, build: str, case: str
):
    raw = rec.stage_run(build, case, work_dir / "recorded")
    api = SyncApi(state_no_sim)
    reply = api.analyze_results(sources=[{"path": str(raw)}], recipes=[SUMMARY])
    (row,) = _rows(reply)
    assert sorted(row["blocks_left_out"]) == _HELD[case]
    (answered,) = _rows(api.analyze_results(**_written(reply)))
    assert sorted(answered["value"]) == _HELD[case]


async def test_an_analysis_attached_to_a_run_names_the_blocks_too(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The receipt's analysis is rendered from the job's record, not by the
    call that made it, and its two rows need the fields that tell them apart."""
    raw = rec.stage_run("ltspice26", "deck/directive_fourier", work_dir / "recorded")
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    receipt = await _run(
        state_with_sim,
        "deck/directive_fourier",
        work_dir,
        variations=[{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
        analyze={"recipes": [SUMMARY]},
    )
    attached = receipt["analysis"]["result"]
    named = [row["blocks_left_out"] for row in _rows(attached)]
    assert [sorted(names) for names in named] == [_HELD["deck/directive_fourier"]] * 2
    answered = _rows(await dispatched(state_with_sim, "analyze_results", **_written(attached)))
    assert [row["run_index"] for row in answered] == [0, 1]
    assert all(row["value"]["fourier"][0]["signal"] == "V(a)" for row in answered)


async def test_only_the_recipes_that_left_a_block_out_are_asked_again(
    state_no_sim: SessionState, work_dir: Path
):
    """``measurements`` leaves its ``stats`` out where ``measured`` holds the
    numbers; an operating point and a waveform leave nothing out; a recipe
    whose value has only scalar fields has nothing to leave out."""
    ac = rec.stage_run("ltspice26", "raw/ac", work_dir / "ac")
    bias = rec.stage_run("ltspice26", "raw/op", work_dir / "op")
    recipes = [
        {"key": "m", "metric": "measurements", "sources": ["ac"]},
        {"key": "o", "metric": "operating_point", "sources": ["bias"]},
        {"key": "w", "metric": "waveform", "signals": ["V(out)"], "sources": ["ac"]},
        {"key": "g", "metric": "value", "expr": "V(out)", "at": 1000, "sources": ["ac"]},
    ]
    sources = [{"path": str(ac), "label": "ac"}, {"path": str(bias), "label": "bias"}]
    reply = await dispatched(state_no_sim, "analyze_results", sources=sources, recipes=recipes)
    assert "failures" not in reply, reply["failures"]
    named = {key: _rows(reply, key)[0].get("blocks_left_out") for key in ("m", "o", "w", "g")}
    assert named.pop("m") == ["stats"]
    assert named == {"o": None, "w": None, "g": None}
    written = _written(reply)
    assert [recipe["key"] for recipe in written["recipes"]] == ["m"]
    answered = await dispatched(state_no_sim, "analyze_results", **written)
    assert _rows(answered, "m")[0]["value"]["stats"]["gain1k"]["mean"] == pytest.approx(
        0.7071067814
    )


async def test_a_projected_row_names_no_block_where_the_default_row_does(
    state_no_sim: SessionState, work_dir: Path
):
    raw = rec.stage_run("ltspice26", "deck/directive_fourier", work_dir)
    request = {"sources": [{"path": str(raw)}], "recipes": [SUMMARY]}
    default = await dispatched(state_no_sim, "analyze_results", **request)
    assert "fourier" in _rows(default)[0]["blocks_left_out"]
    projected = await dispatched(
        state_no_sim, "analyze_results", **request, include={"fields": ["value.point_count"]}
    )
    assert "blocks_left_out" not in _rows(projected)[0]
    assert "blocks_left_out" not in projected.get("hint", "")


async def test_a_call_too_long_for_a_hint_reads_the_first_row_and_says_so(
    state_no_sim: SessionState, work_dir: Path
):
    """Twenty results files written out in one call would fill the reply; the
    call reads the first, still as written, and the hint says how to read the
    others."""
    sources = []
    for index in range(20):
        raw = rec.stage_run("ltspice26", "deck/directive_fourier", work_dir / f"run_{index:02}")
        sources.append({"path": str(raw), "label": f"corner_{index:02}"})
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=sources,
        recipes=[{**SUMMARY, "sources": ["corner_03", "corner_04"]}],
    )
    written = _written(reply)
    assert written["sources"] == [sources[3]]
    assert "read the others the same way" in reply["hint"]
    (row,) = _rows(await dispatched(state_no_sim, "analyze_results", **written))
    assert row["value"]["fourier"]


async def test_a_read_of_every_step_gets_every_step_back(
    state_no_sim: SessionState, work_dir: Path
):
    """The call keeps the request's own selection: one row per step comes back
    as one row per step, each named."""
    raw = rec.stage_run("ltspice26", "raw/step_tran", work_dir)
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw)}],
        recipes=[SUMMARY],
        all_steps=True,
    )
    # A Python caller's call spells true as Python does.
    assert "all_steps=true" in reply["hint"] and "all_steps=True" in reply["hint"]
    steps = [row["step_index"] for row in _rows(reply)]
    assert len(steps) > 1
    answered = await dispatched(state_no_sim, "analyze_results", **_written(reply))
    assert [row["step_index"] for row in _rows(answered)] == steps
    assert all(row["value"]["signals"] for row in _rows(answered))


_BANDWIDTH_CALL = "Read them on 'V(out)', or another trace, with "


def _own_call_with_the_warnings_recipes(
    reply: dict[str, Any], request: dict[str, Any], said: str = _BANDWIDTH_CALL
) -> dict[str, Any]:
    """``request`` as the warning says to send it again: ``...`` is every
    argument the caller sent, and the recipes are the ones it writes."""
    (warning,) = [w for w in reply["results"]["s"]["warnings"] if said in w]
    call = warning.partition(said)[2].removesuffix(", or api.analyze_results in Python.")
    assert calls_refused(call) == []
    written = _arguments(call.partition("(")[2][:-1])
    assert written.elides_arguments and set(written.arguments) == {"recipes"}
    return {**request, **written.arguments}


@pytest.mark.parametrize("surface", ["tool", "python"])
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_the_warning_of_an_ac_summary_names_a_call_that_reads_another_trace(
    state_no_sim: SessionState, work_dir: Path, build: str, surface: str
):
    """The summary takes no signal, so the way to the bandwidth of another
    trace is the recipes the warning writes: 1 kHz for this RC low-pass, and
    no unity crossing, since its gain never reaches 0 dB."""
    raw = rec.stage_run(build, "raw/ac", work_dir)

    async def ask(request: dict[str, Any]) -> dict[str, Any]:
        if surface == "tool":
            return await dispatched(state_no_sim, "analyze_results", **request)
        api = SyncApi(state_no_sim)
        return await asyncio.to_thread(lambda: api.analyze_results(**request))

    request = {"sources": [{"path": str(raw)}], "recipes": [SUMMARY]}
    again = _own_call_with_the_warnings_recipes(await ask(request), request)
    reply = await ask(again)
    assert "failures" not in reply, reply["failures"]
    (crossing,) = _rows(reply, "bandwidth_3db")
    assert crossing["value"]["first_crossing_hz"] == pytest.approx(1000, rel=1e-3)
    (stability,) = _rows(reply, "unity_gain_freq")
    assert stability["value"]["stability"] == "no_unity_crossing"


async def test_an_ac_plot_with_no_node_voltage_names_a_call_on_a_trace_it_holds(
    state_no_sim: SessionState, work_dir: Path
):
    """The recorded text raw with its two node voltages renamed to currents:
    the summary has no trace to read a bandwidth on, and names the first."""
    raw = rec.stage_run("ltspice26", "raw/ac_as_text", work_dir)
    text = raw.read_bytes().decode("ascii")
    for voltage, current in (("V(in)\tvoltage", "I(L1)\t"), ("V(out)\tvoltage", "I(L2)\t")):
        assert text.count(voltage) == 1
        text = text.replace(voltage, f"{current}device_current")
    raw.write_bytes(text.encode("ascii"))
    request = {"sources": [{"path": str(raw)}], "recipes": [SUMMARY]}
    reply = await dispatched(state_no_sim, "analyze_results", **request)
    said = "Read them on 'I(L1)', or another trace, with "
    again = _own_call_with_the_warnings_recipes(reply, request, said)
    answered = await dispatched(state_no_sim, "analyze_results", **again)
    assert "failures" not in answered, answered["failures"]
    assert _rows(answered, "unity_gain_freq")[0]["value"]["signal"] == "I(L1)"


def test_one_function_says_what_a_short_row_left_out():
    """A second function that writes the field could name other blocks than
    the ones the row dropped."""

    def written(node: ast.AST) -> list[ast.expr | None]:
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            return [node.slice]
        return list(node.keys) if isinstance(node, ast.Dict) else []

    writers = {
        (module, scope)
        for module, tree in modules().items()
        for scope, nodes in scopes(tree)
        # A module's own dicts are its schemas.
        if scope != "<module>"
        for node in nodes
        for key in written(node)
        if (getattr(key, "id", None) or getattr(key, "value", None))
        in ("LEFT_OUT_KEY", "blocks_left_out")
    }
    assert writers == {("tools/analyze.py", "_lean_row")}
