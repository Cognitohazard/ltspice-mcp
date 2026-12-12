"""Which steps of a source a request reads under ``group_by``, and which
dimensions a source holds.

A ``group_by`` dimension that names a ``.step`` axis reads every step of each
source that holds the axis, on every route that answers an analysis: the
``analyze_results`` handler, the Python API and the analysis attached to
``run_experiments``, over a results file or a job, and for the waveform
recipes and the ``measurements`` recipe alike. The reply says so once
(``steps_read_for_group_by``). A dimension that a source the recipe read does
not hold is refused (``group_by_unknown``), naming the dimensions each source
holds. The runs are recordings under ``tests/fixtures/ltspice_recorded``:
``raw/step_tran`` steps ``r`` over 1k, 2k and 4k (``.step param r list 1k 2k
4k``) and measures ``vfinal`` at each step.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.lib.simulator_build import reported_build
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from tests import _ltspice_recorded as rec
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    fake_artifact_paths,
    replaying_simulator,
)

#: The step values ``raw/step_tran`` steps ``r`` over, as its deck writes them.
STEP_TRAN_R = [1000.0, 2000.0, 4000.0]

_STATS = {"key": "s", "metric": "signal_stats", "signal": "V(out)"}
_MEAS = {"key": "m", "metric": "measurements"}


def _codes(reply: dict[str, Any]) -> list[str]:
    return [observation["code"] for observation in reply.get("observations", [])]


def _note(reply: dict[str, Any], code: str) -> dict[str, Any]:
    (note,) = [o for o in reply.get("observations", []) if o["code"] == code]
    return note


def _groups(reply: dict[str, Any], key: str) -> list[tuple[dict[str, Any], int]]:
    assert reply.get("failures", []) == [], reply["failures"]
    return [(group["by"], group["count"]) for group in reply["results"][key]["groups"]]


def _stage(build: str, directory: Path) -> tuple[Path, Path]:
    """``raw/step_tran``'s raw with its log beside it, and its deck."""
    raw = rec.stage_run(build, "raw/step_tran", directory / build)
    deck = raw.with_suffix(".cir")
    deck.write_bytes((rec.INPUTS / "raw/step_tran.cir").read_bytes())
    return raw, deck


async def _handler(state: SessionState, **request: Any) -> dict[str, Any]:
    reply = (
        await handle_analyze_results(AnalyzeResultsInput.model_validate(request), state)
    ).structured_content
    assert reply is not None
    return reply


async def _python_api(state: SessionState, **request: Any) -> dict[str, Any]:
    return await asyncio.to_thread(SyncApi(state).analyze_results, **request)


async def _mcp(state: SessionState, **request: Any) -> dict[str, Any]:
    return await dispatched(state, "analyze_results", **request)


ROUTES = {"handler": _handler, "python_api": _python_api, "mcp": _mcp}


async def _job(state: SessionState, deck: Path, **experiment: Any) -> dict[str, Any]:
    """A job of ``deck`` whose every run hands back the staged recording."""
    receipt = await dispatched(
        state,
        "run_experiments",
        circuits=[{"path": str(deck), "id": "rc"}],
        execution={"wait_s": LIVENESS_S},
        **experiment,
    )
    assert receipt["status"] == "completed", receipt
    return receipt


async def _attached(state: SessionState, deck: Path, **experiment: Any) -> dict[str, Any]:
    """The analysis attached to a job of ``deck``, as its receipt carries it."""
    receipt = await _job(state, deck, **experiment)
    analysis = receipt["analysis"]
    assert analysis["status"] == "completed", analysis
    return analysis["result"]


_TWO_CASES = [{"kind": "assign", "assign": {"C1": ["100n", "220n"]}}]


# --------------------------------------------------------------------------
# A step axis in group_by reads every step of the source
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("route", sorted(ROUTES))
async def test_group_by_a_step_axis_reads_every_step_of_a_results_file(
    build: str, route: str, state_no_sim: SessionState, work_dir: Path
):
    """Before, the request read step 0 only: one group ``{r: 1000}`` and a
    ``first_step_read`` note. Every step of the file is one group each."""
    raw, _deck = _stage(build, work_dir)
    reply = await ROUTES[route](
        state_no_sim,
        sources=[{"path": str(raw), "label": "dut"}],
        recipes=[_STATS],
        group_by=["r"],
    )
    assert _groups(reply, "s") == [({"r": value}, 1) for value in STEP_TRAN_R]
    assert "first_step_read" not in _codes(reply)
    note = _note(reply, "steps_read_for_group_by")
    assert note["kind"] == "coverage"
    assert note["evidence"] == {"dimensions": ["r"], "step_counts": {"dut": 3}}
    assert note["detail"] == (
        "group_by r names a .step axis, so every step of each source holding it "
        "was read (steps per source: dut 3)."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_group_by_a_step_axis_reads_every_step_in_the_attached_analysis(
    build: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    raw, deck = _stage(build, work_dir)
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    result = await _attached(
        state_with_sim, deck, analyze={"recipes": [_STATS], "group_by": ["r"]}
    )
    assert _groups(result, "s") == [({"r": value}, 1) for value in STEP_TRAN_R]
    assert "first_step_read" not in _codes(result)
    assert _note(result, "steps_read_for_group_by")["evidence"]["dimensions"] == ["r"]


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_group_by_an_assignment_and_a_step_axis_gives_a_group_per_pair_on_every_route(
    build: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A job of two cases (C1 assigned) of a run of three steps. Before, the
    two groups were both at r = 1000, the first step."""
    raw, deck = _stage(build, work_dir)
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    analyze = {"recipes": [_STATS], "group_by": ["C1", "r"]}
    expected = [({"C1": c1, "r": r}, 1) for c1 in ("100n", "220n") for r in STEP_TRAN_R]

    receipt = await _job(state_with_sim, deck, variations=_TWO_CASES, analyze=analyze)
    assert _groups(receipt["analysis"]["result"], "s") == expected
    request = {"sources": [{"job_id": receipt["job_id"], "label": "sweep"}], **analyze}
    for route in ROUTES.values():
        reply = await route(state_with_sim, **request)
        assert _groups(reply, "s") == expected
        note = _note(reply, "steps_read_for_group_by")
        assert note["evidence"] == {"dimensions": ["r"], "step_counts": {"sweep": 3}}
    # An assignment alone still reads the first step: two groups of one row.
    reply = await _handler(state_with_sim, **{**request, "group_by": ["C1"]})
    assert _groups(reply, "s") == [({"C1": "100n"}, 1), ({"C1": "220n"}, 1)]
    assert "steps_read_for_group_by" not in _codes(reply)
    assert _note(reply, "first_step_read")["evidence"]["step_counts"] == {"sweep": 3}


@pytest.mark.asyncio
async def test_the_step_read_note_names_three_sources_and_counts_every_one(
    state_no_sim: SessionState, work_dir: Path
):
    labels = ["a", "b", "c", "d"]
    sources = [
        {"path": str(_stage(rec.BUILDS[0], work_dir / label)[0]), "label": label}
        for label in labels
    ]
    reply = await _handler(state_no_sim, sources=sources, recipes=[_STATS], group_by=["r"])
    note = _note(reply, "steps_read_for_group_by")
    assert note["evidence"]["step_counts"] == dict.fromkeys(labels, 3)
    assert "(steps per source: a 3, b 3, c 3, and 1 more)." in note["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_an_explicit_step_wins_over_a_step_axis_in_group_by(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    raw, _deck = _stage(build, work_dir)
    reply = await _handler(
        state_no_sim,
        sources=[{"path": str(raw), "label": "dut"}],
        recipes=[_STATS],
        group_by=["r"],
        step={"axis": "r", "value": "2k"},
        include={"per_run": True},
    )
    assert _groups(reply, "s") == [({"r": 2000.0}, 1)]
    (row,) = reply["results"]["s"]["per_run"]["items"]
    assert row["step_index"] == 1
    assert "steps_read_for_group_by" not in _codes(reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_all_steps_with_a_step_axis_in_group_by_gives_the_same_groups_and_no_note(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    raw, _deck = _stage(build, work_dir)
    reply = await _handler(
        state_no_sim,
        sources=[{"path": str(raw), "label": "dut"}],
        recipes=[_STATS],
        group_by=["r"],
        all_steps=True,
    )
    assert _groups(reply, "s") == [({"r": value}, 1) for value in STEP_TRAN_R]
    assert "steps_read_for_group_by" not in _codes(reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_name_assigned_and_stepped_groups_by_the_step_value_and_says_so(
    build: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The cases assign ``r`` and the deck steps it. The result file holds
    the stepped values, so the groups are those; which of the two the
    simulator used is not recorded, so the reply says only what it did,
    also when every step was asked for."""
    raw, deck = _stage(build, work_dir)
    text = deck.read_bytes()
    newline = b"\r\n" if b"\r\n" in text else b"\n"
    deck.write_bytes(text.replace(b".step param r", b".param r=1k" + newline + b".step param r"))
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    receipt = await _job(
        state_with_sim, deck, variations=[{"kind": "assign", "assign": {"r": ["3k"]}}]
    )
    for selection in ({}, {"all_steps": True}):
        reply = await _handler(
            state_with_sim,
            sources=[{"job_id": receipt["job_id"], "label": "sweep"}],
            recipes=[_STATS],
            group_by=["r"],
            **selection,
        )
        assert _groups(reply, "s") == [({"r": value}, 1) for value in STEP_TRAN_R]
        note = _note(reply, "steps_read_for_group_by")
        assert note["evidence"]["also_assigned"] == ["r"]
        assert "the step value of the result was used" in note["detail"]


# --------------------------------------------------------------------------
# A dimension a source does not hold is refused
# --------------------------------------------------------------------------

_UNKNOWN_X = (
    "group_by 'x' is not a dimension of these sources. dut: circuit, r (.step axis). "
    "Name one of them, or give the recipe the sources that hold it (recipe `sources`)."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("route", sorted(ROUTES))
async def test_a_dimension_no_source_holds_is_refused_naming_what_each_holds(
    build: str, route: str, state_no_sim: SessionState, work_dir: Path
):
    """Before, the reply held one group whose ``by`` was ``{x: null}``,
    emptied by the reply rule, and no warning."""
    raw, _deck = _stage(build, work_dir)
    reply = await ROUTES[route](
        state_no_sim,
        sources=[{"path": str(raw), "label": "dut"}],
        recipes=[_STATS],
        group_by=["x"],
    )
    (failure,) = reply["failures"]
    assert failure == {
        "code": "group_by_unknown",
        "stage": "analyze",
        "where": "s",
        "message": _UNKNOWN_X,
    }
    entry = reply["results"]["s"]
    assert "groups" not in entry and not entry.get("values")


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_dimension_no_case_holds_is_refused_in_the_attached_analysis(
    build: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    raw, deck = _stage(build, work_dir)
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    receipt = await _job(
        state_with_sim,
        deck,
        variations=_TWO_CASES,
        analyze={"recipes": [_STATS], "group_by": ["x"]},
    )
    analysis = receipt["analysis"]
    (failure,) = analysis["result"]["failures"]
    # The attached analysis reads its job as the source its rows name
    # 'experiment'.
    assert (failure["code"], failure["where"]) == ("group_by_unknown", "s")
    assert failure["message"] == (
        "group_by 'x' is not a dimension of these sources. experiment: circuit, "
        "C1 (assigned), r (.step axis). Name one of them, or give the recipe the "
        "sources that hold it (recipe `sources`)."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_step_axis_only_some_sources_hold_refuses_only_the_recipe_that_reads_them(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``raw/tran`` is not stepped. A recipe that reads it beside the
    stepped run is refused, naming what each holds; a recipe of the stepped
    run alone gives its groups in the same reply."""
    stepped, _deck = _stage(build, work_dir)
    flat = rec.stage_run(build, "raw/tran", work_dir / "flat" / build)
    reply = await _handler(
        state_no_sim,
        sources=[{"path": str(stepped), "label": "a"}, {"path": str(flat), "label": "b"}],
        recipes=[
            {"key": "both", "metric": "signal_stats", "signal": "V(out)"},
            {"key": "a_only", "metric": "signal_stats", "signal": "V(out)", "sources": ["a"]},
        ],
        group_by=["r"],
    )
    (failure,) = reply["failures"]
    assert (failure["code"], failure["where"]) == ("group_by_unknown", "both")
    assert failure["message"] == (
        "group_by 'r' is not a dimension of these sources. a: circuit, r (.step axis); "
        "b: circuit. Name one of them, or give the recipe the sources that hold it "
        "(recipe `sources`)."
    )
    assert "groups" not in reply["results"]["both"]
    assert [(g["by"], g["count"]) for g in reply["results"]["a_only"]["groups"]] == [
        ({"r": value}, 1) for value in STEP_TRAN_R
    ]


# --------------------------------------------------------------------------
# The measurements recipe reads the steps of its log the same way
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("route", sorted(ROUTES))
async def test_group_by_a_step_axis_gives_the_measurements_recipe_a_row_per_step(
    build: str, route: str, state_no_sim: SessionState, work_dir: Path
):
    """Each build's log of ``raw/step_tran`` prints ``vfinal`` at each of
    the three steps, each under its ``.step r=`` line. With no step named,
    the recipe gave one row over every step, so the step's value was null."""
    raw, _deck = _stage(build, work_dir)
    reply = await ROUTES[route](
        state_no_sim,
        sources=[{"path": str(raw), "label": "dut"}],
        recipes=[_MEAS],
        group_by=["r"],
    )
    assert _groups(reply, "m") == [({"r": value}, 1) for value in STEP_TRAN_R]
    assert _note(reply, "steps_read_for_group_by")["evidence"]["step_counts"] == {"dut": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_group_by_one_of_two_step_axes_groups_the_logs_rows(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``log/step_two_params`` steps r (1k, 2k) under each c (100n, 200n)."""
    log = rec.stage_run(build, "log/step_two_params", work_dir).with_suffix(".log")
    reply = await _handler(
        state_no_sim,
        sources=[{"path": str(log), "label": "dut"}],
        recipes=[{"key": "meas", "metric": "measurements"}],
        group_by=["c"],
    )
    assert _groups(reply, "meas") == [({"c": 1e-7}, 2), ({"c": 2e-7}, 2)]
    assert _note(reply, "steps_read_for_group_by")["evidence"] == {
        "dimensions": ["c"],
        "step_counts": {"dut": 4},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_group_by_a_step_axis_gives_the_measurements_recipe_a_row_per_step_in_a_job(
    build: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    raw, deck = _stage(build, work_dir)
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    result = await _attached(
        state_with_sim,
        deck,
        variations=_TWO_CASES,
        analyze={"recipes": [_MEAS], "group_by": ["C1", "r"]},
    )
    assert _groups(result, "m") == [
        ({"C1": c1, "r": r}, 1) for c1 in ("100n", "220n") for r in STEP_TRAN_R
    ]


# --------------------------------------------------------------------------
# A recipe of one row per run, a log without results, and runs of one source
# that differ
# --------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize(
    "recipe",
    [
        {"key": "p", "metric": "plot", "signals": ["V(out)"]},
        {"key": "p", "metric": "waveform", "signals": ["V(out)"], "format": "csv"},
    ],
    ids=["plot", "csv"],
)
async def test_a_recipe_of_one_row_per_run_reads_the_first_step_beside_one_read_whole(
    build: str, recipe: dict[str, Any], state_no_sim: SessionState, work_dir: Path
):
    """A plot or a csv waveform gives one row for the run, which no step
    axis divides: it reads the first step, as with no group_by, and its
    source is still named in first_step_read, while a recipe of a row per
    step reads every step of the same source in the same reply."""
    raw, _deck = _stage(build, work_dir)
    reply = await _handler(
        state_no_sim,
        sources=[{"path": str(raw), "label": "dut"}],
        recipes=[recipe, _STATS],
        group_by=["r"],
    )
    assert _groups(reply, "p") == [({"r": 1000.0}, 1)]
    assert _groups(reply, "s") == [({"r": value}, 1) for value in STEP_TRAN_R]
    assert _note(reply, "first_step_read")["evidence"]["step_counts"] == {"dut": 3}
    assert _note(reply, "steps_read_for_group_by")["evidence"]["step_counts"] == {"dut": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_stepped_log_without_measurements_is_refused_for_that_alone(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``log/cond_grid_step_warnings`` steps vg and measures nothing: the
    recipe fails because the log holds no .MEAS results, not because of
    group_by."""
    log = rec.stage_run(build, "log/cond_grid_step_warnings", work_dir).with_suffix(".log")
    reply = await _handler(
        state_no_sim,
        sources=[{"path": str(log), "label": "dut"}],
        recipes=[{"key": "m", "metric": "measurements"}],
        group_by=["vg"],
    )
    assert [failure["code"] for failure in reply["failures"]] == ["recipe_failed"]


def _replaying_by_circuit(monkeypatch: pytest.MonkeyPatch, runs: dict[str, Path]) -> None:
    """A stand-in simulator whose run of circuit id ``c`` hands back the raw
    ``runs[c]`` and the log beside it."""

    def submit(self, netlist: Path, run_filename: str, callback, **kwargs):
        del kwargs
        # The staged deck sits under a folder named after its circuit id.
        raw = runs[Path(netlist).parent.name]
        raw_out, log_out = fake_artifact_paths(self.output_folder, run_filename)
        shutil.copy(raw, raw_out)
        shutil.copy(raw.with_suffix(".log"), log_out)
        outcome = RunOutcome(
            str(raw_out),
            str(log_out),
            raw_out.stat().st_size,
            None,
            simulator_version=reported_build(log_out, raw_out),
        )
        self.loop.call_soon_threadsafe(callback, outcome)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)


async def _two_circuit_job(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, other: str
) -> str:
    """A job of ``raw/step_tran`` (circuit ``three``) and recording ``other``
    (circuit ``other``), each run handing back its own recording."""
    build = rec.BUILDS[0]
    runs = {}
    for circuit, case_id in (("three", "raw/step_tran"), ("other", other)):
        raw = rec.stage_run(build, case_id, work_dir / circuit)
        deck = raw.with_suffix(".cir")
        deck.write_bytes((rec.INPUTS / f"{case_id}.cir").read_bytes())
        runs[circuit] = raw
    _replaying_by_circuit(monkeypatch, runs)
    receipt = await dispatched(
        state,
        "run_experiments",
        circuits=[
            {"path": str(raw.with_suffix(".cir")), "id": circuit} for circuit, raw in runs.items()
        ],
        execution={"wait_s": LIVENESS_S},
    )
    assert receipt["status"] == "completed", receipt
    return receipt["job_id"]


@pytest.mark.asyncio
async def test_one_source_whose_runs_step_different_counts_lists_each_count(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """``raw/step_dc`` steps r over 1k and 3k, ``raw/step_tran`` over 1k, 2k
    and 4k: one job source holds runs of 2 and of 3 steps."""
    job_id = await _two_circuit_job(state_with_sim, work_dir, monkeypatch, "raw/step_dc")
    reply = await _handler(
        state_with_sim,
        sources=[{"job_id": job_id, "label": "sweep"}],
        recipes=[{"key": "s", "metric": "signal_stats", "signal": "V(out)"}],
        group_by=["r"],
    )
    assert [by["r"] for by, _count in _groups(reply, "s")] == [1000.0, 2000.0, 4000.0, 3000.0]
    note = _note(reply, "steps_read_for_group_by")
    assert note["evidence"]["step_counts"] == {"sweep": [2, 3]}
    assert "(steps per source: sweep 2 or 3)." in note["detail"]


@pytest.mark.asyncio
async def test_a_step_axis_only_some_runs_of_a_source_hold_is_refused_saying_so(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """``raw/tran`` is not stepped; ``raw/step_tran`` steps r. One job
    source holds both runs."""
    job_id = await _two_circuit_job(state_with_sim, work_dir, monkeypatch, "raw/tran")
    reply = await _handler(
        state_with_sim,
        sources=[{"job_id": job_id, "label": "sweep"}],
        recipes=[_STATS],
        group_by=["r"],
    )
    (failure,) = reply["failures"]
    assert (failure["code"], failure["message"]) == (
        "group_by_unknown",
        "group_by 'r' is not a dimension of these sources. sweep: circuit, "
        "r (.step axis, some runs). Name one of them, or give the recipe the sources "
        "that hold it (recipe `sources`).",
    )
