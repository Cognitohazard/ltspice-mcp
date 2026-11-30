"""A step over a model's parameter, by either name a reply shows it under.

The decks step ``.step D DM(Is) list 1e-14 1e-13``. A run that stores a sweep
a step keeps its step values in its log, which names the step by model and
parameter (``.step dm(is)=1e-14``); a run that stores one point a step keeps
them in its raw, which declares the parameter alone (a variable ``is`` of
type ``d``), and its log has no ``.step`` line. A selector of either name
picks the step on every route, and a step of one run pairs with the other's.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import SyncApi, dispatched

#: Each recorded run of the grid stepped over the model's parameter, with the
#: name its replies show the step under.
NAMED_AS = {
    "raw/layout_grid_op_model": "is",
    "raw/layout_grid_tf_model": "is",
    "raw/layout_grid_ac_one_model": "is",
    "raw/layout_grid_ac_model": "dm(is)",
    "raw/layout_grid_tran_model": "dm(is)",
}
AXES = ("is", "dm(is)", "DM(Is)")


def _runs() -> list[Any]:
    return [
        pytest.param(build, case_id, id=f"{build}/{case_id}")
        for case_id in NAMED_AS
        for build in rec.BUILDS
        if case_id in rec.manifest(build)["cases"]
    ]


def _recipe(case_id: str) -> dict[str, Any]:
    if NAMED_AS[case_id] == "is":
        return {"metric": "value", "expr": "V(out)"}
    return {"metric": "signal_stats", "signal": "V(out)"}


def test_a_run_storing_a_point_a_step_names_a_model_step_by_its_parameter_alone(
    work_dir: Path,
):
    """The name of the step differs between the analyses: a raw does not say
    which model it steps, and the log of a run storing a point a step has no
    ``.step`` line to say it. This pins the difference; the selectors below
    hold either name to the same step."""
    for case_id, name in NAMED_AS.items():
        for build in rec.BUILDS:
            steps = rec.decode(build, case_id, work_dir / build).raw.descriptor.steps
            assert [dict(step.parameters) for step in steps] == [
                {name: pytest.approx(1e-14)},
                {name: pytest.approx(1e-13)},
            ], (build, case_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(("build", "case_id"), _runs())
async def test_either_name_of_a_model_step_selects_it_on_every_route(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    staged = rec.stage_run(build, case_id, work_dir / "run")
    # A transfer function is a table, which analyze_results refers to inspect's
    # table view; it is read here through the Python API alone.
    analyzed = AXES if case_id != "raw/layout_grid_tf_model" else ()
    for axis in analyzed:
        for value, index in ((1e-14, 0), ("0.1p", 1)):
            reply = await dispatched(
                state_no_sim,
                "analyze_results",
                sources=[{"path": str(staged), "label": "dut"}],
                recipes=[{"key": "k", **_recipe(case_id)}],
                step={"axis": axis, "value": value},
            )
            assert not reply.get("failures"), (axis, reply.get("failures"))
            (row,) = reply["results"]["k"]["values"]
            assert row["step_index"] == index, (axis, row)
            assert list(row["step_values"]) == [NAMED_AS[case_id]], row
            if NAMED_AS[case_id] == "dm(is)":
                plotted = await dispatched(
                    state_no_sim,
                    "plot_waveform",
                    path=str(staged),
                    signals=["V(out)"],
                    step={"axis": axis, "value": value},
                    open=False,
                )
                assert plotted.get("traces"), (axis, plotted)
    api = SyncApi(state_no_sim)
    loaded = await asyncio.to_thread(lambda: api.load_raw(staged))
    steps = await asyncio.to_thread(lambda: loaded.steps)
    for axis in AXES:
        assert [step[axis] for step in steps] == pytest.approx([1e-14, 1e-13]), axis


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_model_step_pairs_with_the_same_step_of_a_run_naming_it_otherwise(build: str):
    from ltspice_mcp.lib.step_values import step_with

    point = [{"is": 1e-14}, {"is": 1e-13}]
    swept = [{"dm(is)": 1e-14}, {"dm(is)": 1e-13}]
    assert [step_with(swept, step) for step in point] == [0, 1]
    assert [step_with(point, step) for step in swept] == [0, 1]
    # A bare parameter is no one step when two models step it.
    assert step_with([{"d1(is)": 1e-14, "d2(is)": 1e-14}], {"is": 1e-14, "d2(is)": 1e-14}) is None


def test_a_model_and_parameter_never_read_a_bare_step_beside_a_model_step():
    """A step that names a model step says its bare parameter is a step of
    its own, so another model's name for it is not present there; only a step
    naming no model step, as a raw storing one point a step does, aliases it."""
    from ltspice_mcp.lib.step_values import StepValues, step_axis_key

    assert step_axis_key("d2(is)", ["is", "dm(is)"]) == "d2(is)"
    assert step_axis_key("dm(is)", ["is", "dm(is)"]) == "dm(is)"
    assert step_axis_key("dm(is)", ["is"]) == "is"
    assert "d2(is)" not in StepValues({"is": 1e-14, "dm(is)": 1e-14})


def test_a_step_pairs_only_when_every_value_it_holds_is_read():
    """Two wanted names that read one held value leave the other value unread,
    so the step is no pair for them."""
    from ltspice_mcp.lib.step_values import step_with

    assert step_with([{"is": 1e-14, "x": 1}], {"d1(is)": 1e-14, "d2(is)": 1e-14}) is None
    assert step_with([{"is": 1e-14, "x": 1}], {"dm(is)": 1e-14, "x": 1}) == 0
