"""What a cut analysis reply says, held against the ways it went wrong.

Following a reply's ``next`` from page to page ends; a thinned waveform is
thinned for the rows a reply shows, and its ``cut`` names only those; the
Python API gets a receipt's attached analysis with every failure; a row an
observation names after a source drifted is the row it was made of; and the
part on rows left out names at most three kinds, whatever a recipe is keyed.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import analysis_snapshot, not_shown
from ltspice_mcp.lib.experiment_types import AnalysisStage
from ltspice_mcp.lib.response_budget import estimate_tokens
from ltspice_mcp.lib.store import KIND_ANALYSIS_SNAPSHOT
from ltspice_mcp.lib.store import envelope as store_envelope
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze as analyze_mod
from tests.conftest import SyncApi, dispatched, make_experiment_job, read_page_entry
from tests.test_analyze_results_through_the_presenter import _analyze, _job


@pytest.mark.asyncio
async def test_following_next_from_page_to_page_ends_and_reads_every_list(
    state_no_sim: SessionState, work_dir: Path
):
    job = _job(state_no_sim, work_dir, 40)
    request = {
        "sources": [{"job_id": job, "label": "dut"}],
        "recipes": [
            {"key": "a", "metric": "value", "expr": "V(out)", "at": "100u"},
            {"key": "b", "metric": "value", "expr": "V(out)", "at": "900u"},
        ],
        "include": {"per_run": {"limit": 100}},
        "budget": 1500,
    }
    first = await _analyze(state_no_sim, request)
    seen: dict[str, list[Any]] = {
        key: list(first["results"][key]["per_run"].get("items", [])) for key in ("a", "b")
    }
    # Each cut list reads on from its own cut entry and ends with it.
    for key in seen:
        pointer = f"/results/{key}/per_run/items"
        cursor = first["cut"].get(pointer, {}).get("next")
        for _ in range(200):
            if cursor is None:
                break
            reply = await read_page_entry(state_no_sim, cursor)
            seen[key].extend(reply["results"][key]["per_run"].get("items", []))
            cursor = reply["cut"][pointer].get("next")
        else:
            pytest.fail("following next never ended")
    whole = await asyncio.to_thread(
        lambda: (
            __import__("tests.conftest", fromlist=["SyncApi"])
            .SyncApi(state_no_sim)
            .analyze_results(**{key: value for key, value in request.items() if key != "budget"})
        )
    )
    for key in ("a", "b"):
        assert seen[key] == whole["results"][key]["per_run"]["items"], key


_ITEMS = "/results/w/per_run/items"


def _rows_of(reply: dict[str, Any]) -> list[dict[str, Any]]:
    return reply["results"]["w"]["per_run"]["items"]


def _drawn_at(row: dict[str, Any], points: int) -> dict[str, Any]:
    """``row`` of the whole answer with its series drawn at ``points``."""
    return {**row, "value": analyze_mod.SERIES.redraw(row["value"], points)}


def _with_rows(reply: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """``reply`` holding ``rows`` instead of its own, each row's cut entry and
    the count of rows returned said as for those rows."""
    per_run = {**reply["results"]["w"]["per_run"], "items": rows, "returned": len(rows)}
    entry = reply["cut"][f"{_ITEMS}/0/value/x"]
    cut = {pointer: value for pointer, value in reply["cut"].items() if not pointer.endswith("/x")}
    cut[_ITEMS] = {**cut[_ITEMS], "returned": len(rows)}
    for index, row in enumerate(rows):
        cut[f"{_ITEMS}/{index}/value/x"] = {**entry, "returned": len(row["value"]["x"])}
    return {
        **reply,
        "results": {"w": {**reply["results"]["w"], "per_run": per_run}},
        "cut": cut,
    }


def _holds_the_rule(reply: dict[str, Any], whole: dict[str, Any], budget: int, runs: int) -> None:
    """The rule of a thinned series cut by rows, held against the whole
    answer: every series is thinned to the floor before a row is left out,
    so each row shown is a drawing of its whole row at no fewer points than
    the floor, and the rows shown fill the budget: the reply with one more
    row, and every row drawn at the floor, is over it."""
    floor = analyze_mod.THIN_FLOOR_POINTS
    shown, rows = _rows_of(reply), _rows_of(whole)
    assert reply["cut"][_ITEMS]["returned"] == len(shown) < reply["cut"][_ITEMS]["total"] == runs
    for row, full in zip(shown, rows, strict=False):
        assert len(row["value"]["x"]) >= floor
        assert row == _drawn_at(full, len(row["value"]["x"]))
    assert estimate_tokens(reply) <= budget
    one_more = [_drawn_at(full, floor) for full in rows[: len(shown) + 1]]
    assert estimate_tokens(_with_rows(reply, one_more)) > budget


async def _whole(state: SessionState, request: dict[str, Any]) -> dict[str, Any]:
    """The whole answer to ``request``, as the Python API sends it."""
    api = SyncApi(state)
    return await asyncio.to_thread(
        functools.partial(
            api.analyze_results,
            **{key: value for key, value in request.items() if key != "budget"},
        )
    )


@pytest.mark.asyncio
async def test_a_series_is_thinned_for_the_rows_the_reply_shows(
    state_no_sim: SessionState, work_dir: Path
):
    request = {
        "recipes": [{"key": "w", "metric": "waveform", "signals": ["V(out)"], "max_points": 400}],
        "include": {"per_run": {"limit": 100}},
        "budget": 3000,
    }
    few = await _analyze(
        state_no_sim,
        {"sources": [{"job_id": _job(state_no_sim, work_dir, 3, "few"), "label": "d"}], **request},
    )
    many_request = {
        "sources": [{"job_id": _job(state_no_sim, work_dir, 30, "many"), "label": "d"}],
        **request,
    }
    many = await _analyze(state_no_sim, many_request)
    shown = many["results"]["w"]["per_run"]["items"]
    # Every cut entry names a list the reply holds.
    for pointer in many["cut"]:
        if pointer.endswith("/value/x"):
            index = int(pointer.split("/")[-3])
            assert index < len(shown), pointer
    _holds_the_rule(many, await _whole(state_no_sim, many_request), request["budget"], 30)
    # A reply of fewer rows draws each with at least as many points.
    assert len(few["results"]["w"]["per_run"]["items"][0]["value"]["x"]) >= len(
        shown[0]["value"]["x"]
    )


#: A request whose thinned waveform is cut to fit, over a few runs and over
#: many, the second leaving rows out.
_THINNED = {
    "recipes": [{"key": "w", "metric": "waveform", "signals": ["V(out)"], "max_points": 400}],
    "include": {"per_run": {"limit": 100}},
}


def _drawn(reply: dict[str, Any]) -> list[int]:
    """The points each row of the reply holds, in order."""
    return [len(row["value"]["x"]) for row in reply["results"]["w"]["per_run"]["items"]]


def _holds_every_row_at_the_most_points(
    reply: dict[str, Any], whole: dict[str, Any], budget: int
) -> None:
    """A reply that cuts no row and so carries no stored answer: every row is
    a drawing of its whole row, and the next drawing that holds more points,
    for every row, is over the budget."""
    shown, rows = _rows_of(reply), _rows_of(whole)
    assert "stored_answer" not in reply
    assert _ITEMS not in reply["cut"] and len(shown) == len(rows)
    drawn = min(len(row["value"]["x"]) for row in shown)
    assert all(
        row == _drawn_at(full, len(row["value"]["x"]))
        for row, full in zip(shown, rows, strict=True)
    )
    more = next(
        points
        for points in range(drawn + 1, 222)
        if len(_drawn_at(rows[0], points)["value"]["x"]) > drawn
    )
    bigger = {**reply, "cut": {**reply["cut"]}}
    bigger["results"] = {
        "w": {
            **reply["results"]["w"],
            "per_run": {
                **reply["results"]["w"]["per_run"],
                "items": [_drawn_at(full, more) for full in rows],
            },
        }
    }
    for index, row in enumerate(_rows_of(bigger)):
        pointer = f"{_ITEMS}/{index}/value/x"
        bigger["cut"][pointer] = {**reply["cut"][pointer], "returned": len(row["value"]["x"])}
    assert estimate_tokens(bigger) > budget


#: Store folders of three lengths; each full path stays short of the Windows
#: path limit, which a session without long-path support cannot pass.
_FOLDERS = ("s", "l" * 30, "l" * 60)


@pytest.mark.parametrize("runs", [3, 30], ids=["few runs", "rows left out"])
@pytest.mark.asyncio
async def test_a_store_path_changes_a_reply_only_by_the_path_it_carries_and_the_python_api_sends_every_point(
    config: ServerConfig, tmp_path: Path, runs: int
):
    """A reply cut to fit is measured as it is sent, whatever the length of
    the server's store path (Windows' escaped separators lengthen it). Over a
    few runs no row is cut, the reply carries no path, and every row is drawn
    at the most points that fit, the same at each path; over many, rows are
    left out and the reply fills its budget by the rule at each path. The
    Python API sends the whole answer at every path."""
    replies: list[dict[str, Any]] = []
    for name in _FOLDERS:
        work = tmp_path / name
        work.mkdir(parents=True)
        state = SessionState.create(
            dataclasses.replace(config, working_dir=work, allowed_paths=[work]), available={}
        )
        job = _job(state, work, runs, "dut")
        request = {"sources": [{"job_id": job, "label": "d"}], **_THINNED}
        reply = await dispatched(state, "analyze_results", **request, budget=3000)
        whole = await _whole(state, request)
        assert _drawn(whole) == [221] * runs
        if runs == 3:
            _holds_every_row_at_the_most_points(reply, whole, 3000)
        else:
            assert "stored_answer" in reply
            _holds_the_rule(reply, whole, 3000, runs)
        replies.append(reply)
    if runs == 3:
        assert all(_drawn(reply) == _drawn(replies[0]) for reply in replies)


def test_the_python_api_gets_an_attached_analysis_with_every_failure(
    state_no_sim: SessionState,
):
    """Through the Python API's own door: the attached analysis is the
    complete answer, every failure one per place, as analyze_results gives it."""
    job = make_experiment_job(state_no_sim, job_id="exp_attached_failures", count=1)
    job.analysis = AnalysisStage(
        status="completed",
        request={"recipes": []},
        result=analysis_snapshot.envelope(
            {
                "answer": {
                    "result_set_id": "rs_attached",
                    "outcome": "partial",
                    "results": {},
                    "observations": [],
                    "failures": [
                        {
                            "code": "recipe_failed",
                            "stage": "s",
                            "where": f"run-{index}",
                            "message": "same",
                        }
                        for index in range(3)
                    ],
                },
                "snapshot": {},
                "request": {},
            }
        ),
    )
    status = SyncApi(state_no_sim).jobs(action="status", job_id=job.job_id)
    assert len(status["analysis"]["result"]["failures"]) == 3


def test_the_part_on_rows_left_out_names_at_most_three_kinds():
    facts = not_shown.Facts(
        (
            (0, {"case_id": "a"}, ("k1", "k2")),
            (1, {"case_id": "b"}, ("k3", "k4")),
            (2, {"case_id": "c"}, ("k5",)),
        ),
        frozenset(),
    )
    part = not_shown.not_shown(
        {"g": not_shown.LeftOut(facts, 0, lambda _index: None)},
        bound=10_000,
        field="f",
        entries="rows",
    )
    named = [kind for row in part["g"]["rows"] for kind in row["kinds"]]
    assert named == ["k1", "k2", "k3"]


def test_a_recipe_keyed_like_the_folded_group_is_not_folded_into_it():
    facts = not_shown.Facts(
        tuple((index, {"case_id": f"c{index}"}, (f"k{index}",)) for index in range(40)),
        frozenset(),
    )
    groups = {
        key: not_shown.LeftOut(facts, 0, lambda _index: None) for key in ("*", "a", "b", "c")
    }
    part = not_shown.not_shown(groups, bound=300, field="f", entries="rows")
    assert part["*"]["counts"] == {f"k{index}": 1 for index in range(40)}
    assert "groups" not in part["*"]


def test_an_observations_rows_follow_the_rows_kept_after_a_source_drifted():
    def record(manifest: str) -> analyze_mod.Record:
        return analyze_mod.Record(
            manifest_id=manifest, source=manifest, identity=analyze_mod.RowIdentity(), value={}
        )

    observation = analyze_mod.Observation(
        code="c",
        kind="value",
        detail="d",
        evidence={
            "recipe": "k",
            "rows": [{"source": "A", "index": 0}, {"source": "A", "index": 2}],
        },
    )
    unit = analyze_mod.WorkUnit(
        key="k",
        recipe=analyze_mod.validate_recipe({"key": "k", "metric": "summary"}),
        records=[record("A"), record("B"), record("A")],
        failures=[],
        pending=[],
        eligible_ids={"A", "B"},
        position=0,
        observations=[observation],
    )
    analyze_mod._discard_drifted(  # pyright: ignore[reportPrivateUsage]
        [unit], [], {"B": analyze_mod.SourceFault("source_drift")}
    )
    assert [r.manifest_id for r in unit.records] == ["A", "A"]
    assert observation.evidence is not None
    assert [row["index"] for row in observation.evidence["rows"]] == [0, 1]


#: The attached analysis the release before this one stored: a snapshot of
#: its own assembly, with no complete answer in it, in the store's envelope
#: of the same store version, with no analysis version.
_EARLIER_RELEASE_ANALYSIS = store_envelope(
    KIND_ANALYSIS_SNAPSHOT,
    **{
        "top": {"outcome": "complete"},
        "results": {"v": {"values": []}},
        "missing_offset": 0,
        "coverage_cursor_base": None,
        "natural_cursor_base": None,
        "natural_has_next": False,
        "natural_deferred": False,
    },
)


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["status", "wait", "runs"])
async def test_a_job_from_an_earlier_release_still_answers_with_its_runs(
    state_no_sim: SessionState, action: str
):
    """Only the attached analysis is replaced, by the note that says to run
    analyze_results over the job; the receipt and its run rows answer."""
    from ltspice_mcp.tools.jobs import JobsInput, handle_jobs

    job = make_experiment_job(state_no_sim, job_id=f"exp_earlier_{action}", count=3)
    job.analysis = AnalysisStage(
        status="completed", request={"recipes": []}, result=_EARLIER_RELEASE_ANALYSIS
    )
    result = await handle_jobs(
        JobsInput.model_validate({"action": action, "job_id": job.job_id}), state_no_sim
    )
    assert not result.is_error, result.content
    data = result.structured_content
    assert data is not None
    rows = data["runs"]["items"]
    assert len(rows) == 3
    if action != "runs":
        analysis = data["analysis"]
        assert analysis["status"] == "completed"
        assert "result" not in analysis
        assert "analyze_results" in analysis["error"]


@pytest.mark.parametrize("action", ["status", "wait", "runs"])
def test_the_python_api_answers_a_job_from_an_earlier_release(
    state_no_sim: SessionState, action: str
):
    job = make_experiment_job(state_no_sim, job_id=f"exp_earlier_api_{action}", count=3)
    job.analysis = AnalysisStage(
        status="completed", request={"recipes": []}, result=_EARLIER_RELEASE_ANALYSIS
    )
    data = SyncApi(state_no_sim).jobs(action=action, job_id=job.job_id)
    assert len(data["runs"]["items"]) == 3
    if action != "runs":
        assert "analyze_results" in data["analysis"]["error"]
