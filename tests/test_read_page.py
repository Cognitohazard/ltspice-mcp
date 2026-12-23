"""Every cursor a tool returns is read by one function, ``_base.read_page``,
which hands it to the reader of what it names; each tool then takes only the
cursors it returned and refuses any other with its own words."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import presenter, recent
from ltspice_mcp.lib.pin_legend import encode_page_cursor
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import _base
from ltspice_mcp.tools.receipts import JOBS_PAGE_LIMIT
from tests.conftest import (
    dispatched,
    make_experiment_job,
    stage_recorded_fixture,
)

_ROWS = "/results/v/per_run/items"
_EARLIER_OFFSET = "Offset cursors from earlier releases are not read"


def _ohms_deck(state: SessionState) -> Path:
    cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(90))
    deck = state.working_dir / "ohms.cir"
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    return deck


def _analysis_request(state: SessionState) -> dict[str, Any]:
    raw = stage_recorded_fixture(state.working_dir, "ltspice_tran_rc")
    return {
        "sources": [{"path": str(raw), "label": f"dut{index}"} for index in range(60)],
        "recipes": [{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        "include": {"per_run": True},
    }


async def _verify_cursor(state: SessionState) -> tuple[Path, str]:
    deck = _ohms_deck(state)
    first = await dispatched(state, "verify_circuit", path=str(deck))
    return deck, first["cut"]["/findings"]["next"]


async def _analysis_cursor(state: SessionState) -> tuple[dict[str, Any], str]:
    first = await dispatched(state, "analyze_results", **_analysis_request(state))
    return first, first["cut"][_ROWS]["next"]


async def _list_cursor(
    state: SessionState, monkeypatch: pytest.MonkeyPatch, count: int = 30, limit: int | None = 1
) -> str:
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state.working_dir / "recent-state"))
    for index in range(count):
        circuit = state.working_dir / f"c{index:02d}.cir"
        circuit.write_text("* c\nR1 a 0 1k\n.end\n")
        recent.touch(circuit, cap=count + 100)
    asked = {} if limit is None else {"limit": limit}
    first = await dispatched(state, "jobs", action="list", **asked)
    return first["cut"]["/circuits/items"]["next"]


async def _runs_cursor(state: SessionState) -> tuple[str, str]:
    job = make_experiment_job(state, job_id="exp_runs", count=120)
    first = await dispatched(state, "jobs", action="runs", job_id=job.job_id)
    return job.job_id, first["cut"]["/runs/items"]["next"]


async def _refusal(state: SessionState, cursor: str) -> str:
    """Why the page call refuses ``cursor``."""
    (entry,) = (await dispatched(state, "inspect", queries=[{"kind": "page", "cursor": cursor}]))[
        "results"
    ]
    assert not entry["ok"], entry
    assert entry["error"]["code"] == "invalid_cursor"
    return entry["error"]["message"]


# ---------------------------------------------------------------------------
# read_page reads each kind of cursor
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_read_page_reads_a_page_of_each_tool_and_a_run_rows_record(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """Guards against a cursor some tool returns that the one reader cannot read."""
    _, verify = await _verify_cursor(state_no_sim)
    _, analysis = await _analysis_cursor(state_no_sim)
    listed = await _list_cursor(state_no_sim, monkeypatch)
    job_id, runs = await _runs_cursor(state_no_sim)

    for tool, cursor, pointer in [
        ("verify_circuit", verify, "/findings"),
        ("analyze_results", analysis, _ROWS),
        ("jobs", listed, "/circuits/items"),
    ]:
        found = await _base.read_page(cursor, state_no_sim, target=None)
        assert isinstance(found, presenter.Answer), tool
        assert found.tool == tool
        assert found.page is not None
        assert found.page.pointer == pointer
        assert found.page.offset > 0

    found = await _base.read_page(runs, state_no_sim, target=None)
    assert isinstance(found, _base.RecordPage)
    assert found.at.record.key == job_id
    assert found.at.offset > 0


@pytest.mark.asyncio
async def test_a_stored_answer_of_a_tool_with_no_reader_is_not_a_cursor(
    state_no_sim: SessionState,
):
    """Guards against a stored answer read for a tool that registered no
    reader, whose schema nobody declared for its pages."""
    schema = {"type": "object", "properties": {"rows": {"type": "array", "x-cut": "items"}}}
    shown = presenter.present(
        {"rows": [{"n": index, "pad": "x" * 40} for index in range(200)]},
        schema,
        target=200,
        tool="no_such_tool",
        snapshot={},
        store=state_no_sim.store,
        ttl_hours=1,
    )
    cursor = shown.reply["cut"]["/rows"]["next"]
    found = await _base.read_page(cursor, state_no_sim, target=None)
    assert found is presenter.NOT_A_CURSOR
    assert "is not a cursor" in await _refusal(state_no_sim, cursor)


# ---------------------------------------------------------------------------
# A cursor of an earlier release, through the page call
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_offset_cursor_of_an_earlier_release_says_how_to_start_again(
    state_no_sim: SessionState,
):
    """Guards against the page call refusing an ``o:`` cursor without saying how to start again."""
    assert _EARLIER_OFFSET in await _refusal(state_no_sim, "o:100")


@pytest.mark.asyncio
async def test_a_view_cursor_given_to_the_page_call_is_sent_back_to_edit_schematic(
    state_no_sim: SessionState,
):
    """Guards against the page call reading, or refusing without a way on, the
    cursor of an ``edit_schematic`` view."""
    said = await _refusal(state_no_sim, encode_page_cursor("components", 100))
    assert "is an edit_schematic view cursor, not a page cursor" in said
    assert "view_cursors" in said


@pytest.mark.asyncio
@pytest.mark.parametrize(("limit", "held"), [(None, JOBS_PAGE_LIMIT), (1, 1), (7, 7)])
async def test_a_list_page_read_with_no_cap_holds_what_its_call_s_limit_holds(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch, limit: int | None, held: int
):
    """Guards against a page of a stored jobs list that holds every remaining
    row, or another number than the call that cut it asked for: its ``limit``,
    or the default page size when it sent none."""
    cursor = await _list_cursor(state_no_sim, monkeypatch, count=120, limit=limit)
    found = await _base.read_page(cursor, state_no_sim, target=None)
    assert isinstance(found, presenter.Answer)
    assert found.page is not None
    assert found.page.cap == held
    shown = await _base.present_pages([found], target=None)
    assert len(shown["circuits"]["items"]) == held
