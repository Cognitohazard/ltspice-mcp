"""Every cursor a tool returns is read by one function, ``_base.read_page``,
which hands it to the reader of what it names; each tool then takes only the
cursors it returned and refuses any other with its own words."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import InvalidCursorError
from ltspice_mcp.lib import presenter, recent
from ltspice_mcp.lib.pin_legend import encode_page_cursor
from ltspice_mcp.server import call_tool
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import _base
from ltspice_mcp.tools.receipts import JOBS_PAGE_LIMIT
from tests._source_scan import modules
from tests.conftest import (
    call_tool_params,
    dispatched,
    fake_request_context,
    make_experiment_job,
    stage_recorded_fixture,
    tool_text,
)

_ROWS = "/results/v/per_run/items"
_EARLIER_OFFSET = "Offset cursors from earlier releases are not read"
_EARLIER_VIEW = (
    "View cursors from earlier releases are not read; the same call with no cursor "
    "starts again from the first entry."
)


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
    state: SessionState, monkeypatch: pytest.MonkeyPatch, count: int = 30
) -> str:
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state.working_dir / "recent-state"))
    for index in range(count):
        circuit = state.working_dir / f"c{index:02d}.cir"
        circuit.write_text("* c\nR1 a 0 1k\n.end\n")
        recent.touch(circuit, cap=count + 100)
    first = await dispatched(state, "jobs", action="list", limit=1)
    return first["cut"]["/items"]["next"]


async def _runs_cursor(state: SessionState) -> tuple[str, str]:
    job = make_experiment_job(state, job_id="exp_runs", count=120)
    first = await dispatched(state, "jobs", action="runs", job_id=job.job_id)
    return job.job_id, first["cut"]["/items"]["next"]


async def _refusal(state: SessionState, tool: str, args: dict[str, Any]) -> str:
    result = await call_tool(fake_request_context(state), call_tool_params(tool, args))
    assert result.is_error
    data = result.structured_content
    # jobs nests its error under ``error``; the other tools put it at the root.
    error = data["error"] if isinstance(data.get("error"), dict) else data
    assert error["code"] == "invalid_cursor"
    return tool_text(result)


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
        ("jobs", listed, "/items"),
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
    with pytest.raises(InvalidCursorError, match="is not a cursor this tool returned"):
        _base.page_answer(found, cursor, tool="verify_circuit")


# ---------------------------------------------------------------------------
# A cursor given to a tool that did not return it
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_run_rows_cursor_given_to_verify_or_analyze_is_refused(
    state_no_sim: SessionState,
):
    """Guards against a record cursor read as a page by a tool that keeps no record."""
    _, runs = await _runs_cursor(state_no_sim)
    deck = _ohms_deck(state_no_sim)
    said = await _refusal(
        state_no_sim, "verify_circuit", {"path": str(deck), "findings_cursor": runs}
    )
    assert "is not a cursor this tool returned" in said

    request = _analysis_request(state_no_sim)
    request["include"] = {"per_run": {"cursor": runs}}
    said = await _refusal(state_no_sim, "analyze_results", request)
    assert "is not a cursor this tool returned" in said


@pytest.mark.asyncio
@pytest.mark.parametrize("cursor", ["o:100", "garbage"])
async def test_a_runs_call_refuses_a_cursor_it_did_not_return_as_this_actions(
    state_no_sim: SessionState, cursor: str
):
    """Guards against a ``runs`` refusal that names the tool instead of the action."""
    job = make_experiment_job(state_no_sim, job_id="exp_runs", count=3)
    said = await _refusal(
        state_no_sim, "jobs", {"action": "runs", "job_id": job.job_id, "cursor": cursor}
    )
    assert "is not a cursor this action returned" in said
    assert ("earlier releases" in said) is cursor.startswith("o:")


@pytest.mark.asyncio
async def test_a_runs_cursor_given_to_list_is_refused_as_this_tools(state_no_sim: SessionState):
    """Guards against a record cursor read as a page of a stored list."""
    _, runs = await _runs_cursor(state_no_sim)
    said = await _refusal(state_no_sim, "jobs", {"action": "list", "cursor": runs})
    assert "is not a cursor this tool returned" in said


# ---------------------------------------------------------------------------
# A cursor of an earlier release, through each tool
# ---------------------------------------------------------------------------


async def _each_tool(state: SessionState, cursor: str) -> dict[str, str]:
    deck = _ohms_deck(state)
    request = _analysis_request(state)
    request["include"] = {"per_run": {"cursor": cursor}}
    job = make_experiment_job(state, job_id="exp_old", count=3)
    return {
        "verify_circuit": await _refusal(
            state, "verify_circuit", {"path": str(deck), "findings_cursor": cursor}
        ),
        "analyze_results": await _refusal(state, "analyze_results", request),
        "jobs list": await _refusal(state, "jobs", {"action": "list", "cursor": cursor}),
        "jobs runs": await _refusal(
            state, "jobs", {"action": "runs", "job_id": job.job_id, "cursor": cursor}
        ),
    }


@pytest.mark.asyncio
async def test_an_offset_cursor_of_an_earlier_release_is_named_by_each_tool(
    state_no_sim: SessionState,
):
    """Guards against a tool that refuses an ``o:`` cursor without saying how to start again."""
    for tool, said in (await _each_tool(state_no_sim, "o:100")).items():
        assert _EARLIER_OFFSET in said, tool


@pytest.mark.asyncio
async def test_a_view_cursor_of_an_earlier_release_is_named_by_each_tool(
    state_no_sim: SessionState,
):
    """Guards against a tool that refuses a view cursor of an earlier release
    without saying how to start again."""
    cursor = encode_page_cursor("components", 100)
    for tool, said in (await _each_tool(state_no_sim, cursor)).items():
        assert _EARLIER_VIEW in said, tool


# ---------------------------------------------------------------------------
# One caller holds a page to its own cap
# ---------------------------------------------------------------------------


def test_only_the_jobs_list_cursor_argument_passes_a_cap_to_read_page():
    """Guards against a second caller of ``read_page`` holding a page to a
    cap of its own instead of its reader's."""
    found: list[str] = []
    for name, tree in modules().items():
        for scope in ast.walk(tree):
            if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(scope):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                if called == "read_page" and any(k.arg == "cap" for k in node.keywords):
                    found.append(f"{name}:{scope.name}")
    assert found == ["tools/jobs.py:_list_page"]


@pytest.mark.asyncio
async def test_a_list_page_read_with_no_cap_holds_what_a_call_with_no_limit_holds(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """Guards against a page of a stored jobs list, read by a caller that
    passes no ``cap``, that holds every remaining row instead of the rows a
    call with no ``limit`` holds."""
    cursor = await _list_cursor(state_no_sim, monkeypatch, count=120)
    found = await _base.read_page(cursor, state_no_sim, target=None)
    assert isinstance(found, presenter.Answer)
    assert found.page is not None
    assert found.page.cap == JOBS_PAGE_LIMIT
    shown = await _base.present_pages([found], target=None)
    assert len(shown["items"]) == JOBS_PAGE_LIMIT
