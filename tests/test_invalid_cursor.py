"""A malformed cursor is the same failure on every tool that takes one.

Each argument that resumes a page is sent a cursor no tool minted, through the
server's own dispatch. Every one answers ``invalid_cursor`` with that kind's
one recovery step (``errors.ERROR_HINTS``), a call-level refusal and a failed
``inspect`` item alike, which sends the caller back to that tool's own cursor
rather than to a job check or a netlist lint.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import ERROR_HINTS, InvalidCursorError
from ltspice_mcp.server import call_tool
from ltspice_mcp.state import SessionState
from tests.conftest import SyncApi, call_tool_params, fake_request_context

GARBAGE = "garbage"
#: The recovery step every surface gives a cursor no tool minted.
_STEP = ERROR_HINTS[InvalidCursorError]


async def _call(state: SessionState, tool: str, arguments: dict[str, Any]) -> Any:
    return await call_tool(fake_request_context(state), call_tool_params(tool, arguments))


def _assert_invalid_cursor(result: Any) -> dict[str, Any]:
    assert result.is_error
    data = result.structured_content
    assert data is not None
    error = data.get("error")
    # jobs and edit_schematic report inside their envelope; the others raise.
    code = error["code"] if isinstance(error, dict) else data["code"]
    assert code == "invalid_cursor", data
    # jobs' hint is its message, then the step; the first reply of a session
    # carries the guide reminder after it.
    assert _STEP in data["hint"], data
    return data


class TestCallLevelCursors:
    @pytest.mark.parametrize("view", ["pin_legend", "label_only_pins", "touched", "preexisting"])
    async def test_edit_schematic_view_cursor(
        self, state_no_sim: SessionState, work_dir: Path, view: str
    ) -> None:
        data = _assert_invalid_cursor(
            await _call(
                state_no_sim,
                "edit_schematic",
                {
                    "path": str(work_dir / "sheet.asc"),
                    "ops": [],
                    "return_views": ["pin_legend"],
                    "view_cursors": {view: GARBAGE},
                },
            )
        )
        assert "verify_circuit" not in data["hint"]


class TestItemLevelCursors:
    async def test_inspect_page_cursor(self, state_no_sim: SessionState) -> None:
        result = await _call(
            state_no_sim, "inspect", {"queries": [{"kind": "page", "cursor": GARBAGE}]}
        )
        data = result.structured_content
        assert data is not None
        (item,) = data["results"]
        assert item["ok"] is False
        assert item["error"]["code"] == "invalid_cursor"
        assert item["error"]["hint"] == _STEP

    def test_inspect_page_cursor_through_the_python_api(self, state_no_sim: SessionState) -> None:
        data = SyncApi(state_no_sim).inspect(
            raw_page=True, queries=[{"kind": "page", "cursor": GARBAGE}]
        )
        (item,) = data["results"]
        assert item["ok"] is False
        assert item["error"] == {
            "code": "invalid_cursor",
            "message": item["error"]["message"],
            "hint": _STEP,
        }


class TestDecoders:
    """Every reader of a stored answer's cursor raises the one type."""

    def test_a_garbage_analysis_cursor_raises_the_cursor_error(self, work_dir: Path) -> None:
        from ltspice_mcp.lib import presenter
        from ltspice_mcp.lib.store import Store
        from ltspice_mcp.tools.analyze import OUTPUT_SCHEMA

        with pytest.raises(InvalidCursorError):
            presenter.open_page(
                GARBAGE, OUTPUT_SCHEMA, tool="analyze_results", store=Store(work_dir), gone=""
            )
