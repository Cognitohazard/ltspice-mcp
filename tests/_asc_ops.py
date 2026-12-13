"""Helpers for driving .asc op batches through the live ``edit_schematic`` tool.

The op appliers, the route planner, the post-op validation pass and the symbol
geometry layer are all reached the same way in production: one ``edit_schematic``
call carrying a batch of typed ops. These helpers wrap that call so a test can
say what it means (build this sheet, apply these ops, read that pin's geometry)
without repeating the revision-guard and view plumbing every time.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from ltspice_mcp.lib.sheet_findings import Finding
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic

#: Two resistors side by side on a blank sheet; R1.1<->R2.1 wired over the top,
#: R1.2 labeled.
DIVIDER_OPS: list[dict[str, Any]] = [
    {"op": "add_component", "reference": "R1", "symbol": "res", "x": 400, "y": 300},
    {"op": "add_component", "reference": "R2", "symbol": "res", "x": 700, "y": 300},
    {
        "op": "wire_pins",
        "from_pin": "R1.1",
        "to_pin": "R2.1",
        "waypoints": [{"x": 400, "y": 200}, {"x": 700, "y": 200}],
    },
    {"op": "add_net_label", "net": "vout", "pin": "R1.2"},
]
#: A divider deck, and one wired otherwise, to compare a built sheet with,
#: each led by the title line an LTspice export writes and a deck reader skips.
DIVIDER_DECK = "* divider\nVin in 0 5\nR1 in out 1k\nR2 out 0 2k\n.end\n"
DIVIDER_DECK_REWIRED = "* divider\nVin in 0 5\nR1 in out 1k\nR2 out mid 2k\nR3 mid 0 3k\n.end\n"


def sha_of(path: Path) -> str:
    """Current sha256 of a file, for the revision guard."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_at(path: Path) -> tuple[bytes, int, int]:
    """The file at ``path``, bytes and identity: a rewrite renames a new one into place."""
    st = path.stat()
    return path.read_bytes(), st.st_ino, st.st_mtime_ns


def _envelope(result: Any) -> dict[str, Any]:
    data = result.structured_content
    assert data is not None, "edit_schematic must always return structuredContent"
    return dict(data)


def blank_sheet_file(state: SessionState, name: str) -> Path:
    """Write an empty ``{name}.asc`` — setup, not the behaviour under test.

    ``edit_schematic`` requires at least one op, so a test that needs a bare
    sheet to mutate afterwards writes the same blank template the tool's
    base='blank' path starts from.
    """
    from ltspice_mcp.tools.schematic_edit import _BLANK_TEMPLATE

    path = Path(state.working_dir) / f"{name}.asc"
    path.write_text(_BLANK_TEMPLATE, encoding="utf-8", newline="\n")
    return path


async def build_sheet(
    state: SessionState,
    name: str,
    ops: list[dict[str, Any]] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """Create ``{name}.asc`` from a blank sheet and apply ``ops`` in one call.

    With no ops the sheet is written directly (the tool refuses an empty batch).
    """
    if not ops:
        blank_sheet_file(state, name)
        return {}
    return _envelope(
        await handle_edit_schematic(
            EditSchematicInput.model_validate(
                {"path": f"{name}.asc", "base": "blank", "ops": ops, **kw}
            ),
            state,
        )
    )


async def apply_ops(
    state: SessionState,
    path: str | Path,
    ops: list[dict[str, Any]],
    **kw: Any,
) -> dict[str, Any]:
    """Apply ``ops`` to an existing sheet, satisfying the revision guard.

    ``path`` is relative to the working directory: a bare name for a sheet in it.
    """
    target = Path(state.working_dir) / path
    payload: dict[str, Any] = {"path": str(path), "ops": ops, **kw}
    payload.setdefault("expected_sha256", sha_of(target))
    return _envelope(
        await handle_edit_schematic(EditSchematicInput.model_validate(payload), state)
    )


# --- op facts past the envelope -----------------------------------------------
#
# The envelope folds per-op geometry into paginated views and flattens the
# validation pass to message strings. A test about one op's facts or about the
# validation pass therefore reads the runner's own entries and the editor the
# batch mutated, taken from inside an ``edit_schematic`` call: every edit goes
# through the tool, so the sheet edit record holds it.


def load_editor(state: SessionState, path: Path):
    """The cached AscEditor for ``path`` — the one an op batch mutates."""
    from ltspice_mcp.lib.schematic_ops import get_asc_editor

    return get_asc_editor(path, state)


async def run_ops(
    state: SessionState,
    path: Path,
    ops: list[dict[str, Any]],
    *,
    stop_on_error: bool = True,
) -> tuple[list[dict[str, Any]], str | None, Any]:
    """Apply ``ops`` through ``edit_schematic``; return (entries, abort, editor).

    Entries are the runner's unified ``{index, op, ok, error, **op_result}``
    records, which carry the per-op geometry the response envelope pages away,
    and the editor is the one the call mutated: both are taken as the tool's
    own ``run_op_batch`` hands them back, the call otherwise untouched. A batch
    that goes on past a refused op (``stop_on_error=False``) is the tool's dry
    run, which writes nothing: read what it did off the returned editor.
    """
    from ltspice_mcp.tools import schematic_edit

    dry_run = not stop_on_error
    seen: list[tuple[list[dict[str, Any]], str | None, Any]] = []
    runner = schematic_edit.run_op_batch  # pyright: ignore[reportPrivateImportUsage]

    def observed(editor: Any, *args: Any, **kw: Any) -> tuple[list[dict[str, Any]], str | None]:
        entries, abort = runner(editor, *args, **kw)
        seen.append((entries, abort, editor))
        return entries, abort

    schematic_edit.run_op_batch = observed  # pyright: ignore[reportPrivateImportUsage]
    try:
        data = await apply_ops(state, path, ops, **({"dry_run": True} if dry_run else {}))
    finally:
        schematic_edit.run_op_batch = runner  # pyright: ignore[reportPrivateImportUsage]
    assert len(seen) == 1, f"edit_schematic ran no op batch: {data}"
    entries, abort, editor = seen[0]
    if abort is None and not dry_run:
        assert data["commit_state"] == "committed", data
    return entries, abort, editor


def editor_text(editor: Any) -> str:
    """The sheet ``editor`` holds, as the tool would write it."""
    from ltspice_mcp.tools.schematic_edit import (
        _render_editor_text,  # pyright: ignore[reportPrivateUsage]
    )

    return _render_editor_text(editor)


def sheet_findings(editor: Any) -> list[Finding]:
    """What ``edit_schematic`` finds of the sheet ``editor`` holds.

    Read as the tool reads them: off the scene of the editor's own rendering,
    with symbols found where the editor's pin geometry finds them.
    """
    from ltspice_mcp.lib.circuit_checks import sheet_findings_of
    from ltspice_mcp.lib.schematic_ops import symbols_of

    return sheet_findings_of(
        editor_text(editor), Path(editor.asc_file_path), symbols_of(editor)
    ).findings


def structured_warnings(editor: Any) -> list[dict[str, Any]]:
    """Those findings as the rows the ``preexisting`` view lists."""
    from ltspice_mcp.tools.schematic_edit import finding_row

    return [finding_row(found) for found in sheet_findings(editor)]


async def batch_view(
    state: SessionState,
    path: Path,
    ops: list[dict[str, Any]],
    *,
    stop_on_error: bool = True,
) -> dict[str, Any]:
    """One live op batch, presented as a flat dict of its own outputs.

    Nothing here is recomputed: ``results`` are the runner's own entries,
    ``saved`` is whether it aborted, and ``validation_warnings`` is the
    validation pass's output for the editor it mutated. An aborted batch saves
    nothing, so it carries no warnings about a state that was never written.
    """
    entries, abort, editor = await run_ops(state, path, ops, stop_on_error=stop_on_error)
    view: dict[str, Any] = {
        "results": entries,
        "saved": abort is None,
        "abort_reason": abort,
        "applied_count": sum(1 for e in entries if e["ok"]),
        "failed_count": sum(1 for e in entries if not e["ok"]),
        "editor": editor,
    }
    if abort is None:
        warnings = structured_warnings(editor)
        if warnings:
            view["validation_warnings"] = warnings
    return view


async def apply_one(
    state: SessionState,
    path: Path,
    op: dict[str, Any],
) -> dict[str, Any]:
    """Apply a single op and return its facts, re-raising a per-op refusal.

    The batch runner records a ``NetlistError``/``ValueError`` against the op
    rather than propagating it. A test about one op's contract wants the refusal
    itself, so this re-raises the error the runner recorded — the same message
    the caller reads off the response's ``failures`` entry.
    """
    from ltspice_mcp.errors import NetlistError

    entries, _, _ = await run_ops(state, path, [op])
    entry = entries[0]
    if not entry["ok"]:
        raise NetlistError(str(entry["error"]))
    return entry


async def add_component(
    state: SessionState,
    path: Path,
    reference: str,
    symbol: str,
    x: int,
    y: int,
    **kw: Any,
) -> dict[str, Any]:
    """Place one component through ``edit_schematic``; returns the op's facts."""
    return await apply_one(
        state,
        path,
        {"op": "add_component", "reference": reference, "symbol": symbol, "x": x, "y": y, **kw},
    )


async def wire_pins(
    state: SessionState,
    path: Path,
    from_pin: str | dict[str, int],
    to_pin: str | dict[str, int],
    waypoints: list[dict[str, int]] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """Wire two endpoints (a pin, a label, or {x, y}) through ``edit_schematic``;
    returns the op's facts."""
    op: dict[str, Any] = {"op": "wire_pins", "from_pin": from_pin, "to_pin": to_pin, **kw}
    if waypoints is not None:
        op["waypoints"] = waypoints
    return await apply_one(state, path, op)


async def add_net_label(state: SessionState, path: Path, net: str, **kw: Any) -> dict[str, Any]:
    """Place one net label through ``edit_schematic``; returns the op's facts."""
    return await apply_one(state, path, {"op": "add_net_label", "net": net, **kw})


async def _inspect_item(state: SessionState, query: dict[str, Any]) -> dict[str, Any]:
    """Run one ``inspect`` query and return its result item."""
    from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect

    result = await handle_inspect(InspectInput.model_validate({"queries": [query]}), state)
    data = result.structured_content
    assert data is not None
    return data["results"][0]


async def inspect_one(state: SessionState, query: dict[str, Any]) -> dict[str, Any]:
    """Run one ``inspect`` query and return its data, asserting it succeeded."""
    item = await _inspect_item(state, query)
    assert item["ok"], item
    return item["data"]


async def inspect_refusal(state: SessionState, query: dict[str, Any]) -> str:
    """Run one ``inspect`` query and return its error message, asserting it was refused."""
    item = await _inspect_item(state, query)
    assert not item["ok"], item
    return item["error"]["message"]


async def components_of(state: SessionState, path: Path, **kw: Any) -> dict[str, Any]:
    """Full component detail for a sheet, read through ``inspect``."""
    return await inspect_one(
        state, {"kind": "components", "path": str(path), "detail": "full", **kw}
    )
