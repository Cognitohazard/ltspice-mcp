"""Tests for edit_schematic — the transactional, revision-guarded .asc author tool.

Covers the revision guard (sha match / mismatch / missing), the commit protocol
(staged write + rename-last, with crash injection before and after the rename),
a base:"blank" build reaching the same sheet as the same ops applied to an
existing one, each op's own facts under ``results``, the wiring metric and the
paginated touched / pin_legend / label_only_pins views, the refusal of every spelling of a render this tool no
longer has, the post-commit compare stage (success / mismatch / export
failure), an archetype-scale blank build, the sheet records the schematic
editor does not model (data labels written back, an unreadable line refused
by file and line), and the routes that leave a sheet's bytes as they were.
"""

from __future__ import annotations

import hashlib
import shutil
import threading
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from pydantic import TypeAdapter, ValidationError
from spicelib import AscEditor

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import InvalidCursorError, NetlistError, PathSecurityError
from ltspice_mcp.lib.connectivity import build_on_wire_predicate
from ltspice_mcp.lib.encoding import decode_spice_bytes
from ltspice_mcp.lib.schematic_ops import (
    KEEPS_WIRING,
    OP_RESULT_FACTS,
    collect_component_geometry,
    get_asc_editor,
    run_op_batch,
)
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import schematic_edit as se
from ltspice_mcp.tools._base import as_sent
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.schematic_edit import (
    EditSchematicInput,
    complete_edit_schematic_data,
    evaluate_edit_schematic,
    handle_edit_schematic,
)
from tests import _fake_netlister as fake_netlister
from tests._asc_ops import (
    DIVIDER_DECK,
    DIVIDER_DECK_REWIRED,
    DIVIDER_OPS,
    apply_ops,
    build_sheet,
    file_at,
    sheet_findings,
)
from tests._schematic_fixtures import BOX2_ASY, write_file
from tests.ltspice_recorder import INPUTS
from tests.test_api_reference import _op_kinds
from tests.test_verify_circuit import ACROSS_WIRE_SHEET
from tests.test_verify_circuit import _run as run_verify_circuit

# Validates a raw op dict into the tool's own op union, so the control path
# below builds exactly the op objects the tool would have built.
_OPS_ADAPTER = TypeAdapter(list[se.ConsolidatedOp])


def _assert_schema(result) -> dict:
    data = result.structured_content
    assert data is not None
    jsonschema.Draft202012Validator(se._OUTPUT_SCHEMA).validate(data)
    return data


def _edit_input(**kw) -> EditSchematicInput:
    """Build the input from kwargs via model_validate so op dicts validate at
    runtime without tripping the static arg-type check on the op union."""
    return EditSchematicInput.model_validate(kw)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file()
    }


_DIVIDER_OPS = DIVIDER_OPS


async def _build_blank(state: SessionState, name: str, ops: list[dict], **kw) -> dict:
    result = await handle_edit_schematic(
        _edit_input(path=f"{name}.asc", base="blank", ops=ops, **kw), state
    )
    return _assert_schema(result)


# ---------------------------------------------------------------------------
# Blank-build parity + basic commit
# ---------------------------------------------------------------------------


async def test_blank_build_parity_with_the_shared_op_runner(asc_state, work_dir):
    """base:"blank" writes the same .asc the shared op runner produces directly.

    The tool wraps the runner in a revision guard, a staged write and a view
    pass; none of that may alter the geometry the ops describe. Driving the
    runner against the same blank template is the control.
    """
    data = await _build_blank(asc_state, "parity_edit", _DIVIDER_OPS)
    assert data["outcome"] == "complete"
    assert data["commit_state"] == "committed"

    control = work_dir / "parity_runner.asc"
    control.write_text(se._BLANK_TEMPLATE, newline="\n")
    editor = get_asc_editor(control, asc_state)
    ops = _OPS_ADAPTER.validate_python(_DIVIDER_OPS)
    _, abort = run_op_batch(editor, ops, control, stop_on_error=True)
    assert abort is None
    editor.save_netlist(control)

    assert (work_dir / "parity_edit.asc").read_text() == control.read_text()


async def test_a_t_junction_endpoint_commits_through_the_whole_transaction(asc_state):
    """A wire_pins endpoint given as {x, y} on a wire's interior is carried
    through the tool's own validation, commit and touched view, which reads each
    op's pins by name and must pass over one that has none."""
    ops = [
        *_DIVIDER_OPS,
        {"op": "add_component", "reference": "R3", "symbol": "res", "x": 550, "y": 100},
        {"op": "wire_pins", "from_pin": "R3.2", "to_pin": {"x": 550, "y": 200}},
    ]
    data = await _build_blank(asc_state, "tee_edit", ops)
    assert data["outcome"] == "complete"
    assert data["commit_state"] == "committed"
    touched = {row["ref"] for row in data["views"]["touched"]["items"]}
    assert "R3" in touched


# The divider's route over the top leaves this rail along y=200; the res
# fixture's pins sit 48 above and below its origin, so R1.2 and R2.2 are at
# y=348.
_RAIL = {"from": _DIVIDER_OPS[2]["waypoints"][0], "to": _DIVIDER_OPS[2]["waypoints"][1]}
_BOTTOM = {"from": {"x": 400, "y": 348}, "to": {"x": 700, "y": 348}}

_FACT_OPS: list[dict] = [
    *_DIVIDER_OPS,
    {"op": "add_component", "reference": "R3", "symbol": "res", "x": 550, "y": 100},
    # 5: a stem from R3 ending on the rail's interior
    {"op": "wire_pins", "from_pin": "R3.2", "to_pin": {"x": 550, "y": 200}},
    # 6 and 7: the same straight run twice
    {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.2"},
    {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.2"},
]

_FACT_RESULTS: list[dict] = [
    {
        "index": 5,
        "op": "wire_pins",
        "junctions": [{"x": 550, "y": 200, "via": "tee", "wire": _RAIL}],
    },
    {"index": 7, "op": "wire_pins", "already_present": [_BOTTOM]},
]


@pytest.mark.parametrize("dry_run", [False, True], ids=["commit", "dry_run"])
async def test_the_response_carries_each_ops_own_facts(asc_state, dry_run: bool):
    """What an op found on the sheet reaches the caller as a field, not text.

    A T onto a wire's interior names the wire it joined; a route already on
    the sheet names the segments it did not redraw. Both used to stop at the
    op runner, so the caller could learn of neither from the response. The
    ops that found nothing, the plain routes included, have no entry.
    """
    data = await _build_blank(asc_state, "facts", _FACT_OPS, dry_run=dry_run)

    assert data["outcome"] == "complete"
    assert data["results"] == _FACT_RESULTS


def test_every_op_declaring_result_facts_is_an_op_this_tool_takes():
    # A misspelt key would relay nothing for that op, without an error.
    assert set(OP_RESULT_FACTS) <= _op_kinds()


def test_every_op_said_to_keep_wiring_is_an_op_this_tool_takes():
    # A misspelt name would list pins for that op, without an error.
    assert _op_kinds() >= KEEPS_WIRING


async def test_a_value_set_on_several_ops_is_said_once_of_the_sheet(asc_state):
    """A subcircuit given an opamp's complexity label by three ops holds it
    once when the batch ends, and the sheet says so once, of the part, not of
    each op that set it."""
    level = {"op": "set_component_value", "reference": "X1", "value": "Level.2"}
    # Its own Prefix makes the part a subcircuit call.
    place = {"op": "add_component", "reference": "X1", "symbol": "res", "x": 400, "y": 300}
    ops = [{**place, "attributes": {"Prefix": "X"}}]
    ops += [level] * 3

    data = await _build_blank(asc_state, "dupwarn", ops)

    said = [w for w in data["warnings"] if "complexity-level label" in w]
    assert len(said) == 1
    assert said[0].startswith("X1: Value 'Level.2'")


async def test_committed_sha_matches_file(asc_state, work_dir):
    data = await _build_blank(asc_state, "shacheck", _DIVIDER_OPS)
    assert data["sha256"] == _sha(work_dir / "shacheck.asc")


# ---------------------------------------------------------------------------
# Revision guard
# ---------------------------------------------------------------------------


async def test_existing_edit_requires_and_honors_sha(asc_state, work_dir):
    first = await _build_blank(asc_state, "rev", _DIVIDER_OPS)
    sha0 = first["sha256"]

    add_r3 = [{"op": "add_component", "reference": "R3", "symbol": "res", "x": 1000, "y": 300}]
    ok = _assert_schema(
        await handle_edit_schematic(
            _edit_input(path="rev.asc", expected_sha256=sha0, ops=add_r3), asc_state
        )
    )
    assert ok["outcome"] == "complete"
    assert ok["sha256"] != sha0
    assert "R3" in (work_dir / "rev.asc").read_text()


@pytest.mark.parametrize("stale_caller", ["same_session", "other_session"])
async def test_stale_sha_returns_revision_conflict(config, work_dir, asc_symbols, stale_caller):
    """A commit carrying a stale sha is refused, writes nothing, and names the
    revision now in force, so the retry needs no re-read.

    Without the current sha the caller learns only that its token is stale and
    has to go fetch the current one. The stale caller may be the session that
    moved the file or a second session over the same directory, which never
    cached the sheet: the sha is checked against the file inside the edit guard.
    The two commits run one after the other; this is not a concurrency test.
    """
    session_a = SessionState.create(config, available={})
    stale = (
        session_a if stale_caller == "same_session" else SessionState.create(config, available={})
    )
    first = await _build_blank(session_a, "conflict", _DIVIDER_OPS)
    sha0 = first["sha256"]

    def add(ref: str, x: int) -> list[dict]:
        return [{"op": "add_component", "reference": ref, "symbol": "res", "x": x, "y": 300}]

    winner = _assert_schema(
        await handle_edit_schematic(
            _edit_input(path="conflict.asc", expected_sha256=sha0, ops=add("R3", 1000)),
            session_a,
        )
    )
    assert winner["outcome"] == "complete"
    current = _sha(work_dir / "conflict.asc")

    loser = _assert_schema(
        await handle_edit_schematic(
            _edit_input(path="conflict.asc", expected_sha256=sha0, ops=add("R4", 1300)),
            stale,
        )
    )
    assert loser["outcome"] == "failed"
    assert loser["error"]["code"] == "revision_conflict"
    # Full error envelope: a revision conflict is retryable, nothing was written.
    assert loser["error"]["stage"] == "revision_check"
    assert loser["error"]["retryable"] is True
    assert loser["error"]["commit_state"] == "not_started"
    assert loser["commit_state"] == "not_committed"
    assert loser["sha256"] == current
    # Nothing written: the file is unchanged and R4 never landed.
    assert _sha(work_dir / "conflict.asc") == current
    assert "R4" not in (work_dir / "conflict.asc").read_text()


async def test_first_edit_commits_with_the_digest_inspect_reported(asc_state, work_dir):
    """A fresh session must be able to obtain its first edit token through the
    product: read the sheet, edit it, one call each. Before inspect reported the
    digest, no read tool did — the only way to get one was to provoke an error
    or hash the file outside the server."""
    await _build_blank(asc_state, "firstedit", _DIVIDER_OPS)
    (found,) = (
        await handle_inspect(
            InspectInput.model_validate(
                {"queries": [{"kind": "components", "path": "firstedit.asc"}]}
            ),
            asc_state,
        )
    ).structured_content["results"]

    committed = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="firstedit.asc",
                expected_sha256=found["data"]["sha256"],
                ops=[
                    {
                        "op": "add_component",
                        "reference": "R3",
                        "symbol": "res",
                        "x": 1000,
                        "y": 300,
                    }
                ],
            ),
            asc_state,
        )
    )
    assert committed["outcome"] == "complete"
    assert "R3" in (work_dir / "firstedit.asc").read_text()


async def test_missing_expected_sha_refusal_hands_back_the_current_digest(asc_state, work_dir):
    """The guard stands — nothing is written without the token — but the
    refusal is what the caller reads next, so it carries the digest they need
    instead of sending them off to fetch it. Otherwise the first edit of every
    session pays a refused call plus a read before anything can commit."""
    await _build_blank(asc_state, "needsha", _DIVIDER_OPS)
    current = _sha(work_dir / "needsha.asc")
    before = (work_dir / "needsha.asc").read_bytes()

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="needsha.asc",
                ops=[
                    {
                        "op": "add_component",
                        "reference": "R3",
                        "symbol": "res",
                        "x": 1000,
                        "y": 300,
                    }
                ],
            ),
            asc_state,
        )
    )

    assert data["outcome"] == "failed"
    assert data["commit_state"] == "not_committed"
    assert data["error"]["code"] == "expected_sha256_required"
    assert data["sha256"] == current
    assert current in data["error"]["message"]
    assert (work_dir / "needsha.asc").read_bytes() == before


async def test_dry_run_needs_no_expected_sha_and_hands_back_the_digest(asc_state, work_dir):
    """The token prevents a lost update, which only a write can cause. A dry run
    used to be refused without it, so validating an edit cost a read first."""
    await _build_blank(asc_state, "drysha", _DIVIDER_OPS)
    target = work_dir / "drysha.asc"
    current = _sha(target)
    before = _fingerprint(work_dir)

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="drysha.asc",
                dry_run=True,
                ops=[{"op": "set_component_value", "reference": "R2", "value": "4k7"}],
            ),
            asc_state,
        )
    )

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "not_committed"
    assert "error" not in data
    assert data["sha256"] == current
    assert "expected_sha256" in data["hint"]
    assert "observations" not in data
    assert _fingerprint(work_dir) == before


async def test_op_less_read_needs_no_expected_sha(asc_state, work_dir):
    """Paging the preexisting view is an op-less read; it writes nothing."""
    await _build_blank(asc_state, "readsha", _DIVIDER_OPS)
    current = _sha(work_dir / "readsha.asc")

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(path="readsha.asc", ops=[], return_views=["pin_legend"]),
            asc_state,
        )
    )

    assert data["outcome"] == "complete"
    assert {row["ref"] for row in data["views"]["pin_legend"]["items"]} == {"R1", "R2"}
    assert data["sha256"] == current
    assert _sha(work_dir / "readsha.asc") == current


async def test_dry_run_reports_a_stale_expected_sha_as_a_fact(asc_state, work_dir):
    await _build_blank(asc_state, "stalesha", _DIVIDER_OPS)
    current = _sha(work_dir / "stalesha.asc")
    stale = "0" * 64

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="stalesha.asc",
                expected_sha256=stale,
                dry_run=True,
                ops=[{"op": "set_component_value", "reference": "R2", "value": "4k7"}],
            ),
            asc_state,
        )
    )

    assert data["outcome"] == "complete"
    assert "error" not in data
    assert data["sha256"] == current
    (note,) = data["observations"]
    assert stale in note and current in note and "revision_conflict" in note
    assert {"stage": "revision_check", "ok": False, "error": "sha mismatch"} in data["stages"]
    # A commit quoting the same stale token is still refused.
    committed = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="stalesha.asc",
                expected_sha256=stale,
                ops=[{"op": "set_component_value", "reference": "R2", "value": "4k7"}],
            ),
            asc_state,
        )
    )
    assert committed["error"]["code"] == "revision_conflict"
    assert _sha(work_dir / "stalesha.asc") == current


# ---------------------------------------------------------------------------
# Commit-protocol crash injection
# ---------------------------------------------------------------------------


async def test_crash_before_rename_leaves_the_target_and_writes_nothing_else(
    asc_state, work_dir, monkeypatch
):
    first = await _build_blank(asc_state, "crash", _DIVIDER_OPS)
    sha0 = first["sha256"]

    def boom(_tmp, _target):
        raise RuntimeError("injected rename failure")

    monkeypatch.setattr(se, "_commit_rename", boom)

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="crash.asc",
                expected_sha256=sha0,
                ops=[
                    {
                        "op": "add_component",
                        "reference": "R3",
                        "symbol": "res",
                        "x": 1000,
                        "y": 300,
                    }
                ],
            ),
            asc_state,
        )
    )
    assert data["outcome"] == "failed"
    assert data["commit_state"] == "not_committed"
    # Full error envelope on the commit-failure path: a transient I/O fault is
    # retryable and the failed commit phase is named from the stage bookkeeping.
    assert data["error"]["code"] == "commit_failed"
    assert data["error"]["retryable"] is True
    assert data["error"]["commit_state"] == "not_started"
    assert data["error"]["stage"] in {"stage_asc", "rename"}
    assert data["build_id"]  # echoed
    # Target untouched.
    assert _sha(work_dir / "crash.asc") == sha0
    # Nothing else is written either: no staging temp, and no quarantined
    # draft beside the target. The caller still holds its own ops, and the
    # response names the stage that failed.
    assert not list(work_dir.glob("crash.asc.staging-*"))
    assert not list(work_dir.glob("crash.draft-*.asc"))
    # The cached editor the ops mutated is evicted, so the next read parses the
    # untouched file instead of returning the uncommitted R3.
    assert "R3" not in _cached_refs(asc_state, work_dir / "crash.asc")


def _cached_refs(state: SessionState, path: Path) -> set[str]:
    """References on the editor the session cache hands the next caller."""
    return {c.reference for c in get_asc_editor(path, state).components.values()}


async def test_render_failure_leaves_the_target_and_evicts_the_edited_editor(
    asc_state, work_dir, monkeypatch
):
    first = await _build_blank(asc_state, "render", _DIVIDER_OPS)
    target = work_dir / "render.asc"
    original = target.read_bytes()

    def partial_then_fail(_editor, sink):
        # Write a truncated sheet to whatever sink the tool hands over, then
        # fail, so a sink that is the target itself would corrupt it.
        partial = "Version 4\nSHEET 1 0 0\n"
        if hasattr(sink, "write"):
            sink.write(partial)
        else:
            Path(sink).write_text(partial, encoding="utf-8", newline="\n")
        raise OSError("disk full")

    monkeypatch.setattr(AscEditor, "save_netlist", partial_then_fail)
    op = {"op": "add_component", "reference": "R3", "symbol": "res", "x": 1000, "y": 300}
    with pytest.raises(OSError, match="disk full"):
        await handle_edit_schematic(
            _edit_input(path="render.asc", expected_sha256=first["sha256"], ops=[op]),
            asc_state,
        )
    monkeypatch.undo()

    assert target.read_bytes() == original
    assert not list(work_dir.glob("render.asc.staging-*"))
    assert "R3" not in _cached_refs(asc_state, target)


async def test_crash_after_rename_stays_committed(asc_state, work_dir, monkeypatch):
    (work_dir / "ref.cir").write_text("Vin in 0 5\nR1 in out 1k\nR2 out 0 2k\n.end\n")

    async def boom_export(_copy, _state):
        raise RuntimeError("injected export failure")

    monkeypatch.setattr(se, "_export_asc_to_netlist", boom_export)

    data = await _build_blank(
        asc_state, "aftercommit", _DIVIDER_OPS, compare={"reference": "ref.cir"}
    )
    # The rename succeeded, so the sheet is committed even though a post-rename
    # (reference-export) stage failed. The failed stage is the shortfall that
    # keeps the call off "complete".
    assert data["outcome"] == "partial"
    assert data["commit_state"] == "committed"
    assert (work_dir / "aftercommit.asc").is_file()
    assert data["verification"]["export_error"]
    assert data["verification"]["equivalent"] is None


# ---------------------------------------------------------------------------
# The former "connect" spelling of wire_pins is not accepted
# ---------------------------------------------------------------------------


def test_connect_op_rejected_by_model():
    with pytest.raises(ValidationError):
        _edit_input(
            path="x.asc",
            ops=[{"op": "connect", "from_pin": "R1.1", "to_pin": "R2.1"}],
        )


def test_connect_absent_from_input_schema():
    from ltspice_mcp.tools._base import registry

    reg = next(r for r in registry._registered if r.definition.name == "edit_schematic")
    import json

    schema_text = json.dumps(reg.definition.input_schema)
    # No op literal "connect" anywhere in the schema (description prose aside).
    assert '"connect"' not in schema_text
    assert "wire_pins" in schema_text


# ---------------------------------------------------------------------------
# dry_run leaves everything untouched
# ---------------------------------------------------------------------------


async def test_dry_run_writes_nothing(asc_state, work_dir):
    first = await _build_blank(asc_state, "dry", _DIVIDER_OPS)
    sha0 = first["sha256"]

    before = _fingerprint(work_dir)

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="dry.asc",
                expected_sha256=sha0,
                dry_run=True,
                return_views=["pin_legend"],
                ops=[
                    {
                        "op": "add_component",
                        "reference": "R3",
                        "symbol": "res",
                        "x": 1000,
                        "y": 300,
                    }
                ],
            ),
            asc_state,
        )
    )
    assert data["outcome"] == "complete"
    assert data["commit_state"] == "not_committed"
    # Every op validated, geometry computed, nothing written.
    assert data["wiring"]["pins_total"] == 6  # R1, R2, R3
    assert {row["ref"] for row in data["views"]["pin_legend"]["items"]} == {"R1", "R2", "R3"}
    # Directory fingerprint and target sha both unchanged.
    assert _fingerprint(work_dir) == before
    assert _sha(work_dir / "dry.asc") == sha0
    assert not (work_dir / ".ltspice-mcp" / "renders").exists()


async def test_empty_ops_with_views_reads_the_sheet(asc_state, work_dir):
    """The whole-sheet pin table is only reachable through this tool, so a batch
    with no ops and a requested view is a read: nothing written, views returned."""
    first = await _build_blank(asc_state, "readonly", _DIVIDER_OPS)
    sha0 = first["sha256"]
    before = _fingerprint(work_dir)
    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="readonly.asc",
                expected_sha256=sha0,
                ops=[],
                return_views=["pin_legend"],
            ),
            asc_state,
        )
    )
    assert data["outcome"] == "complete"
    assert data["commit_state"] == "not_committed"
    assert {row["ref"] for row in data["views"]["pin_legend"]["items"]} >= {"R1", "R2"}
    assert _fingerprint(work_dir) == before
    assert _sha(work_dir / "readonly.asc") == sha0


async def test_empty_ops_without_views_is_rejected(asc_state):
    await _build_blank(asc_state, "noop", _DIVIDER_OPS)
    with pytest.raises(NetlistError, match="return_views"):
        await handle_edit_schematic(
            _edit_input(
                path="noop.asc",
                expected_sha256=_sha(Path(asc_state.working_dir) / "noop.asc"),
                ops=[],
                return_views=[],
            ),
            asc_state,
        )


async def test_dry_run_surfaces_all_op_failures(asc_state):
    await _build_blank(asc_state, "dryfail", _DIVIDER_OPS)
    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="dryfail.asc",
                expected_sha256=_sha(Path(asc_state.working_dir) / "dryfail.asc"),
                dry_run=True,
                ops=[
                    {"op": "set_component_value", "reference": "NOPE1", "value": "1k"},
                    {"op": "set_component_value", "reference": "NOPE2", "value": "2k"},
                ],
            ),
            asc_state,
        )
    )
    # Both bad ops surface at once (dry run does not stop on the first), and a
    # validation pass in which every op failed is not a complete call.
    assert len(data["failures"]) == 2
    assert data["outcome"] == "partial"


async def test_default_view_covers_only_the_refs_the_batch_touched(asc_state, work_dir):
    """An ack-shaped edit returns the geometry of what it edited, not the sheet.

    R8 adds one net label and used to be handed every pin on the sheet. The
    whole-sheet table is still one explicit ``return_views`` away. A part moved
    to where it already is was rewired as far as the reply knows, and is listed.
    """
    built = await _build_blank(asc_state, "touched-scope", _DIVIDER_OPS)
    assert {row["ref"] for row in built["views"]["touched"]["items"]} == {"R1", "R2"}
    assert "pin_legend" not in built["views"]

    follow_up = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="touched-scope.asc",
                expected_sha256=_sha(work_dir / "touched-scope.asc"),
                ops=[{"op": "move_component", "reference": "R2", "x": 700, "y": 300}],
            ),
            asc_state,
        )
    )

    assert [row["ref"] for row in follow_up["views"]["touched"]["items"]] == ["R2"]
    # Nothing was lost — the sheet still has both, on request.
    whole_sheet = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="touched-scope.asc",
                expected_sha256=_sha(work_dir / "touched-scope.asc"),
                return_views=["pin_legend"],
                ops=[{"op": "set_component_value", "reference": "R2", "value": "5k"}],
            ),
            asc_state,
        )
    )
    assert {row["ref"] for row in whole_sheet["views"]["pin_legend"]["items"]} == {"R1", "R2"}


async def test_the_parts_a_move_lists_are_the_ones_it_touched(asc_state, work_dir):
    """``move`` names its parts in a list of its own; they are the touched
    view's, as a part ``move_component`` names is."""
    await _build_blank(asc_state, "move-scope", _DIVIDER_OPS)

    moved = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="move-scope.asc",
                expected_sha256=_sha(work_dir / "move-scope.asc"),
                ops=[{"op": "move", "references": ["R2"], "dx": 160, "dy": 0, "drag": True}],
            ),
            asc_state,
        )
    )

    assert {row["ref"] for row in moved["views"]["touched"]["items"]} == {"R2"}


async def test_dry_run_seam_keeps_full_views_while_mcp_pages_them(asc_state, work_dir):
    args = _edit_input(
        path="dry-full.asc",
        base="blank",
        dry_run=True,
        return_views=["pin_legend"],
        view_limit=2,
        ops=_many_labeled_ops(5),
    )
    neutral = await evaluate_edit_schematic(args, asc_state)
    assert neutral.views is not None
    assert len(neutral.views.pin_legend) == 5
    assert len(neutral.views.label_only_pins) == 5
    complete = complete_edit_schematic_data(neutral, args)
    assert complete["views"]["pin_legend"]["items"] == list(neutral.views.pin_legend)
    assert complete["wiring"]["label_only_pins"]["items"] == list(neutral.views.label_only_pins)
    assert complete["views"]["pin_legend"]["truncated"] is False
    assert not (work_dir / "dry-full.asc").exists()

    mcp = _assert_schema(await handle_edit_schematic(args, asc_state))
    page = mcp["views"]["pin_legend"]
    # The same rows, as a reply sends them: without the fields that say nothing.
    assert page["items"] == as_sent(list(neutral.views.pin_legend[:2]), "edit_schematic")
    assert (page["total"], page["returned"], page["truncated"]) == (5, 2, True)
    assert page["total"] - page["returned"] == len(neutral.views.pin_legend) - 2


async def test_views_are_bound_to_the_committed_bytes_not_a_later_file_revision(
    asc_state,
    work_dir,
    monkeypatch,
):
    original_commit = se._commit_asc

    def commit_then_peer_revision(text, target, build_id, encoding, plot=None):
        outcome = original_commit(text, target, build_id, encoding, plot)
        if outcome.failed_stage is None:
            target.write_text("Version 4.1\nSHEET 1 880 680\nTEXT 32 32 Left 2 ;peer revision\n")
        return outcome

    monkeypatch.setattr(se, "_commit_asc", commit_then_peer_revision)
    args = _edit_input(
        path="interleaved.asc",
        base="blank",
        return_views=["pin_legend"],
        ops=_DIVIDER_OPS,
    )
    neutral = await evaluate_edit_schematic(args, asc_state)
    assert neutral.views is not None
    assert neutral.data["sha256"] == neutral.views.sha256
    assert neutral.views.sha256 != _sha(work_dir / "interleaved.asc")
    # The legend describes the bytes this transaction committed, not the
    # peer's revision that landed on the target a moment later.
    assert {row["ref"] for row in neutral.views.pin_legend} == {"R1", "R2"}

    complete = complete_edit_schematic_data(neutral, args)
    assert complete["sha256"] == neutral.views.sha256
    assert {row["ref"] for row in complete["views"]["pin_legend"]["items"]} == {
        "R1",
        "R2",
    }


# ---------------------------------------------------------------------------
# Wiring metric
# ---------------------------------------------------------------------------


async def test_wiring_metric_and_label_only(asc_state):
    data = await _build_blank(asc_state, "wiring", _DIVIDER_OPS)
    w = data["wiring"]
    assert w["pins_total"] == 4
    assert w["pins_wired"] == 2  # R1.1 and R2.1 on the wire
    assert w["pins_label_only"] == 1  # R1.2 carries "vout", no wire
    page = w["label_only_pins"]
    assert page["total"] == 1
    only = page["items"][0]
    assert only["pin"] == "R1.2"
    assert only["net"] == "vout"


# ---------------------------------------------------------------------------
# Findings scoped to the edit
# ---------------------------------------------------------------------------

# A sheet that already has problems before anyone edits it: four resistors with
# no wires (every free pin floats), two of them tied to their nets by a label
# alone, and a label sitting on nothing. Seven sheet findings, two label-only
# pins.
_UNTIDY_OPS: list[dict] = [
    {"op": "add_component", "reference": "R1", "symbol": "res", "x": 100, "y": 300},
    {"op": "add_component", "reference": "R2", "symbol": "res", "x": 300, "y": 300},
    {"op": "add_component", "reference": "R3", "symbol": "res", "x": 500, "y": 300},
    {"op": "add_component", "reference": "R4", "symbol": "res", "x": 700, "y": 300},
    {"op": "add_net_label", "net": "n3", "pin": "R3.1"},
    {"op": "add_net_label", "net": "n4", "pin": "R4.1"},
    {"op": "add_net_label", "net": "orphan", "x": 900, "y": 900},
]
_UNTIDY_FINDINGS = 7
_UNTIDY_LABEL_ONLY = 2


def _whole_sheet(state: SessionState, path: Path) -> tuple[list[str], list[str]]:
    """Every finding message and label-only pin on the sheet as committed.

    Read through a fresh parse of the file with the same validation pass the
    tool runs, so the control shares nothing with the envelope under test.
    """
    state.editors.invalidate(path)
    editor = get_asc_editor(path, state)
    labels = {(int(lbl.coord.X), int(lbl.coord.Y)) for lbl in editor.labels}
    wired = build_on_wire_predicate(
        [((int(w.V1.X), int(w.V1.Y)), (int(w.V2.X), int(w.V2.Y))) for w in editor.wires]
    )
    label_only = [
        f"{comp['ref']}.{pin['name']}"
        for comp in collect_component_geometry(editor)
        for pin in comp["pins"]
        if not wired((pin["x"], pin["y"])) and (pin["x"], pin["y"]) in labels
    ]
    return [found.detail for found in sheet_findings(editor)], label_only


async def _untidy_sheet(state: SessionState, name: str) -> Path:
    built = await _build_blank(state, name, _UNTIDY_OPS)
    assert built["commit_state"] == "committed"
    return Path(state.working_dir) / f"{name}.asc"


async def test_a_blank_build_withholds_nothing(asc_state):
    """Everything on a sheet built from blank is new, so everything is reported."""
    data = await _build_blank(asc_state, "untidy-blank", _UNTIDY_OPS)
    assert len(data["warnings"]) == _UNTIDY_FINDINGS
    assert data["wiring"]["label_only_pins"]["total"] == _UNTIDY_LABEL_ONLY
    assert data["preexisting"] == {
        "count": 0,
        "findings": 0,
        "label_only_pins": 0,
    }


async def test_an_edit_reports_what_it_introduced_and_counts_the_rest(asc_state):
    """Adding one unwired part reports that part's two floating pins, not the
    seven findings the sheet already had; those are counted, not listed."""
    sheet = await _untidy_sheet(asc_state, "untidy-add")

    data = await apply_ops(
        asc_state,
        sheet,
        [{"op": "add_component", "reference": "R5", "symbol": "res", "x": 1100, "y": 300}],
    )

    assert data["commit_state"] == "committed"
    assert data["warnings"] == [
        "Floating pin: R5.1 at (1100,252)",
        "Floating pin: R5.2 at (1100,348)",
    ]
    assert data["preexisting"]["findings"] == _UNTIDY_FINDINGS
    assert data["preexisting"]["label_only_pins"] == _UNTIDY_LABEL_ONLY
    assert data["preexisting"]["count"] == _UNTIDY_FINDINGS + _UNTIDY_LABEL_ONLY
    assert data["preexisting"]["cursor"]
    # structuredContent is all a structured-aware client reads, so the route
    # to the rest rides in the hint as well as in the schema.
    assert "predate" in data["hint"]
    assert "view_cursors.preexisting" in data["hint"]
    # Reported plus withheld is the whole sheet: nothing was dropped.
    whole, _ = _whole_sheet(asc_state, sheet)
    assert len(whole) == len(data["warnings"]) + data["preexisting"]["findings"]


@pytest.mark.parametrize(
    "ops",
    [
        pytest.param(
            [{"op": "set_component_value", "reference": "R1", "value": "2k"}],
            id="a_new_value_on_the_part_with_floating_pins",
        ),
        pytest.param(
            [{"op": "add_directive", "instruction": ".op", "x": 900, "y": 900}],
            id="a_directive_on_the_dangling_labels_point",
        ),
        pytest.param(
            [
                {"op": "move", "dx": 16, "dy": 0, "labels": [{"x": 900, "y": 900}]},
                {"op": "move", "dx": -16, "dy": 0, "labels": [{"x": 916, "y": 900}]},
            ],
            id="the_dangling_label_moved_away_and_back",
        ),
    ],
)
async def test_a_finding_the_batch_names_but_leaves_as_it_was_is_still_the_sheets(
    asc_state, ops: list[dict]
):
    """R1's floating pins and the orphan label at (900,900) predate the edit.
    A batch that gives R1 a new value, puts a directive on the label's point,
    or moves the label away and back names them but leaves each as it was: the
    finding is the sheet's, counted with the sheet's."""
    sheet = await _untidy_sheet(asc_state, "untidy-named")

    data = await apply_ops(asc_state, sheet, ops)

    assert "warnings" not in data
    assert data["preexisting"]["findings"] == _UNTIDY_FINDINGS


async def test_a_finding_at_a_routes_coordinate_endpoint_is_still_the_sheets(asc_state, work_dir):
    """The duplicated stub predates the edit; a route ending on its free end
    leaves it duplicated as it was, so it is counted with the sheet's."""
    await _build_blank(
        asc_state,
        "dup-stub",
        [
            {"op": "add_component", "reference": "R1", "symbol": "res", "x": 100, "y": 300},
            {"op": "add_component", "reference": "R2", "symbol": "res", "x": 300, "y": 300},
        ],
    )
    sheet = work_dir / "dup-stub.asc"
    # edit_schematic never draws a segment twice, so the duplicate is written raw.
    sheet.write_bytes(sheet.read_bytes() + b"WIRE 100 252 100 200\n" * 2)

    data = await apply_ops(
        asc_state,
        sheet,
        [
            {
                "op": "wire_pins",
                "from_pin": "R2.1",
                "to_pin": {"x": 100, "y": 200},
                "waypoints": [{"x": 300, "y": 200}],
            }
        ],
    )

    assert data["commit_state"] == "committed"
    assert not any(w.startswith("Duplicate wire") for w in data.get("warnings", []))
    assert data["preexisting"]["findings"] >= 1


# Two resistors drawn over one another, a comment inside them, and (written
# raw below) a wire straight through both with nothing on either end.
_CROWDED_OPS: list[dict] = [
    {"op": "add_component", "reference": "R1", "symbol": "res", "x": 100, "y": 300},
    {"op": "add_component", "reference": "R2", "symbol": "res", "x": 108, "y": 316},
    {"op": "add_component", "reference": "R3", "symbol": "res", "x": 500, "y": 300},
]
_OVERLAP = "R1 and R2: bounding boxes share a 24x80 region at (92,268)"


async def _crowded_sheet(state: SessionState, name: str) -> Path:
    built = await _build_blank(state, name, _CROWDED_OPS)
    assert built["commit_state"] == "committed"
    sheet = Path(state.working_dir) / f"{name}.asc"
    sheet.write_bytes(sheet.read_bytes() + b"WIRE 60 300 140 300\nTEXT 100 300 Left 2 ;a note\n")
    return sheet


async def _every_row(state: SessionState, sheet: Path) -> list[dict]:
    """Every finding of the sheet as an op-less read lists it: nothing is new to
    a read, so the preexisting view is the whole sheet."""
    data = await apply_ops(state, sheet, [], return_views=["preexisting"], view_limit=200)
    page = data["views"]["preexisting"]
    assert page["total"] == page["returned"]
    return [row for row in page["items"] if row["kind"] != "label_only_pin"]


async def test_an_edit_says_of_a_sheet_what_a_check_of_it_says(asc_state):
    """Sentence for sentence: the two tools read one list of findings."""
    sheet = await _crowded_sheet(asc_state, "crowded-both")

    rows = await _every_row(asc_state, sheet)
    checked = await run_verify_circuit(
        asc_state, path=str(sheet), checks=["symbols", "layout", "quality"]
    )

    assert sorted(row["message"] for row in rows) == sorted(
        finding["evidence"]["detail"] for finding in checked["findings"]
    )
    by_kind = Counter(row["kind"] for row in rows)
    assert by_kind == {
        "floating_pin": 6,
        "dangling_wire_end": 2,
        "symbol_overlap": 1,
        "wire_through_symbol": 2,
        "text_in_symbol_body": 2,
    }
    assert by_kind == Counter(finding["rule_id"] for finding in checked["findings"])


@pytest.mark.parametrize(
    ("ground_x", "across"),
    [
        # The base runs 157..193 at y=170, through the value's text, whose
        # core (its extent less the slack) runs x 49..163, y 165..177: only
        # the part of the triangle beyond 6 units from the point reaches it.
        (175, ["R1's text '{Rload*2}' at (168,168) is drawn across the ground at (175,170)"]),
        # The base starts at x=162, one unit into the text.
        (180, ["R1's text '{Rload*2}' at (168,168) is drawn across the ground at (180,170)"]),
        # The base starts at x=164, one unit clear of the text.
        (182, []),
    ],
)
async def test_both_tools_find_text_under_the_ground_triangle_ltspice_draws(
    asc_state, work_dir, ground_x, across
):
    """A ground's triangle is as wide and as deep as both builds draw it
    (draw/ground_flags), so text under its outer part is reported, by an edit
    and by a check alike, and text one unit clear of it is not."""
    sheet = work_dir / f"ground-{ground_x}.asc"
    sheet.write_text(
        "Version 4\nSHEET 1 880 680\n"
        "SYMBOL res 200 200 R180\nSYMATTR InstName R1\nSYMATTR Value {Rload*2}\n"
        f"FLAG {ground_x} 170 0\n",
        encoding="utf-8",
    )
    rows = await _every_row(asc_state, sheet)
    checked = await run_verify_circuit(asc_state, path=str(sheet), checks=["layout"])

    assert [row["message"] for row in rows if row["kind"] == "attribute_text_overlap"] == across
    assert [
        finding["evidence"]["detail"]
        for finding in checked["findings"]
        if finding["rule_id"] == "attribute_text_overlap"
    ] == across


async def test_a_reply_lists_every_rule_that_ran_with_what_it_found(asc_state):
    """A rule that found nothing is listed with zero, so it is told from one
    that did not run; the counts are of the sheet as it now is, what the batch
    is told of and what is counted as there before alike."""
    sheet = await _crowded_sheet(asc_state, "crowded-rules")

    data = await apply_ops(
        asc_state, sheet, [{"op": "set_component_value", "reference": "R3", "value": "2k"}]
    )
    checked = await run_verify_circuit(
        asc_state, path=str(sheet), checks=["symbols", "layout", "quality"]
    )

    assert data["rules_run"] == {
        "unresolved_symbol": 0,
        "shared_reference": 0,
        "dropped_wire": 0,
        "duplicate_parameter": 0,
        "subcircuit_value_slot": 0,
        "net_with_two_names": 0,
        "labels_on_one_point": 0,
        "joined_at_crossing": 0,
        "pin_inside_wire": 0,
        "unjoined_crossing": 0,
        "diagonal_wire": 0,
        "floating_pin": 6,
        "a_device_open_pins": 0,
        "dangling_wire_end": 2,
        "dangling_label": 0,
        "duplicate_wire": 0,
        "symbol_overlap": 1,
        "wire_through_symbol": 2,
        "attribute_text_overlap": 0,
        "sheet_text_overlap": 0,
        "label_over_component": 0,
        "text_in_symbol_body": 2,
        "stacked_directive": 0,
        "label_island": 0,
    }
    assert list(data["rules_run"]) == list(se.RULES)
    assert sum(data["rules_run"].values()) == (
        len(data.get("warnings", [])) + data["preexisting"]["findings"]
    )
    # A check of the same sheet ran all of them but the one its export check holds.
    assert checked["rules_run"] == {
        rule: count
        for rule, count in data["rules_run"].items()
        # The export check's rules, which this call did not ask for.
        if se.RULES[rule].check != "export"
    }


async def test_an_edit_reports_what_it_drew_badly(asc_state):
    """A part placed over another, and a wire left hanging by moving the part
    it ran to, are the batch's own."""
    await _build_blank(
        asc_state,
        "drawn-badly",
        [
            _CROWDED_OPS[0],
            _CROWDED_OPS[2],
            {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R3.1"},
        ],
    )
    data = await apply_ops(
        asc_state,
        "drawn-badly.asc",
        [_CROWDED_OPS[1], {"op": "move_component", "reference": "R3", "x": 700, "y": 300}],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    said = data["warnings"]
    assert _OVERLAP in said
    assert "Wire end at (500,252) meets no pin, net label, or other wire" in said
    # R1's free pin was there before, and R3's free pin moved with R3, free as
    # it was: neither is the batch's. R3.1, wired before the move, is.
    assert "Floating pin: R1.2 at (100,348)" not in said
    assert not any(line.startswith("Floating pin: R3.2") for line in said)
    assert any(line.startswith("Floating pin: R3.1") for line in said)
    assert data["preexisting"]["findings"] == 2


@pytest.mark.parametrize("op", ["remove_component", "move_component"])
async def test_a_wire_a_later_op_removes_is_not_said_to_hang(asc_state, op):
    """A wire left on a part's former pin is judged on the finished sheet, so
    one the batch goes on to remove is mentioned nowhere in the reply."""
    await _build_blank(
        asc_state,
        "left-then-removed",
        [
            {"op": "add_component", "reference": "R1", "symbol": "res", "x": 200, "y": 200},
            {"op": "add_component", "reference": "R2", "symbol": "res", "x": 200, "y": 400},
            {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.1"},
        ],
    )
    first = {"op": op, "reference": "R1"}
    if op == "move_component":
        first.update(x=600, y=200)
    data = await apply_ops(
        asc_state,
        "left-then-removed.asc",
        [first, {"op": "remove_wire", "pin": "R2.1"}],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    # The parts are left with no wire, and their pins are rightly said to float.
    assert [w for w in data["warnings"] if not w.startswith("Floating pin: ")] == []


# R1 and R3 with R4 standing between their top pins, level with them.
_ACROSS_R4_OPS: list[dict] = [
    _CROWDED_OPS[0],
    _CROWDED_OPS[2],
    {"op": "add_component", "reference": "R4", "symbol": "res", "x": 300, "y": 252},
    {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R3.1"},
]
_THROUGH_R4 = "Wire (100,252)->(500,252) passes through R4's body"


async def test_a_fact_of_the_finished_sheet_is_said_once(asc_state):
    """A part placed over another, a route drawn through a part and a label put
    on nothing are the finished sheet's to say. The op that did it adds no
    sentence of its own, so a reply does not say one thing twice."""
    data = await _build_blank(
        asc_state,
        "said-once",
        [
            *_ACROSS_R4_OPS,
            _CROWDED_OPS[1],
            {"op": "add_net_label", "net": "loose", "x": 900, "y": 900},
        ],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert [w for w in data["warnings"] if not w.startswith("Floating pin")] == [
        "Dangling label 'loose' at (900,900), which LTspice leaves out of the netlist",
        _OVERLAP,
        _THROUGH_R4,
    ]


async def test_a_label_wired_later_in_the_batch_is_never_called_loose(asc_state):
    """A label may be placed before the wire that reaches it. What is said is of
    the sheet the batch leaves, not of a moment inside it."""
    data = await _build_blank(
        asc_state,
        "label-first",
        [
            {"op": "add_net_label", "net": "out", "x": 300, "y": 252},
            _CROWDED_OPS[0],
            {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "net:out"},
        ],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert data["warnings"] == ["Floating pin: R1.2 at (100,348)"]
    assert data["rules_run"]["dangling_label"] == 0


async def test_a_route_already_drawn_through_a_part_is_not_the_batchs(asc_state):
    """Asked for again, a route that is there draws nothing. The wire through
    R4 was there before and is about no part or point the batch named, so it
    is counted with what the sheet already had and not said again."""
    built = await _build_blank(asc_state, "drawn-already", _ACROSS_R4_OPS)
    assert _THROUGH_R4 in built["warnings"]

    data = await apply_ops(
        asc_state,
        "drawn-already.asc",
        [_ACROSS_R4_OPS[3]],
        return_views=["preexisting"],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    (drawn,) = data["results"]
    assert drawn["already_present"] == [{"from": {"x": 100, "y": 252}, "to": {"x": 500, "y": 252}}]
    assert _THROUGH_R4 not in data.get("warnings", [])
    assert _THROUGH_R4 in [row["message"] for row in data["views"]["preexisting"]["items"]]


async def test_a_finding_the_batch_leaves_as_it_was_is_not_the_batchs(asc_state):
    """The overlap of R1 and R2 and R3's floating pins predate the edit. A new
    value on a part they name leaves each as it was, so none is the batch's:
    they are counted with what the sheet already had."""
    sheet = await _crowded_sheet(asc_state, "crowded-named")

    about_r2 = await apply_ops(
        asc_state,
        sheet,
        [{"op": "set_component_value", "reference": "R2", "value": "2k"}],
        return_views=["preexisting"],
    )
    about_r3 = await apply_ops(
        asc_state, sheet, [{"op": "set_component_value", "reference": "R3", "value": "2k"}]
    )

    assert _OVERLAP not in about_r2.get("warnings", [])
    assert _OVERLAP in [row["message"] for row in about_r2["views"]["preexisting"]["items"]]
    assert "warnings" not in about_r3


_ACROSS = "is drawn across wire (100,120)->(100,220)"


def _across_sheet(state: SessionState, name: str, value: str) -> Path:
    sheet = Path(state.working_dir) / f"{name}.asc"
    write_file(sheet, ACROSS_WIRE_SHEET.replace("{value}", value))
    return sheet


async def test_a_new_value_on_a_text_that_overlapped_before_is_not_the_batchs(asc_state):
    """The value's text crossed the wire before and crosses it after: the same
    finding, though its words changed."""
    sheet = _across_sheet(asc_state, "across-value", "{Rload*2}")

    data = await apply_ops(
        asc_state,
        sheet,
        [{"op": "set_component_value", "reference": "R1", "value": "{Rload*3}"}],
        return_views=["preexisting"],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert "warnings" not in data
    left = [row["message"] for row in data["views"]["preexisting"]["items"]]
    assert any(_ACROSS in message for message in left), left


async def test_what_a_moved_part_had_moves_with_it_and_is_not_the_batchs(asc_state):
    """Moved along the wire, the part keeps its text across it and its two pins
    on nothing: each finding is where the part took it, and none is new."""
    sheet = _across_sheet(asc_state, "across-move", "{Rload*2}")

    data = await apply_ops(
        asc_state, sheet, [{"op": "move", "dx": 0, "dy": 16, "references": ["R1"]}]
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert "warnings" not in data


async def test_a_value_that_makes_an_overlap_is_the_batchs(asc_state):
    """A short value stops short of the wire; the long one the batch sets
    crosses it, which the batch made."""
    sheet = _across_sheet(asc_state, "across-made", "1k")

    data = await apply_ops(
        asc_state,
        sheet,
        [{"op": "set_component_value", "reference": "R1", "value": "{Rload*2}"}],
    )

    assert [w for w in data["warnings"] if _ACROSS in w] == [
        f"R1's text '{{Rload*2}}' at (168,168) {_ACROSS}"
    ]


async def test_a_spiceline_the_batch_draws_across_a_wire_is_the_batchs(asc_state):
    """R1 shows its SpiceLine through a window of its own, across a wire, which
    both builds draw (``draw/attribute_windows``). Giving it a SpiceLine is the
    batch's, and the reply says that text now crosses the wire."""
    sheet = Path(asc_state.working_dir) / "spiceline.asc"
    write_file(
        sheet,
        "Version 4\nSHEET 1 880 680\nSYMBOL res 200 200 R0\nWINDOW 39 36 132 Left 2\n"
        "SYMATTR InstName R1\nSYMATTR Value 1k\nWIRE 276 320 276 360\n",
    )

    data = await apply_ops(
        asc_state,
        sheet,
        [
            {
                "op": "set_component_attribute",
                "reference": "R1",
                "attribute": "SpiceLine",
                "value": "tc=1",
            }
        ],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert data["warnings"] == [
        "R1's text 'tc=1' at (236,332) is drawn across wire (276,320)->(276,360)"
    ]


async def test_a_row_carries_every_part_and_point_of_its_finding(asc_state):
    sheet = await _crowded_sheet(asc_state, "crowded-rows")

    rows = {row["message"]: row for row in await _every_row(asc_state, sheet)}

    assert rows[_OVERLAP] == {
        "kind": "symbol_overlap",
        "ref": "R1",
        "refs": ["R1", "R2"],
        "x": 92,
        "y": 268,
        "points": [{"x": 92, "y": 268}, {"x": 116, "y": 348}],
        "message": _OVERLAP,
    }
    assert rows["Wire (60,300)->(140,300) passes through R2's body"] == {
        "kind": "wire_through_symbol",
        "ref": "R2",
        "x": 60,
        "y": 300,
        "points": [{"x": 60, "y": 300}, {"x": 140, "y": 300}],
        "message": "Wire (60,300)->(140,300) passes through R2's body",
    }
    assert rows["Text 'a note' at (100,300) is anchored inside R1's body"]["text"] == "a note"
    assert rows["Floating pin: R3.1 at (500,252)"] == {
        "kind": "floating_pin",
        "ref": "R3",
        "x": 500,
        "y": 252,
        "pin": "R3.1",
        "message": "Floating pin: R3.1 at (500,252)",
    }


async def test_what_the_editor_drops_on_reading_a_sheet_is_not_the_batchs(asc_state, work_dir):
    """spicelib reads a text line only with its ``!`` or ``;`` and writes back
    what it read, so a sheet with one that has neither is one line shorter once
    edited. The sheet before the batch is read the same way, or the two stacked
    directives left would be reported as something the batch did. A check of
    the file does not draw that line either: it reports it as a line it does
    not read."""
    sheet = work_dir / "three-texts.asc"
    sheet.write_text(
        "Version 4\nSHEET 1 880 680\n"
        "TEXT 16 16 Left 2 !.op\n"
        "TEXT 16 16 Left 2 ;a comment\n"
        "TEXT 16 16 Left 2 no marker\n",
        encoding="utf-8",
    )
    of_the_file = await run_verify_circuit(asc_state, path=str(sheet), checks=["quality"])
    assert [f["evidence"]["detail"] for f in of_the_file["findings"]] == [
        "2 directives/comments share anchor (16,16) — they render on top of each other"
    ]

    data = await apply_ops(
        asc_state,
        sheet,
        [{"op": "add_component", "reference": "R9", "symbol": "res", "x": 500, "y": 300}],
    )

    assert data["commit_state"] == "committed"
    assert data["warnings"] == [
        "Floating pin: R9.1 at (500,252)",
        "Floating pin: R9.2 at (500,348)",
    ]
    assert data["preexisting"]["findings"] == 1
    stacked = [
        row for row in await _every_row(asc_state, sheet) if row["kind"] == "stacked_directive"
    ]
    assert [row["count"] for row in stacked] == [2]


async def test_the_sheets_findings_are_read_off_the_event_loop(asc_state, monkeypatch):
    """Two scenes are built for an edit, each reading symbol files."""
    read_on: list[bool] = []
    real = se._findings_before_and_after

    def watched(before, after, target, resolver):
        read_on.append(threading.current_thread() is threading.main_thread())
        return real(before, after, target, resolver)

    monkeypatch.setattr(se, "_findings_before_and_after", watched)
    data = await _build_blank(asc_state, "off-loop", _CROWDED_OPS)

    assert data["commit_state"] == "committed"
    assert read_on == [False]


async def test_label_only_pins_are_scoped_and_reconcile_with_the_sheet_totals(asc_state):
    sheet = await _untidy_sheet(asc_state, "untidy-labels")

    data = await apply_ops(
        asc_state,
        sheet,
        [
            {"op": "add_component", "reference": "R6", "symbol": "res", "x": 1300, "y": 300},
            {"op": "add_net_label", "net": "n6", "pin": "R6.1"},
        ],
    )

    wiring = data["wiring"]
    assert [row["pin"] for row in wiring["label_only_pins"]["items"]] == ["R6.1"]
    # The metric stays whole-sheet; the list is what this edit did, and the
    # difference is counted rather than dropped.
    assert wiring["pins_label_only"] == _UNTIDY_LABEL_ONLY + 1
    assert (
        wiring["label_only_pins"]["total"] + data["preexisting"]["label_only_pins"]
        == wiring["pins_label_only"]
    )
    _, label_only = _whole_sheet(asc_state, sheet)
    assert len(label_only) == wiring["pins_label_only"]


@pytest.mark.parametrize(
    ("ops", "changed"),
    [
        (
            [
                {"op": "set_component_value", "reference": "R3", "value": "2k"},
                {"op": "set_component_value", "reference": "R3", "value": "3k"},
            ],
            # An attribute that was not there before has no "was".
            [{"Value": {"now": "2k"}}, {"Value": {"was": "2k", "now": "3k"}}],
        ),
        (
            # The second changes nothing, and says nothing.
            [
                {"op": "set_component_value", "reference": "R3", "value": "2k"},
                {"op": "set_component_value", "reference": "R3", "value": "2k"},
            ],
            [{"Value": {"now": "2k"}}],
        ),
        (
            [
                {
                    "op": "set_component_attribute",
                    "reference": "R3",
                    "attribute": "SpiceLine",
                    "value": "tc=0.001",
                }
            ],
            [{"SpiceLine": {"now": "tc=0.001"}}],
        ),
    ],
    ids=["value", "attribute", "value-unchanged"],
)
async def test_a_batch_that_changes_no_wiring_lists_no_pins(asc_state, ops, changed):
    """A value or an attribute leaves a part's pins where they were and joined
    as they were, so the reply lists none of them by default: its label-only
    pins stay counted under preexisting, and the touched view is empty. What
    each op changed is the reply instead, as it was and as it is now."""
    sheet = await _untidy_sheet(asc_state, "untidy-values")

    data = await apply_ops(asc_state, sheet, ops)

    assert "items" not in data["wiring"]["label_only_pins"]
    assert data["preexisting"]["label_only_pins"] == _UNTIDY_LABEL_ONLY
    assert "items" not in data["views"]["touched"]
    assert [entry["changed"] for entry in data["results"]] == changed


async def test_asking_for_the_preexisting_view_returns_the_rest_in_the_same_call(asc_state):
    sheet = await _untidy_sheet(asc_state, "untidy-ask")

    data = await apply_ops(
        asc_state,
        sheet,
        [{"op": "add_component", "reference": "R5", "symbol": "res", "x": 1100, "y": 300}],
        return_views=["touched", "preexisting"],
    )

    page = data["views"]["preexisting"]
    assert page["total"] == data["preexisting"]["count"]
    assert "listed in views.preexisting" in data["hint"]
    assert "next_cursor" not in page
    findings = [row["message"] for row in page["items"] if row["kind"] != "label_only_pin"]
    pins = [row["pin"] for row in page["items"] if row["kind"] == "label_only_pin"]
    assert sorted(pins) == ["R3.1", "R4.1"]
    whole, _ = _whole_sheet(asc_state, sheet)
    assert sorted(findings + data["warnings"]) == sorted(whole)


async def test_the_preexisting_cursor_pages_every_withheld_row(asc_state):
    """Echoing preexisting.cursor is the request: no return_views entry needed.
    An op-less read reports nothing as new, so its pages cover the whole sheet."""
    sheet = await _untidy_sheet(asc_state, "untidy-page")
    edit = await apply_ops(
        asc_state,
        sheet,
        [{"op": "add_component", "reference": "R5", "symbol": "res", "x": 1100, "y": 300}],
    )

    rows: list[dict] = []
    cursor = edit["preexisting"]["cursor"]
    for _ in range(10):
        page = await apply_ops(
            asc_state, sheet, [], view_cursors={"preexisting": cursor}, view_limit=3
        )
        assert page["commit_state"] == "not_committed"
        view = page["views"]["preexisting"]
        assert view["returned"] <= 3
        rows += view["items"]
        cursor = view.get("next_cursor")
        if cursor is None:
            break

    whole, label_only = _whole_sheet(asc_state, sheet)
    assert sorted(r["message"] for r in rows if r["kind"] != "label_only_pin") == sorted(whole)
    assert sorted(r["pin"] for r in rows if r["kind"] == "label_only_pin") == sorted(label_only)
    assert len(rows) == len(whole) + len(label_only)


async def test_an_echoed_cursor_returns_its_view_without_a_return_views_entry(asc_state):
    """The cursor is the request. A pin_legend cursor sent with the default
    return_views used to be validated and then ignored, so the page it asked
    for never came back."""
    built = await _build_blank(
        asc_state,
        "cursor-implies",
        _many_labeled_ops(5),
        return_views=["pin_legend"],
        view_limit=2,
    )
    sheet = Path(asc_state.working_dir) / "cursor-implies.asc"

    page = await apply_ops(
        asc_state,
        sheet,
        [],
        view_cursors={"pin_legend": built["views"]["pin_legend"]["next_cursor"]},
        view_limit=2,
    )

    assert [row["ref"] for row in page["views"]["pin_legend"]["items"]] == ["R2", "R3"]


async def test_a_label_only_pin_is_named_by_the_labels_at_its_coordinate(asc_state):
    """A label-only pin is on no wire, so its net holds only what sits at its
    coordinate: the label-only list names it from the labels there, without
    tracing the sheet, and must agree with the traced whole-sheet legend."""
    await _build_blank(
        asc_state,
        "label-only-nets",
        # The same name on the wired net as on the label-only pin: it may not
        # leak from one into the other's net name.
        [*_DIVIDER_OPS, {"op": "add_net_label", "net": "vout", "x": 550, "y": 200}],
    )
    sheet = Path(asc_state.working_dir) / "label-only-nets.asc"
    # A second name on the label-only pin. The tool refuses to write one (it
    # shorts two nets), so only a hand-written sheet carries it.
    with sheet.open("a", newline="\n") as handle:
        handle.write("FLAG 400 348 alias\n")

    data = await apply_ops(asc_state, sheet, [], return_views=["pin_legend", "preexisting"])

    traced = {
        # A pin no label names has no net.
        f"{row['ref']}.{pin['name']}": pin.get("net")
        for row in data["views"]["pin_legend"]["items"]
        for pin in row["pins"]
    }
    rows = [r for r in data["views"]["preexisting"]["items"] if r["kind"] == "label_only_pin"]
    assert [(row["pin"], row["net"]) for row in rows] == [("R1.2", "alias/vout")]
    assert all(row["net"] == traced[row["pin"]] for row in rows)


async def test_malformed_preexisting_cursor_is_rejected_before_the_sheet_is_written(asc_state):
    sheet = await _untidy_sheet(asc_state, "untidy-badcursor")
    before = sheet.read_bytes()
    with pytest.raises(InvalidCursorError, match="preexisting"):
        await apply_ops(
            asc_state,
            sheet,
            [{"op": "set_component_value", "reference": "R1", "value": "2k"}],
            view_cursors={"preexisting": "tampered"},
        )
    assert sheet.read_bytes() == before


async def test_the_python_seam_scopes_the_same_way_and_completes_the_view(asc_state):
    """One evaluator: the API gets the MCP's scoped lists, and the withheld rows
    complete rather than paged."""
    sheet = await _untidy_sheet(asc_state, "untidy-api")
    args = _edit_input(
        path=sheet.name,
        expected_sha256=_sha(sheet),
        dry_run=True,
        return_views=["preexisting"],
        view_limit=1,
        ops=[{"op": "add_component", "reference": "R5", "symbol": "res", "x": 1100, "y": 300}],
    )

    complete = complete_edit_schematic_data(await evaluate_edit_schematic(args, asc_state), args)

    assert complete["warnings"] == [
        "Floating pin: R5.1 at (1100,252)",
        "Floating pin: R5.2 at (1100,348)",
    ]
    view = complete["views"]["preexisting"]
    assert view["total"] == view["returned"] == _UNTIDY_FINDINGS + _UNTIDY_LABEL_ONLY
    assert view["truncated"] is False
    assert complete["preexisting"]["count"] == view["total"]


# ---------------------------------------------------------------------------
# Paginated views + cursor resumption
# ---------------------------------------------------------------------------


def _many_labeled_ops(n: int) -> list[dict]:
    ops: list[dict] = []
    for i in range(n):
        ref = f"R{i}"
        ops.append(
            {
                "op": "add_component",
                "reference": ref,
                "symbol": "res",
                "x": 200 + 200 * i,
                "y": 300,
            }
        )
        ops.append({"op": "add_net_label", "net": f"n{i}", "pin": f"{ref}.1"})
    return ops


async def test_view_pagination_cursor_resumption(asc_state):
    data = await _build_blank(
        asc_state, "pages", _many_labeled_ops(5), return_views=["pin_legend"], view_limit=2
    )
    # label_only_pins page 1
    lo1 = data["wiring"]["label_only_pins"]
    assert lo1["total"] == 5
    assert lo1["returned"] == 2
    assert lo1["truncated"] is True
    assert lo1["next_cursor"]
    # pin_legend page 1
    pl1 = data["views"]["pin_legend"]
    assert pl1["total"] == 5
    assert pl1["returned"] == 2

    seen_refs = [it["ref"] for it in pl1["items"]]
    seen_pins = [it["pin"] for it in lo1["items"]]
    cursor_lo = lo1.get("next_cursor")
    cursor_pl = pl1.get("next_cursor")
    # Walk the rest through cursor resumption.
    for _ in range(5):
        page = _assert_schema(
            await handle_edit_schematic(
                _edit_input(
                    path="pages.asc",
                    expected_sha256=_sha(Path(asc_state.working_dir) / "pages.asc"),
                    dry_run=True,
                    return_views=["pin_legend"],
                    view_limit=2,
                    view_cursors={"label_only_pins": cursor_lo, "pin_legend": cursor_pl},
                    # Ops that rewire every part without moving one keep the paged
                    # list identical across resume calls: add_net_label would change
                    # label_only membership, and an op rewiring none of the parts
                    # (a value change) would leave their label-only pins counted
                    # under preexisting. Each part is moved to where it is.
                    ops=[
                        {
                            "op": "move_component",
                            "reference": f"R{i}",
                            "x": 200 + 200 * i,
                            "y": 300,
                        }
                        for i in range(5)
                    ],
                ),
                asc_state,
            )
        )
        seen_pins += [it["pin"] for it in page["wiring"]["label_only_pins"]["items"]]
        seen_refs += [it["ref"] for it in page["views"]["pin_legend"]["items"]]
        cursor_lo = page["wiring"]["label_only_pins"].get("next_cursor")
        cursor_pl = page["views"]["pin_legend"].get("next_cursor")
        if cursor_lo is None and cursor_pl is None:
            break
    # Full coverage, no duplicates.
    assert len(seen_pins) == 5 and len(set(seen_pins)) == 5
    assert len(seen_refs) == 5 and len(set(seen_refs)) == 5


async def test_cross_view_cursor_rejected(asc_state):
    data = await _build_blank(asc_state, "xcursor", _many_labeled_ops(5), view_limit=2)
    legend_cursor = data["wiring"]["label_only_pins"].get("next_cursor")
    # Feeding a label_only_pins cursor to pin_legend is rejected up front.
    with pytest.raises(InvalidCursorError, match="pin_legend"):
        await handle_edit_schematic(
            _edit_input(
                path="xcursor.asc",
                expected_sha256=_sha(Path(asc_state.working_dir) / "xcursor.asc"),
                dry_run=True,
                view_cursors={"pin_legend": legend_cursor},
                ops=[{"op": "add_net_label", "net": "spare", "pin": "R0.2"}],
            ),
            asc_state,
        )


async def test_malformed_touched_cursor_is_rejected_before_the_sheet_is_written(asc_state):
    """A bad views.touched cursor must be caught with the other arguments.

    The touched view is paged after the commit, so a cursor only checked there
    rejects the call with the sheet already rewritten — the exact failure the
    up-front check exists to prevent.
    """
    await _build_blank(asc_state, "touchedcursor", _DIVIDER_OPS)
    sheet = Path(asc_state.working_dir) / "touchedcursor.asc"
    before = sheet.read_bytes()

    with pytest.raises(InvalidCursorError, match="touched"):
        await handle_edit_schematic(
            _edit_input(
                path="touchedcursor.asc",
                expected_sha256=_sha(sheet),
                return_views=["touched"],
                view_cursors={"touched": "tampered"},
                ops=[{"op": "add_net_label", "net": "spare", "pin": "R2.2"}],
            ),
            asc_state,
        )
    assert sheet.read_bytes() == before


# ---------------------------------------------------------------------------
# Views this tool does not have
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("view", ["render", "occupancy"])
async def test_a_view_this_tool_does_not_have_is_rejected(asc_state, view: str):
    """Strict validation rejects the variant at the schema, so no dead stub
    path can exist behind it.

    'render' is verify_circuit's — its policy carries a pixel cap, a delivery
    channel and a render-only mode this one never had — and 'occupancy' was
    measured against the plain views and produced no placement defect either
    way, so it was never shipped."""
    with pytest.raises(ValidationError):
        await _build_blank(asc_state, f"noview-{view}", _DIVIDER_OPS, return_views=[view])


async def test_the_edit_response_carries_no_render_block(asc_state):
    data = await _build_blank(asc_state, "norender", _DIVIDER_OPS)
    assert "render" not in data["views"]
    # Rendering was this tool's only artifact producer, so the key went with it.
    assert "artifacts" not in data


@pytest.mark.parametrize(
    "payload",
    [
        {"render": True},
        {"render_format": "svg"},
        {"render_scale": 2.0},
        {"reference": "ref.cir"},
        {"write_failed_draft": True},
        {"format": "json"},
    ],
    ids=["render", "render-format", "render-scale", "flat-reference", "draft", "format"],
)
def test_the_arguments_this_tool_no_longer_takes(payload: dict):
    """Each of these had somewhere better to be, or nothing to do.

    Drawing belongs to verify_circuit; the flat 'reference' was a second
    spelling of 'compare'; a failed batch writes nothing by design, so there
    was no draft to quarantine that the caller's own ops did not already
    describe; and 'format' chose a text rendering that structured-aware
    clients drop, which the other six tools stopped advertising.
    """
    with pytest.raises(ValidationError):
        _edit_input(path="gone.asc", base="blank", ops=_DIVIDER_OPS, **payload)


# ---------------------------------------------------------------------------
# Post-commit reference stage
# ---------------------------------------------------------------------------

_REF_DECK = DIVIDER_DECK
_REF_DECK_DIFFERENT = DIVIDER_DECK_REWIRED


@pytest.mark.parametrize("as_text", [False, True], ids=["file", "text"])
async def test_an_equivalent_comparison_commits_and_leaves_the_netlist_out(
    asc_state, work_dir, monkeypatch, as_text: bool
):
    """A confirmed match commits, completes, and does not echo the exported deck.

    The reference may be a file or, like verify_circuit's, netlist text. Every
    compare used to return the committed sheet's whole netlist, even when the
    verdict was ``equivalent: true``. That deck is equivalent to the reference
    the caller supplied, so it carried no fact the verdict did not, and every
    later turn re-read it.
    """
    (work_dir / "ref.cir").write_text(_REF_DECK, encoding="utf-8", newline="\n")

    async def fake_export(_copy, _state):
        return _REF_DECK

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    reference = _REF_DECK if as_text else "ref.cir"
    data = await _build_blank(asc_state, "refok", _DIVIDER_OPS, compare={"reference": reference})
    assert data["commit_state"] == "committed"
    assert data["outcome"] == "complete"
    assert data["verification"]["equivalent"] is True
    named = data["verification"]["reference"]
    if as_text:
        assert named == "inline netlist"
    else:
        assert Path(named).resolve() == (work_dir / "ref.cir").resolve()  # noqa: ASYNC240
    assert "netlist" not in data
    # Every stage completed, so none is listed.
    assert "stages" not in data


async def test_a_measurement_with_a_parenthesis_left_open_is_not_added(asc_state, work_dir):
    """LTspice 26 refused the recorded .meas like it and ran nothing
    (log/meas_bad_syntax), so the sheet is not written with it."""
    data = await _build_blank(
        asc_state,
        "open_meas",
        [{"op": "add_directive", "instruction": ".meas tran m MAX V(out", "x": 64, "y": 96}],
    )

    assert data["outcome"] == "failed", data
    assert data["commit_state"] == "not_committed"
    assert "Add the ) that closes the ( it opens." in data["error"]["message"]
    assert not (work_dir / "open_meas.asc").exists()


async def test_replace_directive_reports_what_it_changed(asc_state, work_dir):
    """One call changes a directive's text, and the reply says where it was,
    what it was and what it is now."""
    await _build_blank(
        asc_state, "repl", [{"op": "add_directive", "instruction": ".tran 1m", "x": 64, "y": 96}]
    )
    target = work_dir / "repl.asc"
    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="repl.asc",
                expected_sha256=_sha(target),
                ops=[
                    {
                        "op": "replace_directive",
                        "instruction": r"regex:^\.tran",
                        "text": ".tran 0 5m",
                    }
                ],
            ),
            asc_state,
        )
    )
    assert data["commit_state"] == "committed"
    (result,) = data["results"]
    assert result["text"] == {
        "kind": "directive",
        "x": 64,
        "y": 96,
        "was": ".tran 1m",
        "now": ".tran 0 5m",
    }
    assert "TEXT 64 96 Left 2 !.tran 0 5m" in target.read_text(encoding="utf-8")


async def test_replace_component_reports_what_it_did(asc_state, work_dir):
    """One call swaps a resistor for a capacitor whose pins sit nearer its
    middle: the reply names the old symbol and the wires that reach each pin's
    label where it moved, and the part keeps its name and value."""
    await _build_blank(
        asc_state,
        "swap",
        [
            {
                "op": "add_component",
                "reference": "R1",
                "symbol": "res",
                "x": 0,
                "y": 0,
                "value": "1k",
            },
            {"op": "add_net_label", "net": "in", "pin": "R1.1"},
            {"op": "add_net_label", "net": "0", "pin": "R1.2"},
        ],
    )
    target = work_dir / "swap.asc"
    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="swap.asc",
                expected_sha256=_sha(target),
                ops=[{"op": "replace_component", "reference": "R1", "symbol": "cap"}],
            ),
            asc_state,
        )
    )
    assert data["commit_state"] == "committed"
    (result,) = data["results"]
    assert result["was"] == "res"
    assert sorted((w["from"]["y"], w["to"]["y"]) for w in result["wires"]) == [
        (-32, -48),
        (32, 48),
    ]
    text = target.read_text(encoding="utf-8")
    assert "SYMBOL cap 0 0 R0" in text and "SYMATTR Value 1k" in text


async def test_a_dry_run_compares_the_sheet_it_would_write(asc_state, work_dir, monkeypatch):
    """A dry run with a reference returns the verdict on the sheet the batch
    would write, exported from a staged copy of it, and writes nothing."""
    staged: list[bytes] = []

    async def fake_export(copy, _state):
        staged.append(copy.read_bytes())
        return _REF_DECK

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    data = await _build_blank(
        asc_state, "drycmp", _DIVIDER_OPS, dry_run=True, compare={"reference": _REF_DECK}
    )
    assert data["commit_state"] == "not_committed"
    assert data["verification"]["equivalent"] is True
    assert data["outcome"] == "complete"
    assert "Reference netlist verified: equivalent." in data["hint"]
    assert not (work_dir / "drycmp.asc").exists()
    (sheet,) = staged
    assert decode_spice_bytes(sheet).count("SYMATTR InstName R") == 2


async def test_a_dry_run_reports_a_mismatch_with_the_netlist(asc_state, work_dir, monkeypatch):
    async def fake_export(_copy, _state):
        return _REF_DECK_DIFFERENT

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    data = await _build_blank(
        asc_state, "drydiff", _DIVIDER_OPS, dry_run=True, compare={"reference": _REF_DECK}
    )
    assert data["commit_state"] == "not_committed"
    assert data["verification"]["equivalent"] is False
    assert data["netlist"] == _REF_DECK_DIFFERENT
    assert data["outcome"] == "partial"
    assert {"stage": "reference", "ok": False} in data["stages"]
    assert not (work_dir / "drydiff.asc").exists()


async def test_a_dry_run_with_a_failed_op_says_it_compared_nothing(asc_state, monkeypatch):
    """With an op failed the batch would write nothing, so there is no sheet
    to compare, and the verification block says so."""

    async def fake_export(_copy, _state):
        raise AssertionError("nothing is exported when an op failed")

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    ops = [*_DIVIDER_OPS, {"op": "remove_component", "reference": "R9"}]
    data = await _build_blank(
        asc_state, "dryfail", ops, dry_run=True, compare={"reference": _REF_DECK}
    )
    assert data["failures"]
    verification = data["verification"]
    assert verification["equivalent"] is None
    assert verification["compare_error"] == (
        "an op failed, so this batch would write nothing to compare"
    )
    assert (
        "Reference check could not compare: an op failed, so this batch would write "
        "nothing to compare." in data["hint"]
    )


async def test_a_directive_difference_says_the_wiring_matched(asc_state, monkeypatch):
    """The reference check compares directives too: a sheet wired as the
    reference but with another analysis is not equivalent, and the verification
    says which part held."""

    async def fake_export(_copy, _state):
        return _REF_DECK.replace(".end", ".tran 0 1m\n.end")

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    reference = _REF_DECK.replace(".end", ".tran 0 2m\n.end")
    data = await _build_blank(asc_state, "refdir", _DIVIDER_OPS, compare={"reference": reference})
    verification = data["verification"]
    assert verification["equivalent"] is False
    assert verification["structurally_equivalent"] is True
    assert verification["directives_equivalent"] is False
    assert verification["comparison"]["directives_added"] == [".tran 0 1m"]
    assert verification["comparison"]["directives_removed"] == [".tran 0 2m"]


async def test_reference_outside_sandbox_names_the_text_alternative(asc_state):
    """A reference written outside allowed paths is rejected before anything is
    written, and the rejection says the deck's text can be passed instead."""
    with pytest.raises(PathSecurityError, match="netlist text itself"):
        await _build_blank(
            asc_state, "refout", _DIVIDER_OPS, compare={"reference": "/outside/ref.cir"}
        )


async def test_reference_structural_diff_reports_the_delta(asc_state, monkeypatch):
    """The compare argument is verify_circuit's: 'structural_diff' returns the
    added/removed/changed delta with the verdict derived from it."""

    async def fake_export(_copy, _state):
        return _REF_DECK_DIFFERENT

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    data = await _build_blank(
        asc_state,
        "refdiff",
        _DIVIDER_OPS,
        compare={"reference": _REF_DECK, "mode": "structural_diff"},
    )
    assert data["commit_state"] == "committed"
    comparison = data["verification"]["comparison"]
    assert comparison["mode"] == "structural_diff"
    assert comparison["components_added"] == ["R3"]
    # A node rewire is not a value change: structural_diff lists it under neither
    # 'changed' nor 'removed'; equivalence mode is the one that catches it.
    assert "components_removed" not in comparison
    assert data["verification"]["equivalent"] is False
    assert data["outcome"] == "partial"


async def test_reference_anchors_are_honoured(asc_state, monkeypatch):
    # The same divider with its nets renamed: wired alike, so it matches by
    # structure, but the name 'out' now sits on the source node instead of
    # the R1-R2 junction. Only an anchor on 'out' can tell the two apart.
    renamed = "* divider\nVin out 0 5\nR1 out mid 1k\nR2 mid 0 2k\n.end\n"

    async def fake_export(_copy, _state):
        return renamed

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    loose = await _build_blank(
        asc_state, "refloose", _DIVIDER_OPS, compare={"reference": _REF_DECK}
    )
    assert loose["verification"]["equivalent"] is True

    anchored = await _build_blank(
        asc_state, "refanchor", _DIVIDER_OPS, compare={"reference": _REF_DECK, "anchors": ["out"]}
    )
    comparison = anchored["verification"]["comparison"]
    assert comparison["mode"] == "equivalence"
    assert anchored["verification"]["equivalent"] is False
    assert [v["anchor"] for v in comparison["anchor_violations"]] == ["out"]


async def test_reference_mismatch_stays_committed(asc_state, work_dir, monkeypatch):
    (work_dir / "ref.cir").write_text(_REF_DECK)

    async def fake_export(_copy, _state):
        return _REF_DECK_DIFFERENT

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    data = await _build_blank(asc_state, "refbad", _DIVIDER_OPS, compare={"reference": "ref.cir"})
    assert data["commit_state"] == "committed"
    assert data["verification"]["equivalent"] is False
    # A difference is data, not a failure: the sheet stays committed.
    assert (work_dir / "refbad.asc").is_file()
    # The sheet's exported deck is the side of the difference to diagnose from.
    assert data["netlist"] == _REF_DECK_DIFFERENT


async def test_reference_mismatch_is_a_partial_outcome(asc_state, work_dir, monkeypatch):
    """A committed sheet that does not match its reference is not a clean call.

    verify_circuit already reports a non-equivalent comparison as ``partial``;
    the same comparison reached through edit_schematic's reference stage must
    say the same thing, or the caller is told the same mismatch is a shortfall
    on one tool and a clean result on the other.
    """
    (work_dir / "ref.cir").write_text(_REF_DECK)

    async def fake_export(_copy, _state):
        return _REF_DECK_DIFFERENT

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    data = await _build_blank(
        asc_state, "refpartial", _DIVIDER_OPS, compare={"reference": "ref.cir"}
    )
    assert data["verification"]["equivalent"] is False
    assert data["outcome"] == "partial"
    assert data["commit_state"] == "committed"


async def test_reference_export_failure_is_a_partial_outcome(asc_state, work_dir, monkeypatch):
    """An unexportable sheet leaves the comparison with no verdict at all.

    ``equivalent: null`` is the absence of a result, so it keeps the call off
    ``complete`` the same way a real difference does.
    """
    (work_dir / "ref.cir").write_text(_REF_DECK)

    async def boom_export(_copy, _state):
        raise RuntimeError("injected export failure")

    monkeypatch.setattr(se, "_export_asc_to_netlist", boom_export)
    data = await _build_blank(
        asc_state, "refnoverdict", _DIVIDER_OPS, compare={"reference": "ref.cir"}
    )
    assert data["verification"]["equivalent"] is None
    assert data["verification"]["export_error"]
    # Nothing exported, so there is no deck to return.
    assert "netlist" not in data
    assert data["outcome"] == "partial"
    assert data["commit_state"] == "committed"


async def test_rejected_reference_path_refuses_before_committing(asc_state, work_dir):
    """A reference outside allowed_paths is an argument fault, caught pre-commit.

    Resolving it in the post-commit stage instead wrote the sheet and then
    aborted with a bare raise, so the caller was told only "error" and never
    learned the new sha of the file it had just committed.
    """
    with pytest.raises(PathSecurityError):
        await _build_blank(
            asc_state,
            "denied_ref",
            _DIVIDER_OPS,
            compare={"reference": "/etc/ltspice-mcp-not-allowed.cir"},
        )
    # Nothing was written: the rejection lands before the commit protocol runs.
    assert not (work_dir / "denied_ref.asc").exists()
    assert not list(work_dir.glob("denied_ref.asc.staging-*"))


_ADD_R2 = [{"op": "add_component", "reference": "R2", "symbol": "res", "x": 400, "y": 96}]


@pytest.mark.edit_reply_per_platform(
    "the export's .lib line names a Windows install path, which Windows reads as "
    "absolute, WSL through its /mnt mount and other Linux as a relative name, so the "
    "equivalence check's include warnings differ"
)
@pytest.mark.parametrize("mode", ["equivalence", "structural_diff"])
async def test_asc_reference_is_exported_like_the_committed_sheet(
    asc_state, work_dir, monkeypatch, mode
):
    """An additive edit compared with the sheet it started from reports the
    addition and nothing else.

    The committed sheet reaches the comparison as its LTspice export, so the
    reference .asc has to as well: read through the schematic editor instead,
    every SpiceLine read as a changed component and the exporter's boilerplate
    as added directives, and the netlist graph lexed the schematic as SPICE.
    """
    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_netlister.export_asc_to_netlist)
    sheet = work_dir / "amp.asc"
    sheet.write_text(fake_netlister.amp_asc(), newline="\n")
    original = work_dir / "amp_orig.asc"
    original.write_text(fake_netlister.amp_asc(), newline="\n")

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="amp.asc",
                expected_sha256=_sha(sheet),
                ops=_ADD_R2,
                compare={"reference": "amp_orig.asc", "mode": mode},
            ),
            asc_state,
        )
    )

    assert data["commit_state"] == "committed"
    verification = data["verification"]
    assert verification.get("compare_error") is None
    comparison = verification["comparison"]
    if mode == "structural_diff":
        assert comparison["components_added"] == ["R2"]
        assert "components_removed" not in comparison
        assert "components_changed" not in comparison
        assert "directives_added" not in comparison
        assert "directives_removed" not in comparison
    else:
        assert [c["ref"] for c in comparison["added"]] == ["R2"]
        assert "removed" not in comparison
        assert "value_mismatches" not in comparison
    assert verification["equivalent"] is False
    # The reference was exported from a copy; nothing was written beside it.
    assert not (work_dir / "amp_orig.net").exists()


#: A symbol of the recorded symbol-search cases: a resistor under a name no
#: library has, which LTspice finds only beside the sheet.
_LOCAL_SYMBOL = INPUTS / "search" / "lib" / "part.asy"


@pytest.mark.edit_reply_per_platform(
    "the export's .lib line names a Windows install path, which Windows reads as "
    "absolute, WSL through its /mnt mount and other Linux as a relative name, so the "
    "comparison's include warnings differ"
)
@pytest.mark.parametrize(
    ("folder", "symbol"),
    [(".", "part"), ("lib", "lib\\part")],
    ids=["beside", "in-the-folder-its-name-says"],
)
async def test_a_symbol_saved_beside_the_sheet_is_found_by_the_compare_export(
    asc_state, work_dir, monkeypatch, folder, symbol
):
    """The commit-time compare exports copies of the sheet and of an ``.asc``
    reference elsewhere; each copy has the symbols saved beside its original,
    as LTspice finds them where the sheet stands: right beside it, or in the
    folder beside it that the symbol's name says (the symbol-beside-sheet
    recordings)."""
    (work_dir / folder).mkdir(exist_ok=True)
    shutil.copy(_LOCAL_SYMBOL, work_dir / folder / "part.asy")
    local = f"SYMBOL {symbol} 560 96 R0\nSYMATTR InstName R9\nSYMATTR Value 1k\n"
    sheet = work_dir / "amp.asc"
    sheet.write_text(fake_netlister.amp_asc(local), newline="\n")
    (work_dir / "amp_orig.asc").write_text(fake_netlister.amp_asc(local), newline="\n")
    monkeypatch.setattr(
        se, "_export_asc_to_netlist", fake_netlister.exporter_needing_symbols_beside(symbol)
    )

    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="amp.asc",
                expected_sha256=_sha(sheet),
                ops=_ADD_R2,
                compare={"reference": "amp_orig.asc", "mode": "structural_diff"},
            ),
            asc_state,
        )
    )

    verification = data["verification"]
    assert (verification.get("export_error"), verification.get("compare_error")) == (None, None)
    assert verification["comparison"]["components_added"] == ["R2"]
    assert "components_changed" not in verification["comparison"]


async def test_unexportable_asc_reference_is_a_compare_error(asc_state, work_dir, monkeypatch):
    """The committed sheet exported, the reference did not: nothing to compare
    against, so no verdict — and the sheet stays committed."""
    sheet = work_dir / "amp.asc"
    sheet.write_text(fake_netlister.amp_asc(), newline="\n")
    (work_dir / "amp_orig.asc").write_text(fake_netlister.amp_asc(), newline="\n")

    async def export_only_the_committed_sheet(asc_copy: Path, state: SessionState) -> str:
        netlist = await fake_netlister.export_asc_to_netlist(asc_copy, state)
        if "R2" not in netlist:  # the reference: the sheet before R2 was added
            raise RuntimeError("injected reference export failure")
        return netlist

    monkeypatch.setattr(se, "_export_asc_to_netlist", export_only_the_committed_sheet)
    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="amp.asc",
                expected_sha256=_sha(sheet),
                ops=_ADD_R2,
                compare={"reference": "amp_orig.asc", "mode": "structural_diff"},
            ),
            asc_state,
        )
    )

    assert data["commit_state"] == "committed"
    verification = data["verification"]
    assert verification.get("export_error") is None
    assert "injected reference export failure" in verification["compare_error"]
    assert verification["equivalent"] is None
    assert data["outcome"] == "partial"
    # No verdict is not a match: the sheet's deck is the half the caller has.
    assert "R2" in data["netlist"]


# ---------------------------------------------------------------------------
# Post-commit escapes still return a committed envelope
# ---------------------------------------------------------------------------


async def test_post_commit_reference_error_returns_committed_envelope(
    asc_state, work_dir, monkeypatch
):
    """An exception in the reference stage reports the commit, not a bare raise."""
    (work_dir / "ref.cir").write_text(_REF_DECK)

    def boom(*_a, **_kw):
        raise OSError("no space left on device")

    monkeypatch.setattr(se, "stage_sheet", boom)

    data = await _build_blank(asc_state, "refboom", _DIVIDER_OPS, compare={"reference": "ref.cir"})
    committed = work_dir / "refboom.asc"
    assert committed.is_file()
    # The caller learns the commit happened AND the sha it must edit against next.
    assert data["outcome"] == "partial"
    assert data["commit_state"] == "committed"
    assert data["sha256"] == _sha(committed)
    assert data["error"]["code"] == "post_commit_failed"
    assert data["error"]["stage"] == "reference"
    assert data["error"]["commit_state"] == "committed"
    assert "no space left on device" in data["error"]["message"]
    assert data["stages"][-1] == {
        "stage": "reference",
        "ok": False,
        "error": "no space left on device",
    }
    # And that sha is usable: the follow-up edit does not hit revision_conflict.
    nxt = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="refboom.asc",
                expected_sha256=data["sha256"],
                ops=[
                    {
                        "op": "add_component",
                        "reference": "R3",
                        "symbol": "res",
                        "x": 1000,
                        "y": 300,
                    }
                ],
            ),
            asc_state,
        )
    )
    assert nxt["outcome"] == "complete"


async def test_failure_after_a_completed_stage_is_not_reported_against_it(
    asc_state, work_dir, monkeypatch
):
    """One stage, one verdict: a later failure must not overwrite an earlier ok.

    The reference stage records its own outcome. An exception raised after it —
    in hint or envelope assembly — used to append a SECOND 'reference' entry with
    ok=false, leaving two entries for one stage with opposite verdicts and no way
    to tell the caller which of the two actually happened.
    """
    (work_dir / "ref.cir").write_text(_REF_DECK)

    async def fake_export(_copy, _state):
        return _REF_DECK

    def boom(*_a, **_kw):
        raise RuntimeError("hint assembly blew up")

    monkeypatch.setattr(se, "_export_asc_to_netlist", fake_export)
    monkeypatch.setattr(se, "_commit_hint", boom)

    data = await _build_blank(
        asc_state, "hintboom", _DIVIDER_OPS, compare={"reference": "ref.cir"}
    )
    assert data["commit_state"] == "committed"
    assert data["outcome"] == "partial"
    # The reference stage completed, so the one entry is the response stage's.
    assert data["stages"] == [{"stage": "response", "ok": False, "error": "hint assembly blew up"}]
    assert data["error"]["stage"] == "response"


async def test_post_commit_view_error_returns_committed_envelope(asc_state, work_dir, monkeypatch):
    """A view-assembly exception is post-commit too, and reports the same way."""

    def boom(*_a, **_kw):
        raise RuntimeError("legend blew up")

    monkeypatch.setattr(se, "paginate_view", boom)

    result = await handle_edit_schematic(
        _edit_input(path="viewboom.asc", base="blank", ops=_DIVIDER_OPS), asc_state
    )
    data = _assert_schema(result)
    committed = work_dir / "viewboom.asc"
    assert committed.is_file()
    assert data["commit_state"] == "committed"
    assert data["sha256"] == _sha(committed)
    assert data["error"]["stage"] == "views"
    assert "legend blew up" in data["error"]["message"]


# ---------------------------------------------------------------------------
# Op-failure transaction abort
# ---------------------------------------------------------------------------


async def test_bad_op_aborts_transaction_nothing_written(asc_state, work_dir):
    data = _assert_schema(
        await handle_edit_schematic(
            _edit_input(
                path="abort.asc",
                base="blank",
                ops=[
                    {
                        "op": "add_component",
                        "reference": "R1",
                        "symbol": "res",
                        "x": 400,
                        "y": 300,
                    },
                    {"op": "set_component_value", "reference": "GHOST", "value": "1k"},
                ],
            ),
            asc_state,
        )
    )
    assert data["outcome"] == "failed"
    assert data["commit_state"] == "not_committed"
    assert data["failures"][0]["op"] == "set_component_value"
    # Full error envelope: an op-application failure is a validation fault, so it
    # is not retryable, and nothing was written.
    assert data["error"]["code"] == "op_failed"
    assert data["error"]["stage"] == "apply_ops"
    assert "retryable" not in data["error"]
    assert data["error"]["commit_state"] == "not_started"
    assert not (work_dir / "abort.asc").exists()


# ---------------------------------------------------------------------------
# Which text a part's Value may be written with
# ---------------------------------------------------------------------------

#: Every way an op writes a part's Value: placing the part with ``value``,
#: placing it with a ``Value`` among its ``attributes``, and setting it on a
#: placed part with either op that can.
_VALUE_WRITERS = (
    "add_component value",
    "add_component attributes",
    "set_component_value",
    "set_component_attribute",
)


async def _write_value(
    state: SessionState, writer: str, symbol: str, value: str, prefix: str | None = None
) -> tuple[dict, bytes, bytes]:
    """Write ``value`` as the Value of part P1, placed from ``symbol`` with its
    own ``prefix`` when one is given, through ``writer``, one edit_schematic call.

    Returns the reply and the sheet's bytes before and after that call.
    """
    own = {"Prefix": prefix} if prefix else {}
    place = {"op": "add_component", "reference": "P1", "symbol": symbol, "x": 400, "y": 300}
    if writer.startswith("add_component"):
        other = {"op": "add_component", "reference": "R9", "symbol": "res", "x": 800, "y": 300}
        await build_sheet(state, "value_text", [{**other, "value": "1k"}])
        if writer == "add_component value":
            op = {**place, "value": value, **({"attributes": own} if own else {})}
        else:
            # The Value comes ahead of the Prefix, which still sets its class.
            op = {**place, "attributes": {"Value": value, **own}}
    else:
        await build_sheet(state, "value_text", [{**place, **({"attributes": own} if own else {})}])
        if writer == "set_component_value":
            op = {"op": "set_component_value", "reference": "P1", "value": value}
        else:
            op = {
                "op": "set_component_attribute",
                "reference": "P1",
                "attribute": "Value",
                "value": value,
            }
    path = Path(state.working_dir) / "value_text.asc"
    before = path.read_bytes()
    data = await apply_ops(state, path.name, [op])
    return data, before, path.read_bytes()


@pytest.mark.parametrize("writer", _VALUE_WRITERS)
@pytest.mark.parametrize("value", ["1 k tc=0.001", "1 k", "10k 2"])
async def test_a_value_a_resistor_would_read_as_another_node_is_refused_by_every_writer(
    asc_state, writer: str, value: str
):
    """LTspice writes a part's Value after its nodes, so a resistor's ``1 k``
    puts ``1`` in the value slot and ``k`` past it. set_component_value refused
    such a value while add_component and set_component_attribute wrote it."""
    data, before, after = await _write_value(asc_state, writer, "res", value)

    assert data["commit_state"] == "not_committed", data
    assert [f["index"] for f in data["failures"]] == [0]
    assert "R-class value is a single token" in data["failures"][0]["error"]
    assert after == before


@pytest.mark.parametrize("writer", _VALUE_WRITERS)
@pytest.mark.parametrize(
    ("symbol", "value"),
    [("voltage", "AC 1"), ("voltage", "PULSE(0 1 0 1n 1n 5n 10n)"), ("npn", "2N3904 2 off")],
)
async def test_a_value_with_spaces_its_class_reads_whole_is_written_by_every_writer(
    asc_state, writer: str, symbol: str, value: str
):
    """A source's spec and a transistor's area factor and ``off`` follow the
    model or the nodes as one value, so every writer takes them as given."""
    data, _before, _after = await _write_value(asc_state, writer, symbol, value)

    assert data["commit_state"] == "committed", data
    editor = AscEditor(str(Path(asc_state.working_dir) / "value_text.asc"))
    assert str(editor.get_component_value("P1")) == value


@pytest.mark.parametrize("writer", _VALUE_WRITERS)
@pytest.mark.parametrize(
    ("symbol", "prefix", "refused"),
    [("voltage", "R", True), ("res", "V", False)],
    ids=["source-symbol-as-resistor", "resistor-symbol-as-source"],
)
async def test_a_value_is_checked_for_the_class_the_parts_own_prefix_gives(
    asc_state, writer: str, symbol: str, prefix: str, refused: bool
):
    """A part's own Prefix sets the element letter it netlists as, ahead of its
    symbol's, so a source spec on a source symbol made a resistor is refused,
    and on a resistor symbol made a source is written, whichever writer sets it
    and whether the Prefix comes in the same op or was there before."""
    data, before, after = await _write_value(asc_state, writer, symbol, "AC 1", prefix)

    if refused:
        assert data["commit_state"] == "not_committed", data
        assert "R-class value" in data["failures"][0]["error"]
        assert after == before
    else:
        assert data["commit_state"] == "committed", data


@pytest.mark.parametrize(
    ("writer", "symbol", "prefix", "refused"),
    [
        ("set", "voltage", "R", True),
        ("set", "voltage", "I", False),
        ("clear", "res", "V", True),
        ("clear", "voltage", "I", False),
    ],
    ids=[
        "set-source-symbol-as-resistor",
        "set-source-symbol-as-current-source",
        "clear-resistor-symbol-made-a-source",
        "clear-source-symbol-made-a-current-source",
    ],
)
async def test_a_prefix_written_or_cleared_holds_the_parts_value_to_its_new_class(
    asc_state, writer: str, symbol: str, prefix: str, refused: bool
):
    """Setting or clearing a part's Prefix changes the element class it
    netlists as, so the Value it already has is checked for the new class, as
    add_component checks the same Value and Prefix placed in one op. A Prefix
    set to ``R`` on a source holding ``AC 1`` was written unchecked, leaving
    a resistor whose netlist reads ``1`` as another node."""
    value = "AC 1"
    if writer == "set":
        await build_sheet(
            asc_state,
            "value_text",
            [
                {
                    "op": "add_component",
                    "reference": "P1",
                    "symbol": symbol,
                    "x": 400,
                    "y": 300,
                    "value": value,
                }
            ],
        )
        op = {
            "op": "set_component_attribute",
            "reference": "P1",
            "attribute": "Prefix",
            "value": prefix,
        }
        final = {"Value": value, "Prefix": prefix}
    else:
        await build_sheet(
            asc_state,
            "value_text",
            [
                {
                    "op": "add_component",
                    "reference": "P1",
                    "symbol": symbol,
                    "x": 400,
                    "y": 300,
                    "attributes": {"Prefix": prefix, "Value": value},
                }
            ],
        )
        op = {
            "op": "set_component_attribute",
            "reference": "P1",
            "attribute": "Prefix",
            "value": "",
        }
        final = {"Value": value}
    path = Path(asc_state.working_dir) / "value_text.asc"
    before = path.read_bytes()

    data = await apply_ops(asc_state, path.name, [op])
    # The part the op would leave, placed in one op.
    placed = await build_sheet(
        asc_state,
        "value_placed",
        [
            {
                "op": "add_component",
                "reference": "P1",
                "symbol": symbol,
                "x": 400,
                "y": 300,
                "attributes": final,
            }
        ],
    )

    if refused:
        assert data["commit_state"] == "not_committed", data
        error = data["failures"][0]["error"]
        assert "R-class value" in error
        assert "set_component_value" in error
        assert path.read_bytes() == before
        assert placed["commit_state"] == "not_committed", placed
    else:
        assert data["commit_state"] == "committed", data
        assert placed["commit_state"] == "committed", placed
        editor = AscEditor(str(path))
        assert str(editor.get_component_value("P1")) == value


# ---------------------------------------------------------------------------
# Archetype-scale blank build (ops-at-scale through base:"blank")
# ---------------------------------------------------------------------------

_ARCHETYPE_OPS: list[dict] = [
    {"op": "add_component", "reference": "M1", "symbol": "nmos", "x": 400, "y": 300},
    {"op": "add_component", "reference": "D1", "symbol": "diode", "x": 700, "y": 300},
    {"op": "add_component", "reference": "E1", "symbol": "e", "x": 1000, "y": 300},
    {"op": "add_component", "reference": "G1", "symbol": "g", "x": 1300, "y": 300},
    {"op": "add_component", "reference": "R1", "symbol": "res", "x": 400, "y": 600},
    {"op": "add_component", "reference": "R2", "symbol": "res", "x": 700, "y": 600},
    {"op": "add_component", "reference": "C1", "symbol": "cap", "x": 1000, "y": 600},
]


async def test_archetype_scale_blank_build(asc_state, work_dir):
    """The >2-pin classes (MOSFET, controlled sources) build through base:"blank"."""
    data = await _build_blank(
        asc_state, "arch", _ARCHETYPE_OPS, return_views=["pin_legend"], view_limit=50
    )
    assert data["outcome"] == "complete"
    legend = {
        e["ref"]: {p["name"] for p in e["pins"]} for e in data["views"]["pin_legend"]["items"]
    }
    assert legend["M1"] == {"D", "G", "S"}
    assert legend["D1"] == {"A", "K"}
    assert legend["E1"] == {"+", "-", "P", "N"}
    assert legend["G1"] == {"+", "-", "NC+", "NC-"}
    # All seven landed in the committed file.
    text = (work_dir / "arch.asc").read_text()
    for ref in ("M1", "D1", "E1", "G1", "R1", "R2", "C1"):
        assert ref in text


class TestRenderAndCompareArguments:
    """What this tool accepts for `compare`, and that it accepts no render.

    Rendering belongs to verify_circuit alone: its policy has a pixel cap, a
    delivery channel and a render-only mode, so an edit that also wants a
    picture is one call away from the better tool. Asserted on the RESOLVED
    value, not on the raw payload.
    """

    @staticmethod
    def _edit(**kwargs: Any) -> EditSchematicInput:
        return EditSchematicInput.model_validate({"path": "sheet.asc", "ops": [], **kwargs})

    @pytest.mark.parametrize(
        "payload",
        [{"render": True}, {"render": {"format": "svg"}}, {"return_views": ["render"]}],
        ids=["bool", "policy", "view-name"],
    )
    def test_no_render_spelling_is_accepted(self, payload: dict[str, Any]):
        with pytest.raises(ValidationError):
            self._edit(**payload)

    def test_no_compare_argument_means_no_comparison(self):
        assert self._edit().compare is None

    def test_the_object_names_the_reference(self):
        spec = self._edit(compare={"reference": "golden.cir"}).compare
        assert spec is not None
        assert spec.reference == "golden.cir"
        # The tolerance and anchors keep the netlist graph's own defaults.
        assert spec.rtol == 1e-6
        assert spec.anchors is None

    def test_the_object_carries_the_comparison_controls(self):
        spec = self._edit(compare={"reference": "g.cir", "rtol": 1e-3, "anchors": ["out"]}).compare
        assert spec is not None
        assert (spec.rtol, spec.anchors) == (1e-3, ["out"])

    @pytest.mark.parametrize(
        "payload",
        [{"compare": {"rtol": 1e-3}}, {"compare": {"reference": "g.cir", "mode": "x"}}],
        ids=["no-reference", "verify-only-mode"],
    )
    def test_refused_compare_spellings(self, payload: dict[str, Any]):
        with pytest.raises(ValidationError):
            self._edit(**payload)


class TestHierarchicalPortPreservation:
    @staticmethod
    def _sheet(work_dir: Path) -> Path:
        path = work_dir / "ports.asc"
        path.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "FLAG 0 0 IN\nIOPIN 0 0 In\n"
            "FLAG 160 0 OUT\nIOPIN 160 0 Out\n"
            "FLAG 320 0 IN\nIOPIN 320 0 BiDir\n",
            encoding="utf-8",
            newline="\n",
        )
        return path

    async def test_an_ordinary_edit_keeps_ordered_ports(self, state_no_sim, work_dir):
        path = self._sheet(work_dir)
        result = await handle_edit_schematic(
            _edit_input(
                path=str(path),
                expected_sha256=_sha(path),
                ops=[{"op": "add_directive", "instruction": ".param marker=1"}],
            ),
            state_no_sim,
        )
        assert _assert_schema(result)["commit_state"] == "committed"
        reopened = AscEditor(path)
        assert [(p.text.text, p.text.coord.X, p.direction) for p in reopened.ports] == [
            ("IN", 0, "In"),
            ("OUT", 160, "Out"),
            ("IN", 320, "BiDir"),
        ]
        assert ".param marker=1" in path.read_text()

    async def test_removing_a_port_label_refuses_before_write(self, state_no_sim, work_dir):
        path = self._sheet(work_dir)
        original = path.read_bytes()
        with pytest.raises(NetlistError, match="port"):
            await handle_edit_schematic(
                _edit_input(
                    path=str(path),
                    expected_sha256=_sha(path),
                    ops=[{"op": "remove_net_label", "x": 0, "y": 0}],
                ),
                state_no_sim,
            )
        assert path.read_bytes() == original

    def test_ports_follow_their_label_objects(self, work_dir):
        editor = AscEditor(self._sheet(work_dir))
        editor.labels[0].text = "RENAMED"
        editor.labels[0].coord.X = 64
        before = [(id(p.text), p.text.text, p.text.coord.X, p.direction) for p in editor.ports]
        rendered = se._render_editor_text(editor)
        assert "FLAG 64 0 RENAMED\nIOPIN 64 0 In\n" in rendered
        assert "FLAG 320 0 IN\nIOPIN 320 0 BiDir\n" in rendered
        assert [
            (id(p.text), p.text.text, p.text.coord.X, p.direction) for p in editor.ports
        ] == before

    @pytest.mark.parametrize("invalid", ["duplicate_label", "duplicate_port", "orphan"])
    def test_ambiguous_port_associations_refuse(self, work_dir, invalid):
        editor = AscEditor(self._sheet(work_dir))
        if invalid == "duplicate_label":
            editor.labels.append(editor.labels[0])
        elif invalid == "duplicate_port":
            editor.ports.append(editor.ports[0])
        else:
            editor.labels.pop(0)
        with pytest.raises(NetlistError, match="port"):
            se._render_editor_text(editor)

    @pytest.mark.parametrize("dry_run", [False, True])
    @pytest.mark.parametrize("pending_level", [None, "child", "grandchild"])
    async def test_pending_child_changes_never_write_through_parent(
        self,
        asc_state,
        work_dir,
        dry_run,
        pending_level,
    ):
        child = self._sheet(work_dir)
        (work_dir / "ports.asy").write_text(
            "Version 4\nSymbolType BLOCK\nRECTANGLE Normal -32 -32 32 32\n"
            "PIN -32 0 LEFT 8\nPINATTR PinName IN\nPINATTR SpiceOrder 1\n"
            "PIN 32 0 RIGHT 8\nPINATTR PinName OUT\nPINATTR SpiceOrder 2\n",
            encoding="utf-8",
            newline="\n",
        )
        outer = work_dir / "outer.asc"
        outer.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "FLAG -32 0 IN\nIOPIN -32 0 In\n"
            "FLAG 32 0 OUT\nIOPIN 32 0 Out\n"
            "SYMBOL ports 0 0 R0\nSYMATTR InstName X2\n",
            encoding="utf-8",
            newline="\n",
        )
        (work_dir / "outer.asy").write_bytes((work_dir / "ports.asy").read_bytes())
        parent = work_dir / "parent.asc"
        parent.write_text(
            "Version 4\nSHEET 1 880 680\nSYMBOL outer 0 0 R0\nSYMATTR InstName X1\n",
            encoding="utf-8",
            newline="\n",
        )
        editor = get_asc_editor(parent, asc_state)
        loaded_child = editor.get_subcircuit("X1")
        grandchild = loaded_child.get_subcircuit("X2")
        changed = loaded_child if pending_level == "child" else grandchild
        if pending_level is not None:
            changed.set_parameter("child_change", 1)
            assert changed.updated
        if pending_level != "child":
            assert not loaded_child.updated
        before = {p: p.read_bytes() for p in (parent, outer, child)}
        request = _edit_input(
            path=str(parent),
            expected_sha256=_sha(parent),
            dry_run=dry_run,
            ops=[{"op": "add_directive", "instruction": ".param parent_change=1"}],
        )
        if pending_level is None:
            data = _assert_schema(await handle_edit_schematic(request, asc_state))
            assert data["commit_state"] == ("not_committed" if dry_run else "committed")
            assert outer.read_bytes() == before[outer]
            assert child.read_bytes() == before[child]
            if dry_run:
                assert parent.read_bytes() == before[parent]
            assert not loaded_child.updated and not grandchild.updated
            return
        with pytest.raises(NetlistError, match=r"child|descendant"):
            await handle_edit_schematic(request, asc_state)
        assert {p: p.read_bytes() for p in (parent, outer, child)} == before
        assert changed.updated


# ---------------------------------------------------------------------------
# Records the schematic editor does not model
# ---------------------------------------------------------------------------
#
# Both LTspice builds are recorded reading a sheet that holds each of these
# lines: a data label (export/data_flags), a bus tap (export/bus_tap) and an
# empty line (export/blank_line), where neither exports a sheet holding a
# keyword it does not know (export/unknown_record). TestSheetRecords in
# tests/test_recorded_ltspice_schematics.py holds the editor to those sheets;
# the ones below hold the same lines in smaller sheets of their own.
#
# DATAFLAG <x> <y> "<expression>" is the form in the example sheets both
# builds install, which have an empty expression. BUSTAP <x1> <y1> <x2> <y2>
# is the layout KiCad's LTspice importer reads; no recording confirms it,
# because an export does not check a tap's fields (docs/spicelib_bugs.md,
# Bug 26).

# An edit that touches none of the records under test.
_MID_LABEL = {"op": "add_net_label", "net": "MID", "x": 40, "y": 0}


async def _commit(state: SessionState, path: Path, op: dict = _MID_LABEL, **kw) -> dict:
    """Commit ``op`` to the sheet at ``path``, quoting its current digest."""
    request = _edit_input(path=str(path), expected_sha256=_sha(path), ops=[op], **kw)
    return _assert_schema(await handle_edit_schematic(request, state))


class TestDataFlagPreservation:
    """A data label (DATAFLAG) survives an edit, though spicelib's reader skips
    it and its writer never writes one (docs/spicelib_bugs.md)."""

    @staticmethod
    def _sheet(work_dir: Path) -> Path:
        path = work_dir / "flags.asc"
        path.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 0 0 160 0\n"
            "FLAG 0 0 IN\nIOPIN 0 0 In\n"
            'DATAFLAG 80 0 ""\n'
            "FLAG 160 0 OUT\n"
            'DATAFLAG 160 0 "$*2"\n'
            "TEXT 0 64 Left 2 !.op\n",
            encoding="utf-8",
            newline="\n",
        )
        return path

    async def test_an_edit_keeps_the_data_flags_on_disk(self, state_no_sim, work_dir):
        path = self._sheet(work_dir)
        data = await _commit(state_no_sim, path)
        assert data["commit_state"] == "committed"
        assert data["sha256"] == _sha(path)
        # Both data labels, in their order, after the labels and their ports:
        # never between a FLAG and its IOPIN, never inside a symbol's block.
        assert path.read_text(encoding="utf-8").splitlines() == [
            "Version 4",
            "SHEET 1 880 680",
            "WIRE 0 0 160 0",
            "FLAG 0 0 IN",
            "IOPIN 0 0 In",
            "FLAG 160 0 OUT",
            "FLAG 40 0 MID",
            'DATAFLAG 80 0 ""',
            'DATAFLAG 160 0 "$*2"',
            "TEXT 0 64 Left 2 !.op",
        ]
        assert [(p.text.text, p.direction) for p in AscEditor(path).ports] == [("IN", "In")]

    async def test_a_data_flag_is_written_back_in_the_sheets_codec(self, asc_state, work_dir):
        """A cp1252 sheet stays cp1252, whatever the platform's own codec is."""
        path = work_dir / "flags_cp1252.asc"
        path.write_bytes(
            b"Version 4\nSHEET 1 880 680\nWIRE 0 0 160 0\n"
            b'DATAFLAG 160 0 "$*1\xb5"\nSYMBOL res 0 0 R0\nSYMATTR InstName R1\n'
            b"SYMATTR Value 1\xb5\n"
        )
        data = await _commit(asc_state, path, {**_MID_LABEL, "net": "OUT", "x": 160})
        assert data["commit_state"] == "committed"
        written = path.read_bytes()
        assert b'\nDATAFLAG 160 0 "$*1\xb5"\nSYMBOL res 0 0 R0\n' in written
        assert data["sha256"] == _sha(path)

    async def test_a_blank_base_starts_without_the_targets_data_flags(
        self, state_no_sim, work_dir
    ):
        path = self._sheet(work_dir)
        await _commit(state_no_sim, path, base="blank")
        assert b"DATAFLAG" not in path.read_bytes()


@pytest.mark.usefixtures("isolated_spicelib_symbol_cache")
class TestRecordTheEditorCannotRead:
    """A sheet holding a record spicelib's reader has no branch for is refused
    with the record and its line named, not reported as an internal error."""

    @staticmethod
    def _sheet(work_dir: Path, record: str) -> Path:
        path = work_dir / "bus.asc"
        path.write_text(
            "Version 4\nSHEET 1 880 680\nWIRE 0 0 160 0\nFLAG 0 0 D[0:3]\n"
            f"{record}\nFLAG 160 0 OUT\n",
            encoding="utf-8",
            newline="\n",
        )
        return path

    @staticmethod
    def _parent_loading(work_dir: Path) -> Path:
        """``top.asc``, whose one block instance loads the ``bus.asc`` beside it."""
        (work_dir / "bus.asy").write_text(
            "Version 4\nSymbolType BLOCK\nRECTANGLE Normal -32 -32 32 32\n"
            "PIN -32 0 LEFT 8\nPINATTR PinName IN\nPINATTR SpiceOrder 1\n",
            encoding="utf-8",
            newline="\n",
        )
        parent = work_dir / "top.asc"
        parent.write_text(
            "Version 4\nSHEET 1 880 680\nSYMBOL bus 0 0 R0\nSYMATTR InstName X1\n",
            encoding="utf-8",
            newline="\n",
        )
        return parent

    @pytest.mark.parametrize(
        ("record", "named"),
        [("BUSTAP 80 0 80 16", "BUSTAP 80 0 80 16"), ("", "empty")],
    )
    async def test_an_edit_names_the_record_and_its_line(
        self, state_no_sim, work_dir, record, named
    ):
        path = self._sheet(work_dir, record)
        original = path.read_bytes()
        with pytest.raises(NetlistError) as caught:
            await _commit(state_no_sim, path)
        message = str(caught.value)
        assert "bus.asc" in message
        assert "line 5" in message
        assert named in message
        assert path.read_bytes() == original

    async def test_inspect_reads_the_sheet_and_names_the_record(self, state_no_sim, work_dir):
        path = self._sheet(work_dir, "BUSTAP 80 0 80 16")
        results = (
            await handle_inspect(
                InspectInput.model_validate(
                    {
                        "queries": [
                            {"kind": "components", "path": str(path)},
                            {"kind": "net", "path": str(path), "at": [0, 0]},
                        ]
                    }
                ),
                state_no_sim,
            )
        ).structured_content["results"]
        components, net = results
        # Both read the sheet themselves, and name the record they do not read.
        assert components["ok"] is True
        assert components["data"]["warnings"] == [
            "line 5: a BUSTAP record, which this listing does not read; a part it holds "
            "is not listed"
        ]
        assert net["ok"] is True
        assert net["data"]["labels"] == ["D[0:3]", "OUT"]
        assert net["data"]["warnings"] == [
            "line 5: a BUSTAP record, which this trace does not read; anything it "
            "connects is not followed"
        ]

    async def test_a_record_in_a_sheet_the_target_loads_names_that_sheet(
        self, asc_state, work_dir
    ):
        child = self._sheet(work_dir, "BUSTAP 80 0 80 16")
        parent = self._parent_loading(work_dir)
        before = (parent.read_bytes(), child.read_bytes())
        with pytest.raises(NetlistError) as caught:
            await _commit(asc_state, parent)
        message = str(caught.value)
        assert "top.asc" in message
        assert "bus.asc, a sheet it loads: line 5" in message
        assert "BUSTAP 80 0 80 16" in message
        assert (parent.read_bytes(), child.read_bytes()) == before

    async def test_a_byte_order_mark_on_a_sheet_the_target_loads_names_that_sheet(
        self, asc_state, work_dir
    ):
        """Neither LTspice build reads a sheet behind a UTF-8 byte order mark
        (recorded as export/micro_utf8_bom); the refusal names the sheet that
        has one, not the parent being opened."""
        (work_dir / "bus.asc").write_bytes(
            b"\xef\xbb\xbfVersion 4\nSHEET 1 880 680\nWIRE 0 0 160 0\n"
        )
        parent = self._parent_loading(work_dir)
        with pytest.raises(NetlistError) as caught:
            await _commit(asc_state, parent)
        message = str(caught.value)
        assert "top.asc" in message
        assert "bus.asc, a sheet it loads, starts with a UTF-8 byte order mark" in message


class TestPathsThatLeaveTheSheetAsItIs:
    """A read, a dry run and a batch of plot panes alone never rewrite the
    sheet, so they keep bytes the editor would not write back.

    The sheet's line ends, its comment ahead of the wires and its data label
    are each something a render through the editor changes; the test checks
    that first, so a rewrite on any of these paths would show."""

    SHEET = (
        b"Version 4\r\nSHEET 1 880 680\r\n"
        b"TEXT 0 64 Left 2 ;drawn by hand\r\n"
        b"WIRE 0 0 160 0\r\n"
        b"FLAG 0 0 IN\r\n"
        b'DATAFLAG 80 0 ""\r\n'
    )

    @pytest.mark.parametrize(
        ("request_fields", "commit_state"),
        [
            ({"ops": [], "return_views": ["pin_legend"]}, "not_committed"),
            ({"dry_run": True, "ops": [_MID_LABEL]}, "not_committed"),
            (
                {
                    "expected_sha256": hashlib.sha256(SHEET).hexdigest(),
                    "ops": [
                        {
                            "op": "set_plot_panes",
                            "analysis": "tran",
                            "panes": [{"traces": ["V(in)"]}],
                        }
                    ],
                },
                "committed",
            ),
        ],
        ids=["read", "dry_run", "plot_panes_only"],
    )
    async def test_the_sheet_keeps_its_bytes(
        self, asc_state, work_dir, request_fields, commit_state
    ):
        path = work_dir / "kept.asc"
        path.write_bytes(self.SHEET)
        assert se._render_editor_text(AscEditor(path)).encode("utf-8") != self.SHEET
        before = file_at(path)
        data = _assert_schema(
            await handle_edit_schematic(_edit_input(path=str(path), **request_fields), asc_state)
        )
        assert data["outcome"] == "complete"
        assert data["commit_state"] == commit_state
        assert file_at(path) == before
        assert data["sha256"] == _sha(path)


async def test_a_reply_counts_every_op_and_says_what_a_removal_matched(asc_state):
    """An op with nothing to report has no entry in results, so the count says
    the batch applied every op; a removal names each text it matched, which a
    regex would otherwise leave unknown."""
    await _build_blank(
        asc_state,
        "directives",
        [
            {"op": "add_component", "reference": "R1", "symbol": "res", "x": 200, "y": 200},
            {"op": "add_directive", "instruction": ".tran 1m", "x": 0, "y": 400},
            {"op": "add_directive", "instruction": ".tran 2m", "x": 0, "y": 432},
            {"op": "add_directive", "instruction": "a note", "kind": "comment", "x": 0, "y": 464},
        ],
    )

    data = await apply_ops(
        asc_state,
        "directives.asc",
        [
            {"op": "set_component_value", "reference": "R1", "value": "2k"},
            {"op": "remove_directive", "instruction": r"regex:\.tran"},
            {"op": "add_directive", "instruction": ".op", "x": 0, "y": 496},
        ],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert data["applied"] == 3
    assert [entry["op"] for entry in data["results"]] == [
        "set_component_value",
        "remove_directive",
    ]
    assert data["results"][1]["removed_texts"] == [
        {"kind": "directive", "text": ".tran 1m", "x": 0, "y": 400},
        {"kind": "directive", "text": ".tran 2m", "x": 0, "y": 432},
    ]


async def test_a_move_reply_says_what_moved(asc_state):
    """The reply relays what a move selected, so a region's catch can be checked."""
    await _build_blank(
        asc_state,
        "moved",
        [
            {"op": "add_component", "reference": "R1", "symbol": "res", "x": 200, "y": 200},
            {"op": "add_component", "reference": "R2", "symbol": "res", "x": 200, "y": 400},
            {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.1"},
        ],
    )
    data = await apply_ops(
        asc_state,
        "moved.asc",
        [{"op": "move", "dx": 0, "dy": 64, "references": ["R2"], "drag": True}],
    )

    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    assert data["results"] == [
        {
            "index": 0,
            "op": "move",
            "moved": {
                "parts": ["R2"],
                "labels": 0,
                "wires": 0,
                "texts": 0,
                "dragged_wire_ends": 1,
            },
        }
    ]
    # Dragged along its own axis, the wire stays straight.
    assert data["rules_run"]["diagonal_wire"] == 0


# ---------------------------------------------------------------------------
# A library symbol redrawn while the session runs
# ---------------------------------------------------------------------------


async def test_a_library_symbol_redrawn_between_edits_is_read_again(
    config: ServerConfig,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_spicelib_symbol_cache: None,
):
    """The next edit finds the pin where the redrawn symbol has it, not where
    the first edit read it."""
    library = work_dir / "library"
    write_file(library / "redrawn_between_edits.asy", BOX2_ASY)
    monkeypatch.setattr(AscEditor, "custom_lib_paths", [str(library)])
    state = SessionState.create(replace(config, symbol_paths=[library]), available={})
    write_file(
        work_dir / "s.asc",
        "Version 4\nSHEET 1 880 680\nSYMBOL redrawn_between_edits 96 0 R0\nSYMATTR InstName U1\n",
    )

    first = await apply_ops(
        state, "s.asc", [{"op": "add_net_label", "net": "before", "pin": "U1.B"}]
    )
    assert first["commit_state"] == "committed", first.get("error") or first.get("failures")
    redrawn = BOX2_ASY.replace("PIN 32 8 NONE 0", "PIN 32 16 NONE 0")
    write_file(library / "redrawn_between_edits.asy", redrawn)
    second = await apply_ops(
        state, "s.asc", [{"op": "add_net_label", "net": "after", "pin": "U1.B"}]
    )
    assert second["commit_state"] == "committed", second.get("error") or second.get("failures")

    text = (work_dir / "s.asc").read_text()
    assert [line for line in text.splitlines() if line.startswith("FLAG")] == [
        "FLAG 128 8 before",
        "FLAG 128 16 after",
    ]
