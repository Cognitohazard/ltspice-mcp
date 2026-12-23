"""What the editor and the checker each say of every sheet in the suite, held to a record of it.

The two tools report on a sheet through different passes, and the work of
making them one pass moves every check they make. This is what that work is
held to: for every ``.asc`` under ``tests/``, the editor's whole-sheet findings
and wiring counts and the checker's findings, as they were when the record was
made. A difference is either a regression or a rule changed on purpose, and a
rule changed on purpose changes the record in the same commit, where the
difference can be read.

The record is ``fixtures/sheet_findings.json``. To make it again, run this file
with ``LTSPICE_MCP_RECORD_SHEET_FINDINGS=1``; ``git diff`` then shows exactly
which findings of which sheets changed.

The record is the same on every machine: a symbol is looked for beside its
sheet and in the suite's stand-in library only, never in an LTspice library
the machine has.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
from spicelib import AscEditor

from ltspice_mcp.lib.schematic_ops import symbols_of, wiring_profile
from ltspice_mcp.lib.schematic_scene import Scene, build_scene, scene_of_text, sheet_view
from ltspice_mcp.lib.sheet_findings import Finding, findings
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.schematic_edit import (
    _render_editor_text,  # pyright: ignore[reportPrivateUsage]  # the text an edit writes
    finding_row,
)
from ltspice_mcp.tools.verify import (
    VerifyCircuitInput,
    _check_findings,  # pyright: ignore[reportPrivateUsage]  # a dropped wire is reported only beside an export
    evaluate_verify_circuit,
)
from tests._asc_ops import sheet_findings
from tests._schematic_fixtures import SUITE_SHEETS, TESTS, open_editor
from tests._schematic_fixtures import suite_name as _name

_RECORD = TESTS / "fixtures" / "sheet_findings.json"
_RECORDING = os.environ.get("LTSPICE_MCP_RECORD_SHEET_FINDINGS") == "1"


def _stage(sheet: Path, sandbox: Path) -> Path:
    """Copy ``sheet`` into a folder of the sandbox with the symbols kept beside it,
    folders included."""
    staged = sandbox / f"sheet{len(list(sandbox.glob('sheet*')))}"
    staged.mkdir()
    for symbol in sheet.parent.rglob("*.asy"):
        target = staged / symbol.relative_to(sheet.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(symbol, target)
    return Path(shutil.copyfile(sheet, staged / sheet.name))


def _without_folder(finding: dict[str, Any]) -> dict[str, Any]:
    """A checker finding with its sheet named by file name, not by where the test put it."""
    at = dict(finding["at"])
    at["file"] = Path(at["file"]).name
    return {**finding, "at": at}


def _staged_afresh(sheet: Path, state: SessionState) -> Path:
    """``sheet`` copied into the sandbox, with nothing remembered of the sheet before it."""
    # spicelib's symbol cache is keyed by file name alone for the whole process:
    # without this a sheet is read with whatever symbol of that name the sheet
    # before it left behind.
    AscEditor.symbol_cache = {}
    return _stage(sheet, Path(state.working_dir))


def _from_the_file(staged: Path, state: SessionState) -> list[Finding]:
    """What the sheet rules find of the file, read as ``verify_circuit`` reads it."""
    return findings(sheet_view(build_scene(staged, resolver=state.symbols.for_sheet(staged))))


async def findings_of(sheet: Path, state: SessionState) -> dict[str, Any]:
    """Everything both tools say of ``sheet``, in the order they say it."""
    staged = _staged_afresh(sheet, state)
    try:
        editor = open_editor(staged, state.symbols.for_sheet(staged))
        edit: dict[str, Any] = {
            "warnings": [finding_row(found) for found in sheet_findings(editor)],
            "wiring": wiring_profile(editor),  # type: ignore[arg-type]
        }
    except Exception:
        # A sheet the editor cannot open is a fact about it too; why is not
        # recorded, since the wording is another library's.
        edit = {"unopenable": True}
    evaluation = await evaluate_verify_circuit(
        VerifyCircuitInput(path=str(staged), checks=["symbols", "layout", "quality"]), state
    )
    dropped, _counts = _check_findings(_from_the_file(staged, state), staged, "export")
    said = {
        "edit": edit,
        "verify": [_without_folder(finding) for finding in evaluation.data["findings"]],
        "dropped_wire": [_without_folder(finding) for finding in dropped],
    }
    return _folders_named(said, {staged.parent: "<sheet>", **_symbol_folders(state, staged)})


def _symbol_folders(state: SessionState, staged: Path) -> dict[Path, str]:
    """The library folders a symbol of ``staged`` is searched in, by placeholder."""
    resolver = state.symbols.for_sheet(staged)
    return {
        folder: "<sheet>" if tier == "schematic-local" else f"<{tier} {index}>"
        for index, (folder, tier) in enumerate(resolver.precedence)
    }


def _folders_named(said: Any, folders: dict[Path, str]) -> Any:
    """``said`` with each folder of ``folders`` written as its placeholder,
    wherever a finding names it: the folders a symbol was searched in, and the
    sentence that says so, which differ from machine to machine."""
    if isinstance(said, dict):
        return {key: _folders_named(value, folders) for key, value in said.items()}
    if isinstance(said, list | tuple):
        return [_folders_named(value, folders) for value in said]
    if isinstance(said, str):
        for folder, name in sorted(folders.items(), key=lambda item: -len(str(item[0]))):
            said = said.replace(str(folder), name)
    return said


@pytest.fixture(autouse=True)
def _only_the_suites_own_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    """A symbol is found beside its sheet or in the suite's stand-in library,
    and nowhere else.

    The session's library is the suite's (the ``config`` fixture). An LTspice
    installed on the machine would otherwise be searched by spicelib, whose
    library paths are a class attribute read at import, and a sheet that
    places a stock symbol the suite does not hold would then open on a machine
    that has LTspice and not on one that has not. spicelib's symbol cache,
    which ``findings_of`` empties, is put back afterwards.
    """
    monkeypatch.setattr(AscEditor, "simulator_lib_paths", [])
    monkeypatch.setattr(AscEditor, "symbol_cache", dict(AscEditor.symbol_cache))


def _recorded() -> dict[str, Any]:
    return json.loads(_RECORD.read_text(encoding="utf-8"))


@pytest.mark.skipif(not _RECORDING, reason="set LTSPICE_MCP_RECORD_SHEET_FINDINGS=1 to record")
async def test_record_the_findings_of_every_sheet(asc_state: SessionState):
    record = {_name(sheet): await findings_of(sheet, asc_state) for sheet in SUITE_SHEETS}
    _RECORD.write_text(
        json.dumps(record, indent=1, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


@pytest.mark.skipif(_RECORDING, reason="recording")
def test_the_record_covers_the_sheets_the_suite_holds():
    assert sorted(_recorded()) == [_name(sheet) for sheet in SUITE_SHEETS]


@pytest.mark.skipif(_RECORDING, reason="recording")
def test_the_record_holds_findings_of_every_kind_both_tools_report():
    """A record of sheets with nothing wrong on them would hold nothing to."""
    edit: set[str] = set()
    verify: set[str] = set()
    for entry in _recorded().values():
        edit |= {warning["kind"] for warning in entry["edit"].get("warnings", [])}
        verify |= {finding["rule_id"] for finding in entry["verify"] + entry["dropped_wire"]}
    assert edit >= {"floating_pin", "dangling_label", "label_over_component"}
    assert verify >= {
        "floating_pin",
        "dangling_wire_end",
        "symbol_overlap",
        "unresolved_symbol",
        "label_island",
        "dropped_wire",
    }


@pytest.mark.skipif(_RECORDING, reason="recording")
@pytest.mark.parametrize("sheet", SUITE_SHEETS, ids=_name)
async def test_both_tools_say_of_a_sheet_what_the_record_says(
    sheet: Path, asc_state: SessionState
):
    said = await findings_of(sheet, asc_state)
    # Through JSON, as the record went: a tuple there is a list here.
    assert json.loads(json.dumps(said)) == _recorded()[_name(sheet)]


@pytest.mark.parametrize("sheet", SUITE_SHEETS, ids=_name)
def test_an_edit_and_a_check_find_the_same_of_a_sheet(sheet: Path, asc_state: SessionState):
    """What an edit reports of a sheet is what the checker finds of its file.

    The edit's side is read off the editor's own rendering of the sheet, which
    is the text an edit writes; the checker's off the file as it is.
    """
    staged = _staged_afresh(sheet, asc_state)
    try:
        editor = open_editor(staged, asc_state.symbols.for_sheet(staged))
    except Exception:
        pytest.skip("the editor cannot open this sheet")
    from_the_edit = sorted(found.identity for found in sheet_findings(editor))
    from_the_file = sorted(found.identity for found in _from_the_file(staged, asc_state))
    assert from_the_edit == from_the_file


# ---------------------------------------------------------------------------
# A label on nothing: the drawing's marker and the dangling_label finding
# ---------------------------------------------------------------------------

Label = tuple[int, int, str]


def _marked(scene: Scene) -> set[Label]:
    """The labels a drawing of ``scene`` marks as on nothing."""
    return {(flag.x, flag.y, flag.text) for flag in scene.flags if flag.unconnected}


def _dangling(found: Iterable[Finding]) -> set[Label]:
    """The labels ``dangling_label`` names among ``found``: one per finding,
    or every label of one finding gathered beside parts with no usable symbol."""
    return {
        (x, y, text)
        for finding in found
        if finding.rule == "dangling_label"
        for (x, y), text in zip(
            finding.points,
            finding.facts.get("labels", (finding.facts.get("label"),)),
            strict=True,
        )
    }


@pytest.mark.parametrize("sheet", SUITE_SHEETS, ids=_name)
def test_the_drawing_marks_the_labels_the_sheet_rules_call_dangling(
    sheet: Path, asc_state: SessionState
):
    """The drawing ``verify_circuit`` renders of a file marks the labels its
    ``dangling_label`` finding names, and the drawing ``edit_schematic``
    renders of its editor's sheet marks the labels the edit's finding names:
    the same labels, at the same points."""
    staged = _staged_afresh(sheet, asc_state)
    resolver = asc_state.symbols.for_sheet(staged)
    drawn = build_scene(staged, resolver=resolver)
    marked = _marked(drawn)
    assert _dangling(findings(sheet_view(drawn))) == marked
    assert marked <= set(sheet_view(drawn).labels)
    try:
        editor = open_editor(staged, resolver)
    except Exception:
        return  # The editor cannot open this sheet; the file's two answers agree.
    edited = scene_of_text(_render_editor_text(editor), staged, symbols_of(editor))
    assert _marked(edited) == _dangling(sheet_findings(editor)) == marked


def test_the_suite_has_labels_on_nothing_and_on_something(asc_state: SessionState):
    """The comparison above meets both answers: labels marked and labels not."""
    marked = unmarked = 0
    for sheet in SUITE_SHEETS:
        staged = _staged_afresh(sheet, asc_state)
        flags = build_scene(staged, resolver=asc_state.symbols.for_sheet(staged)).flags
        marked += sum(flag.unconnected for flag in flags)
        unmarked += sum(not flag.unconnected for flag in flags)
    assert marked >= 3 and unmarked >= 3, (marked, unmarked)
