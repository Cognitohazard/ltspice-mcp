"""edit_schematic on a sheet that is open in an LTspice window.

LTspice never reads a file again once it has it open, so the window holds a
copy of its own: an edit has to be shown there or the window's next save
writes the old sheet back, and an edit under a window that differs from the
file would lose whichever side was not saved. These go through the real
transaction against the stand-in bridge (``tests/fake_ltspice_bridge.py``,
itself replayed against a recording of LTspice 26.1.1 in
``test_ltspice_bridge.py``); the sheets LTspice rewrites on opening are the
recorded ones.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import re
import shutil
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib import ltspice_window
from ltspice_mcp.lib.encoding import (
    WHOLE_BYTE_CP1252,
    decode_spice_bytes,
    decode_windows_1252,
    eight_bit_reading_note,
)
from ltspice_mcp.lib.ltspice_bridge import BridgeError, BridgeSession
from ltspice_mcp.lib.ltspice_window import OpenSheet, OpenWindows
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import schematic_edit as se
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic
from tests._ltspice_window import (
    PID,
    FakeFrame,
    FrameWhoseSheetChangesAsItAsks,
    a_window,
    as_ltspice_reads,
    digest,
    fake_command,
    follow_open_window_referral,
    put_windows,
    read_world,
    recorded_open,
    recorded_pair,
    running_in,
    stand_in,
    write_world,
)
from tests._source_scan import modules, scopes
from tests.conftest import LIVENESS_S, await_until, written
from tests.fake_ltspice_bridge import calls_of, silence_of
from tests.ltspice_bridge_recorder import (
    INPUTS,
    LOSES,
    input_names,
    observed,
)
from tests.ltspice_recorder import NEUTRAL_DIR

#: The stand-in bridge runs under this interpreter, which is what a message names.
BRIDGE_PROGRAM = Path(sys.executable).name
SET_VALUE = [{"op": "set_component_value", "reference": "R1", "value": "2.2k"}]


#: What every reply on the recorded sheet says of its 8-bit text, which holds a µ.
_READING_NOTE = eight_bit_reading_note(b"\xb5", WHOLE_BYTE_CP1252)


def window_notes(data: dict[str, Any]) -> list[str]:
    """The reply's observations other than the note on how its text was read."""
    return [one for one in data.get("observations", []) if one != _READING_NOTE]


def file_bytes(sheet: Path) -> bytes:
    return sheet.read_bytes()


def as_the_server_reads(sheet: Path) -> str:
    return decode_spice_bytes(sheet.read_bytes())


def store_as_utf8(sheet: Path) -> str:
    """Rewrite ``sheet`` in UTF-8 and return it as LTspice then reads it."""
    stored = decode_windows_1252(sheet.read_bytes()).encode("utf-8")
    sheet.write_bytes(stored)
    return decode_windows_1252(stored)


class _KeptSessions(OpenWindows):
    """The windows behind the stand-in bridge, each bridge session kept as it
    starts, so that a test can have the one in progress pass its deadline."""

    def __init__(self, world: Path) -> None:
        super().__init__(
            fake_command(world),
            timeout=LIVENESS_S,
            frame=FakeFrame(world),
            running=running_in(world),
        )
        self.sessions: list[BridgeSession] = []

    def _session(self, waits: float = 0.0) -> BridgeSession:
        session = super()._session(waits)
        self.sessions.append(session)
        return session


class Window:
    """One LTspice window, as the stand-in bridge reports it."""

    def __init__(self, state: SessionState, world: Path) -> None:
        self._state = state
        self._world = world
        put_windows(state, world, [a_window()])

    def shows(self, sheet: Path | None, text: str, **extra: Any) -> None:
        """Have the window hold ``text`` for ``sheet``; with no sheet, nothing is open."""
        write_world(
            self._world, [a_window(None if sheet is None else {str(sheet): text})], **extra
        )

    def answers_within(self, seconds: float) -> None:
        """Give the bridge ``seconds`` for a whole session, for a test of the deadline."""
        self._state.open_windows = stand_in(self._world, timeout=seconds)

    async def silent_until_the_deadline(self, call: Coroutine[Any, Any, dict]) -> dict:
        """Run ``call`` under the liveness cap, and have the session's deadline
        pass once the bridge has gone silent (``silence_of``), and not before."""
        windows = _KeptSessions(self._world)
        self._state.open_windows = windows
        running = asyncio.create_task(call)
        silent = written(silence_of(self._world), str)
        await await_until(lambda: running.done() or silent(), what="the bridge to go silent")
        if not running.done():
            [waiting] = [session for session in windows.sessions if not session._ended]
            # What the session's watchdog does when its deadline passes.
            await asyncio.to_thread(waiting._expire)
        return await running

    def closes(self) -> None:
        write_world(self._world, [])

    def text(self, sheet: Path) -> str:
        return read_world(self._world)["windows"][0]["designs"][str(sheet)]

    def someone_deletes(self, sheet: Path, line: str) -> None:
        """Have someone delete ``line`` from the window's copy of ``sheet``."""
        world = read_world(self._world)
        designs = world["windows"][0]["designs"]
        assert designs[str(sheet)].count(line) == 1
        designs[str(sheet)] = designs[str(sheet)].replace(line, "")
        write_world(self._world, **world)

    def someone_opens_again(self, sheet: Path, text: str) -> None:
        """Have someone close ``sheet`` and open it again, and LTspice hold ``text`` of it."""
        world = read_world(self._world)
        (entry,) = world["windows"]
        entry["closings"] = {str(sheet): entry.get("closings", {}).get(str(sheet), 0) + 1}
        entry["designs"][str(sheet)] = text
        write_world(self._world, **world)


@pytest.fixture
def window(asc_state: SessionState, tmp_path: Path) -> Window:
    return Window(asc_state, tmp_path / "world.json")


async def edit(state: SessionState, sheet: Path, ops: list[dict] | None = None, **kw: Any) -> dict:
    arguments: dict[str, Any] = {
        "path": str(sheet),
        "ops": SET_VALUE if ops is None else ops,
        **kw,
    }
    if "expected_sha256" not in kw and not kw.get("dry_run"):
        arguments["expected_sha256"] = digest(sheet)
    result = await handle_edit_schematic(EditSchematicInput.model_validate(arguments), state)
    data = result.structured_content
    assert data is not None
    jsonschema.Draft202012Validator(se._OUTPUT_SCHEMA).validate(data)
    return data


async def test_a_committed_edit_is_shown_in_the_window_that_has_the_sheet_open(
    asc_state: SessionState, asc_file: Path, window: Window
):
    window.shows(asc_file, as_ltspice_reads(asc_file))

    data = await edit(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
    # The window holds the sheet that was committed, character for character.
    assert window.text(asc_file) == as_the_server_reads(asc_file)
    assert "SYMATTR Value 2.2k" in window.text(asc_file)
    assert "now shows it" in data["hint"]
    assert window_notes(data) == []


async def test_an_edit_is_refused_while_the_window_holds_a_different_sheet(
    asc_state: SessionState, asc_file: Path, window: Window
):
    before = file_bytes(asc_file)
    held = decode_windows_1252(before).replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    window.shows(asc_file, held)

    data = await edit(asc_state, asc_file)

    assert data["outcome"] == "failed"
    assert data["commit_state"] == "not_committed"
    assert data["error"]["code"] == "open_window_differs"
    assert data["error"]["stage"] == "window_check"
    assert "only in the window: SYMBOL res 128 112 R90" in data["error"]["message"]
    assert data["stages"] == [
        {
            "stage": "window_check",
            "ok": False,
            "error": "the open LTspice window differs from the file",
        }
    ]
    assert "open_window=<save or discard>" in data["hint"]
    # Neither side was touched.
    assert file_bytes(asc_file) == before
    assert window.text(asc_file) == held
    assert data["sha256"] == hashlib.sha256(before).hexdigest()


async def test_the_call_a_refusal_under_a_different_window_names_is_taken(
    asc_state: SessionState, asc_file: Path, window: Window
):
    """Sent as the hint writes it, with the expected_sha256 the refused call
    sent, the call drops the window's copy, and the edit then goes through."""
    sent = digest(asc_file)
    window.shows(asc_file, a_change(asc_file))
    refused = await edit(asc_state, asc_file, expected_sha256=sent)
    assert refused["error"]["code"] == "open_window_differs"

    settled = await follow_open_window_referral(
        asc_state, refused["hint"], asc_file, "discard", sha256=sent
    )

    assert settled["outcome"] == "complete", settled
    assert window.text(asc_file) == as_ltspice_reads(asc_file)
    assert (await edit(asc_state, asc_file))["commit_state"] == "committed"


# ---------------------------------------------------------------------------
# A sheet LTspice wrote in its own way as it opened it
# ---------------------------------------------------------------------------

#: The recorded sheet ``edit_schematic`` wrote.
_TOOLS_SHEET = "written_by_the_tools"


async def marked_changed(state: SessionState, sheet: Path) -> bool:
    """Whether ``inspect(kind='open_in_ltspice')`` says the window's copy of
    ``sheet`` differs from the file: the same of its row in the listing and of
    the query on the sheet itself."""
    queries: Any = [
        {"kind": "open_in_ltspice"},
        {"kind": "open_in_ltspice", "path": str(sheet)},
    ]
    read = await handle_inspect(InspectInput(queries=queries), state)
    assert read.structured_content is not None
    listing, alone = (item["data"] for item in read.structured_content["results"])
    (row,) = listing["designs"]
    said = {one.get("differs_from_file", False) for one in (row, alone)}
    assert len(said) == 1, (row, alone)
    return said.pop()


async def test_edits_of_a_sheet_the_tools_wrote_commit_while_it_is_open_and_unchanged(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """A sheet edit_schematic wrote, with wires joined inside another, drawn
    from left to right and from top to bottom, opened in LTspice and changed by
    nobody: LTspice cuts and turns the wires in its own copy. Every edit was
    refused as if someone had changed it there."""
    sheet, held = recorded_open(_TOOLS_SHEET, work_dir)
    closed = work_dir / "closed" / sheet.name
    closed.parent.mkdir()
    shutil.copyfile(INPUTS / "leg.asy", closed.parent / "leg.asy")
    shutil.copyfile(sheet, closed)
    window.shows(sheet, held)
    assert not await marked_changed(asc_state, sheet)

    for value in ("12k", "15k"):
        ops = [{"op": "set_component_value", "reference": "R1", "value": value}]
        data = await edit(asc_state, sheet, ops=ops)

        assert data["commit_state"] == "committed", data
        assert window_notes(data) == []
        assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
        # The window was handed the file, which is the one the same edit writes
        # with no window open: not LTspice's own writing of the sheet.
        await edit(asc_state, closed, ops=ops)
        assert file_bytes(sheet) == file_bytes(closed)
        assert window.text(sheet) == as_the_server_reads(sheet)
        assert f"SYMATTR Value {value}" in window.text(sheet)
        assert not await marked_changed(asc_state, sheet)


@pytest.mark.parametrize("name", sorted({*input_names()} - LOSES))
async def test_a_sheet_ltspice_only_opened_is_not_marked(
    asc_state: SessionState, work_dir: Path, window: Window, name: str
):
    """Each recorded sheet, whatever LTspice wrote another way as it opened it."""
    sheet, held = recorded_open(name, work_dir)
    window.shows(sheet, held)

    assert not await marked_changed(asc_state, sheet)


#: The wires of the recorded sheets that LTspice left out as it opened them.
LEFT_OUT_OF = {
    "wires": ["WIRE 640 0 640 0"],
    "wires_and_pins": [
        "WIRE 160 576 96 512; WIRE 352 192 352 96; WIRE 352 576 288 512; "
        "WIRE 528 576 592 512; WIRE 608 192 608 96"
    ],
}


@pytest.mark.parametrize("name", sorted({*input_names()} - LOSES - {"symbol_defaults"}))
async def test_a_sheet_ltspice_only_opened_takes_an_edit(
    asc_state: SessionState, work_dir: Path, window: Window, name: str
):
    """The edit answers as the listing does, and names the wires LTspice left
    out. Without the sheet of symbol defaults: it has an attribute line that
    ends at its name, and spicelib opens no sheet with one."""
    sheet, held = recorded_open(name, work_dir)
    window.shows(sheet, held)
    note = {"op": "add_directive", "instruction": ".param from_the_tools=1"}

    data = await edit(asc_state, sheet, ops=[note])

    assert data["commit_state"] == "committed", data
    assert [note.split(". ")[0] for note in window_notes(data)] == [
        f"In the file and not in the LTspice window: {wires}"
        for wires in LEFT_OUT_OF.get(name, [])
    ]
    assert ".param from_the_tools=1" in window.text(sheet)


#: What a person did to a sheet in LTspice: the recorded sheet it was open as,
#: and each text of the window's copy with what replaced it.
CHANGES = {
    "a wire's end moved one grid step": (
        _TOOLS_SHEET,
        [("WIRE 528 240 352 240\n", "WIRE 512 240 352 240\n")],
    ),
    "a wire deleted": (_TOOLS_SHEET, [("WIRE 352 288 352 240\n", "")]),
    "the end of a wire cut off at a joint": (_TOOLS_SHEET, [("WIRE 96 240 96 192\n", "")]),
    "a wire drawn from one net to another": (
        _TOOLS_SHEET,
        [
            (
                "WIRE 224 240 96 240\n",
                "WIRE 224 96 96 96\nWIRE 224 240 96 240\nWIRE 224 240 224 96\n",
            )
        ],
    ),
    # The nets stay as they were: both ends were on ground already.
    "a wire drawn between two points of one net": (
        _TOOLS_SHEET,
        [("WIRE 224 240 96 240\n", "WIRE 224 240 96 240\nWIRE 352 384 96 384\n")],
    ),
    # LTspice leaves such a wire out of its copy as it opens a file, so one in
    # the window was drawn there. The netlist does not hold it.
    "a wire drawn straight between two pins of one part": (
        _TOOLS_SHEET,
        [("WIRE 96 240 96 192\n", "WIRE 96 192 96 96\nWIRE 96 240 96 192\n")],
    ),
    # Two wires that only cross, and four that end at the point: LTspice joins
    # the second, and draws a dot there.
    "two crossing wires joined where they cross": (
        "wires",
        [
            ("WIRE 256 320 0 320\n", "WIRE 128 320 0 320\nWIRE 256 320 128 320\n"),
            ("WIRE 128 384 128 256\n", "WIRE 128 320 128 256\nWIRE 128 384 128 320\n"),
        ],
    ),
    "a gap closed between two wires on one line": (
        "wires",
        [("WIRE 320 0 192 0\n", "WIRE 320 0 128 0\n")],
    ),
    "a part's value changed": (_TOOLS_SHEET, [("SYMATTR Value 10k", "SYMATTR Value 11k")]),
    # The window's copy has no line for a value that is the symbol's own.
    "the symbol's own value changed": (
        "symbol_defaults",
        [("SYMATTR InstName R1\n", "SYMATTR InstName R1\nSYMATTR Value 2k\n")],
    ),
    "the symbol's own value cleared": (
        "symbol_defaults",
        [("SYMATTR InstName R1\n", 'SYMATTR InstName R1\nSYMATTR Value ""\n')],
    ),
    "a part's value set to the symbol's own": ("symbol_defaults", [("SYMATTR Value 4k\n", "")]),
    "a part's text moved": (
        "symbol_defaults",
        [("SYMBOL leg 96 144 R0\n", "SYMBOL leg 96 144 R0\nWINDOW 3 32 48 Left 2\n")],
    ),
    "a label renamed": (_TOOLS_SHEET, [("FLAG 224 240 out", "FLAG 224 240 output")]),
    "a directive changed": (_TOOLS_SHEET, [("!.tran 1m", "!.tran 2m")]),
    "a label made a port": (
        _TOOLS_SHEET,
        [("FLAG 224 240 out\n", "FLAG 224 240 out\nIOPIN 224 240 Out\n")],
    ),
    "a text's size changed": ("text_and_shapes", [("Right 0 ;small", "Right 1 ;small")]),
    "a drawn line moved": (
        "text_and_shapes",
        [("LINE Normal 400 96 528 224\n", "LINE Normal 400 112 528 224\n")],
    ),
}


@pytest.mark.parametrize("change", CHANGES)
async def test_a_change_a_person_made_in_the_window_is_refused_and_marked(
    asc_state: SessionState, work_dir: Path, window: Window, change: str
):
    """guard: reading past what LTspice rewrites hides none of these. Comparing
    the nets instead of the runs of wire, joining wires that only cross or that
    leave a gap, passing over a wire the netlist leaves out wherever it is drawn,
    or leaving out every value a symbol also gives would each hide one. The edit is
    refused in the words it always was, and the listing marks the sheet."""
    name, replacements = CHANGES[change]
    sheet, held = recorded_open(name, work_dir)
    for old, new in replacements:
        assert held.count(old) == 1, old
        held = held.replace(old, new)
    before = file_bytes(sheet)
    window.shows(sheet, held)

    data = await edit(asc_state, sheet)

    assert data["error"]["code"] == "open_window_differs", data
    assert data["hint"] == se._WINDOW_REMEDY
    assert (file_bytes(sheet), window.text(sheet)) == (before, held)
    assert await marked_changed(asc_state, sheet)


@pytest.mark.parametrize("name", sorted(LOSES))
async def test_a_sheet_ltspice_lost_part_of_as_it_opened_it_is_refused_and_marked(
    asc_state: SessionState, work_dir: Path, window: Window, name: str
):
    """guard: the window lacks a label or a part the file has, though nobody
    removed it there: saved from that window, the file would lose it too.
    Comparing one label a point, or only the parts whose symbol is found, would
    take the two for the same sheet."""
    sheet, held = recorded_open(name, work_dir)
    window.shows(sheet, held)

    data = await edit(asc_state, sheet)

    assert data["error"]["code"] == "open_window_differs", data
    assert await marked_changed(asc_state, sheet)


@pytest.mark.parametrize("open_window", ["save", "discard"])
async def test_a_sheet_ltspice_only_opened_has_nothing_to_save_or_discard(
    asc_state: SessionState, work_dir: Path, window: Window, open_window: str
):
    """The two calls compare as the edit does, with the sheet's own symbols: a
    window that holds nothing of its own neither writes the file nor loses its
    copy. LTspice cut this sheet's wires at the pins of a symbol beside it."""
    sheet, held = recorded_open("wires_and_pins", work_dir)
    before = file_bytes(sheet)
    window.shows(sheet, held)

    data = await edit(asc_state, sheet, ops=[], open_window=open_window)

    assert data["commit_state"] == "not_committed"
    assert data["hint"].startswith("No LTspice window holds a sheet different from the file")
    assert (
        f"In the file and not in the LTspice window: {LEFT_OUT_OF[sheet.stem][0]}." in data["hint"]
    )
    assert (file_bytes(sheet), window.text(sheet)) == (before, held)


#: Wires of the sheet ``_TOOLS_SHEET`` with one more, by what makes LTspice
#: leave that one out when it opens the file.
LEFT_OUT_ON_OPENING = {
    "straight between two pins of one part": "WIRE 96 96 96 192\n",
    "of no length": "WIRE 640 640 640 640\n",
}


def as_ltspice_writes(wire: str) -> str:
    """``wire``, a line drawn downwards, from its lower end to its upper one."""
    keyword, x1, y1, x2, y2 = wire.split()
    return " ".join([keyword, x2, y2, x1, y1])


def with_a_wire(work_dir: Path, wire: str) -> tuple[Path, str]:
    """The sheet ``_TOOLS_SHEET`` with ``wire`` added to its file, and LTspice's
    copy of it once it opened that file, which has no such wire."""
    sheet, opened = recorded_open(_TOOLS_SHEET, work_dir)
    text = as_the_server_reads(sheet)
    at = text.index("WIRE ")
    sheet.write_bytes((text[:at] + wire + text[at:]).encode("cp1252"))
    return sheet, opened


@pytest.mark.parametrize("known_by", ["an edit handed it over", "the window was read"])
@pytest.mark.parametrize("wire", LEFT_OUT_ON_OPENING.values(), ids=list(LEFT_OUT_ON_OPENING))
async def test_a_wire_deleted_from_a_window_that_held_it_is_not_put_back(
    asc_state: SessionState, work_dir: Path, window: Window, wire: str, known_by: str
):
    """LTspice leaves such a wire out when it opens a file, and holds it when it
    is handed the sheet or someone draws it. So a window without it was taken for
    one that only opened the file, and the next edit put back, in the file and in
    the window, a wire someone had deleted there."""
    sheet, opened = with_a_wire(work_dir, wire)
    if known_by == "the window was read":
        window.shows(sheet, as_the_server_reads(sheet))
        assert not await marked_changed(asc_state, sheet)
    else:
        window.shows(sheet, opened)
        assert (await edit(asc_state, sheet))["commit_state"] == "committed"
    assert wire in window.text(sheet)

    window.someone_deletes(sheet, wire)
    before = file_bytes(sheet)

    # Asked again, the answer is the same: having seen the wire gone once does
    # not make it one that was never there.
    for _ in range(2):
        data = await edit(asc_state, sheet)
        assert data["error"]["code"] == "open_window_differs", data
        assert f"only in the file: {as_ltspice_writes(wire)}" in data["error"]["message"]
        assert await marked_changed(asc_state, sheet)
    assert file_bytes(sheet) == before
    assert wire not in window.text(sheet)

    saved = await save(asc_state, sheet)
    assert saved["commit_state"] == "committed", saved
    assert wire not in as_the_server_reads(sheet)


@pytest.mark.parametrize("opened_again", [False, True])
@pytest.mark.parametrize("wire", LEFT_OUT_ON_OPENING.values(), ids=list(LEFT_OUT_ON_OPENING))
async def test_a_wire_the_window_may_never_have_held_is_said_to_be_missing_there(
    asc_state: SessionState, work_dir: Path, window: Window, wire: str, opened_again: bool
):
    """Nothing says whether LTspice left the wire out as it opened the sheet or
    someone deleted it since, so nothing is refused and each reply says where the
    wire is and is not. A sheet someone closed and opened again is one LTspice
    opened, whatever the window held before."""
    sheet, opened = with_a_wire(work_dir, wire)
    window.shows(sheet, opened)
    if opened_again:
        assert (await edit(asc_state, sheet))["commit_state"] == "committed"
        window.someone_opens_again(
            sheet, opened.replace("SYMATTR Value 10k", "SYMATTR Value 2.2k", 1)
        )
    said = f"In the file and not in the LTspice window: {as_ltspice_writes(wire)}."

    assert not await marked_changed(asc_state, sheet)
    queries: Any = [{"kind": "open_in_ltspice"}, {"kind": "open_in_ltspice", "path": str(sheet)}]
    read = await handle_inspect(InspectInput(queries=queries), asc_state)
    assert read.structured_content is not None
    listing, alone = (item["data"] for item in read.structured_content["results"])
    for each in (listing["designs"][0], alone):
        assert each["not_in_window"].startswith(said)
    nothing = await save(asc_state, sheet)
    assert nothing["commit_state"] == "not_committed"
    assert said in nothing["hint"]
    [note] = window_notes(await edit(asc_state, sheet, dry_run=True))
    assert note.startswith(said)

    ops = [{"op": "set_component_value", "reference": "R1", "value": "3.3k"}]
    data = await edit(asc_state, sheet, ops=ops)
    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith(said)
    # The window was handed the sheet, wire and all, so it is known to hold it.
    assert wire in window.text(sheet)
    assert window_notes(await edit(asc_state, sheet)) == []


async def test_a_wire_an_edit_took_from_the_window_is_not_one_someone_deleted(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """The window is known to have held the wire, but it was the edit's own sheet
    that came without it. So when the file has the wire again, written by
    something else, nobody is known to have deleted it in the window."""
    wire = LEFT_OUT_ON_OPENING["of no length"]
    sheet, _ = with_a_wire(work_dir, wire)
    before = file_bytes(sheet)
    window.shows(sheet, as_the_server_reads(sheet))
    ends = dict(zip(("x1", "y1", "x2", "y2"), map(int, wire.split()[1:]), strict=True))
    data = await edit(asc_state, sheet, ops=[{"op": "remove_wire", **ends}])
    assert data["commit_state"] == "committed", data
    assert wire not in window.text(sheet)
    sheet.write_bytes(before)

    data = await edit(asc_state, sheet)

    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith("In the file and not in the LTspice window: WIRE 640 640 640 640.")


def _docstrings(tree: ast.AST) -> set[int]:
    """The ids of ``tree``'s strings that stand alone as a statement: the
    docstrings of its module, classes, functions and attributes, which no
    reply sends."""
    return {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }


def test_every_text_that_sends_the_caller_to_open_window_writes_the_call_out():
    """Replies named edit_schematic's open_window in prose, without the
    expected_sha256 the call needs, and the call they named was refused. Every
    text of the package that names both is written by
    ``_base.open_window_call``, which writes out each argument the call needs,
    and the tests above follow each such reply."""
    offenders = []
    for module, tree in modules().items():
        docstrings = _docstrings(tree)
        for scope, nodes in scopes(tree):
            if (module, scope) == ("tools/_base.py", "open_window_call"):
                continue
            for node in nodes:
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstrings
                    and re.search(r"\bedit_schematic\b", node.value)
                    and re.search(r"\bopen_window\b", node.value)
                ):
                    offenders.append(f"{module}:{node.lineno} ({scope})")
    assert offenders == []


async def test_a_refusal_names_part_of_a_long_difference_and_the_call_that_reads_it_all(
    asc_state: SessionState, asc_file: Path, window: Window
):
    """The refusal names a few entries a side by their first line; the call
    its hint names reads every entry, in full."""
    added = [f"WIRE {x} 2016 {x} 2000" for x in range(0, 16 * 30, 16)]
    window.shows(asc_file, as_ltspice_reads(asc_file) + "".join(f"{w}\n" for w in added))

    data = await edit(asc_state, asc_file)

    assert data["error"]["code"] == "open_window_differs"
    assert "; and 27 more" in data["error"]["message"]
    assert se._DIFFERENCE_IN_ONE in data["hint"]
    queries: Any = [{"kind": "open_in_ltspice", "path": str(asc_file)}]
    read = await handle_inspect(InspectInput(queries=queries), asc_state)
    assert read.structured_content is not None
    (item,) = read.structured_content["results"]
    assert item["data"]["only_in_window"] == sorted(added)
    assert "only_in_file" not in item["data"]
    assert "next_cursor" not in item


def a_change(sheet: Path) -> str:
    """``sheet`` as a window holds it with a resistor value nobody saved."""
    return decode_windows_1252(file_bytes(sheet)).replace("SYMATTR Value 1k", "SYMATTR Value 5k")


def holding_a_change(window: Window, sheet: Path, **extra: Any) -> str:
    """Have the window hold ``a_change`` of ``sheet``; returns that copy."""
    held = a_change(sheet)
    window.shows(sheet, held, **extra)
    return held


def write_protected_box(sheet: Path) -> str:
    """The words of the box LTspice showed when told to save a write-protected
    sheet, as recorded, for ``sheet``."""
    (words,) = observed("ltspice26")[
        "Save of a write-protected sheet leaves the file as it was, takes no input and "
        "shows a box with these words"
    ][2]
    return words.replace(f"{NEUTRAL_DIR}\\locked.asc", str(sheet))


async def save(state: SessionState, sheet: Path, **kw: Any) -> dict:
    return await edit(state, sheet, ops=[], open_window="save", **kw)


async def test_with_the_users_agreement_ltspice_saves_the_window_and_the_edit_goes_on(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """The refusal says to ask the user. Once they agree, LTspice saves the
    sheet from the window, and an edit made against the saved sheet commits."""
    held = holding_a_change(window, asc_file)
    refused = await edit(asc_state, asc_file)
    assert refused["error"]["code"] == "open_window_differs"

    data = await save(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "committed"
    assert data["sha256"] == digest(asc_file)
    assert data["open_in_ltspice"] == [
        {"pid": PID, "version": "26.1.1", "shown": True, "saved": True}
    ]
    assert "Read it again before editing it" in data["hint"]
    # LTspice wrote the window's copy, and was sent its own Save to do it.
    assert decode_windows_1252(file_bytes(asc_file)) == held
    assert read_world(tmp_path / "world.json")["windows"][0]["commands"] == ["Save"]

    edited = await edit(asc_state, asc_file, expected_sha256=data["sha256"])
    assert edited["commit_state"] == "committed"
    assert "SYMATTR Value 2.2k" in window.text(asc_file)


@pytest.mark.parametrize(
    ("open_window", "done", "untouched"),
    [("save", "saved", "commands"), ("discard", "dropped", "closed")],
)
async def test_nothing_is_done_where_no_window_holds_a_different_sheet(
    asc_state: SessionState,
    asc_file: Path,
    window: Window,
    tmp_path: Path,
    open_window: str,
    done: str,
    untouched: str,
):
    before = file_bytes(asc_file)
    window.shows(asc_file, as_ltspice_reads(asc_file))

    data = await edit(asc_state, asc_file, ops=[], open_window=open_window)

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "not_committed"
    assert "open_in_ltspice" not in data
    assert data["hint"] == (
        f"No LTspice window holds a sheet different from the file, so nothing was {done}."
    )
    assert file_bytes(asc_file) == before
    assert untouched not in read_world(tmp_path / "world.json")["windows"][0]


async def test_a_stale_revision_saves_nothing(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    holding_a_change(window, asc_file)

    data = await save(asc_state, asc_file, expected_sha256="0" * 64)

    assert data["error"]["code"] == "revision_conflict"
    assert "commands" not in read_world(tmp_path / "world.json")["windows"][0]


@pytest.mark.parametrize(
    "other",
    [
        {"ops": SET_VALUE},
        {"ops": [], "dry_run": True},
        {"ops": [], "base": "blank"},
        {"ops": [], "return_views": ["pin_legend"]},
    ],
)
async def test_a_save_is_a_call_of_its_own(
    asc_state: SessionState, asc_file: Path, window: Window, other: dict
):
    """The edit is made in another call, against the saved sheet once read."""
    holding_a_change(window, asc_file)
    with pytest.raises(NetlistError, match="open_window takes only path and expected_sha256"):
        await edit(asc_state, asc_file, open_window="save", **other)


async def test_other_windows_with_the_sheet_open_are_handed_the_saved_one(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """A second LTspice that held the file's sheet would otherwise show the old one."""
    held = a_change(asc_file)
    world = tmp_path / "world.json"
    write_world(
        world,
        [
            a_window({str(asc_file): held}),
            a_window({str(asc_file): as_ltspice_reads(asc_file)}, pid=PID + 1),
        ],
    )

    data = await save(asc_state, asc_file)

    assert data["commit_state"] == "committed"
    assert data["open_in_ltspice"] == [
        {"pid": PID, "version": "26.1.1", "shown": True, "saved": True},
        {"pid": PID + 1, "version": "26.1.1", "shown": True},
    ]
    assert [entry["designs"][str(asc_file)] for entry in read_world(world)["windows"]] == [
        held,
        held,
    ]


async def discard(state: SessionState, sheet: Path, **kw: Any) -> dict:
    return await edit(state, sheet, ops=[], open_window="discard", **kw)


async def test_with_the_users_agreement_the_window_is_closed_and_opened_from_the_file(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """The user changed the sheet in LTspice, so LTspice asks before closing
    it; the answer is No, and the window then holds the file."""
    before = file_bytes(asc_file)
    world = tmp_path / "world.json"
    write_world(world, [a_window({str(asc_file): a_change(asc_file)}, unsaved=[str(asc_file)])])

    data = await discard(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "not_committed"
    assert data["sha256"] == hashlib.sha256(before).hexdigest()
    assert data["open_in_ltspice"] == [
        {"pid": PID, "version": "26.1.1", "shown": True, "reopened": True}
    ]
    assert "the changes made in the window are gone" in data["hint"]
    assert file_bytes(asc_file) == before
    entry = read_world(world)["windows"][0]
    assert entry["answers"] == ["no"]
    assert window.text(asc_file) == as_ltspice_reads(asc_file)

    edited = await edit(asc_state, asc_file)
    assert edited["commit_state"] == "committed"


@pytest.mark.parametrize("meanwhile", ["quits LTspice", "closes the sheet"])
async def test_a_window_without_the_sheet_by_the_time_it_is_closed_has_nothing_to_drop(
    asc_state: SessionState,
    asc_file: Path,
    window: Window,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: str,
):
    """The user's changes went with the window, or with the sheet they closed,
    after the windows were read."""
    window.shows(asc_file, a_change(asc_file))
    windows = asc_state.open_windows
    holding = windows.holding

    def then_gone(sheet: Path) -> list[OpenSheet]:
        held = holding(sheet)
        if meanwhile == "quits LTspice":
            window.closes()
        else:
            window.shows(None, "")
        return held

    monkeypatch.setattr(windows, "holding", then_gone)

    data = await discard(asc_state, asc_file)

    assert data["commit_state"] == "not_committed", data
    assert "open_in_ltspice" not in data
    assert data["hint"] == (
        "No LTspice window holds a sheet different from the file, so nothing was dropped."
    )


def two_windows(tmp_path: Path, sheet: Path) -> str:
    """Two LTspice windows with ``sheet`` open, each holding a copy of its own;
    returns the second window's copy."""
    second = a_change(sheet).replace("5k", "6k")
    write_world(
        tmp_path / "world.json",
        [a_window({str(sheet): a_change(sheet)}), a_window({str(sheet): second}, pid=PID + 1)],
    )
    return second


# A part is named by its first line, so the copies read alike here; the
# open_in_ltspice listing gives each entry whole.
CHANGED_R1 = "only in the window: SYMBOL res 128 112 R90. only in the file: SYMBOL res 128 112 R90"
TWO_COPIES = f"process {PID}: {CHANGED_R1}; process {PID + 1}: {CHANGED_R1}"


async def test_every_window_with_a_different_copy_is_closed_and_opened_from_the_file(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """Unlike a save, a discard leaves no choice between copies: the file's is kept."""
    world = tmp_path / "world.json"
    two_windows(tmp_path, asc_file)

    data = await discard(asc_state, asc_file)

    assert [(row["pid"], row.get("reopened")) for row in data["open_in_ltspice"]] == [
        (PID, True),
        (PID + 1, True),
    ]
    assert {entry["designs"][str(asc_file)] for entry in read_world(world)["windows"]} == {
        as_ltspice_reads(asc_file)
    }


async def test_a_window_changed_while_ltspice_asks_is_left_open(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """The user agreed to drop the changes they had; ones made after the
    window was read are not dropped."""
    world = tmp_path / "world.json"
    held = a_change(asc_file)
    later = held.replace("5k", "7k")
    write_world(world, [a_window({str(asc_file): held}, unsaved=[str(asc_file)])])
    asc_state.open_windows = stand_in(
        world,
        timeout=LIVENESS_S,
        frame=FrameWhoseSheetChangesAsItAsks(world, asc_file, later),
    )

    data = await discard(asc_state, asc_file)

    assert data["error"]["code"] == "window_not_discarded"
    assert data["error"]["message"] == (
        f"LTspice did not drop the changes to {asc_file.name}: its copy changed after it "
        "was read, so it was left open. Read the sheet again before editing it."
    )
    entry = read_world(world)["windows"][0]
    assert entry["answers"] == ["cancel"]
    assert entry["designs"][str(asc_file)] == later


async def test_two_windows_with_different_copies_save_nothing_until_one_is_chosen(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """Which copy to keep is the user's choice."""
    before = file_bytes(asc_file)
    two_windows(tmp_path, asc_file)

    data = await save(asc_state, asc_file)

    assert data["error"]["code"] == "window_not_chosen"
    assert data["error"]["message"] == (
        f"Nothing was saved: 2 LTspice windows hold different copies ({TWO_COPIES})."
    )
    assert "window_pid=<that window's process>" in data["hint"]
    assert file_bytes(asc_file) == before
    assert all("commands" not in entry for entry in read_world(tmp_path / "world.json")["windows"])


async def test_the_copy_the_user_chose_is_saved_and_the_other_window_is_handed_it(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    second = two_windows(tmp_path, asc_file)

    data = await save(asc_state, asc_file, window_pid=PID + 1)

    assert data["commit_state"] == "committed", data
    assert data["sha256"] == digest(asc_file)
    assert decode_windows_1252(file_bytes(asc_file)) == second
    assert data["open_in_ltspice"] == [
        {"pid": PID + 1, "version": "26.1.1", "shown": True, "saved": True},
        {"pid": PID, "version": "26.1.1", "shown": True},
    ]
    held = [
        entry["designs"][str(asc_file)] for entry in read_world(tmp_path / "world.json")["windows"]
    ]
    assert held == [second, second]


@pytest.mark.parametrize(
    ("chosen", "reason"),
    [(PID + 7, "does not have the sheet open"), (PID + 1, "holds the file's copy")],
)
async def test_a_window_pid_without_a_different_copy_saves_nothing(
    asc_state: SessionState,
    asc_file: Path,
    window: Window,
    tmp_path: Path,
    chosen: int,
    reason: str,
):
    before = file_bytes(asc_file)
    write_world(
        tmp_path / "world.json",
        [
            a_window({str(asc_file): a_change(asc_file)}),
            a_window({str(asc_file): as_ltspice_reads(asc_file)}, pid=PID + 1),
        ],
    )

    data = await save(asc_state, asc_file, window_pid=chosen)

    assert data["error"]["code"] == "window_not_chosen"
    assert data["error"]["message"] == (
        f"Nothing was saved: LTspice process {chosen} {reason}, and one LTspice window "
        f"holds a different copy (process {PID}: {CHANGED_R1})."
    )
    assert file_bytes(asc_file) == before


async def test_a_window_that_does_not_take_the_chosen_copy_is_opened_again_from_the_file(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """The user chose to drop that window's copy, so it is closed and opened
    again from the saved file, though it never held the file's sheet."""
    second = two_windows(tmp_path, asc_file)
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json")

    data = await save(asc_state, asc_file, window_pid=PID + 1)

    assert data["commit_state"] == "committed", data
    assert data["open_in_ltspice"][1] == {
        "pid": PID,
        "version": "26.1.1",
        "shown": True,
        "reopened": True,
    }
    assert window.text(asc_file) == as_ltspice_reads(asc_file)
    assert decode_windows_1252(file_bytes(asc_file)) == second


@pytest.mark.parametrize("open_window", [None, "discard"])
async def test_window_pid_goes_with_a_save(
    asc_state: SessionState, asc_file: Path, window: Window, open_window: str | None
):
    with pytest.raises(NetlistError, match="window_pid goes with open_window='save'"):
        await edit(asc_state, asc_file, ops=[], open_window=open_window, window_pid=PID)


async def test_an_edit_under_two_different_windows_names_both_and_asks_which_to_keep(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    two_windows(tmp_path, asc_file)

    data = await edit(asc_state, asc_file)

    assert data["error"]["code"] == "open_window_differs"
    assert data["error"]["message"] == (
        f"2 LTspice windows have this sheet open and each holds a different one from the "
        f"file ({TWO_COPIES}). Nothing was written."
    )
    assert data["hint"] == se._WINDOWS_REMEDY


@pytest.mark.parametrize("choice", ["save", "discard"])
async def test_each_call_a_refusal_under_two_different_windows_names_is_taken(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path, choice: str
):
    """Sent as the hint writes it, the save of the copy the user chose names
    that window's process, and the discard of every copy needs none."""
    sent = digest(asc_file)
    second = two_windows(tmp_path, asc_file)
    refused = await edit(asc_state, asc_file, expected_sha256=sent)
    assert refused["error"]["code"] == "open_window_differs"

    settled = await follow_open_window_referral(
        asc_state, refused["hint"], asc_file, choice, sha256=sent, window_pid=PID + 1
    )

    assert settled["outcome"] == "complete", settled
    kept = second if choice == "save" else as_ltspice_reads(asc_file)
    held = {
        entry["designs"][str(asc_file)] for entry in read_world(tmp_path / "world.json")["windows"]
    }
    assert held == {kept}


async def test_the_box_ltspice_shows_instead_of_saving_is_quoted_and_cancelled(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """A write-protected file: LTspice shows a box with only OK, which Cancel
    closes, leaving the window's copy as it was (recorded)."""
    before = file_bytes(asc_file)
    words = write_protected_box(asc_file)
    held = holding_a_change(window, asc_file, save_box=words)

    data = await save(asc_state, asc_file)

    assert data["outcome"] == "failed"
    assert data["commit_state"] == "not_committed"
    assert data["error"]["code"] == "window_not_saved"
    assert data["error"]["message"] == (
        f"LTspice did not save {asc_file.name}; it showed a box: {words}. Read the sheet "
        "again before editing it."
    )
    assert file_bytes(asc_file) == before
    entry = read_world(tmp_path / "world.json")["windows"][0]
    assert entry["answers"] == ["cancel"] and "box_words" not in entry
    assert window.text(asc_file) == held


async def test_a_window_that_does_not_save_is_reported(
    asc_state: SessionState, asc_file: Path, window: Window, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(ltspice_window, "_SAVED_S", 0.3)  # timing: the wait under test
    before = file_bytes(asc_file)
    holding_a_change(window, asc_file, frame_ignores=True)

    data = await save(asc_state, asc_file)

    assert data["error"]["code"] == "window_not_saved"
    assert data["error"]["message"].startswith(
        f"LTspice did not save {asc_file.name} within 0.3 s"
    )
    assert file_bytes(asc_file) == before


@pytest.mark.parametrize("name", ["older_version", "symbol_attributes"])
async def test_a_sheet_ltspice_rewrote_on_opening_is_not_taken_for_an_unsaved_one(
    asc_state: SessionState, work_dir: Path, window: Window, name: str
):
    """The window's copy differs from the file in text and not in content: the
    recorded pair, an older first line, wires in another order, attributes
    reordered and one written with a micro sign."""
    sheet, held = recorded_pair(name, work_dir)
    assert held != as_the_server_reads(sheet)
    window.shows(sheet, held)

    data = await edit(asc_state, sheet)

    assert data["outcome"] == "complete"
    assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
    assert window.text(sheet) == as_the_server_reads(sheet)


async def test_a_sheet_stored_as_utf8_matches_the_window_that_read_it_as_cp1252(
    asc_state: SessionState, asc_file: Path, window: Window
):
    """LTspice reads a micro sign stored as UTF-8 as two characters, and shows
    those: that window holds the file, not a change to it."""
    held = store_as_utf8(asc_file)
    assert "Âµ" in held
    window.shows(asc_file, held)

    data = await edit(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert data["open_in_ltspice"][0]["shown"] is True


async def test_a_dry_run_reports_a_window_that_differs_and_is_not_refused(
    asc_state: SessionState, asc_file: Path, window: Window
):
    held = as_ltspice_reads(asc_file).replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    window.shows(asc_file, held)

    data = await edit(asc_state, asc_file, dry_run=True)

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "not_committed"
    assert len(window_notes(data)) == 1
    assert "holds a different one from the file" in window_notes(data)[0]
    assert "A commit is refused until the window's copy is saved" in window_notes(data)[0]
    assert window.text(asc_file) == held
    assert "open_in_ltspice" not in data

    # The call the note names, with the reply's sha256, drops the window's copy.
    assert data["sha256"] == digest(asc_file)
    settled = await follow_open_window_referral(
        asc_state, window_notes(data)[0], asc_file, "discard", sha256=data["sha256"]
    )
    assert settled["outcome"] == "complete", settled
    assert window.text(asc_file) == as_ltspice_reads(asc_file)


@pytest.mark.parametrize("choice", ["save", "discard"])
async def test_each_call_a_dry_run_under_two_different_windows_names_is_taken(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path, choice: str
):
    """A dry run under two windows with different copies names, as the refusal
    does, the save of the copy the user chose with that window's process and
    the discard of every copy, each with the reply's sha256."""
    second = two_windows(tmp_path, asc_file)
    data = await edit(asc_state, asc_file, dry_run=True)
    assert data["commit_state"] == "not_committed"

    settled = await follow_open_window_referral(
        asc_state,
        window_notes(data)[0],
        asc_file,
        choice,
        sha256=data["sha256"],
        window_pid=PID + 1,
    )

    assert settled["outcome"] == "complete", settled
    kept = second if choice == "save" else as_ltspice_reads(asc_file)
    held = {
        entry["designs"][str(asc_file)] for entry in read_world(tmp_path / "world.json")["windows"]
    }
    assert held == {kept}


async def test_a_sheet_no_window_has_open_is_edited_as_before(
    asc_state: SessionState, asc_file: Path, window: Window
):
    data = await edit(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert "open_in_ltspice" not in data
    assert data["hint"].startswith("Committed.")
    assert "LTspice" not in data["hint"]
    assert window_notes(data) == []


@pytest.mark.parametrize(
    "ops",
    [[], [{"op": "set_plot_panes", "analysis": "tran", "panes": [{"traces": ["V(out)"]}]}]],
    ids=["no ops", "plot panes only"],
)
async def test_a_call_that_leaves_the_sheet_as_it_is_asks_no_window(
    asc_state: SessionState, asc_file: Path, window: Window, ops: list[dict]
):
    """A window with unsaved changes stops a commit that would replace the
    sheet under it. A read, or a batch that writes only the plot settings
    beside the sheet, replaces nothing, so it is not stopped and not asked."""
    before = file_bytes(asc_file)
    held = decode_windows_1252(before).replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    window.shows(asc_file, held)

    data = await edit(asc_state, asc_file, ops=ops)

    assert data["outcome"] == "complete"
    assert window_notes(data) == []
    assert "open_in_ltspice" not in data
    assert "window_check" not in [stage["stage"] for stage in data.get("stages", [])]
    assert file_bytes(asc_file) == before
    assert window.text(asc_file) == held


async def test_a_new_sheet_asks_no_window(asc_state: SessionState, work_dir: Path, window: Window):
    """Nothing can have a file open that does not exist yet, so nothing is asked:
    a bridge that never answers would otherwise stop this build."""
    window.shows(None, "", silent_on="status")

    data = await edit(
        asc_state,
        work_dir / "new.asc",
        ops=[{"op": "add_directive", "instruction": ".op"}],
        base="blank",
        expected_sha256=None,
    )

    assert data["outcome"] == "complete"
    assert window_notes(data) == []


async def test_a_window_that_does_not_take_the_edit_is_closed_and_opened_again(
    asc_state: SessionState, asc_file: Path, window: Window
):
    """The bridge never answers the request that hands the window the committed
    sheet; only that request meets the deadline, not the ones before it. The
    window still holds the sheet as it was, so it is closed and opened again
    from the committed file, and it then shows the edit."""
    window.shows(asc_file, as_ltspice_reads(asc_file), silent_on="set_design_content")
    before = file_bytes(asc_file)

    data = await window.silent_until_the_deadline(edit(asc_state, asc_file))

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "committed"
    assert file_bytes(asc_file) != before
    assert data["sha256"] == digest(asc_file)
    assert data["open_in_ltspice"] == [
        {"pid": PID, "version": "26.1.1", "shown": True, "reopened": True}
    ]
    assert window.text(asc_file) == as_ltspice_reads(asc_file)
    assert "SYMATTR Value 2.2k" in window.text(asc_file)
    assert "closed there and opened again from the file" in data["hint"]


class _DoesNotTakeIt(_KeptSessions):
    """A window whose request to take a committed sheet fails. With
    ``meanwhile``, someone changes the sheet in it first; with ``after_all``,
    the request was carried out all the same."""

    def __init__(
        self, world: Path, meanwhile: str | None = None, *, after_all: bool = False
    ) -> None:
        super().__init__(world)
        self._world = world
        self._meanwhile = meanwhile
        self._after_all = after_all

    def show(self, sheet: OpenSheet, text: str) -> None:
        if self._after_all:
            super().show(sheet, text)
        if self._meanwhile is not None:
            changed = read_world(self._world)
            changed["windows"][0]["designs"][sheet.path] = self._meanwhile
            write_world(self._world, **changed)
        raise BridgeError("LTspice did not take it")


async def test_a_request_carried_out_after_all_is_not_taken_for_a_change(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """A request that timed out may still have been carried out: the window
    then holds the committed sheet, and is left as it is."""
    window.shows(asc_file, as_ltspice_reads(asc_file))
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", after_all=True)

    data = await edit(asc_state, asc_file)

    assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
    assert "SYMATTR Value 2.2k" in window.text(asc_file)
    assert "closed" not in read_world(tmp_path / "world.json")["windows"][0]


async def test_a_window_changed_since_it_was_read_is_left_open_and_reported(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """Closing it would lose what was done there since, so it is not closed."""
    held = as_ltspice_reads(asc_file)
    window.shows(asc_file, held)
    meanwhile = held.replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", meanwhile)

    data = await edit(asc_state, asc_file)

    assert data["commit_state"] == "committed"
    assert data["open_in_ltspice"] == [
        {
            "pid": PID,
            "version": "26.1.1",
            "shown": False,
            "reason": (
                "LTspice did not take it; it was not closed and opened again, because it "
                "holds changes made there since"
            ),
        }
    ]
    assert "saving from it would overwrite this edit" in data["hint"]
    assert window.text(asc_file) == meanwhile
    assert "closed" not in read_world(tmp_path / "world.json")["windows"][0]


async def test_the_call_the_note_of_a_window_left_showing_the_old_sheet_names_is_taken(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """The note sends the caller to edit_schematic's open_window once the user
    chooses. Sent as the note writes it, with the sha256 from where it says,
    the call opens the committed file in the window. The note named no
    expected_sha256, and the call it named was refused for want of one."""
    world = tmp_path / "world.json"
    held = as_ltspice_reads(asc_file)
    window.shows(asc_file, held)
    asc_state.open_windows = _DoesNotTakeIt(
        world, held.replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    )
    data = await edit(asc_state, asc_file)
    assert data["commit_state"] == "committed"
    assert data["open_in_ltspice"][0]["shown"] is False
    # The window is reached again as before; only the one request failed.
    put_windows(asc_state, world, read_world(world)["windows"])

    settled = await follow_open_window_referral(
        asc_state, data["hint"], asc_file, "discard", sha256=data["sha256"]
    )

    assert settled["outcome"] == "complete", settled
    assert window.text(asc_file) == as_ltspice_reads(asc_file)
    assert "SYMATTR Value 2.2k" in window.text(asc_file)


async def test_a_window_that_does_not_close_either_is_reported(
    asc_state: SessionState,
    asc_file: Path,
    window: Window,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(ltspice_window, "_CLOSED_S", 0.3)  # timing: the wait under test
    window.shows(asc_file, as_ltspice_reads(asc_file), frame_keeps_panes=True)
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json")

    data = await edit(asc_state, asc_file)

    assert data["commit_state"] == "committed"
    (row,) = data["open_in_ltspice"]
    assert row["shown"] is False and "reopened" not in row
    assert row["reason"] == (
        "LTspice did not take it; closing it and opening it again failed too: LTspice "
        f"did not close {asc_file.name} within 0.3 s"
    )


async def test_a_bridge_that_cannot_say_does_not_stop_the_edit(
    asc_state: SessionState, asc_file: Path, window: Window
):
    window.shows(asc_file, as_ltspice_reads(asc_file), silent_on="status")
    # The deadline is the whole session's, its start included, and status is
    # the first request the session makes: a deadline that falls sooner, while
    # the bridge is still starting, ends the session the same way.
    window.answers_within(1.0)  # timing: the deadline under test

    data = await edit(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert data["commit_state"] == "committed"
    assert "open_in_ltspice" not in data
    assert window_notes(data) == [
        "LTspice could not be asked whether Draft1.asc is open in a window "
        f"({BRIDGE_PROGRAM} did not answer within 1 s and was ended); one that has "
        "it open still shows the sheet as it was."
    ]


def an_ended_ltspice() -> dict[str, Any]:
    """The file an LTspice that was ended left behind, which the bridge lists
    as a window once another program has its process id (recorded)."""
    return a_window(pid=7, ended=True)


def bridge_calls(world: Path) -> list[str]:
    """What the stand-in bridge was asked, by method and tool; none when it never ran."""
    if not calls_of(world).exists():
        return []
    sent = [json.loads(line) for line in calls_of(world).read_text("utf-8").splitlines()]
    return [
        " ".join(filter(None, [one["method"], one.get("params", {}).get("name")])) for one in sent
    ]


async def test_with_no_ltspice_running_an_edit_starts_no_bridge_and_notes_nothing(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """No window can hold the sheet, so the bridge is not asked. Asked, it
    listed an ended LTspice, and an edit of a sheet waited seconds on it and
    noted that LTspice could not be asked."""
    world = tmp_path / "world.json"
    write_world(world, [an_ended_ltspice()])

    data = await edit(asc_state, asc_file)

    assert data["commit_state"] == "committed"
    assert window_notes(data) == []
    assert "open_in_ltspice" not in data
    assert bridge_calls(world) == []


async def test_an_ended_ltspice_listed_first_does_not_hide_a_window_with_unsaved_changes(
    asc_state: SessionState, asc_file: Path, window: Window, tmp_path: Path
):
    """Asked first, the ended LTspice's refusal stood for the whole answer: the
    edit was committed over the window's unsaved copy with a note."""
    before = file_bytes(asc_file)
    held = a_change(asc_file)
    world = tmp_path / "world.json"
    write_world(world, [an_ended_ltspice(), a_window({str(asc_file): held})])

    data = await edit(asc_state, asc_file)

    assert data["commit_state"] == "not_committed"
    assert data["error"]["code"] == "open_window_differs"
    assert file_bytes(asc_file) == before
    assert read_world(world)["windows"][1]["designs"][str(asc_file)] == held


async def test_a_window_that_closes_before_the_commit_is_shown_as_not_updated(
    asc_state: SessionState, asc_file: Path, window: Window, monkeypatch: pytest.MonkeyPatch
):
    window.shows(asc_file, as_ltspice_reads(asc_file))
    commit = se._commit_asc

    def close_then_commit(*args: Any) -> Any:
        window.closes()
        return commit(*args)

    monkeypatch.setattr(se, "_commit_asc", close_then_commit)

    data = await edit(asc_state, asc_file)

    assert data["commit_state"] == "committed"
    assert data["open_in_ltspice"] == [
        {
            "pid": PID,
            "version": "26.1.1",
            "shown": False,
            "reason": "no live LTspice instance with that pid",
        }
    ]


async def test_with_the_setting_off_no_window_is_asked(
    asc_state: SessionState, asc_file: Path, window: Window
):
    held = as_ltspice_reads(asc_file).replace("SYMATTR Value 1k", "SYMATTR Value 5k")
    window.shows(asc_file, held)
    asc_state.open_windows = OpenWindows.detect([], enabled=False)

    data = await edit(asc_state, asc_file)

    assert data["outcome"] == "complete"
    assert "open_in_ltspice" not in data
    assert window.text(asc_file) == held
