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
from collections import Counter
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ltspice_mcp.errors import NetlistError, SymbolResolutionError
from ltspice_mcp.lib import ltspice_window
from ltspice_mcp.lib.encoding import (
    WHOLE_BYTE_CP1252,
    decode_spice_bytes,
    decode_windows_1252,
    eight_bit_reading_note,
)
from ltspice_mcp.lib.ltspice_bridge import BridgeError, BridgeSession
from ltspice_mcp.lib.ltspice_window import OpenSheet, OpenWindows, ReadBack
from ltspice_mcp.lib.symbol_library import SymbolLibrary, SymbolResolver
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import schematic_edit as se
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic
from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit
from tests._ltspice_window import (
    LEFT_OUT,
    PID,
    FakeFrame,
    FrameWhoseSheetChangesAsItAsks,
    LeavingBridges,
    LeftOut,
    a_window,
    as_ltspice_reads,
    digest,
    fake_command,
    follow_open_window_referral,
    left_out_of,
    lost_of,
    put_windows,
    read_world,
    recorded_open,
    recorded_pair,
    running_in,
    stand_in,
    write_world,
)
from tests._schematic_fixtures import SUITE_LIBRARY, SUITE_LIBRARY_DIR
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
A_NOTE = [{"op": "add_directive", "instruction": ".param from_the_tools=1"}]

#: The part of ``missing_symbol`` that LTspice leaves out.
LOST_X1 = "SYMBOL nowhere_to_be_found 96 336 R0\nSYMATTR InstName X1\nSYMATTR Value sub"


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
            library=SUITE_LIBRARY,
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
            # One it has closed may still be leaving.
            [waiting] = [each for each in windows.sessions if not each._stdin.closed]
            # What the session's watchdog does when its deadline passes.
            await asyncio.to_thread(waiting._expire)
        return await running

    def closes(self) -> None:
        write_world(self._world, [])

    def text(self, sheet: Path) -> str:
        return read_world(self._world)["windows"][0]["designs"][str(sheet)]

    def someone_changes(self, sheet: Path, text: str) -> None:
        """Have someone make the window's copy of ``sheet`` into ``text``."""
        world = read_world(self._world)
        world["windows"][0]["designs"][str(sheet)] = text
        write_world(self._world, **world)

    def someone_opens(self, sheet: Path, text: str) -> None:
        """Have someone open ``sheet`` in the same window, and LTspice hold ``text`` of it."""
        world = read_world(self._world)
        world["windows"][0]["designs"][str(sheet)] = text
        write_world(self._world, **world)

    def someone_closes(self, sheet: Path) -> None:
        """Have someone close ``sheet``, and the window stay with nothing open."""
        world = read_world(self._world)
        (entry,) = world["windows"]
        entry["closings"] = {str(sheet): entry.get("closings", {}).get(str(sheet), 0) + 1}
        del entry["designs"][str(sheet)]
        write_world(self._world, **world)

    def remembered(self) -> list[frozenset[str]]:
        """The lines the session remembers each sheet it has seen open to have held."""
        windows = self._state.open_windows
        assert windows is not None
        return [look.known.held for look in windows._looks.values()]

    def cuts(self, wires: dict[str, list[str]]) -> None:
        """From now on LTspice, opening a file, keeps of each of ``wires`` the
        pieces given for it (``as_opened``)."""
        write_world(self._world, **{**read_world(self._world), "cut": wires})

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


# LTspice's bridge takes about a second to exit once it is let go (recorded),
# and an edit asks through two of them.


async def test_an_edit_is_answered_while_its_bridges_are_still_leaving(
    asc_state: SessionState, asc_file: Path, window: Window, leaving_bridges: LeavingBridges
):
    window.shows(asc_file, as_ltspice_reads(asc_file), lingers=leaving_bridges.port)

    data = await edit(asc_state, asc_file)

    assert data["commit_state"] == "committed"
    assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
    # Each was still there, waiting to be let go.
    assert leaving_bridges.let_go(2) == [True, True]


async def test_the_next_edit_does_not_wait_for_the_bridges_of_the_one_before(
    asc_state: SessionState, asc_file: Path, window: Window, leaving_bridges: LeavingBridges
):
    window.shows(asc_file, as_ltspice_reads(asc_file), lingers=leaving_bridges.port)

    first = await edit(asc_state, asc_file)
    second = await edit(
        asc_state,
        asc_file,
        [{"op": "set_component_value", "reference": "R1", "value": "3.3k"}],
    )

    assert [data["commit_state"] for data in (first, second)] == ["committed", "committed"]
    assert "SYMATTR Value 3.3k" in window.text(asc_file)
    assert window.text(asc_file) == as_the_server_reads(asc_file)
    assert leaving_bridges.let_go(4) == [True] * 4


async def test_a_change_made_while_a_bridge_leaves_stops_the_next_edit(
    asc_state: SessionState, asc_file: Path, window: Window, leaving_bridges: LeavingBridges
):
    window.shows(asc_file, as_ltspice_reads(asc_file), lingers=leaving_bridges.port)
    await edit(asc_state, asc_file)
    committed = file_bytes(asc_file)
    window.someone_changes(
        asc_file, window.text(asc_file).replace("SYMATTR Value 2.2k", "SYMATTR Value 9k")
    )

    data = await edit(
        asc_state,
        asc_file,
        [{"op": "set_component_value", "reference": "R1", "value": "3.3k"}],
    )

    assert data["error"]["code"] == "open_window_differs"
    assert file_bytes(asc_file) == committed
    assert "SYMATTR Value 9k" in window.text(asc_file)
    assert leaving_bridges.let_go(3) == [True] * 3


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


def in_part(lines: list[str]) -> bool:
    """Whether LTspice left out only part of one of ``lines``."""
    return any(wire.rest and {*wire.lines} <= {*lines} for wire in LEFT_OUT)


def in_the_file_only(lines: list[str]) -> str:
    """How a reply that writes no edit begins to name ``lines``."""
    absent = "not or only partly" if in_part(lines) else "not"
    return f"In the file and {absent} in the LTspice window of process {PID}: {'; '.join(lines)}. "


def given_back(lines: list[str]) -> str:
    """How the reply to a commit begins to name ``lines``."""
    it = "it" if len(lines) == 1 else "them"
    had = "have all of" if in_part(lines) else "have"
    return (
        f"Before this edit the LTspice window of process {PID} did not {had} "
        f"{'; '.join(lines)}. It has {it} now, "
    )


def changed(lines: list[str]) -> str:
    """How the reply to a commit begins to name ``lines``, none of which the
    window had, and gives no op for them."""
    it, they = ("it", "it") if len(lines) == 1 else ("them", "they")
    return given_back(lines).removesuffix(f"It has {it} now, ") + (
        f"This edit moved or changed part of the sheet, so {they} may be drawn elsewhere or by "
        "other lines now, and a line in the old place can be another wire. "
    )


def changed_in_part(line: str, stretch: str) -> str:
    """``changed`` for a ``line`` of which the window lacked ``stretch``."""
    whole = changed([line])
    at = whole.index("This edit")
    return whole[:at].replace("did not have ", "did not have all of ") + (
        f"It lacked {stretch} of {line}. " + whole[at:]
    )


def way_on(text: str, lines: tuple[str, ...]) -> list[dict[str, Any]]:
    """The ``remove_wire`` ops ``text`` names to delete the wire ``lines`` draw:
    the points it gives for those lines, or else each line's own ends."""
    assert "remove_wire" in text
    points = re.search(
        r"x1=(-?\d+), y1=(-?\d+), x2=(-?\d+), y2=(-?\d+) for " + re.escape(" and ".join(lines)),
        text,
    )
    if points is None:
        assert "the line's x1, y1, x2 and y2" in text
        # Beside wires with points of their own, the text says which lines it means.
        assert "x1=" not in text or "and y2 for any other line" in text
        ends = [line.split()[1:] for line in lines]
    else:
        ends = [list(points.groups())]
    return [
        {"op": "remove_wire", **dict(zip(("x1", "y1", "x2", "y2"), map(int, each), strict=True))}
        for each in ends
    ]


async def open_in_ltspice(state: SessionState, sheet: Path) -> tuple[dict, dict]:
    """What ``inspect`` says of the open ``sheet``: the listing it is the only
    row of, and the answer about the sheet itself."""
    queries: Any = [{"kind": "open_in_ltspice"}, {"kind": "open_in_ltspice", "path": str(sheet)}]
    read = await handle_inspect(InspectInput(queries=queries), state)
    assert read.structured_content is not None
    listing, alone = (item["data"] for item in read.structured_content["results"])
    assert len(listing["designs"]) == 1
    return listing, alone


@pytest.mark.parametrize("name", sorted({*input_names()} - LOSES - {"symbol_defaults"}))
async def test_a_sheet_ltspice_only_opened_takes_an_edit(
    asc_state: SessionState, work_dir: Path, window: Window, name: str
):
    """The edit answers as the listing does, and names the wires LTspice left
    out. Without the sheet of symbol defaults: it has an attribute line that
    ends at its name, and spicelib opens no sheet with one."""
    sheet, held = recorded_open(name, work_dir)
    window.shows(sheet, held)

    data = await edit(asc_state, sheet, ops=A_NOTE)

    assert data["commit_state"] == "committed", data
    lines = left_out_of(name)
    if not lines:
        assert window_notes(data) == []
    else:
        [said] = window_notes(data)
        assert said.startswith(given_back(lines))
        assert {*lines} <= {*window.text(sheet).splitlines()}
    assert ".param from_the_tools=1" in window.text(sheet)


@pytest.mark.parametrize("told_by", ["inspect", "a dry run", "the reply to a commit"])
@pytest.mark.parametrize("wire", LEFT_OUT, ids=lambda wire: " and ".join(wire.lines))
async def test_a_wire_ltspice_left_out_is_deleted_as_the_reply_says(
    asc_state: SessionState, work_dir: Path, window: Window, wire: LeftOut, told_by: str
):
    """Each wire is named by the file's own lines, and the edit the text gives
    for it, sent as written, takes it out of the file and the window. The line
    that goes on past both pins keeps the rest, which could not be drawn again:
    one is diagonal, and both end on nothing. The reply used to name the wire
    as LTspice joins it, from pin to pin, and remove_wire refused four of them."""
    sheet, held = recorded_open(wire.sheet, work_dir)
    window.shows(sheet, held)
    lines = left_out_of(wire.sheet)
    if told_by == "inspect":
        listing, alone = await open_in_ltspice(asc_state, sheet)
        assert listing["designs"][0]["not_in_window"] == alone["not_in_window"] == lines
        assert listing["designs"][0]["hint"] == alone["hint"]
        assert "hint" not in listing
        text = alone["hint"]
    elif told_by == "a dry run":
        [text] = window_notes(await edit(asc_state, sheet, ops=A_NOTE, dry_run=True))
        assert text.startswith(in_the_file_only(lines))
    else:
        [text] = window_notes(await edit(asc_state, sheet, ops=A_NOTE))
        assert text.startswith(given_back(lines))
    before = as_the_server_reads(sheet).splitlines()
    assert {*wire.lines} <= {*before}
    assert (f"{wire.lines[0]} (the rest of the line stays)" in text) is bool(wire.rest)
    for rest in wire.rest:
        assert as_ltspice_writes(rest) in held.splitlines()

    data = await edit(asc_state, sheet, ops=way_on(text, wire.lines))

    assert data["commit_state"] == "committed", data
    now = as_the_server_reads(sheet)
    assert Counter(now.splitlines()) == Counter(before) - Counter(wire.lines) + Counter(wire.rest)
    assert window.text(sheet) == now
    # Only the other wires are still given back, and nothing of this one.
    others = [line for line in lines if line not in wire.lines]
    if told_by == "the reply to a commit" or not others:
        assert window_notes(data) == []
    else:
        [said] = window_notes(data)
        assert said.startswith(given_back(others))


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
async def test_what_ltspice_lost_of_a_sheet_as_it_opened_it_is_listed_and_no_difference(
    asc_state: SessionState, work_dir: Path, window: Window, name: str
):
    """The window lacks labels or a part the file has, and nobody removed them
    there. A save from that window takes them out of the file, so they are
    named; but the sheet was refused as if someone had changed it."""
    sheet, held = recorded_open(name, work_dir)
    window.shows(sheet, held)
    lost = [LOST_X1] if name == "missing_symbol" else lost_of(name)

    assert not await marked_changed(asc_state, sheet)
    listing, alone = await open_in_ltspice(asc_state, sheet)
    for each in (listing["designs"][0], alone):
        assert each["not_in_window"] == lost
        assert "A save from the window removes" in each["hint"]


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
    assert data["open_in_ltspice"] == [
        {
            "pid": PID,
            "version": "26.1.1",
            "shown": True,
            "not_in_window": left_out_of("wires_and_pins"),
        }
    ]
    assert "not_in_window lists what the file has" in data["hint"]
    assert "x1=608, y1=96, x2=608, y2=192 for WIRE 608 0 608 288" in data["hint"]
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


async def test_only_the_wires_ltspice_leaves_out_are_remembered_of_a_window(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """Whatever else is drawn or changed in a window between two looks at it is
    not kept: a session that read a large sheet over and over held every copy."""
    wires = list(LEFT_OUT_ON_OPENING.values())
    sheet, opened = with_a_wire(work_dir, wires[0])
    window.shows(sheet, opened)
    for step in range(20):
        window.someone_changes(sheet, f"{opened}WIRE {step} 960 {step} 992\n{wires[step % 2]}")
        await marked_changed(asc_state, sheet)

    assert window.remembered() == [frozenset(map(as_ltspice_writes, wires))]


@pytest.mark.parametrize("gone", ["the sheet", "LTspice"])
async def test_nothing_is_remembered_of_a_sheet_that_is_no_longer_open(
    asc_state: SessionState, work_dir: Path, window: Window, gone: str
):
    """The next look at any window drops what was kept of a pane that is gone,
    though nobody asks for that sheet again."""
    wire = LEFT_OUT_ON_OPENING["straight between two pins of one part"]
    sheet, _opened = with_a_wire(work_dir, wire)
    window.shows(sheet, as_the_server_reads(sheet))
    assert not await marked_changed(asc_state, sheet)
    assert window.remembered() == [{as_ltspice_writes(wire)}]

    if gone == "the sheet":
        window.someone_closes(sheet)
    else:
        window.closes()
    read = await handle_inspect(
        InspectInput.model_validate({"queries": [{"kind": "open_in_ltspice"}]}), asc_state
    )

    assert not read.is_error, read
    assert window.remembered() == []


async def test_a_wire_deleted_after_a_sheet_of_the_same_name_was_opened_is_named_and_not_refused(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """LTspice shows a sheet by its file name, so with two of one name open
    nothing says which pane is whose, and what was seen before is forgotten.
    The deletion is then one the server cannot tell from LTspice's own."""
    wire = LEFT_OUT_ON_OPENING["straight between two pins of one part"]
    sheet, opened = with_a_wire(work_dir, wire)
    window.shows(sheet, as_the_server_reads(sheet))
    assert not await marked_changed(asc_state, sheet)

    elsewhere = work_dir / "elsewhere" / sheet.name
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(sheet.read_bytes())
    window.someone_opens(elsewhere, opened)
    window.someone_deletes(sheet, wire)

    data = await edit(asc_state, sheet)
    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith(given_back([wire.rstrip()]))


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
    line = wire.rstrip()
    said = in_the_file_only([line])

    assert not await marked_changed(asc_state, sheet)
    listing, alone = await open_in_ltspice(asc_state, sheet)
    for each in (listing["designs"][0], alone):
        assert each["not_in_window"] == [line]
    nothing = await save(asc_state, sheet)
    assert nothing["commit_state"] == "not_committed"
    assert nothing["open_in_ltspice"][0]["not_in_window"] == [line]
    assert "not_in_window lists what the file has" in nothing["hint"]
    [note] = window_notes(await edit(asc_state, sheet, dry_run=True))
    assert note.startswith(said)

    ops = [{"op": "set_component_value", "reference": "R1", "value": "3.3k"}]
    data = await edit(asc_state, sheet, ops=ops)
    assert data["commit_state"] == "committed", data
    # The window was handed the sheet, wire and all, so it holds the wire now,
    # which a user who had deleted it is told, and is known to hold it.
    [note] = window_notes(data)
    assert note.startswith(given_back([line]))
    assert wire in window.text(sheet)
    listing, alone = await open_in_ltspice(asc_state, sheet)
    assert "not_in_window" not in listing["designs"][0] and "not_in_window" not in alone
    assert window_notes(await edit(asc_state, sheet)) == []


# LTspice keeps the last of different labels on one point, and leaves out a part
# whose symbol it does not find. ``labels_on_one_point`` has R1 to edit beside
# them, and LTspice's copy of it as it was recorded.

LABELS = "labels_on_one_point"
LOST_LABELS = lost_of(LABELS)


def lost_labels_and_x1(work_dir: Path) -> tuple[Path, str]:
    """``LABELS`` with the part of ``missing_symbol`` whose symbol is nowhere."""
    sheet, held = recorded_open(LABELS, work_dir)
    sheet.write_bytes(sheet.read_bytes() + f"{LOST_X1}\n".encode())
    return sheet, held


async def test_an_edit_goes_on_where_ltspice_lost_labels(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """The edit writes every label, and the window, handed the sheet, holds them
    all (recorded). The reply says what it did not show before."""
    sheet, held = recorded_open(LABELS, work_dir)
    window.shows(sheet, held)
    flags = [line for line in as_the_server_reads(sheet).splitlines() if line[:4] == "FLAG"]

    data = await edit(asc_state, sheet)

    assert data["commit_state"] == "committed", data
    assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
    written = as_the_server_reads(sheet).splitlines()
    assert [line for line in written if line[:4] == "FLAG"] == flags
    assert "SYMATTR Value 2.2k" in written
    [note] = window_notes(data)
    assert note.startswith(
        f"Before this edit the LTspice window of process {PID} did not show label 'one' at "
        "(96,96), where the last is 'three'; label 'two' at (96,96), where the last is 'three'; "
    )
    assert "LTspice 26.1.1 keeps only the last in the file" in note
    assert "It has them now, because it shows the file's sheet." in note
    assert window_notes(await edit(asc_state, sheet, A_NOTE)) == []


async def test_a_label_the_user_deleted_is_not_said_to_be_lost_and_goes_as_the_reply_says(
    asc_state: SessionState, work_dir: Path, window: Window, tmp_path: Path
):
    """The window was handed every label and the user deleted one. A server that
    has not looked before cannot tell that from one LTspice left out, so the reply
    says both, and the ops it names take the label out of the file."""
    sheet, _held = recorded_open(LABELS, work_dir)
    window.shows(sheet, as_the_server_reads(sheet))
    window.someone_deletes(sheet, "FLAG 96 96 one\n")
    kept = {"FLAG 96 96 two", "FLAG 96 96 three"}

    listing, alone = await open_in_ltspice(asc_state, sheet)
    asc_state.open_windows = stand_in(
        tmp_path / "world.json", frame=FakeFrame(tmp_path / "world.json")
    )
    data = await edit(asc_state, sheet)

    [note] = window_notes(data)
    for said in (listing["designs"][0]["hint"], alone["hint"], note):
        assert "so the window may never have held it." in said
        assert "remove_net_label op with the label's x and y removes every label" in said
    assert "If the user had deleted a label there, delete it again: " in note
    again = [
        {"op": "remove_net_label", "x": 96, "y": 96},
        {"op": "add_net_label", "net": "three", "x": 96, "y": 96},
    ]
    for op in again:
        assert (await edit(asc_state, sheet, [op]))["commit_state"] == "committed"
    assert not {"FLAG 96 96 one", "FLAG 96 96 two"} & {*window.text(sheet).splitlines()}
    assert kept & {*window.text(sheet).splitlines()} == {"FLAG 96 96 three"}


async def test_a_window_opened_again_is_said_to_lack_the_labels_still(
    asc_state: SessionState, work_dir: Path, window: Window, tmp_path: Path
):
    """From the copy read back, not from what LTspice is expected to do."""
    sheet, held = recorded_open(LABELS, work_dir)
    window.shows(sheet, held)
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", None)

    for ops in (SET_VALUE, A_NOTE):
        data = await edit(asc_state, sheet, ops)
        [row] = data["open_in_ltspice"]
        assert (row["shown"], row["reopened"]) == (True, True)
        assert row["not_in_window"] == LOST_LABELS
        [note] = window_notes(data)
        assert "A save from the window removes them from the file." in note


async def test_a_dry_run_says_what_the_window_does_not_show(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """It names every label: nothing else in the reply does, and after a commit
    no call lists them again. A reply that lists them names ten."""
    sheet, held = recorded_open(LABELS, work_dir)
    sheet.write_bytes(sheet.read_bytes() + b"FLAG 800 96 eleventh\nFLAG 800 96 last\n")
    window.shows(sheet, f"{held}FLAG 800 96 last\n")
    data = await edit(asc_state, sheet, dry_run=True)
    assert data["outcome"] == "complete", data
    [note] = window_notes(data)
    assert note.startswith(
        f"The LTspice window of process {PID} does not show label 'one' at (96,96), where"
    )
    assert "label 'eleventh' at (800,96), where the last is 'last': of different" in note
    _listing, alone = await open_in_ltspice(asc_state, sheet)
    assert "'eleventh'" not in alone["hint"]
    assert "(showing 10 of 11 labels; not_in_window has the others)" in alone["hint"]
    assert "FLAG 800 96 eleventh" in alone["not_in_window"]


@pytest.mark.parametrize("name", ["missing_symbol", "with the labels too"])
@pytest.mark.parametrize("op", ["set a value", "remove the part"])
async def test_a_sheet_with_a_part_the_server_finds_no_symbol_for_is_refused_for_that(
    asc_state: SessionState, work_dir: Path, window: Window, name: str, op: str
):
    """The refusal names the part and its place, and not the window, which holds
    nothing of its own: closing it or saving from it changes nothing."""
    pair = recorded_open(name, work_dir) if name == "missing_symbol" else None
    sheet, held = pair or lost_labels_and_x1(work_dir)
    window.shows(sheet, held)
    before = file_bytes(sheet)
    ops = SET_VALUE if op == "set a value" else [{"op": "remove_component", "reference": "X1"}]

    with pytest.raises(SymbolResolutionError, match=r"'nowhere_to_be_found' of X1 at \(96,336\)"):
        await edit(asc_state, sheet, ops)

    assert (file_bytes(sheet), window.text(sheet)) == (before, held)
    listing, alone = await open_in_ltspice(asc_state, sheet)
    lost = [LOST_X1] if pair else [*LOST_LABELS, LOST_X1]
    for each in (listing["designs"][0], alone):
        assert each["not_in_window"] == lost
        assert "differs_from_file" not in each
        assert "X1 at (96,336), symbol 'nowhere_to_be_found': LTspice 26.1.1 " in each["hint"]


def changed_in_the_window(held: str) -> str:
    assert held.count("SYMATTR Value 10k") == 1
    return held.replace("SYMATTR Value 10k", "SYMATTR Value 5k")


async def test_a_persons_change_is_told_apart_from_the_labels_ltspice_lost(
    asc_state: SessionState, work_dir: Path, window: Window
):
    sheet, held = recorded_open(LABELS, work_dir)
    window.shows(sheet, changed_in_the_window(held))
    before = file_bytes(sheet)

    data = await edit(asc_state, sheet)

    assert data["error"]["code"] == "open_window_differs", data
    difference, lacks = data["error"]["message"].split("Nothing was written.")
    assert "SYMBOL leg 96 560 R0" in difference and "FLAG" not in difference
    assert "does not show label 'one' at (96,96)" in lacks
    assert "A save from the window removes them from the file." in lacks
    assert file_bytes(sheet) == before
    listing, alone = await open_in_ltspice(asc_state, sheet)
    for each in (listing["designs"][0], alone):
        assert each["differs_from_file"] is True
        assert each["not_in_window"] == LOST_LABELS
        assert len(each["only_in_file"]) == 1


async def test_a_save_lists_the_labels_it_removed_from_the_file(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """It said the file holds the sheet as the window had it, and not that the
    file lost what LTspice had left out."""
    sheet, held = recorded_open(LABELS, work_dir)
    window.shows(sheet, changed_in_the_window(held))

    data = await save(asc_state, sheet)

    assert data["commit_state"] == "committed", data
    [row] = data["open_in_ltspice"]
    assert (row["saved"], row["removed_from_file"]) == (True, LOST_LABELS)
    assert "removed_from_file lists what the window did not show" in data["hint"]
    assert as_the_server_reads(sheet) == changed_in_the_window(held)


async def test_a_discard_lists_the_labels_the_window_still_does_not_show(
    asc_state: SessionState, work_dir: Path, window: Window
):
    sheet, held = recorded_open(LABELS, work_dir)
    window.shows(sheet, changed_in_the_window(held))
    before = file_bytes(sheet)

    data = await edit(asc_state, sheet, ops=[], open_window="discard")

    [row] = data["open_in_ltspice"]
    assert (row["reopened"], row["not_in_window"]) == (True, LOST_LABELS)
    assert "does not show label 'one' at (96,96)" in data["hint"]
    assert file_bytes(sheet) == before


@pytest.mark.parametrize("name", sorted(LOSES))
@pytest.mark.parametrize("open_window", ["save", "discard"])
async def test_a_window_that_only_lost_something_has_nothing_to_save_or_drop(
    asc_state: SessionState, work_dir: Path, window: Window, name: str, open_window: str
):
    sheet, held = recorded_open(name, work_dir)
    window.shows(sheet, held)
    before = file_bytes(sheet)

    data = await edit(asc_state, sheet, ops=[], open_window=open_window)

    assert data["commit_state"] == "not_committed"
    lost = [LOST_X1] if name == "missing_symbol" else lost_of(name)
    assert [row["not_in_window"] for row in data["open_in_ltspice"]] == [lost]
    assert (file_bytes(sheet), window.text(sheet)) == (before, held)


@pytest.mark.parametrize("asked", [False, True])
async def test_ltspice_is_answered_yes_where_it_asks_to_save_without_a_part(
    asc_state: SessionState, work_dir: Path, window: Window, tmp_path: Path, asked: bool
):
    """It asks where it opened the file itself (recorded). The user chose the
    window's copy, and the reply says the part went with it."""
    sheet, held = recorded_open("missing_symbol", work_dir)
    window.shows(sheet, held.replace("InstName R1\n", "InstName R1\nSYMATTR Value 5k\n"))
    world = read_world(tmp_path / "world.json")
    if asked:
        world["windows"][0]["without_parts"] = [str(sheet)]
    write_world(tmp_path / "world.json", **world)

    data = await save(asc_state, sheet)

    assert data["commit_state"] == "committed", data
    assert data["open_in_ltspice"][0]["removed_from_file"] == [LOST_X1]
    assert "nowhere_to_be_found" not in as_the_server_reads(sheet)
    [entry] = read_world(tmp_path / "world.json")["windows"]
    assert entry.get("answers", []) == ["yes"] * asked


async def test_the_label_ltspice_keeps_renamed_in_the_window_is_a_change(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """Nothing then says the others of its point were not deleted there."""
    sheet, held = recorded_open(LABELS, work_dir)
    window.shows(sheet, held.replace("FLAG 96 96 three", "FLAG 96 96 fourth"))

    data = await edit(asc_state, sheet)

    assert data["error"]["code"] == "open_window_differs", data
    assert "FLAG 96 96 fourth" in data["error"]["message"]
    [row] = (await open_in_ltspice(asc_state, sheet))[0]["designs"]
    assert "FLAG 96 96 one" in row["only_in_file"]


async def test_nothing_is_said_of_labels_an_edit_leaves_one_of_on_each_point(
    asc_state: SessionState, work_dir: Path, window: Window
):
    sheet, held = recorded_open("two_labels_on_a_point", work_dir)
    once = "FLAG 352 96 once\n"
    sheet.write_text(as_the_server_reads(sheet).replace(once * 2, once), newline="")
    window.shows(sheet, held)
    ops = [
        {"op": "remove_net_label", "x": 96, "y": 96},
        {"op": "add_net_label", "net": "alone", "x": 96, "y": 96},
    ]
    data = await edit(asc_state, sheet, ops)
    assert data["commit_state"] == "committed", data
    assert "FLAG 96 96 first" not in as_the_server_reads(sheet)
    assert window_notes(data) == []
    assert "not_in_window" not in data["open_in_ltspice"][0]


async def test_a_label_added_on_another_one_is_reported(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """The window, handed the sheet, shows both; LTspice opening it would not."""
    sheet, held = recorded_open("two_labels_on_a_point", work_dir)
    once = "FLAG 352 96 once\n"
    sheet.write_text(as_the_server_reads(sheet).replace(once * 2, once), newline="")
    window.shows(sheet, held)
    data = await edit(asc_state, sheet, [{"op": "add_net_label", "net": "0", "x": 352, "y": 96}])
    assert data["commit_state"] == "committed", data
    assert any("(352,96)" in one and "'once'" in one for one in data["warnings"]), data
    assert "not_in_window" not in data["open_in_ltspice"][0]


@pytest.mark.parametrize("changed_in_one", [False, True])
async def test_each_of_two_windows_lists_what_it_does_not_show(
    asc_state: SessionState, work_dir: Path, tmp_path: Path, changed_in_one: bool
):
    sheet, held = recorded_open(LABELS, work_dir)
    other = PID + 1
    world = tmp_path / "world.json"
    copy = changed_in_the_window(held) if changed_in_one else held
    put_windows(
        asc_state, world, [a_window({str(sheet): held}), a_window({str(sheet): copy}, pid=other)]
    )

    data = await edit(asc_state, sheet)

    if not changed_in_one:
        assert data["commit_state"] == "committed", data
        assert [note.split(" did not show")[0] for note in window_notes(data)] == [
            f"Before this edit the LTspice window of process {pid}" for pid in (PID, other)
        ]
        return
    assert data["error"]["code"] == "open_window_differs", data
    assert f"process {other}" in data["error"]["message"]
    assert f"process {PID}" not in data["error"]["message"].replace(str(other), "")
    saved = await save(asc_state, sheet)
    rows = {row["pid"]: row for row in saved["open_in_ltspice"]}
    assert rows[other]["removed_from_file"] == LOST_LABELS
    assert rows[PID] == {"pid": PID, "version": "26.1.1", "shown": True}
    assert read_world(world)["windows"][0]["designs"][str(sheet)] == copy


_WHOLE = {"x1": -4000, "y1": -4000, "x2": 4000, "y2": 4000}
_ALL_BY_16: dict[str, Any] = {"op": "move", "dx": 16, "dy": 0, "region": _WHOLE}


@pytest.mark.parametrize("window_takes", ["the sheet", "nothing, and is opened again", "nothing"])
@pytest.mark.parametrize(
    "then",
    [[], [{"op": "remove_component", "reference": "R1"}]],
    ids=["with its part", "and its part goes"],
)
async def test_a_wire_an_edit_moves_is_named_as_it_was_and_no_op_is_given_for_it(
    asc_state: SessionState,
    work_dir: Path,
    window: Window,
    tmp_path: Path,
    then: list[dict[str, Any]],
    window_takes: str,
):
    """Where the wire went is not known: the reply looked for it beside its part
    and said nothing where the same edit then removed the part, though the window
    had been given the wire."""
    wire = LEFT_OUT_ON_OPENING["straight between two pins of one part"]
    sheet, opened = with_a_wire(work_dir, wire)
    window.shows(sheet, opened)
    if window_takes != "the sheet":
        meanwhile = opened.replace("SYMATTR Value 10k", "SYMATTR Value 5k", 1)
        asc_state.open_windows = _DoesNotTakeIt(
            tmp_path / "world.json", meanwhile if window_takes == "nothing" else None
        )
    moved = "WIRE 112 96 112 192"
    if not then:
        # Opening the edited file, LTspice leaves the wire out where it is now.
        window.cuts({moved: []})

    data = await edit(asc_state, sheet, ops=[_ALL_BY_16, *then])

    assert data["commit_state"] == "committed", data
    [*lacks, note] = window_notes(data)
    left_out_again = window_takes == "nothing, and is opened again" and not then
    assert data["open_in_ltspice"][0].get("not_in_window", []) == [moved] * left_out_again
    assert len(lacks) == left_out_again
    assert note.startswith(changed([wire.rstrip()]))
    assert "remove_wire" not in note
    assert ("The window shows the file's sheet." in note) is (window_takes == "the sheet")
    assert ("read the sheet again" in note) is (window_takes != "nothing")


async def test_a_wire_that_lands_where_a_deleted_one_was_is_not_taken_for_it(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """The move puts the wire between R2 and R3, which the window had, on the
    very points of the one it lacked. The reply gave its ends to delete."""
    wire, joins = "WIRE 96 96 96 192", "WIRE 288 96 288 192"
    parts = "".join(
        f"SYMBOL res {x} {y} R0\nSYMATTR InstName {name}\nSYMATTR Value 1k\n"
        for name, x, y in [("R1", 96, 144), ("R2", 288, 48), ("R3", 288, 240)]
    )
    head = "Version 4.1\nSHEET 1 880 680\n"
    sheet = work_dir / "lands.asc"
    sheet.write_bytes(f"{head}{wire}\n{joins}\n{parts}".encode())
    window.shows(sheet, f"{head}{as_ltspice_writes(joins)}\n{parts}")

    data = await edit(asc_state, sheet, ops=[{**_ALL_BY_16, "dx": -192}])

    assert data["commit_state"] == "committed", data
    assert wire in as_the_server_reads(sheet).splitlines()
    [note] = window_notes(data)
    assert note.startswith(changed([wire]))
    assert "remove_wire" not in note


@pytest.mark.parametrize(
    "ops",
    [
        [_ALL_BY_16],
        [
            {"op": "remove_wire", "x1": 96, "y1": 96, "x2": 96, "y2": 192},
            {"op": "move", "dx": 64, "dy": 0, "references": ["R9"]},
        ],
    ],
    ids=["moved", "cut out"],
)
async def test_the_stretch_is_named_of_a_line_the_window_had_in_part_and_an_edit_changed(
    asc_state: SessionState, work_dir: Path, window: Window, ops: list[dict[str, Any]]
):
    """The reply said to delete what is left of the line, most of which the
    window had."""
    sheet, opened = past_two_parts(work_dir)
    apart = "SYMBOL res 480 144 R0\nSYMATTR InstName R9\nSYMATTR Value 1k\n"
    sheet.write_bytes(sheet.read_bytes() + apart.encode())
    window.shows(sheet, opened + apart)

    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith(changed_in_part(_PAST, "x1=96, y1=96, x2=96, y2=192"))
    assert "delete only what the window lacked, where it is still drawn." in note
    assert "remove_wire" not in note


async def test_a_wire_an_edit_took_a_piece_of_is_named_by_all_its_lines(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """What is left of it is not the wire the window lacked."""
    lines = ["WIRE 96 96 96 144", "WIRE 96 144 96 192"]
    part = "SYMBOL res 96 144 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
    head = "Version 4.1\nSHEET 1 880 680\n"
    sheet = work_dir / "piece.asc"
    sheet.write_bytes(f"{head}{lines[0]}\n{lines[1]}\n{part}".encode())
    window.shows(sheet, head + part)

    ops = [{"op": "remove_wire", "x1": 96, "y1": 96, "x2": 96, "y2": 144}]
    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    assert [line in as_the_server_reads(sheet) for line in lines] == [False, True]
    [note] = window_notes(data)
    assert note.startswith(changed(lines))
    assert "remove_wire" not in note


async def test_a_line_ltspice_leaves_out_another_part_of_is_not_said_to_be_there(
    asc_state: SessionState, work_dir: Path, window: Window, tmp_path: Path
):
    """R1 moves along a line to a stretch the window had. LTspice, opening the
    sheet, then leaves out that stretch of the line, and the reply said that the
    window has it."""
    line = "WIRE 96 0 96 500"
    part = "SYMATTR InstName R1\nSYMATTR Value 1k\n"
    head = "Version 4.1\nSHEET 1 880 680\n"
    sheet = work_dir / "along.asc"
    sheet.write_bytes(f"{head}{line}\nSYMBOL res 96 144 R0\n{part}".encode())
    pieces = "WIRE 96 96 96 0\nWIRE 96 500 96 192\n"
    window.shows(sheet, f"{head}{pieces}SYMBOL res 96 144 R0\n{part}")
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", None)
    window.cuts({line: ["WIRE 96 288 96 0", "WIRE 96 500 96 384"]})

    ops = [{"op": "move_component", "reference": "R1", "x": 96, "y": 336}]
    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    assert data["open_in_ltspice"][0]["not_in_window"] == [line]
    [lacks, note] = window_notes(data)
    assert lacks.startswith("not_in_window lists what the file has and the LTspice window ")
    assert "remove_wire" not in lacks
    assert note.startswith(changed_in_part(line, "x1=96, y1=96, x2=96, y2=192"))


async def test_a_wire_whose_part_moves_onto_another_is_the_one_named(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """The reply followed the part to the wire it was put on, which the window
    had, and gave the ends of that one to delete."""
    wire, other = "WIRE 96 96 96 192", "WIRE 480 96 480 192"
    part = "SYMBOL res 96 144 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
    head = "Version 4.1\nSHEET 1 880 680\n"
    sheet = work_dir / "onto.asc"
    sheet.write_bytes(f"{head}{wire}\n{other}\n{part}".encode())
    window.shows(sheet, f"{head}{as_ltspice_writes(other)}\n{part}")

    ops = [{"op": "move_component", "reference": "R1", "x": 480, "y": 144}]
    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith(given_back([wire]))
    assert other not in note
    data = await edit(asc_state, sheet, ops=way_on(note, (wire,)))
    assert data["commit_state"] == "committed", data
    left = as_the_server_reads(sheet).splitlines()
    assert (wire in left, other in left) == (False, True)


@pytest.mark.parametrize("gone", ["R1 goes", "R1 moves half a length down"])
@pytest.mark.parametrize("reopened", [False, True])
@pytest.mark.parametrize(
    ("lines", "ops_given"),
    [
        (["WIRE 96 96 96 192"] * 2, 0),
        (["WIRE 96 96 96 192", "WIRE 96 192 96 96"], 0),
        (["WIRE 96 96 96 144", "WIRE 96 144 96 192"], 2),
        (["WIRE 96 96 96 160", "WIRE 96 128 96 192"], 0),
    ],
    ids=["twice", "twice, once upwards", "in two pieces", "by two lines that overlap"],
)
async def test_a_wire_ltspice_no_longer_leaves_out_goes_by_its_whole_lines_or_by_none(
    asc_state: SessionState,
    work_dir: Path,
    window: Window,
    tmp_path: Path,
    lines: list[str],
    ops_given: int,
    reopened: bool,
    gone: str,
):
    """While LTspice leaves the wire out, remove_wire cuts it out of every line
    through it, and since then takes whole lines, by their ends. Those were given
    for lines that lie over each other, though each draws more than one stretch,
    and for one drawn twice, which it refuses where a net would split. A window
    opened again was said to have a line of which LTspice then left out half."""
    part = "SYMBOL res 96 144 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
    below = "WIRE 96 192 96 400\n"
    head = "Version 4.1\nSHEET 1 880 680\n"
    sheet = work_dir / "twice.asc"
    sheet.write_bytes((head + "".join(f"{line}\n" for line in lines) + below + part).encode())
    window.shows(sheet, f"{head}WIRE 96 400 96 192\n{part}")
    if reopened:
        asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", None)
    ops: list[dict[str, Any]] = [{"op": "remove_component", "reference": "R1"}]
    if gone != "R1 goes":
        ops = [{"op": "move_component", "reference": "R1", "x": 96, "y": 192}]
    # LTspice, opening the sheet, leaves out what is between R1's pins now.
    half_out = gone != "R1 goes" and reopened
    if half_out:
        top = ["WIRE 96 144 96 96"]
        cut = {
            "WIRE 96 144 96 192": [],
            "WIRE 96 128 96 192": ["WIRE 96 144 96 128"],
            "WIRE 96 96 96 160": top,
            "WIRE 96 96 96 192": top,
            "WIRE 96 192 96 96": top,
            below.rstrip(): ["WIRE 96 400 96 240"],
        }
        window.cuts(cut)

    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    notes = window_notes(data)
    if half_out:
        # First what the window opened without, which no reader can have deleted.
        lacks = notes.pop(0)
        assert "remove_wire" not in lacks
        assert below.rstrip() in data["open_in_ltspice"][0]["not_in_window"]
    if not ops_given:
        [note] = notes
        assert note.startswith(changed(list(dict.fromkeys(lines))))
        assert "remove_wire" not in note
        return
    named = [re.findall(r"WIRE -?\d+ -?\d+ -?\d+ -?\d+", note.split(". ")[0]) for note in notes]
    assert sorted(line for each in named for line in each) == sorted({*lines})
    for note, each in zip(notes, named, strict=True):
        lower_half = any("192" in line.split() for line in each)
        assert note.startswith("In the file and not or only partly in ") is (
            half_out and lower_half
        )
    delete = []
    for note, each in zip(notes, named, strict=True):
        whole = "x1=" not in note
        for lines_of_one in [(line,) for line in each] if whole else [tuple(each)]:
            delete += way_on(note, lines_of_one)
    assert len(delete) == ops_given
    kept = [line for line in as_the_server_reads(sheet).splitlines() if line not in lines]
    data = await edit(asc_state, sheet, ops=delete)
    assert data["commit_state"] == "committed", data
    assert as_the_server_reads(sheet).splitlines() == kept


async def test_a_window_that_refuses_a_sheet_it_already_shows_is_still_without_the_wire(
    asc_state: SessionState, work_dir: Path, window: Window, tmp_path: Path
):
    """An edit that puts a part where it is leaves the window nothing to take, so
    its old copy counts as the committed sheet; the reply said it had the wire
    now, because it shows the file's sheet."""
    sheet, opened = past_two_parts(work_dir)
    window.shows(sheet, opened)
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", None)

    ops = [{"op": "move_component", "reference": "R1", "x": 96, "y": 144}]
    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    assert data["open_in_ltspice"] == [
        {"pid": PID, "version": "26.1.1", "shown": True, "not_in_window": [_PAST]}
    ]
    [note] = window_notes(data)
    assert note.startswith("not_in_window lists what the file has and the LTspice window of ")
    assert f"x1=96, y1=96, x2=96, y2=192 for {_PAST} (the rest of the line stays)" in note
    assert window.text(sheet) == opened


#: A line of the sheet of ``past_two_parts`` that goes on past R1's two pins, up
#: to R2's upper one and down to R3's.
_PAST = "WIRE 96 0 96 288"

#: Each edit after which R1's pins no longer leave the stretch between them out
#: of the netlist, though the line stays where it is.
JOINS_THE_STRETCH = {
    "a label is put on it": [{"op": "add_net_label", "net": "mid", "x": 96, "y": 144}],
    "its part goes": [{"op": "remove_component", "reference": "R1"}],
    "its part moves off it": [
        {"op": "move_component", "reference": "R1", "x": 480, "y": 144},
    ],
}


def past_two_parts(work_dir: Path, *more: str) -> tuple[Path, str]:
    """A sheet whose one line runs from R2 over R1 to R3, and LTspice's copy of
    it once it opened that file: the line without the stretch between R1's pins."""

    def res(name: str, x: int, y: int) -> str:
        # A resistor of the suite's library: its pins are 48 above and below.
        return f"SYMBOL res {x} {y} R0\nSYMATTR InstName {name}\nSYMATTR Value 1k\n"

    parts = res("R1", 96, 144) + res("R2", 96, -48) + res("R3", 96, 336)
    rest = "".join(f"{line}\n" for line in more)
    head = "Version 4.1\nSHEET 1 880 680\n"
    sheet = work_dir / "past.asc"
    sheet.write_bytes(f"{head}{_PAST}\n{rest}{parts}".encode())
    outside = "WIRE 96 96 96 0\nWIRE 96 288 96 192\n"
    return sheet, f"{head}{outside}{rest}{parts}"


@pytest.mark.parametrize("ops", JOINS_THE_STRETCH.values(), ids=list(JOINS_THE_STRETCH))
@pytest.mark.parametrize("reopened", [False, True])
async def test_a_line_the_window_had_in_part_is_not_offered_whole(
    asc_state: SessionState,
    work_dir: Path,
    window: Window,
    tmp_path: Path,
    ops: list[dict[str, Any]],
    reopened: bool,
):
    """The window lacked the stretch between R1's pins alone, and the edit makes
    it part of a wire LTspice nets, which a window that opens the file has too.
    The reply gave the ends of the whole line to delete, wiring to R2 and R3 that
    the window had all along; and it said a window that opened the file was
    without the line."""
    sheet, opened = past_two_parts(work_dir)
    window.shows(sheet, opened)
    if reopened:
        asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", None)

    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    assert data["open_in_ltspice"][0].get("reopened", False) is reopened
    [note] = window_notes(data)
    assert note.startswith(changed_in_part(_PAST, "x1=96, y1=96, x2=96, y2=192"))
    assert "remove_wire" not in note


@pytest.mark.parametrize("moved", ["R4 onto a wire", "R4 with its wire"])
async def test_only_a_wire_the_window_was_without_is_said_to_be_given_back(
    asc_state: SessionState, work_dir: Path, window: Window, moved: str
):
    """The window has every wire but R1's. The reply named each wire the edited
    sheet leaves to LTspice, though the window had it before, where the edit
    moved a part or its wire to a place nobody had drawn one between two pins."""
    own = "WIRE 480 96 480 192"
    crossing = "WIRE 288 0 288 400"
    sheet, _opened = past_two_parts(work_dir, own, crossing)
    text = as_the_server_reads(sheet) + (
        "SYMBOL res 480 144 R0\nSYMATTR InstName R4\nSYMATTR Value 1k\n"
    )
    sheet.write_bytes(text.encode())
    window.shows(sheet, text.replace(f"{_PAST}\n", "WIRE 96 96 96 0\nWIRE 96 288 96 192\n"))
    if moved == "R4 onto a wire":
        ops: list[dict[str, Any]] = [
            {"op": "move_component", "reference": "R4", "x": 288, "y": 144},
        ]
    else:
        ops = [{"op": "move", "references": ["R4"], "dx": 64, "dy": 0, "drag": True}]

    data = await edit(asc_state, sheet, ops=ops)

    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith(
        f"Before this edit the LTspice window of process {PID} did not have all of {_PAST}. "
    )
    stretch = "x1=96, y1=96, x2=96, y2=192"
    if moved == "R4 onto a wire":
        assert f"{stretch} for {_PAST} (the rest of the line stays)." in note
    else:
        assert note.startswith(changed_in_part(_PAST, stretch))
    assert note.count("WIRE") == 2


async def test_each_open_sheet_says_how_to_delete_its_own_wires(
    asc_state: SessionState, work_dir: Path, tmp_path: Path
):
    """Two sheets can draw one line over a part at two places, so one text for
    the whole listing gave two sets of points for it and no sheet."""
    sheet, opened = past_two_parts(work_dir)
    lower = work_dir / "lower.asc"
    lower.write_bytes(sheet.read_bytes().replace(b"SYMBOL res 96 144 R0", b"SYMBOL res 96 160 R0"))
    lower_opened = opened.replace("SYMBOL res 96 144 R0", "SYMBOL res 96 160 R0")
    lower_opened = lower_opened.replace("WIRE 96 96 96 0\n", "WIRE 96 112 96 0\n")
    lower_opened = lower_opened.replace("WIRE 96 288 96 192\n", "WIRE 96 288 96 208\n")
    put_windows(
        asc_state,
        tmp_path / "world.json",
        [a_window({str(sheet): opened, str(lower): lower_opened})],
    )
    read = await handle_inspect(
        InspectInput.model_validate({"queries": [{"kind": "open_in_ltspice"}]}), asc_state
    )

    assert read.structured_content is not None
    listing = read.structured_content["results"][0]["data"]
    hints = {Path(row["path"]).name: row["hint"] for row in listing["designs"]}
    assert f"x1=96, y1=96, x2=96, y2=192 for {_PAST} " in hints["past.asc"]
    assert f"x1=96, y1=112, x2=96, y2=208 for {_PAST} " in hints["lower.asc"]
    assert all(hint.count("x1=") == 1 for hint in hints.values())
    assert "hint" not in listing


async def test_the_text_gives_the_points_of_ten_wires_and_the_way_for_the_rest(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """The text had the points of every wire, however many, while the list
    beside it is cut to what a reply may hold. A line that ends at both pins
    goes by its own ends, which a longer one must not be taken by."""
    count = 40
    head = "Version 4.1\nSHEET 1 880 680\n"
    parts = "".join(
        f"SYMBOL res {160 * n} 144 R0\nSYMATTR InstName R{n}\nSYMATTR Value 1k\n"
        for n in range(count + 1)
    )
    lines = [f"WIRE {160 * n} 0 {160 * n} 288" for n in range(count)]
    lines.append(f"WIRE {160 * count} 96 {160 * count} 192")
    sheet = work_dir / "many.asc"
    sheet.write_bytes((head + "".join(f"{line}\n" for line in lines) + parts).encode())
    pieces = "".join(
        f"WIRE {160 * n} 96 {160 * n} 0\nWIRE {160 * n} 288 {160 * n} 192\n" for n in range(count)
    )
    window.shows(sheet, head + pieces + parts)

    listing, alone = await open_in_ltspice(asc_state, sheet)
    notes = window_notes(await edit(asc_state, sheet, ops=A_NOTE, dry_run=True))
    notes += window_notes(await edit(asc_state, sheet, ops=A_NOTE))

    assert len(notes) == 2
    for text in (listing["designs"][0]["hint"], alone["hint"], *notes):
        assert text.count("x1=") == 10
        assert (
            "showing 10 of 40 such wires; each of the others goes by the points of the two pins "
            "it lies between; the line's x1, y1, x2 and y2 for a line that ends at both those "
            "pins or has no length."
        ) in text
        assert "any other line" not in text
    # An edit's reply lists the lines nowhere else, so its text has every one.
    assert all("; ".join(lines) in note for note in notes)
    longer, own = ({"x1": x, "y1": 96, "x2": x, "y2": 192} for x in (160 * 39, 160 * count))
    data = await edit(
        asc_state, sheet, ops=[{"op": "remove_wire", **ends} for ends in (longer, own)]
    )
    assert data["results"][0]["cut_wires"][0]["wire"] == {
        "from": {"x": 160 * 39, "y": 0},
        "to": {"x": 160 * 39, "y": 288},
    }
    assert "cut_wires" not in data["results"][1]


async def test_a_wire_left_when_its_part_goes_is_said_to_be_given_back(
    asc_state: SessionState, work_dir: Path, window: Window
):
    """Without the part it is a wire like any other, which LTspice would not
    leave out, and the edit put it in the window all the same."""
    wire = LEFT_OUT_ON_OPENING["straight between two pins of one part"]
    sheet, opened = with_a_wire(work_dir, wire)
    window.shows(sheet, opened)

    data = await edit(asc_state, sheet, ops=[{"op": "remove_component", "reference": "R1"}])

    assert data["commit_state"] == "committed", data
    [note] = window_notes(data)
    assert note.startswith(given_back([wire.rstrip()]))
    assert wire.rstrip() in window.text(sheet).splitlines()


@pytest.mark.parametrize("meanwhile", [None, "R1 at 5k"])
async def test_a_window_that_does_not_take_the_sheet_is_not_said_to_have_been_given_a_wire(
    asc_state: SessionState,
    work_dir: Path,
    window: Window,
    tmp_path: Path,
    meanwhile: str | None,
):
    """Closed and opened again from the file, it is without the wire again, as
    LTspice opens it. Left open because it changed meanwhile, it refuses the
    next edit, so no edit is named for the wire."""
    wire = LEFT_OUT_ON_OPENING["straight between two pins of one part"]
    sheet, opened = with_a_wire(work_dir, wire)
    window.shows(sheet, opened)
    changed = meanwhile and opened.replace("SYMATTR Value 10k", "SYMATTR Value 5k", 1)
    asc_state.open_windows = _DoesNotTakeIt(tmp_path / "world.json", changed)
    window.cuts({wire.rstrip(): []})

    data = await edit(asc_state, sheet)

    assert data["commit_state"] == "committed", data
    [row] = data["open_in_ltspice"]
    assert (row["shown"], row.get("reopened", False)) == (not meanwhile, not meanwhile)
    [note] = window_notes(data)
    if meanwhile:
        assert note.startswith(in_the_file_only([wire.rstrip()]))
    else:
        assert row["not_in_window"] == [wire.rstrip()]
        assert note.startswith("not_in_window lists what the file has")
    assert ("remove_wire" in note) is not bool(meanwhile)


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
    assert note.startswith(given_back(["WIRE 640 640 640 640"]))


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

    def then_gone(sheet: Path, symbols: SymbolResolver) -> list[OpenSheet]:
        held = holding(sheet, symbols)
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


#: A symbol of a project folder that the server is told of and LTspice is not.
FOO = """Version 4
SymbolType CELL
LINE Normal 0 0 64 64
SYMATTR Prefix X
SYMATTR Value foo
PIN 0 0 NONE 8
PINATTR PinName A
PINATTR SpiceOrder 1
PIN 64 64 NONE 8
PINATTR PinName B
PINATTR SpiceOrder 2
"""
ADD_FOO = [
    {"op": "add_component", "reference": "X1", "symbol": "foo", "value": "foo", "x": 640, "y": 640}
]
SHOWN_AGAIN = {
    "pid": PID,
    "version": "26.1.1",
    "shown": True,
    "reopened": True,
    "reason": "not handed the sheet, because LTspice may not find symbol 'foo'",
}
PLACED_FOO = "SYMBOL foo 640 640 R0\nSYMATTR InstName X1\nSYMATTR Value foo"


@pytest.fixture
def foo(asc_state: SessionState, tmp_path: Path) -> Path:
    """``foo.asy`` in a folder only the server searches."""
    folder = tmp_path / "project_symbols"
    folder.mkdir()
    (folder / "foo.asy").write_text(FOO, encoding="ascii")
    asc_state.symbols = SymbolLibrary([folder, SUITE_LIBRARY_DIR])
    return folder / "foo.asy"


async def test_a_sheet_with_a_symbol_ltspice_may_not_find_is_opened_and_not_handed_over(
    asc_state: SessionState, asc_file: Path, window: Window, foo: Path
):
    """LTspice 26.1.1 ends when it is handed a part whose symbol it has not
    loaded (recorded), with whatever else is open in it. Opening the file
    leaves the part out and nothing more, and goes on doing so with each edit."""
    window.shows(asc_file, as_ltspice_reads(asc_file), unfound=["foo"])

    placed = await edit(asc_state, asc_file, ADD_FOO)

    assert placed["commit_state"] == "committed"
    assert placed["open_in_ltspice"] == [{**SHOWN_AGAIN, "not_in_window": [PLACED_FOO]}]
    assert "may not find symbol 'foo'" in placed["hint"]
    assert PLACED_FOO in as_the_server_reads(asc_file)
    assert "SYMBOL foo" not in window.text(asc_file)
    [note] = window_notes(placed)
    assert note.startswith(
        f"The LTspice window of process {PID} does not show X1 at (640,640), symbol 'foo': "
    )

    # The window lacked it right after it opened the file, so nobody deleted it.
    changed = await edit(asc_state, asc_file)
    assert changed["commit_state"] == "committed", changed
    assert changed["open_in_ltspice"] == placed["open_in_ltspice"]
    assert "SYMATTR Value 2.2k" in window.text(asc_file)
    assert not await marked_changed(asc_state, asc_file)


@pytest.mark.parametrize("beside", [False, True], ids=["LTspice never finds it", "beside now"])
async def test_a_part_the_window_lacks_is_undecided_until_the_server_has_opened_the_sheet(
    asc_state: SessionState, asc_file: Path, window: Window, foo: Path, beside: bool
):
    """This session did not see the sheet opened, so the part may have been
    deleted in the window. The refusal says both, and once the file is opened
    there again a part still missing is one LTspice does not find."""
    held = as_ltspice_reads(asc_file)
    asc_file.write_bytes(asc_file.read_bytes() + f"{PLACED_FOO}\n".encode())  # noqa: ASYNC240 - one small local file
    if beside:
        shutil.move(foo, asc_file.with_name("foo.asy"))
    window.shows(asc_file, held, unfound=[] if beside else ["foo"])

    refused = await edit(asc_state, asc_file)

    assert refused["error"]["code"] == "open_window_differs", refused
    folder = asc_file.parent if beside else foo.parent
    assert (
        "X1 is only in the file: it was deleted in the window, or LTspice did not find symbol "
        f"'foo', which the server reads from {folder}. "
    ) in refused["error"]["message"]
    assert await marked_changed(asc_state, asc_file)

    opened = await edit(asc_state, asc_file, ops=[], open_window="discard")
    [row] = opened["open_in_ltspice"]
    assert row.get("not_in_window", []) == ([] if beside else [PLACED_FOO])
    assert ("SYMBOL foo" in window.text(asc_file)) is beside
    data = await edit(asc_state, asc_file)
    assert data["commit_state"] == "committed", data


async def test_a_part_only_ltspices_library_has_a_symbol_for_was_deleted(
    asc_state: SessionState, asc_file: Path, window: Window
):
    """LTspice finds the symbols of its library, so nothing is undecided."""
    held = as_ltspice_reads(asc_file)
    text = as_the_server_reads(asc_file)
    part = "SYMBOL ind 640 640 R0\nSYMATTR InstName L9\nSYMATTR Value 1m\n"
    assert "SYMBOL ind" not in text
    asc_file.write_bytes(asc_file.read_bytes() + part.encode())  # noqa: ASYNC240 - one small local file
    window.shows(asc_file, held)

    refused = await edit(asc_state, asc_file)

    assert refused["error"]["code"] == "open_window_differs", refused
    assert "L9 is only in the file" not in refused["error"]["message"]


@pytest.mark.parametrize("symbol_is", ["beside the sheet", "where LTspice also finds it"])
async def test_a_symbol_beside_the_sheet_is_not_taken_for_one_ltspice_has_loaded(
    asc_state: SessionState, asc_file: Path, window: Window, foo: Path, symbol_is: str
):
    """LTspice ends too when the symbol was put beside the sheet after the sheet
    was opened (recorded), and nothing says when it was put there. Opened from
    the file the sheet has the part, and the next edit is handed over where the
    symbol is still beside the sheet. The server cannot see whether one that is
    elsewhere is still where LTspice read it, so it is opened from the file."""
    if symbol_is == "beside the sheet":
        shutil.move(foo, asc_file.with_name("foo.asy"))
    window.shows(asc_file, as_ltspice_reads(asc_file))

    placed = await edit(asc_state, asc_file, ADD_FOO)
    assert placed["open_in_ltspice"] == [SHOWN_AGAIN]
    assert "SYMBOL foo" in window.text(asc_file)

    changed = await edit(asc_state, asc_file)
    beside = symbol_is == "beside the sheet"
    handed_over = {"pid": PID, "version": "26.1.1", "shown": True}
    assert changed["open_in_ltspice"] == [handed_over if beside else SHOWN_AGAIN]


async def test_a_sheet_whose_symbol_was_moved_from_beside_it_is_not_handed_over(
    asc_state: SessionState, asc_file: Path, window: Window, foo: Path
):
    """The window places the symbol, the server still finds it in another folder,
    and LTspice, which read it beside the sheet, ends when it is handed the sheet
    without it there (recorded)."""
    beside = asc_file.with_name("foo.asy")
    shutil.copy(foo, beside)
    asc_file.write_bytes(asc_file.read_bytes() + f"{PLACED_FOO}\n".encode())  # noqa: ASYNC240 - one small local file
    held = as_ltspice_reads(asc_file)
    beside.unlink()
    window.shows(asc_file, held, unfound=["foo"])

    data = await edit(asc_state, asc_file)

    assert data["open_in_ltspice"] == [{**SHOWN_AGAIN, "not_in_window": [PLACED_FOO]}]
    assert "SYMATTR Value 2.2k" in window.text(asc_file)


@pytest.mark.parametrize("then", ["reopened", "handed over"])
@pytest.mark.parametrize("copy", ["unreadable", "different"])
async def test_a_window_whose_copy_does_not_say_it_shows_the_edit_is_reported(
    asc_state: SessionState,
    work_dir: Path,
    window: Window,
    foo: Path,
    tmp_path: Path,
    then: str,
    copy: str,
):
    """The window took the sheet, so it is not said to show the old one. What it
    lacked before it is not said to have now, which nothing shows."""
    del foo  # in the folder the session searches
    sheet, held = recorded_open(LABELS, work_dir)
    if copy == "unreadable":
        tool = "open_design" if then == "reopened" else "set_design_content"
        world: dict[str, Any] = {"unreadable_after": tool}
        why = "its copy could not be compared with the file: "
    else:
        world = {"rewrites": {"SYMATTR Value 2.2k": "SYMATTR Value 9k"}}
        why = "its copy differs from the file: only in the window: SYMBOL leg 96 560 R0"
    window.shows(sheet, held, **world)

    data = await edit(asc_state, sheet, [*SET_VALUE, *(ADD_FOO if then == "reopened" else [])])

    assert data["commit_state"] == "committed", data
    [row] = data["open_in_ltspice"]
    assert (row["shown"], row.get("reopened", False)) == (True, then == "reopened")
    said = " ".join(window_notes(data))
    window_name = f"the LTspice window of process {PID}"
    assert f"It is not known whether {window_name} shows the file's sheet: {why}" in said
    assert "It has them now" not in said
    assert "label 'one' at (96,96)" in said
    assert "could not be updated" not in data.get("hint", "")
    # And a sheet LTspice opens for a caller who asked to see it.
    entry = {**a_window(), "designs": {}}
    write_world(tmp_path / "world.json", [entry], **{**world, "unreadable_after": "open_design"})
    asked = VerifyCircuitInput(path=str(sheet), checks=["layout"], in_ltspice=True)
    checked = (await handle_verify_circuit(asked, asc_state)).structured_content
    assert checked is not None
    assert checked["ltspice"]["shown"] is True, checked["ltspice"]
    assert "It is not known whether the LTspice window shows" in checked["hint"]


async def test_a_symbol_of_ltspices_library_is_handed_over(
    asc_state: SessionState, asc_file: Path, window: Window
):
    window.shows(asc_file, as_ltspice_reads(asc_file))
    assert "SYMBOL ind" not in window.text(asc_file)
    place = {"op": "add_component", "reference": "L9", "symbol": "ind", "value": "1m"}

    data = await edit(asc_state, asc_file, [{**place, "x": 640, "y": 640}])

    assert data["open_in_ltspice"] == [{"pid": PID, "version": "26.1.1", "shown": True}]
    assert "SYMBOL ind" in window.text(asc_file)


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

    def show(self, sheet: OpenSheet, text: str, symbols: SymbolResolver) -> ReadBack:
        if self._after_all:
            super().show(sheet, text, symbols)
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
