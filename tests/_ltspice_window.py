"""A stand-in LTspice window, put in front of a handler.

``tests/fake_ltspice_bridge.py`` answers as LTspice's bridge was recorded
answering, about the windows a "world" file describes. This writes and reads
that file and points a session at the stand-in: the part every test with a
window in it shares.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import socket
import sys
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ltspice_mcp.lib.encoding import decode_windows_1252
from ltspice_mcp.lib.ltspice_frame import (
    SAVE,
    VISIBLE_TRACES,
    FrameError,
    LtspiceFrame,
    SaveQuestion,
)
from ltspice_mcp.lib.ltspice_window import OpenWindows
from ltspice_mcp.state import SessionState
from tests._schematic_fixtures import SUITE_LIBRARY
from tests.conftest import LIVENESS_S
from tests.fake_ltspice_bridge import front_design, in_front
from tests.ltspice_bridge_recorder import FIXTURES, INPUTS, input_symbols

#: What LTspice was recorded asking (``conversation.json``) before it saves a
#: sheet without the parts whose symbols it did not find.
SAVE_WITHOUT_PARTS = (
    "This schematic uses symbols that couldn't be found.  Saving it will remove all reference "
    "to these symbols from the schematic!\n\n          Do you wish to continue?"
)
FAKE = Path(__file__).with_name("fake_ltspice_bridge.py")
PID = 4242
#: The process a stand-in start of LTspice makes.
STARTED_PID = 5151
VERSION = "26.1.1"


def fake_command(world: Path) -> list[str]:
    return [sys.executable, str(FAKE), str(world)]


def write_world(world: Path, windows: list[dict[str, Any]], **extra: Any) -> None:
    world.write_text(json.dumps({"windows": windows, **extra}), encoding="utf-8")


def read_world(world: Path) -> dict[str, Any]:
    return json.loads(world.read_text(encoding="utf-8"))


def a_window(designs: dict[str, str] | None = None, **entry: Any) -> dict[str, Any]:
    """One window's entry in a world: the text it holds for each path it has open."""
    return {"pid": PID, "version": VERSION, "designs": designs or {}, **entry}


def recorded_pair(name: str, work_dir: Path) -> tuple[Path, str]:
    """A recorded input copied into the sandbox, and LTspice's copy of it."""
    sheet = work_dir / f"{name}.asc"
    shutil.copyfile(INPUTS / f"{name}.asc", sheet)
    return sheet, (FIXTURES / "ltspice26" / "sheets" / f"{name}.asc").read_text(encoding="utf-8")


def recorded_open(name: str, work_dir: Path) -> tuple[Path, str]:
    """``recorded_pair``, with the symbols the inputs place beside the sheet, as
    the recorder had them. One of the inputs' own stands in for the battery of
    LTspice's library: no wire reaches that part."""
    for symbol in input_symbols():
        shutil.copyfile(symbol, work_dir / symbol.name)
    (work_dir / "Misc").mkdir()
    shutil.copyfile(INPUTS / "leg.asy", work_dir / "Misc" / "battery.asy")
    return recorded_pair(name, work_dir)


@dataclass(frozen=True)
class LeftOut:
    """A wire of a recorded sheet that LTspice left out as it opened it: the
    file's own lines that draw it, and what is left of them without it."""

    sheet: str
    lines: tuple[str, ...]
    rest: tuple[str, ...] = ()


#: Every wire of the recorded sheets that LTspice left out as it opened them:
#: one of no length, and those between two pins of one part, which the file
#: draws in one line, in two pieces, or in a line that goes on past both pins.
LEFT_OUT = [
    LeftOut("wires", ("WIRE 640 0 640 0",)),
    LeftOut("wires_and_pins", ("WIRE 96 512 128 544", "WIRE 128 544 160 576")),
    LeftOut(
        "wires_and_pins",
        ("WIRE 272 496 384 608",),
        ("WIRE 272 496 288 512", "WIRE 352 576 384 608"),
    ),
    LeftOut("wires_and_pins", ("WIRE 352 96 352 144", "WIRE 352 144 352 192")),
    LeftOut("wires_and_pins", ("WIRE 592 512 528 576",)),
    LeftOut(
        "wires_and_pins",
        ("WIRE 608 0 608 288",),
        ("WIRE 608 0 608 96", "WIRE 608 192 608 288"),
    ),
]


def lost_of(sheet: str) -> list[str]:
    """The lines of the recorded ``sheet`` that LTspice left out as it opened it
    for the labels on their points: each FLAG and IOPIN line of the input that is
    not in LTspice's copy, which writes ground as ``0``."""
    kept = (FIXTURES / "ltspice26" / "sheets" / f"{sheet}.asc").read_text("utf-8").splitlines()
    lines = (INPUTS / f"{sheet}.asc").read_text("utf-8").splitlines()
    return [
        line
        for line in dict.fromkeys(lines)
        if line.startswith(("FLAG ", "IOPIN ")) and re.sub(r"(?i) gnd$", " 0", line) not in kept
    ]


def left_out_of(sheet: str) -> list[str]:
    """The lines of the recorded ``sheet`` that draw the wires LTspice left out."""
    return [line for wire in LEFT_OUT if wire.sheet == sheet for line in wire.lines]


def running_in(world: Path) -> Callable[[], frozenset[int]]:
    """The processes of ``world`` that can be an LTspice window, read when
    asked, as ``possible_windows`` reads them: each window but an ``ended``
    one, and each process it lists under ``processes``, an LTspice the bridge
    does not list as a window (one still coming up)."""

    def running() -> frozenset[int]:
        found = read_world(world)
        return frozenset(
            [window["pid"] for window in found["windows"] if not window.get("ended")]
            + found.get("processes", [])
        )

    return running


def stand_in(world: Path, **options: Any) -> OpenWindows:
    """``OpenWindows`` reaching the windows of ``world`` through the stand-in
    bridge. The suite's symbols are the LTspice library of those windows."""
    options = {"library": SUITE_LIBRARY, **options}
    return OpenWindows(fake_command(world), running=running_in(world), **options)


def put_windows(
    state: SessionState,
    world: Path,
    windows: list[dict[str, Any]],
    *,
    timeout: float = LIVENESS_S,
    start: FakeStart | None = None,
    **extra: Any,
) -> None:
    """Write ``windows`` into ``world`` and have ``state`` reach them through the stand-in.

    Without a ``start``, LTspice is never started, as with the setting off.
    """
    write_world(world, windows, **extra)
    state.open_windows = stand_in(world, timeout=timeout, frame=FakeFrame(world), start=start)


class LeavingBridge:
    """A stand-in bridge whose input was closed and that has not exited."""

    def __init__(self, gate: socket.socket) -> None:
        self._gate = gate
        gate.settimeout(LIVENESS_S)

    def let_go(self) -> bool:
        """Let it exit, and say whether it was still there: one that was ended
        meanwhile answers nothing."""
        with self._gate:
            try:
                self._gate.sendall(b".")
                return self._gate.recv(1) == b"."
            except ConnectionError:
                return False

    def ended(self) -> bool:
        """Wait for it to be ended, and say whether it was, never let go."""
        with self._gate:
            try:
                return self._gate.recv(1) == b""
            except ConnectionError:
                return True


class LeavingBridges:
    """The stand-in bridges that wait here before they exit, in the order they
    came: those whose world gives this ``port`` as ``lingers``."""

    def __init__(self) -> None:
        self._gates = socket.create_server(("127.0.0.1", 0))
        self._gates.settimeout(LIVENESS_S)
        self._came: list[socket.socket] = []
        self.port: int = self._gates.getsockname()[1]

    def next(self) -> LeavingBridge:
        """The next bridge to have had its input closed, waited for."""
        gate, _address = self._gates.accept()
        self._came.append(gate)
        return LeavingBridge(gate)

    def let_go(self, count: int = 1) -> list[bool]:
        """``LeavingBridge.let_go`` of the next ``count``. All of them are there
        at once before the first is let go."""
        return [bridge.let_go() for bridge in [self.next() for _ in range(count)]]

    def close(self) -> None:
        """Let go of whichever is left, as after a test that failed."""
        for gate in (*self._came, self._gates):
            gate.close()


class FakeStart:
    """Starting LTspice, for the stand-in: a window with nothing open appears in
    the world, as an LTspice started with no document was recorded appearing.

    ``calls`` counts the starts. With ``opens_window`` false the program starts
    and runs, and never offers a window; with an ``error`` it cannot be started.
    """

    def __init__(
        self, world: Path, *, opens_window: bool = True, error: OSError | None = None
    ) -> None:
        self._world = world
        self._opens_window = opens_window
        self._error = error
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        if self._error is not None:
            raise self._error
        world = read_world(self._world)
        if self._opens_window:
            world["windows"].append(a_window(pid=STARTED_PID))
        else:
            world["processes"] = [*world.get("processes", []), STARTED_PID]
        self._world.write_text(json.dumps(world), encoding="utf-8")


def _name(path: str) -> str:
    """A file's name from a path in either spelling, on any platform."""
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def results_of(sheet: str) -> str:
    """The results beside a sheet, from its path in either spelling."""
    return sheet.rsplit(".", 1)[0] + ".raw"


class FakeFrame(LtspiceFrame):
    """The frame of a stand-in window, kept in the same world file.

    A window's entry lists the results files it has open under ``panes``, by
    path and the one in front first, and the commands it was sent under
    ``commands``. Visible Traces opens the results of the sheet in front
    where the window knows of any, as LTspice was recorded doing: the sheets
    under ``with_results``, which the stand-in bridge adds a sheet to when it
    opens one that has results beside it. A world with ``frame_ignores`` is a
    window that does nothing with a command, and one with
    ``frame_has_no_command`` a build whose menu lacks it. The command is
    enabled for a sheet the window knows has results, and a world with
    ``menu_unread`` is one whose menu cannot be read.

    Whatever is told to close is noted under ``closed``, and all of it stays
    in a world with ``frame_keeps_panes``. Otherwise a results pane goes, and
    so does a sheet, with the plot opened from it, unless the window counts
    it changed (``unsaved``): then the window asks (``asking``) and takes no
    input until it is answered, which is noted under ``answers``; No closes
    the sheet and Cancel leaves it. All as LTspice was recorded doing. A
    world with ``box_up`` is a window waiting on a box of its own.

    Save writes the window's copy of the sheet in front to its file and no
    longer counts it changed, as LTspice was recorded doing. Of a sheet it left
    a part out of as it opened it (``without_parts``) it asks first, and writes
    it once it is answered Yes, also as recorded. In a world with
    ``save_box`` the window puts up a box with those words instead, and in
    one with ``frame_ignores`` it does nothing.

    A pane's window is a number made from its path and how often that path
    was closed before, so one opened again is another window.
    """

    def __init__(self, world: Path) -> None:
        super().__init__(lambda _pid: [])
        self._world = world

    def _entry(self, world: dict[str, Any], pid: int) -> dict[str, Any]:
        for entry in world["windows"]:
            if entry["pid"] == pid:
                return entry
        raise FrameError(f"LTspice process {pid} has no window on this desktop")

    def _keep(self, world: dict[str, Any]) -> None:
        write_world(self._world, **world)

    @staticmethod
    def _window_of(entry: dict[str, Any], path: str, kind: str = "pane") -> int:
        times_closed = entry.get("closings", {}).get(path, 0)
        return zlib.crc32(f"{kind}|{entry['pid']}|{path}|{times_closed}".encode())

    @staticmethod
    def _in_order(entry: dict[str, Any]) -> list[str]:
        """Every path with a pane, results first and the one in front of each kind first."""
        front = front_design(entry)
        sheets = sorted(entry["designs"], key=lambda path: path != front)
        return [*entry.get("panes", []), *sheets]

    def _open_windows(self, world: dict[str, Any]) -> dict[int, tuple[dict[str, Any], str]]:
        """Each pane that is open, by its window: the entry it is in and its path."""
        return {
            self._window_of(entry, path): (entry, path)
            for entry in world["windows"]
            for path in self._in_order(entry)
        }

    def panes(self, pid: int) -> list[str]:
        entry = self._entry(read_world(self._world), pid)
        return sorted({_name(path) for path in self._in_order(entry)})

    def panes_titled(self, pid: int, title: str) -> list[int]:
        entry = self._entry(read_world(self._world), pid)
        return [
            self._window_of(entry, path)
            for path in self._in_order(entry)
            if _name(path).casefold() == title.casefold()
        ]

    def send(self, pid: int, label: str) -> None:
        world = read_world(self._world)
        entry = self._entry(world, pid)
        if world.get("frame_has_no_command"):
            raise FrameError(f"this LTspice build's sheet menu has no {label!r} command")
        entry.setdefault("commands", []).append(label)
        front = in_front(entry) or ""
        known = front in entry.get("with_results", [])
        results = results_of(front)
        opened = results in entry.get("panes", [])
        if label == VISIBLE_TRACES and known and not opened and not world.get("frame_ignores"):
            entry.setdefault("panes", []).insert(0, results)
            entry.setdefault("tied", []).append(results)
        if label == SAVE and front and not world.get("frame_ignores"):
            if world.get("save_box"):
                entry["box_words"] = [world["save_box"]]
            elif front in entry.get("without_parts", []):
                entry["box_words"] = [SAVE_WITHOUT_PARTS]
            else:
                self._save(entry, front)
        self._keep(world)

    @staticmethod
    def _save(entry: dict[str, Any], sheet: str) -> None:
        # As the stand-in bridge reads a file it opens.
        Path(sheet).write_bytes(entry["designs"][sheet].encode("cp1252", "replace"))
        for listed in ("unsaved", "without_parts"):
            if sheet in entry.get(listed, []):
                entry[listed].remove(sheet)

    def save_without_parts(self, pid: int) -> int | None:
        world = read_world(self._world)
        entry = self._entry(world, pid)
        if entry.get("box_words") != [SAVE_WITHOUT_PARTS]:
            return None
        del entry["box_words"]
        entry.setdefault("answers", []).append("yes")
        self._save(entry, in_front(entry) or "")
        self._keep(world)
        # No window: the box is gone by the time anyone looks.
        return 0

    @staticmethod
    def _closed(entry: dict[str, Any], path: str) -> None:
        """Take ``path``'s pane out of a window: a sheet's goes with the plot opened from it."""
        closings = entry.setdefault("closings", {})
        closings[path] = closings.get(path, 0) + 1
        if path in entry.get("panes", []):
            if entry["panes"][0] == path:
                entry["plot_in_front"] = False
            entry["panes"].remove(path)
            if path in entry.get("tied", []):
                entry["tied"].remove(path)
            return
        del entry["designs"][path]
        for listed in ("with_results", "unsaved", "without_parts"):
            if path in entry.get(listed, []):
                entry[listed].remove(path)
        if entry.get("active") == path:
            entry["active"] = next(iter(entry["designs"]), None)
        if results_of(path) in entry.get("tied", []):
            FakeFrame._closed(entry, results_of(path))

    def close(self, pane: int) -> None:
        world = read_world(self._world)
        found = self._open_windows(world).get(pane)
        if found is None:
            return  # gone already: Windows takes a message for a window that has closed
        entry, path = found
        entry.setdefault("closed", []).append(path)
        if world.get("frame_keeps_panes"):
            pass  # a window that does not close it
        elif path in entry.get("unsaved", []):
            entry["asking"] = path
        else:
            self._closed(entry, path)
        self._keep(world)

    def command_enabled(self, pid: int, label: str) -> bool | None:
        """Visible Traces is enabled for a sheet in front that knows of results,
        as LTspice was recorded showing it; None in a world whose menu cannot
        be read (``menu_unread``)."""
        world = read_world(self._world)
        if world.get("menu_unread"):
            return None
        entry = self._entry(world, pid)
        return label == VISIBLE_TRACES and in_front(entry) in entry.get("with_results", [])

    def is_open(self, window: int) -> bool:
        world = read_world(self._world)
        boxes = {
            self._window_of(entry, entry["asking"], "box")
            for entry in world["windows"]
            if entry.get("asking")
        }
        return window in boxes or window in self._open_windows(world)

    def takes_input(self, pid: int) -> bool:
        world = read_world(self._world)
        entry = self._entry(world, pid)
        return not (world.get("box_up") or entry.get("asking") or entry.get("box_words"))

    def box_words(self, pid: int) -> list[str]:
        return list(self._entry(read_world(self._world), pid).get("box_words", []))

    def dismiss_boxes(self, pid: int) -> list[str]:
        """Cancel closes a box and leaves the window as it was, as LTspice was
        recorded doing; noted under ``answers``."""
        world = read_world(self._world)
        entry = self._entry(world, pid)
        words = entry.pop("box_words", [])
        if words:
            entry.setdefault("answers", []).append("cancel")
        self._keep(world)
        return words

    def save_question(self, pid: int) -> SaveQuestion | None:
        entry = self._entry(read_world(self._world), pid)
        asked_of = entry.get("asking")
        if asked_of is None:
            return None
        return SaveQuestion(self._window_of(entry, asked_of, "box"), asked_of)

    def answer(self, question: SaveQuestion, *, discard: bool) -> None:
        world = read_world(self._world)
        for entry in world["windows"]:
            if entry.get("asking") != question.path:
                continue
            entry.setdefault("answers", []).append("no" if discard else "cancel")
            del entry["asking"]
            if discard:
                self._closed(entry, question.path)
        self._keep(world)


class FrameWhoseSheetChangesAsItAsks(FakeFrame):
    """A window someone changes the sheet in between its being read and its
    being told to close: by the time LTspice asks, it holds ``text``."""

    def __init__(self, world: Path, sheet: Path, text: str) -> None:
        super().__init__(world)
        self._sheet = str(sheet)
        self._text = text

    def close(self, pane: int) -> None:
        super().close(pane)
        changed = read_world(self._world)
        for entry in changed["windows"]:
            if entry.get("asking") == self._sheet:
                entry["designs"][self._sheet] = self._text
        self._keep(changed)


def as_ltspice_reads(sheet: Path) -> str:
    return decode_windows_1252(sheet.read_bytes())


def digest(sheet: Path) -> str:
    return hashlib.sha256(sheet.read_bytes()).hexdigest()


def _referrals(text: str) -> list[str]:
    """Each place ``text`` sends its reader to ``edit_schematic``: each call it
    writes out, through its closing parenthesis, or where it writes none, each
    sentence from the tool's name on."""
    calls: list[str] = []
    sentences: list[str] = []
    for start in (match.start() for match in re.finditer(r"\bedit_schematic\b", text)):
        rest = text[start + len("edit_schematic") :]
        if not rest.startswith("("):
            sentences.append(text[start:].split(". ", 1)[0])
            continue
        depth = 0
        for end, char in enumerate(rest):
            depth += {"(": 1, ")": -1}.get(char, 0)
            if depth == 0:
                calls.append("edit_schematic" + rest[: end + 1])
                break
    return calls or sentences


async def follow_open_window_referral(
    state: SessionState,
    text: str,
    sheet: Path,
    choice: str,
    *,
    sha256: str,
    window_pid: int | None = None,
) -> dict[str, Any]:
    """Send the ``edit_schematic`` call that ``text`` tells its reader to send
    to settle a window's copy of ``sheet`` with ``choice``, with the arguments
    it names and no others, and return the reply's data.

    ``sha256`` is the file's sha256, found where the referral says, and is
    sent as ``expected_sha256`` only when the referral names that argument;
    ``window_pid`` likewise. A referral that leaves out an argument the call
    needs is followed without it, so the call is refused.
    """
    from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic

    offering = [
        call
        for call in _referrals(text)
        if f'open_window="{choice}"' in call or "open_window=<save or discard>" in call
    ]
    assert offering, f"no edit_schematic call with open_window={choice!r} in: {text}"
    named = set(re.findall(r"\b(ops|expected_sha256|open_window|window_pid)\b", offering[0]))
    assert {"ops", "open_window"} <= named, offering[0]
    arguments: dict[str, Any] = {"path": str(sheet), "ops": [], "open_window": choice}
    if "expected_sha256" in named:
        arguments["expected_sha256"] = sha256
    if "window_pid" in named:
        assert window_pid is not None, offering[0]
        arguments["window_pid"] = window_pid
    result = await handle_edit_schematic(EditSchematicInput.model_validate(arguments), state)
    data = result.structured_content
    assert data is not None
    assert data.get("error", {}).get("code") != "expected_sha256_required", (offering[0], data)
    return data


async def sha256_ltspice_shows(state: SessionState, sheet: Path) -> str:
    """The file's sha256 as ``inspect(kind='open_in_ltspice')`` with ``sheet``
    as its path gives it: what edit_schematic takes as expected_sha256."""
    from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect

    queries: Any = [{"kind": "open_in_ltspice", "path": str(sheet)}]
    result = await handle_inspect(InspectInput(queries=queries), state)
    assert result.structured_content is not None
    (item,) = result.structured_content["results"]
    assert item["ok"], item
    return item["data"]["sha256"]
