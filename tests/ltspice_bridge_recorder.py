"""Records what LTspice's own MCP bridge does, for the tests that model it.

``lib/ltspice_bridge.py`` and ``lib/ltspice_window.py`` encode how a running
LTspice answers through ``ltspice-mcp-bridge.exe``: what a window hands back
for a sheet it has open, that replacing it leaves the file alone, that it
never reads the file again, that a run in the window is of the window's copy,
and that a bridge told where LTspice is not cannot start one.
``lib/ltspice_frame.py`` encodes what the window's own frame does when it is
asked directly: that its panes are titled with their files' names, that a
sheet's Visible Traces command opens the results put beside the sheet, that
with those results open the same command asks which traces to show, that a
results pane goes on holding what it read when its file is replaced, and that
it closes without a question, a trace added by hand or not. The same holds of
results opened on their own and the plot settings beside them, and of two
panes of one title the first found is the one in front. A sheet nobody
changed closes without a question too, and opened again finds the results put
beside it meanwhile; one the window was handed is asked about first, in a box
that can be answered while the bridge still reads the sheet. And
``OpenWindows`` relies on an LTspice it starts with no document being offered
to the bridge as a window, with nothing open in it, and keeps from taking for
a window the file an ended LTspice leaves behind, which the bridge lists once
another program has its process id. Of a sheet LTspice shows only part of it is
recorded what a Save from the window writes, what closing and opening it again
shows, and which sheets end LTspice when they are handed to a window; each of
these is asked of an LTspice started for it alone. Each of those is recorded
here from an installed build, under
``tests/fixtures/ltspice_bridge_recorded/<build>/``:

- ``sheets/<name>.asc``: the window's copy of ``inputs/<name>.asc``, as UTF-8;
- ``conversation.json``: every call made and what came back, in order;
- ``reader/<build>/<case>.json``: what LTspice's own reader says of a results
  file the main recordings hold (below);
- ``manifest.json``: the build, and the digest of each input and recording.

The bridge can also read a results file: its samples, how a stepped run
divides, and the parameter values of each step. That is LTspice reading its
own format, and the server's reader (``lib/raw_parser.py``) is one this
project keeps up itself. So every results file in the main recordings' ``raw``
group, from each build that wrote one, is handed to LTspice's reader, and what
it says is kept for the server's reading to be held to
(``tests/test_ltspice_reader_agreement.py``). A file it refuses is kept as its
refusal.

It is a recorder of its own because it needs a window: the main recorder
(``tests/ltspice_recorder.py``) runs a build once per input and reads the
files it leaves. This one starts LTspice with its window on a desktop of its
own, where it cannot take the keyboard focus, and talks to it with the
server's own client, whose bridge runs on the server's desktop: another one,
so every recording is also of a bridge reaching a window on a desktop that is
not its own, as it does for a person's.

LTspice XVII has no bridge, so only builds from 26.1 on are recorded.

    uv run python scripts/record_ltspice_bridge.py
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Sequence
from pathlib import Path
from typing import Any

import psutil

from ltspice_mcp.lib import plot_settings
from ltspice_mcp.lib.encoding import decode_spice_bytes
from ltspice_mcp.lib.guide import split_front_matter
from ltspice_mcp.lib.hidden_desktop import (
    DIALOG_CLASS,
    HiddenDesktop,
    StartedProcess,
    child_windows,
    post_command,
    takes_input,
    window_class,
    window_text,
)
from ltspice_mcp.lib.ltspice_bridge import (
    _LEAVES_S,
    BridgeError,
    BridgeSession,
    bridge_command,
)
from ltspice_mcp.lib.ltspice_frame import (
    SAVE,
    VISIBLE_TRACES,
    LtspiceFrame,
    SaveQuestion,
    menu_command,
)
from ltspice_mcp.lib.ltspice_window import file_difference, possible_windows
from ltspice_mcp.lib.symbol_library import SymbolLibrary
from tests import ltspice_recorder
from tests.ltspice_recorder import (
    MANIFEST,
    NEUTRAL_DIR,
    Build,
    RecorderError,
    add_trace_by_hand,
    assert_private,
    click_all_over,
    decline_update,
    discover_builds,
    drawn_traces,
    neutral_settings,
    private_strings,
    refuse_unread_settings,
    sha256_bytes,
    unavailable_reason,
)
from tests.ltspice_recorder import load_manifest as load_manifest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ltspice_bridge_recorded"
INPUTS = FIXTURES / "inputs"
CONVERSATION = "conversation.json"
READER = "reader"
MANIFEST_SCHEMA = 1

NEUTRAL_PID = 1000
NEUTRAL_PORT = 50000
NOT_A_PROCESS = 999999
#: The sheet the write and read-back steps are made on.
EDITED = "older_version"
#: A sheet as ``edit_schematic`` wrote it, which a window is also handed as it
#: is after a commit.
TOOL_WRITTEN = "written_by_the_tools"
_STARTED_S = 60.0
#: More than any results file in the main recordings holds, so each is read whole.
_READER_MAX_VALUES = 2_000_000
_RECORDING_S = 600.0
"""How long the session that records a window may take in all: a cap on a
recording that has stopped, where the server's own sessions are a handful of
calls and are capped at seconds."""


#: The inputs LTspice loses part of as it opens them, where what it does to the
#: others leaves the same sheet.
LOSES = {"two_labels_on_a_point", "labels_on_one_point", "missing_symbol"}


def input_names() -> list[str]:
    return sorted(path.stem for path in INPUTS.glob("*.asc"))


def input_symbols() -> list[Path]:
    """The symbols the inputs place besides LTspice's own, which each sheet has beside it."""
    return sorted(INPUTS.glob("*.asy"))


def same_content(on_disk: bytes, held: str) -> bool:
    """Whether a window's copy of a sheet of the inputs is the file's, as the server reads it."""
    symbols = SymbolLibrary().for_sheet(INPUTS / "any.asc")
    return file_difference(on_disk, held, symbols) is None


def recorded_builds() -> list[str]:
    return ltspice_recorder.recorded_builds(FIXTURES)


def load_conversation(directory: Path) -> list[dict[str, Any]]:
    return json.loads((directory / CONVERSATION).read_text(encoding="utf-8"))


def observed(build: str) -> dict[str, Any]:
    """What the recording of ``build`` noted LTspice doing, by the note that says what."""
    return {
        step["note"]: step["observed"]
        for step in load_conversation(FIXTURES / build)
        if "observed" in step
    }


class _Scrub:
    """Replaces what differs between two recordings of one build: the run
    directory, the process id and the port."""

    def __init__(self, work: Path) -> None:
        spelled = re.escape(str(work)).replace(r"\\", r"[\\/]")
        self._work = re.compile(spelled, re.IGNORECASE)
        self.pid: int | None = None
        self.port: int | None = None

    def text(self, value: str) -> str:
        return self._work.sub(lambda _match: NEUTRAL_DIR, value)

    def __call__(self, value: Any, key: str = "") -> Any:
        if isinstance(value, dict):
            return {name: self(item, name) for name, item in value.items()}
        if isinstance(value, list):
            return [self(item, key) for item in value]
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, int) and not isinstance(value, bool):
            if key.lower().endswith("pid") and value == self.pid:
                return NEUTRAL_PID
            if key == "port" and value == self.port:
                return NEUTRAL_PORT
        return value


class _Recording:
    """The conversation so far: each call as it was made and what it returned."""

    def __init__(self, scrub: _Scrub) -> None:
        self.steps: list[dict[str, Any]] = []
        self._scrub = scrub

    def call(
        self, session: BridgeSession, note: str, name: str, **arguments: Any
    ) -> dict[str, Any]:
        """Make one call and record it. A refusal is recorded and returned as ``{}``."""
        step: dict[str, Any] = {"note": note, "call": name, "arguments": self._scrub(arguments)}
        try:
            reply = session.call(name, **arguments)
        except BridgeError as error:
            step["error"] = self._scrub.text(str(error))
            self.steps.append(step)
            return {}
        kept = dict(reply)
        if isinstance(kept.get("text"), str):
            # The sheet itself is recorded beside this file, once.
            kept["text"] = f"<{len(kept['text'].splitlines())} lines>"
        if name == "get_raw_info":
            # The server opens a results file with this call and reads nothing
            # of what it describes, which is the main recorder's subject.
            kept = {"path": kept.get("path")}
        listed = kept.get("instances")
        if isinstance(listed, list):
            # Only the LTspice this recording started. Another bridge on the
            # machine (an assistant's own LTspice server, say) may run one for
            # itself, which comes and goes as windows here open and close.
            kept["instances"] = [
                row
                for row in listed
                if isinstance(row, dict) and row.get("pid") == self._scrub.pid
            ]
        step["reply"] = self._scrub(kept)
        self.steps.append(step)
        return reply

    def fact(self, note: str, value: Any) -> None:
        self.steps.append({"note": note, "observed": value})


def _decline_update(desktop: HiddenDesktop, pid: int) -> None:
    """Answer No to the question whether to update the build now, which one
    whose last update check is old asks as it starts. Until it is answered,
    LTspice does not offer its window to the bridge."""
    with contextlib.suppress(OSError):  # the box closed between the look and the answer
        decline_update(desktop.windows(pid))


def wait_for_window(command: Sequence[str], desktop: HiddenDesktop, pid: int, sheet: Path) -> int:
    """The port of the window ``pid`` on ``desktop`` once it has ``sheet`` open.

    LTspice offers a window to the bridge before it has finished opening the
    sheet it was started with, and says so nowhere but to the bridge, so this
    asks until the sheet is listed.
    """
    deadline = time.monotonic() + _STARTED_S
    while time.monotonic() < deadline:
        _decline_update(desktop, pid)
        with contextlib.suppress(BridgeError), BridgeSession(command) as session:
            for row in session.call("status").get("instances", []):
                if row.get("pid") != pid or row.get("mode") != "gui":
                    continue
                session.attach(pid)
                if any(Path(spelled) == sheet for spelled in session.open_designs()):
                    return int(row["port"])
        time.sleep(0.25)  # timing: between two looks; what is waited for is the listing
    raise RecorderError(f"LTspice process {pid} never offered its window to the bridge")


def _run_in_window(session: BridgeSession, recording: _Recording, sheet: Path) -> Path:
    """Run ``sheet`` in the window, which is how a results file comes to be."""
    recording.call(session, "run the sheet in the window", "start_simulation", path=str(sheet))
    deadline = time.monotonic() + _STARTED_S
    while time.monotonic() < deadline:
        running = session.call("is_simulation_running", path=str(sheet))
        if str(running.get("result")).lower() == "false":
            break
        time.sleep(0.25)  # timing: between two looks; what is waited for is the run's end
    results = sheet.with_suffix(".raw")
    deadline = time.monotonic() + _STARTED_S
    while not results.is_file() and time.monotonic() < deadline:
        time.sleep(0.25)  # timing: between two looks; what is waited for is the file
    if not results.is_file():
        raise RecorderError(f"running {sheet.name} in the window left no results file")
    return results


_IDCANCEL = 2
_IDYES = 6


def _until(condition: Callable[[], Any], doing: str) -> Any:
    deadline = time.monotonic() + _STARTED_S
    while time.monotonic() < deadline:
        found = condition()
        if found:
            return found
        time.sleep(0.1)  # timing: between two looks; what is waited for is the window
    raise RecorderError(f"LTspice's window never got as far as {doing}")


def _started_with_no_document(
    recording: _Recording,
    command: Sequence[str],
    desktop: HiddenDesktop,
    build: Build,
    ini: Path,
) -> int:
    """What the bridge finds of an LTspice started with no document, which is
    how the server starts one for a caller asked to show something in it.

    The LTspice is then ended, and its process id returned."""
    started = desktop.start([str(build.exe), "-ini", str(ini)])

    def windows() -> list[int]:
        with contextlib.suppress(BridgeError), BridgeSession(command) as session:
            return [
                int(row["pid"])
                for row in session.call("status").get("instances", [])
                if row.get("mode") == "gui"
            ]
        return [started.pid]  # not answered: no word on whether it is there

    def offered() -> bool:
        _decline_update(desktop, started.pid)
        return started.pid in windows()

    try:
        _until(offered, "offering a window with no document")
        recording.fact(
            "an LTspice started with no document is offered to the bridge as a window", True
        )
        with BridgeSession(command) as session:
            session.attach(started.pid)
            recording.fact(
                "it has no document open and none in front",
                [session.open_designs(), session.active_design()],
            )
    finally:
        started.kill()
        started.wait(timeout=30)
        started.close()
    _until(lambda: started.pid not in windows(), "being gone from the bridge's list")
    return started.pid


def _servers_directory() -> Path:
    """Where a running LTspice leaves a file saying where the bridge finds it."""
    named = os.environ.get("LTSPICE_MCP_SERVERS_DIR")
    if named:
        return Path(named)
    return Path(os.environ["LOCALAPPDATA"]) / "LTspice" / "ltspice-mcp-servers"


def _ended_ltspice_facts(
    recording: _Recording, command: Sequence[str], scrub: _Scrub, pid: int
) -> None:
    """What the bridge makes of the file an LTspice that was ended left behind.

    While no process has the ended LTspice's id the bridge does not list it.
    Windows gives a freed id out again, and then the file names a running
    program that is not LTspice: that is made here by starting one and
    putting its id in the file in place of the ended LTspice's.
    """
    left = _servers_directory() / f"{pid}.json"
    recording.fact(
        "an LTspice that was ended leaves its file behind, and is not listed", left.is_file()
    )
    if not left.is_file():
        return
    registration = json.loads(left.read_text(encoding="utf-8"))
    other = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
    )
    taken = left.with_name(f"{other.pid}.json")
    try:
        taken.write_text(json.dumps({**registration, "pid": other.pid}), encoding="utf-8")
        left.unlink()
        scrub.pid, scrub.port = other.pid, int(registration["port"])
        # The bridge tries the file's port when it starts and on the attach,
        # and each try of a port nobody listens on takes it a while.
        with BridgeSession(command, timeout=_STARTED_S) as session:
            recording.call(
                session, "an ended LTspice whose process id another program has", "status"
            )
            recording.call(session, "attach to it", "attach", pid=other.pid)
            recording.call(session, "after that attach", "status")
    finally:
        scrub.pid = scrub.port = None
        taken.unlink(missing_ok=True)
        left.unlink(missing_ok=True)
        assert other.stdin is not None
        other.stdin.close()
        other.wait(timeout=30)


#: A run long enough to ask the bridge about while LTspice runs it.
_LONG_RUN = (
    b"* a long run\nV1 in 0 SINE(0 1 1k)\nR1 in out 1k\nC1 out 0 1u\n.tran 0 2 0 1u\n.end\n"
)


def _batch_run_facts(
    recording: _Recording,
    command: Sequence[str],
    desktop: HiddenDesktop,
    build: Build,
    ini: Path,
    scrub: _Scrub,
    work: Path,
) -> None:
    """What the bridge makes of an LTspice running a deck in batch mode, as
    the server runs every simulation (``-Run -b``)."""
    deck = work.parent / "long_run.cir"
    deck.write_bytes(_LONG_RUN)
    run = desktop.start([str(build.exe), "-Run", "-b", str(deck), "-ini", str(ini)])
    try:
        scrub.pid = run.pid
        listed = False
        asked = 0
        deadline = time.monotonic() + _STARTED_S
        with BridgeSession(command, timeout=_RECORDING_S) as session:
            recording.call(session, "an LTspice running a deck in batch mode", "status")
            # Asked again until the run ends, so no moment of it goes unasked.
            while run.poll() is None and time.monotonic() < deadline:
                rows = session.call("status").get("instances", [])
                listed = listed or any(row.get("pid") == run.pid for row in rows)
                asked += 1
                time.sleep(0.25)  # timing: between two looks; what is waited for is the run's end
        recording.fact(
            "asked until the run ended, the bridge never listed it, and it left no file "
            "for the bridge",
            [
                asked > 1 and run.poll() is not None,
                not listed,
                not (_servers_directory() / f"{run.pid}.json").is_file(),
            ],
        )
    finally:
        scrub.pid = None
        run.kill()
        run.wait(timeout=30)
        run.close()


def _close_and_wait(frame: LtspiceFrame, pane: int, doing: str) -> None:
    frame.close(pane)
    _until(lambda: not frame.is_open(pane), doing)


def _told_to_close(frame: LtspiceFrame, pid: int, sheet: Path) -> int:
    """Tell ``sheet``'s pane to close, and wait for it to have gone or for
    LTspice to ask whether to save it. Returns the pane."""
    pane = _until(lambda: frame.pane(pid, sheet.name), "finding the sheet's pane")
    frame.close(pane)
    _until(lambda: not frame.is_open(pane) or frame.save_question(pid), "closing or asking")
    return pane


def _close_all(frame: LtspiceFrame, pid: int, title: str) -> None:
    """Close every pane titled ``title`` and wait for them all to go."""
    for pane in frame.panes_titled(pid, title):
        frame.close(pane)
    _until(lambda: not frame.panes_titled(pid, title), f"closing every pane titled {title}")


def _dialogs(desktop: HiddenDesktop, pid: int) -> list[int]:
    """The dialogs ``pid`` has up that ask something: a waveform viewer keeps
    untitled ones of its own, for its cursors."""
    return [w for w in desktop.windows(pid) if window_class(w) == DIALOG_CLASS and window_text(w)]


def _frame_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    pid: int,
    open_sheet: Path,
    results: Path,
) -> Path:
    """What the window's frame shows, and when a sheet's Visible Traces
    command opens the results beside the sheet.

    ``results`` are a run's, copied beside a sheet under the sheet's name,
    which is how a job's results come to stand there: once beside
    ``open_sheet``, which the window opened with none, and once beside a sheet
    it has yet to open. Returns that second sheet, left open with its results
    open beside it.
    """
    frame = LtspiceFrame(desktop.windows)
    dialogs = functools.partial(_dialogs, desktop, pid)

    late = open_sheet.with_suffix(".raw")
    before = frame.panes(pid)
    recording.fact(
        "the frame has a pane titled for an open sheet, and none for results it has not opened",
        [open_sheet.name in before, late.name in before],
    )
    shutil.copyfile(results, late)
    recording.call(session, "put the open sheet in front", "bring_to_front", path=str(open_sheet))
    frame.send(pid, VISIBLE_TRACES)
    time.sleep(3.0)  # timing: nothing is waited for; what is recorded is that nothing came
    recording.fact(
        "results put beside a sheet that was already open are not opened by its command",
        late.name not in frame.panes(pid) and not dialogs(),
    )

    placed = open_sheet.with_name("placed.asc")
    shutil.copyfile(INPUTS / f"{EDITED}.asc", placed)
    shutil.copyfile(results, placed.with_suffix(".raw"))
    recording.call(
        session, "open a sheet that has results beside it", "open_design", path=str(placed)
    )
    recording.call(session, "put it in front", "bring_to_front", path=str(placed))
    frame.send(pid, VISIBLE_TRACES)
    _until(
        lambda: placed.with_suffix(".raw").name in frame.panes(pid),
        "opening the results beside the sheet",
    )
    recording.fact("results beside a sheet when it is opened are opened by its command", True)
    recording.fact("it asks nothing on the way", not dialogs())
    recording.call(session, "put the sheet in front again", "bring_to_front", path=str(placed))
    frame.send(pid, VISIBLE_TRACES)
    (asked,) = _until(dialogs, "asking which traces to show")
    recording.fact(
        "with those results open the same command asks which traces to show",
        window_text(asked),
    )
    post_command(asked, _IDCANCEL)
    _until(lambda: not dialogs(), "closing the dialog")

    return placed


def _results_pane_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    build: Build,
    pid: int,
    sheet: Path,
    newer: Path,
) -> None:
    """What a results pane does when its file is replaced and when it is closed.

    ``sheet`` is open with the results beside it open in a pane, opened from
    it. ``newer`` are another run's, in double precision where those are in
    single, which is how the two are told apart.
    """
    frame = LtspiceFrame(desktop.windows)
    plot = sheet.with_suffix(".raw")

    def held() -> list[str]:
        """What the results pane in front holds: how many points, in which precision."""
        info = session.call("get_raw_info")
        return [str(info["n_points"]), str(info["precision"])]

    def closes() -> list[bool]:
        """Tell the pane to close: whether it has gone, and whether nothing was asked."""
        pane = frame.pane(pid, plot.name)
        assert pane is not None
        frame.close(pane)
        _until(
            lambda: not frame.is_open(pane) or _dialogs(desktop, pid), "closing the results pane"
        )
        return [not frame.is_open(pane), not _dialogs(desktop, pid)]

    recording.call(session, "put the results in front", "bring_to_front", path=str(plot))
    read_first = held()
    shutil.copyfile(newer, plot)
    recording.fact(
        "a results pane goes on holding what it read when its file is replaced",
        held() == read_first,
    )
    recording.fact(
        "a results pane told to close is closed, and LTspice asks nothing", all(closes())
    )
    recording.fact("the sheet it was opened from stays open", sheet.name in frame.panes(pid))
    recording.call(session, "put the sheet in front", "bring_to_front", path=str(sheet))
    frame.send(pid, VISIBLE_TRACES)
    _until(lambda: frame.pane(pid, plot.name), "opening the results again")
    recording.call(session, "put the results in front", "bring_to_front", path=str(plot))
    recording.fact(
        "the precision of the results the pane held, and of those it holds once opened again",
        [read_first[1], held()[1]],
    )

    add_trace_by_hand(
        _until(lambda: frame.pane(pid, plot.name), "finding the results pane"),
        lambda: desktop.windows(pid),
        build.exe,
        "V(out)",
        functools.partial(_until, doing="adding a trace by hand"),
    )
    recording.fact(
        "with a trace added by hand it closes the same, and saves no plot settings",
        [*closes(), plot.with_suffix(".plt").exists()],
    )


def _results_alone_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    build: Build,
    pid: int,
    open_sheet: Path,
    results: Path,
) -> None:
    """What results opened on their own do: when they read the plot settings
    beside them, and which of two panes of one title is found first.

    ``results`` are a run's, copied twice under one name into two folders,
    which is how the results of two runs of one deck stand. ``open_sheet`` is
    a sheet the window has open with no plot of its own.
    """
    frame = LtspiceFrame(desktop.windows)
    one, other = (open_sheet.parent / "runs" / run / "run.raw" for run in ("one", "other"))
    for copy in (one, other):
        copy.parent.mkdir(parents=True)
        shutil.copyfile(results, copy)
    settings = plot_settings.plot_settings_path(one)
    transient = plot_settings.SECTION_NAMES["tran"]

    def name(trace: str) -> None:
        """Write plot settings naming ``trace`` beside the results, as the server does."""
        settings.unlink(missing_ok=True)
        if plot_settings.write_beside(one, transient, [[trace]]) is not None:
            raise RecorderError("the plot settings were not written")

    def drawn() -> list[list[str]]:
        pane = _until(lambda: frame.pane(pid, one.name), "finding the results pane")
        return drawn_traces(
            pane, build.exe, one, functools.partial(_until, doing="saving plot settings")
        )

    def in_front() -> str:
        """The folder of the results the window has in front."""
        return Path(session.results_in_front() or "").parent.name

    recording.call(session, "put a sheet in front", "bring_to_front", path=str(open_sheet))
    recording.call(
        session, "put results that are not open in front", "bring_to_front", path=str(one)
    )
    recording.call(session, "the results in front, with a sheet in front", "get_raw_info")
    name("I(R1)")
    recording.call(session, "open results on their own", "get_raw_info", path=str(one))
    recording.call(session, "put them in front", "bring_to_front", path=str(one))
    recording.call(session, "the results in front", "get_raw_info")
    recording.fact(
        "results opened on their own draw the traces the plot settings beside them name", drawn()
    )
    name("V(out)")
    session.show_results(str(one))
    recording.fact("asked for again while open, they draw what they drew", drawn())
    pane = frame.pane(pid, one.name)
    assert pane is not None
    _close_and_wait(frame, pane, "closing results opened on their own")
    recording.fact("closed, they are not in front any more", in_front() != one.parent.name)
    session.show_results(str(one))
    recording.fact("closed and opened again, they draw what the settings name now", drawn())

    session.call("get_raw_info", path=str(other))
    _until(lambda: len(frame.panes_titled(pid, one.name)) == 2, "opening a second run's results")
    found: list[tuple[str, int | None]] = []
    for run in (one, other, one):
        session.bring_to_front(str(run))
        _until(lambda: in_front() == run.parent.name, "putting results in front")  # noqa: B023
        found.append((in_front(), frame.pane(pid, one.name)))
    recording.fact(
        "the results put in front, of two of one name", [folder for folder, _pane in found]
    )
    recording.fact(
        "of two results panes of one title, the first found is the one in front",
        found[0][1] == found[2][1] != found[1][1],
    )
    in_front_now = frame.pane(pid, one.name)
    assert in_front_now is not None
    _close_and_wait(frame, in_front_now, "closing the results in front")
    session.bring_to_front(str(one))
    recording.fact("with that one closed, the results left open are the other run's", in_front())
    _close_all(frame, pid, one.name)


def _box_words(desktop: HiddenDesktop, pid: int) -> list[list[str]]:
    """What each box ``pid`` has up says, and the buttons it offers."""
    return [
        [window_text(part) for part in child_windows(box) if window_text(part)]
        for box in _dialogs(desktop, pid)
    ]


def _sheet_close_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    scrub: _Scrub,
    pid: int,
    work: Path,
    results: Path,
) -> None:
    """What a sheet told to close does: one nobody changed, and one the window was handed.

    The sheet is opened with no results beside it, and ``results``, a run's,
    are put there afterwards, which is how a sheet comes to know of none.
    """
    frame = LtspiceFrame(desktop.windows)
    sheet = work / "closing.asc"
    shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
    on_disk = sheet.read_bytes()
    plot = sheet.with_suffix(".raw")

    def in_front() -> int:
        session.bring_to_front(str(sheet))
        return _until(lambda: frame.pane(pid, sheet.name), "finding the sheet's pane")

    def told_to_close() -> int:
        in_front()
        return _told_to_close(frame, pid, sheet)

    def asked() -> SaveQuestion:
        question = frame.save_question(pid)
        if question is None:
            raise RecorderError(f"LTspice closed {sheet.name} and asked nothing")
        return question

    def opened_from_the_sheet() -> bool:
        in_front()
        frame.send(pid, VISIBLE_TRACES)
        _until(lambda: frame.pane(pid, plot.name), "opening the results from the sheet")
        return True

    recording.call(
        session, "open a sheet with no results beside it", "open_design", path=str(sheet)
    )
    shutil.copyfile(results, plot)
    recording.fact("the frame takes input while LTspice asks nothing", frame.takes_input(pid))
    pane = told_to_close()
    recording.fact(
        "a sheet nobody changed, told to close, is closed, and LTspice asks nothing",
        [not frame.is_open(pane), frame.save_question(pid) is None],
    )
    session.open_design(str(sheet))
    recording.fact(
        "opened again, it opens the results put beside it while it was open",
        opened_from_the_sheet(),
    )
    pane = told_to_close()
    _until(lambda: frame.pane(pid, plot.name) is None, "closing the plot with its sheet")
    recording.fact(
        "the plot opened from a sheet closes with it",
        [not frame.is_open(pane), frame.pane(pid, plot.name) is None],
    )

    session.open_design(str(sheet))
    held = session.design_text(str(sheet))
    changed = held.replace("SYMATTR Value 1k", "SYMATTR Value 2k")
    recording.call(
        session,
        "hand the window a changed sheet",
        "set_design_content",
        path=str(sheet),
        text=changed,
    )
    recording.call(
        session, "hand it back what it held", "set_design_content", path=str(sheet), text=held
    )
    recording.fact(
        "it then reads as its file does",
        same_content(on_disk, session.design_text(str(sheet))),
    )
    pane = told_to_close()
    question = asked()
    recording.fact(
        "a sheet the window was handed is asked about before it closes, in these words",
        [[scrub.text(words) for words in box] for box in _box_words(desktop, pid)],
    )
    recording.fact("the document the question names is the sheet", Path(question.path) == sheet)
    recording.fact("the frame takes input while LTspice asks that", frame.takes_input(pid))
    recording.call(
        session, "the window's copy, while LTspice asks", "get_design_content", path=str(sheet)
    )
    frame.answer(question, discard=False)
    _until(lambda: not frame.is_open(question.box), "taking Cancel for an answer")
    recording.fact(
        "answered Cancel, the sheet stays open, holds what it held, and the frame takes input",
        [frame.is_open(pane), session.design_text(str(sheet)) == held, frame.takes_input(pid)],
    )
    pane = told_to_close()
    question = asked()
    frame.answer(question, discard=True)
    _until(lambda: not frame.is_open(pane), "taking No for an answer")
    recording.fact(
        "answered No, the sheet closes and its file is as it was",
        [not frame.is_open(question.box), sheet.read_bytes() == on_disk],
    )

    elsewhere = work / "elsewhere" / sheet.name
    elsewhere.parent.mkdir()
    shutil.copyfile(sheet, elsewhere)
    session.open_design(str(sheet))
    session.open_design(str(elsewhere))
    found: list[int | None] = []
    for each in (sheet, elsewhere, sheet):
        session.bring_to_front(str(each))
        _until(
            lambda: Path(session.active_design() or "") == each,  # noqa: B023
            "putting a sheet in front",
        )
        found.append(frame.pane(pid, sheet.name))
    recording.fact(
        "of two sheets of one title, the first pane found is the one in front",
        found[0] == found[2] != found[1],
    )
    _close_all(frame, pid, sheet.name)


def _with_results(circuit: Path, results: Path) -> None:
    """Put a copy of ``results`` beside ``circuit`` as its own, with plot
    settings naming one trace that clicks will not have drawn, whatever they
    land on first."""
    plot = circuit.with_suffix(".raw")
    shutil.copyfile(results, plot)
    plot_settings.plot_settings_path(plot).unlink(missing_ok=True)
    transient = plot_settings.SECTION_NAMES["tran"]
    if plot_settings.write_beside(plot, transient, [["I(R1)"]]) is not None:
        raise RecorderError("the plot settings were not written")


def _drawn_beside(
    session: BridgeSession, frame: LtspiceFrame, build: Build, pid: int, circuit: Path
) -> list[list[str]]:
    """The traces the open plot of the results beside ``circuit`` draws."""
    plot = circuit.with_suffix(".raw")
    session.bring_to_front(str(plot))
    pane = _until(lambda: frame.pane(pid, plot.name), "finding the plot")
    return drawn_traces(
        pane, build.exe, plot, functools.partial(_until, doing="saving plot settings")
    )


def _follows_clicks(
    session: BridgeSession, frame: LtspiceFrame, build: Build, pid: int, circuit: Path
) -> bool:
    """Whether the plot of the results beside ``circuit`` changes when the circuit is clicked."""
    before = _drawn_beside(session, frame, build, pid, circuit)
    session.bring_to_front(str(circuit))
    pane = _until(lambda: frame.pane(pid, circuit.name), "finding the circuit")
    (view,) = child_windows(pane)[:1]
    click_all_over(view)
    return _drawn_beside(session, frame, build, pid, circuit) != before


def _tie_and_menu_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    build: Build,
    pid: int,
    work: Path,
    results: Path,
) -> None:
    """Which plots are tied to their sheet, and what the sheet menu's Visible
    Traces item says of a sheet's results.

    A plot is tied when a click on its sheet plots what it lands on: the
    sheet is clicked all over, and the traces the plot draws read before and
    after. Each sheet is a copy of one input with ``results``, a run of it,
    beside it, named for the state it is in.
    """
    frame = LtspiceFrame(desktop.windows)
    sheets = {name: work / f"tie_{name}.asc" for name in ("none", "late", "known", "alone")}

    with_results = functools.partial(_with_results, results=results)
    follows_clicks = functools.partial(_follows_clicks, session, frame, build, pid)

    def enabled(sheet: Path) -> bool | None:
        session.bring_to_front(str(sheet))
        return frame.command_enabled(pid, VISIBLE_TRACES)

    for sheet in sheets.values():
        shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
    with_results(sheets["known"])
    for sheet in sheets.values():
        session.open_design(str(sheet))
    with_results(sheets["late"])
    with_results(sheets["alone"])
    states = [enabled(sheets[name]) for name in ("none", "late", "known")]
    session.bring_to_front(str(sheets["known"]))
    frame.send(pid, VISIBLE_TRACES)
    _until(lambda: frame.pane(pid, sheets["known"].with_suffix(".raw").name), "opening the plot")
    recording.fact(
        "Visible Traces is enabled for a sheet with no results, one with results put "
        "beside it after it was opened, one with results beside it when it was opened, "
        "and that one with its plot open",
        [*states, enabled(sheets["known"])],
    )
    recording.fact(
        "a plot opened by its sheet's Visible Traces plots what a click on the sheet lands on",
        follows_clicks(sheets["known"]),
    )

    session.show_results(str(sheets["alone"].with_suffix(".raw")))
    recording.fact(
        "a plot of results opened by their own path does, for a sheet that knows of none",
        follows_clicks(sheets["alone"]),
    )
    for each in ("late", "known"):
        for pane in frame.panes_titled(pid, sheets[each].with_suffix(".raw").name):
            frame.close(pane)
    _until(
        lambda: not frame.panes_titled(pid, sheets["known"].with_suffix(".raw").name),
        "closing the plot opened by the command",
    )
    asked_about = [
        Path(str(session.call("get_raw_info", path=str(sheets[each])).get("path"))).name
        for each in ("late", "known")
    ]
    recording.fact(
        "asked about a sheet by its path, the bridge opens the results beside it", asked_about
    )
    recording.fact(
        "that plot does, for a sheet that knows of none and for one that knows of its results",
        [follows_clicks(sheets["late"]), follows_clicks(sheets["known"])],
    )


def _beside_a_circuit_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    build: Build,
    pid: int,
    work: Path,
    results: Path,
) -> None:
    """What Visible Traces does with results beside a netlist, and with an
    operating point or a frequency response another run left beside a circuit.

    Each netlist is a copy of the one the run that wrote ``results`` left, and
    each sheet a copy of the input it ran, named for the state it is in. What
    the command opened is told by the panes that were not there before it, and
    not by their titles: a plot opened from a netlist has the netlist's own.
    The panes are looked at a few seconds after the command was sent, because
    a command that opens nothing says nothing.
    """
    frame = LtspiceFrame(desktop.windows)
    of_kind = {".asc": INPUTS / f"{EDITED}.asc", ".net": results.with_suffix(".net")}
    recorded = ltspice_recorder.FIXTURES / build.label / "raw"
    another_runs = {
        ".op.raw": recorded / "layout_grid_step_temp_op_raw.op.raw",
        ".fra_1.raw": recorded / "fra.fra_1.raw",
    }

    def circuit(state: str, kind: str) -> Path:
        copy = work / f"beside_{state}{kind}"
        shutil.copyfile(of_kind[kind], copy)
        return copy

    def panes() -> dict[int, str]:
        """Every pane of this function's own documents, and its title."""
        titles = [title for title in frame.panes(pid) if title.startswith("beside_")]
        return {pane: title for title in titles for pane in frame.panes_titled(pid, title)}

    def close_all() -> None:
        for pane in panes():
            if frame.is_open(pane):
                _close_and_wait(frame, pane, "closing a pane")

    def enabled(path: Path) -> bool | None:
        session.bring_to_front(str(path))
        return frame.command_enabled(pid, VISIBLE_TRACES)

    def sent(path: Path) -> tuple[dict[int, str], list[str]]:
        """The panes and the boxes the command brought up with ``path`` in
        front; a box is cancelled again."""
        before = panes()
        session.bring_to_front(str(path))
        frame.send(pid, VISIBLE_TRACES)
        time.sleep(3.0)  # timing: nothing is waited for; nothing at all may come
        boxes = _dialogs(desktop, pid)
        titles = [window_text(box) for box in boxes]
        opened = {pane: title for pane, title in panes().items() if pane not in before}
        for box in boxes:
            post_command(box, _IDCANCEL)
        _until(lambda: not _dialogs(desktop, pid), "closing a box")
        return opened, titles

    def drawn(plot: int, netlist: Path) -> list[list[str]]:
        until = functools.partial(_until, doing="saving plot settings")
        return drawn_traces(plot, build.exe, netlist.with_suffix(".raw"), until)

    def click(netlist: int) -> None:
        (view,) = child_windows(netlist)[:1]
        click_all_over(view)

    none, late, known, alone = (
        circuit(state, ".net") for state in ("none", "late", "known", "alone")
    )
    _with_results(known, results)
    for netlist in (none, late, known, alone):
        session.open_design(str(netlist))
    text_of = {title: pane for pane, title in panes().items()}
    _with_results(late, results)
    _with_results(alone, results)
    recording.fact(
        "Visible Traces is enabled for a netlist with no results, one with results put "
        "beside it after it was opened, and one with results beside it when it was opened",
        [enabled(netlist) for netlist in (none, late, known)],
    )
    answers = [sent(netlist) for netlist in (none, late, known)]
    recording.fact(
        "the title of each pane the command opens for each of those three, and of each box",
        [[sorted(opened.values()), boxes] for opened, boxes in answers],
    )
    (plot,) = answers[-1][0]
    recording.fact(
        "the plot opened from the netlist draws the traces the plot settings beside the "
        "results name",
        before := drawn(plot, known),
    )
    again, boxes = sent(known)
    recording.fact(
        "with it open, the title of each pane the same command opens, and of each box",
        [sorted(again.values()), boxes],
    )
    click(text_of[known.name])
    recording.fact(
        "the plot opened from the netlist plots what a click on the netlist lands on",
        drawn(plot, known) != before,
    )
    frame.close(plot)
    _until(lambda: not frame.is_open(plot) or _dialogs(desktop, pid), "closing the plot")
    recording.fact(
        "that plot told to close is closed, nothing is asked, and the netlist stays open",
        [
            not frame.is_open(plot),
            not _dialogs(desktop, pid),
            frame.is_open(text_of[known.name]),
        ],
    )
    session.show_results(str(alone.with_suffix(".raw")))
    (plot,) = [pane for pane, title in panes().items() if title == f"{alone.stem}.raw"]
    recording.fact(
        "a plot of results opened by their own path, beside a netlist, draws the traces the "
        "plot settings beside them name",
        before := drawn(plot, alone),
    )
    click(text_of[alone.name])
    recording.fact(
        "that plot plots what a click on the netlist lands on", drawn(plot, alone) != before
    )
    close_all()

    for kind, called in ((".asc", "a sheet"), (".net", "a netlist")):
        for suffix, left in another_runs.items():
            only, both = (
                circuit(f"{suffix.split('.')[1]}_{state}", kind) for state in ("only", "both")
            )
            for path in (only, both):
                shutil.copyfile(left, path.with_name(path.stem + suffix))
            shutil.copyfile(results, both.with_suffix(".raw"))
            for path in (only, both):
                session.open_design(str(path))
            recording.fact(
                f"Visible Traces is enabled for {called} opened with only another run's "
                f"{suffix} beside it, and for one with a .raw beside that",
                [enabled(only), enabled(both)],
            )
            answers = [sent(path) for path in (only, both)]
            recording.fact(
                f"the title of each pane the command opens for each, with another run's "
                f"{suffix} beside {called}, and of each box",
                [[sorted(opened.values()), boxes] for opened, boxes in answers],
            )
            close_all()
            for path in work.glob(f"{only.stem[:-5]}_*"):
                path.unlink()


def _save_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    scrub: _Scrub,
    pid: int,
    work: Path,
) -> None:
    """What the sheet menu's Save does to a sheet the bridge handed new text,
    and to one whose file is write-protected.

    The sheet is a copy of the input an older build wrote, so the record also
    shows how LTspice writes such a sheet back.
    """
    frame = LtspiceFrame(desktop.windows)
    sheet = work / "saving.asc"
    shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
    on_disk = sheet.read_bytes()
    recording.call(session, "open a sheet to save", "open_design", path=str(sheet))
    changed = session.design_text(str(sheet)).replace("SYMATTR Value 1k", "SYMATTR Value 4.7k")
    recording.call(
        session,
        "hand the window a changed sheet to save",
        "set_design_content",
        path=str(sheet),
        text=changed,
    )
    session.bring_to_front(str(sheet))
    frame.send(pid, SAVE)
    _until(
        lambda: same_content(sheet.read_bytes(), changed) or not frame.takes_input(pid),
        "saving the sheet or asking something",
    )
    saved = sheet.read_bytes()
    recording.fact(
        "Save writes the window's copy to the file, the first line as LTspice 26 writes it",
        [
            saved != on_disk and same_content(saved, changed),
            saved.splitlines()[0].decode("ascii", "replace"),
        ],
    )
    recording.fact(
        "Save asks nothing on the way", frame.takes_input(pid) and not frame.box_words(pid)
    )
    pane = _told_to_close(frame, pid, sheet)
    recording.fact(
        "saved, it closes without a question",
        [not frame.is_open(pane), frame.save_question(pid) is None],
    )

    locked = work / "locked.asc"
    shutil.copyfile(INPUTS / f"{EDITED}.asc", locked)
    session.open_design(str(locked))
    changed = session.design_text(str(locked)).replace("SYMATTR Value 1k", "SYMATTR Value 4.7k")
    session.replace_design_text(str(locked), changed)
    on_disk = locked.read_bytes()
    os.chmod(locked, stat.S_IREAD)
    try:
        session.bring_to_front(str(locked))
        frame.send(pid, SAVE)
        _until(
            lambda: not frame.takes_input(pid) or locked.read_bytes() != on_disk,
            "saving a write-protected sheet or saying why not",
        )
        recording.fact(
            "Save of a write-protected sheet leaves the file as it was, takes no input "
            "and shows a box with these words",
            [
                locked.read_bytes() == on_disk,
                frame.takes_input(pid),
                [scrub.text(words) for words in frame.box_words(pid)],
            ],
        )
        frame.dismiss_boxes(pid)
        # The frame takes input again before the box it answered is gone.
        _until(lambda: frame.takes_input(pid) and not frame.box_words(pid), "closing the box")
        recording.fact(
            "Cancel closes that box, and the window still holds its copy",
            [not frame.box_words(pid), session.design_text(str(locked)) == changed],
        )
    finally:
        os.chmod(locked, stat.S_IREAD | stat.S_IWRITE)


def _discard_facts(
    recording: _Recording, session: BridgeSession, desktop: HiddenDesktop, pid: int, work: Path
) -> None:
    """What closing a sheet whose window copy differs from the file does when
    LTspice's question is answered No, and what the window holds once the
    sheet is opened again."""
    frame = LtspiceFrame(desktop.windows)
    sheet = work / "discarding.asc"
    shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
    on_disk = sheet.read_bytes()
    session.open_design(str(sheet))
    changed = session.design_text(str(sheet)).replace("SYMATTR Value 1k", "SYMATTR Value 4.7k")
    session.replace_design_text(str(sheet), changed)
    session.bring_to_front(str(sheet))
    pane = _told_to_close(frame, pid, sheet)
    question = frame.save_question(pid)
    recording.fact(
        "a sheet whose window copy differs from the file is asked about before it closes",
        question is not None and Path(question.path) == sheet,
    )
    if question is not None:
        frame.answer(question, discard=True)
    _until(lambda: not frame.is_open(pane), "taking No for an answer")
    recording.fact(
        "answered No, it closes and its file is as it was",
        [not frame.is_open(pane), sheet.read_bytes() == on_disk],
    )
    session.open_design(str(sheet))
    recording.fact(
        "opened again, the window holds the file",
        same_content(on_disk, session.design_text(str(sheet))),
    )


def _two_windows_facts(
    recording: _Recording,
    session: BridgeSession,
    desktop: HiddenDesktop,
    command: Sequence[str],
    exe: Path,
    ini: Path,
    pid: int,
    work: Path,
) -> None:
    """What a second LTspice started with a sheet the first has open does: it
    is a window of its own, with a copy of its own that a Save in the other
    leaves as it is. The session ends attached to ``pid`` again."""
    frame = LtspiceFrame(desktop.windows)
    sheet = work / "twice.asc"
    shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
    session.open_design(str(sheet))

    def held(window: int) -> str:
        session.attach(window)
        return session.design_text(str(sheet))

    def has_it(window: int) -> bool:
        session.attach(window)
        return any(Path(spelled) == sheet for spelled in session.open_designs())

    with desktop.start([str(exe), str(sheet), "-ini", str(ini)]) as second:
        wait_for_window(command, desktop, second.pid, sheet)
        windows = sorted(each.pid for each in session.instances() if each.mode == "gui")
        recording.fact(
            "a second LTspice started with a sheet the first has open is a window of "
            "its own, and both have the sheet open",
            [windows == sorted([pid, second.pid]), has_it(pid), has_it(second.pid)],
        )
        copies = {
            window: held(window).replace("SYMATTR Value 1k", f"SYMATTR Value {value}")
            for window, value in ((pid, "4.7k"), (second.pid, "2.2k"))
        }
        for window, copy in copies.items():
            session.attach(window)
            session.replace_design_text(str(sheet), copy)
        recording.fact(
            "each window holds the copy it was handed",
            [held(window) == copy for window, copy in copies.items()],
        )
        session.attach(second.pid)
        session.bring_to_front(str(sheet))
        frame.send(second.pid, SAVE)
        _until(
            lambda: (
                same_content(sheet.read_bytes(), copies[second.pid])
                or not frame.takes_input(second.pid)
            ),
            "saving the sheet from the second window",
        )
        recording.fact(
            "Save in the second writes its copy to the file, and the first still holds its own",
            [
                same_content(sheet.read_bytes(), copies[second.pid]),
                held(pid) == copies[pid],
            ],
        )
    _forget(second.pid)
    recording.call(session, "attach to the first window again", "attach", pid=pid)


#: How often a thing about a leaving bridge is looked at, and how many pairs of
#: bridges are then let go one after the other with no pause.
_LEAVES = 10
_PAIRS_IN_A_ROW = 30
#: A cap on one leave while it is timed, well above what the server allows a
#: bridge, so that a longer one is seen and not cut short.
_LEAVE_S = 30.0
#: How often an attempt is made again whose first bridge had gone too soon.
_ATTEMPTS = 5

#: A program that stands in for the server: it talks to a window, closes the
#: bridge's input and says which processes the two are, then ends or waits.
_STAND_IN_SERVER = """
import os, sys
import psutil
from ltspice_mcp.lib.ltspice_bridge import BridgeSession
then, window, sheet, *command = sys.argv[1:]
session = BridgeSession(command, timeout=60)
session.attach(int(window))
session.design_text(sheet)
bridge = psutil.Process(session._process.pid)
started = bridge.create_time()
session._let_go()
print(os.getpid(), bridge.pid, started, flush=True)
if then == "waits":
    sys.stdin.read()
"""


def _running(session: BridgeSession) -> bool:
    """Whether the bridge of ``session`` has not exited."""
    try:
        session._process.wait(timeout=0)
    except subprocess.TimeoutExpired:
        return True
    return False


def _forget(pid: int) -> None:
    """Remove the file an LTspice this recording ended leaves behind, whose
    port every bridge started later would try."""
    (_servers_directory() / f"{pid}.json").unlink(missing_ok=True)


def _only_window(command: Sequence[str], pid: int | None) -> None:
    """Stop where the bridge finds a window this recording did not start: it
    binds to one before anything is attached to."""
    with BridgeSession(command, timeout=_STARTED_S) as session:
        windows = {each.pid for each in session.instances() if each.mode == "gui"}
    if windows != ({pid} if pid is not None else set()):
        raise RecorderError("the bridge finds an LTspice window this recording did not start")


def _timed(what: str, seconds: Sequence[float]) -> None:
    """Print how long something took. Times vary, so none is recorded: they
    are written down in ``cases.toml``."""
    in_order = sorted(1000 * each for each in seconds)
    middle = in_order[len(in_order) // 2]
    print(f"  {what}: {in_order[0]:.0f} to {in_order[-1]:.0f} ms, median {middle:.0f} ms")


def _leaving_facts(
    recording: _Recording,
    command: Sequence[str],
    desktop: HiddenDesktop,
    build: Build,
    ini: Path,
    work: Path,
    results: Path,
) -> None:
    """What a bridge does once its input is closed, and what another bridge on
    the same window finds while it does it.

    The window is one of its own, so that no other bridge of the recording is
    attached to it. ``results`` is a run's results file.
    """
    _only_window(command, None)
    _leave_facts(recording, command, "with no LTspice running", lambda _session: None)
    sheet = work / "leaving.asc"
    shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
    window = desktop.start([str(build.exe), str(sheet), "-ini", str(ini)])
    try:
        wait_for_window(command, desktop, window.pid, sheet)
        leaving = _BesideALeavingBridge(recording, command, window.pid, sheet)
        leaving.record_how_each_exits()
        leaving.record_the_next_bridge()
        leaving.record_an_unsaved_change()
        leaving.record_many_in_a_row()
        leaving.record_forced_ends(lambda: window.poll() is None)
        leaving.record_the_server_ending()
        leaving.record_the_menu_command(LtspiceFrame(desktop.windows), work, results)
    finally:
        window.kill()
        window.wait(timeout=30)
        window.close()
        _forget(window.pid)


def _leave_facts(
    recording: _Recording,
    command: Sequence[str],
    when: str,
    after: Callable[[BridgeSession], object],
) -> None:
    """How a bridge exits once its input is closed, having done ``after``."""
    seconds: list[float] = []
    codes: set[int] = set()
    files = _servers_directory()
    before = set(files.glob("*"))
    same_files = True
    for _ in range(_LEAVES):
        session = BridgeSession(command, timeout=_STARTED_S)
        after(session)
        began = time.perf_counter()
        session._let_go()
        same_files &= set(files.glob("*")) == before
        with contextlib.suppress(subprocess.TimeoutExpired):
            codes.add(session._process.wait(timeout=_LEAVE_S))
        seconds.append(time.perf_counter() - began)
        session._see_out()
        same_files &= set(files.glob("*")) == before
    _timed(f"exit of a bridge let go {when}", seconds)
    recording.fact(
        f"let go {when}, a bridge exits by itself within the {_LEAVES_S:g} s the server allows it, "
        "with these exit codes, and neither adds nor removes a file that tells a bridge "
        "where an LTspice is",
        [max(seconds) < _LEAVES_S, sorted(codes), same_files],
    )


class _BesideALeavingBridge:
    """The facts about ``sheet``, open in the one window ``pid``, that need a
    bridge on its way out."""

    def __init__(
        self, recording: _Recording, command: Sequence[str], pid: int, sheet: Path
    ) -> None:
        self._recording = recording
        self._command = command
        self._pid = pid
        self._sheet = str(sheet)
        with self._bridge() as session:
            self._held = session.design_text(self._sheet)

    def _bridge(self) -> BridgeSession:
        """A bridge attached to the window."""
        session = BridgeSession(self._command, timeout=_STARTED_S)
        try:
            session.attach(self._pid)
        except BaseException:
            session.close()
            raise
        return session

    def _with(self, value: str) -> str:
        """The sheet with its resistor given ``value``."""
        changed = self._held.replace("SYMATTR Value 1k", f"SYMATTR Value {value}")
        assert changed != self._held
        return changed

    def _afresh(self) -> None:
        """The window holding the sheet as it was opened, and no other window there."""
        _only_window(self._command, self._pid)
        with self._bridge() as session:
            session.replace_design_text(self._sheet, self._held)

    def _overlapping(self, note: str, attempt: Callable[[], tuple[bool, list[bool]]]) -> None:
        """Record what ``attempt`` found, made again until it says that the
        first bridge was still running at the last answer of the next: an
        attempt it had already left shows nothing."""
        for _ in range(_ATTEMPTS):
            self._afresh()
            overlapped, found = attempt()
            if overlapped:
                self._recording.fact(note, found)
                return
        raise RecorderError(f"the first bridge was gone too soon, each time: {note}")

    def record_how_each_exits(self) -> None:
        def attached(session: BridgeSession) -> None:
            session.attach(self._pid)

        def read(session: BridgeSession) -> None:
            attached(session)
            session.design_text(self._sheet)

        values = iter(range(2, 2 + _LEAVES))

        def edited(session: BridgeSession) -> None:
            read(session)
            session.replace_design_text(self._sheet, self._with(f"{next(values)}k"))

        self._afresh()
        for when, after in (
            ("with a window open and not attached to it", lambda _session: None),
            ("after an attach", attached),
            ("after an attach and a read", read),
            ("after an attach, a read and an edit", edited),
        ):
            _leave_facts(self._recording, self._command, when, after)

    def record_the_next_bridge(self) -> None:
        def after_a_read() -> tuple[bool, list[bool]]:
            first = self._bridge()
            read = first.design_text(self._sheet)
            first._let_go()
            following = self._bridge()
            found = [following.design_text(self._sheet) == read]
            following.replace_design_text(self._sheet, self._with("2.2k"))
            found.append(following.design_text(self._sheet) == self._with("2.2k"))
            overlapped = _running(first)
            first._see_out()
            found.append(following.design_text(self._sheet) == self._with("2.2k"))
            following.close()
            return overlapped, found

        def after_an_edit() -> tuple[bool, list[bool]]:
            first = self._bridge()
            first.replace_design_text(self._sheet, self._with("3.3k"))
            first._let_go()
            following = self._bridge()
            found = [following.design_text(self._sheet) == self._with("3.3k")]
            overlapped = _running(first)
            first._see_out()
            found.append(following.design_text(self._sheet) == self._with("3.3k"))
            following.close()
            return overlapped, found

        self._overlapping(
            "while a bridge that read the sheet is leaving, the next one attaches and reads "
            "the same, its edit is taken, and once the first has gone it still answers and "
            "the window still holds the edit",
            after_a_read,
        )
        self._overlapping(
            "while a bridge that edited the sheet is leaving, the next one reads that edit, "
            "and the window still holds it once the first has gone",
            after_an_edit,
        )

    def record_an_unsaved_change(self) -> None:
        def changed_meanwhile() -> tuple[bool, list[bool]]:
            first = self._bridge()
            first.design_text(self._sheet)
            first._let_go()
            other = self._bridge()
            other.replace_design_text(self._sheet, self._with("5.6k"))
            following = self._bridge()
            found = [following.design_text(self._sheet) == self._with("5.6k")]
            overlapped = _running(first)
            for each in (first, other, following):
                each.close()
            return overlapped, found

        self._overlapping(
            "a change made in the window while a bridge is leaving is what the next one reads",
            changed_meanwhile,
        )

    def record_many_in_a_row(self) -> None:
        for pairs in (_LEAVES, _PAIRS_IN_A_ROW):
            self._afresh()
            sessions: list[BridgeSession] = []
            took: list[float] = []
            in_order = True
            most = 0
            holds = self._held
            for n in range(pairs):
                for hands_over in (False, True):
                    began = time.perf_counter()
                    session = self._bridge()
                    in_order &= session.design_text(self._sheet) == holds
                    if hands_over:
                        holds = self._with(f"{n + 2}k")
                        session.replace_design_text(self._sheet, holds)
                    took.append(time.perf_counter() - began)
                    session._let_go()
                    sessions.append(session)
                    most = max(most, sum(map(_running, sessions)))
            for session in sessions:
                session._see_out()
            with self._bridge() as session:
                in_order &= session.design_text(self._sheet) == holds
            _timed(f"start to last answer, {pairs} pairs, up to {most} bridges at once", took)
            self._recording.fact(
                f"of {pairs} pairs of bridges let go with no pause between them, each reads "
                "what the one before it left in the window",
                in_order,
            )

    def record_forced_ends(self, ltspice_runs: Callable[[], bool]) -> None:
        self._afresh()
        files = _servers_directory()
        before = set(files.glob("*"))
        reads: list[bool] = []
        holds = self._held
        for n in range(_LEAVES):
            for last in ("attach", "read", "edit"):
                session = self._bridge()
                if last != "attach":
                    reads.append(session.design_text(self._sheet) == holds)
                if last == "edit":
                    holds = self._with(f"{n + 2}k")
                    session.replace_design_text(self._sheet, holds)
                session._end()
                session.close()
            with self._bridge() as session:
                reads.append(session.design_text(self._sheet) == holds)
                holds = self._with(f"{n + 2}.5k")
                session.replace_design_text(self._sheet, holds)
        with self._bridge() as session:
            reads.append(session.design_text(self._sheet) == holds)
        self._recording.fact(
            "after bridges ended by force right after an attach, a read and an edit, the next "
            "one attaches and reads what the window was last handed, LTspice still runs, and "
            "no file that tells a bridge where an LTspice is came or went",
            [all(reads), ltspice_runs(), set(files.glob("*")) == before],
        )

    def record_the_server_ending(self) -> None:
        for then, how in (("ends", "exits"), ("waits", "is ended by force")):
            self._afresh()
            before = possible_windows()
            began, gone_after = 0.0, _LEAVE_S
            server = subprocess.Popen(
                [
                    *(sys.executable, "-c", _STAND_IN_SERVER, then),
                    *(str(self._pid), self._sheet, *self._command),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            with server:
                assert server.stdout is not None
                said = server.stdout.readline().split()
                if len(said) != 3:
                    raise RecorderError("the program standing in for the server said nothing")
                itself, bridge, started = int(said[0]), int(said[1]), float(said[2])
                began = time.perf_counter()
                if then == "waits":
                    # By its own id: a virtual environment's python.exe starts another.
                    psutil.Process(itself).kill()
                gone = False
                while not gone and time.perf_counter() - began < _LEAVE_S:
                    try:
                        gone = psutil.Process(bridge).create_time() != started
                    except psutil.NoSuchProcess:
                        gone = True
                gone_after = time.perf_counter() - began
            _timed(f"the bridge gone after its server {how}", [gone_after])
            with self._bridge() as session:
                answers = session.design_text(self._sheet) == self._held
            self._recording.fact(
                f"when a server {how} with its bridge leaving, the bridge ends too, no other "
                "LTspice is left, and the window takes the next attach",
                [gone, possible_windows() == before, answers],
            )

    def record_the_menu_command(self, frame: LtspiceFrame, work: Path, results: Path) -> None:
        sheet = work / "leaving_with_results.asc"
        plot = sheet.with_suffix(".raw")

        def at_once(session: BridgeSession) -> tuple[bool, list[bool]]:
            """Visible Traces for the sheet in front as the bridge is let go."""
            session.bring_to_front(str(sheet))
            session._let_go()
            enabled = frame.command_enabled(self._pid, VISIBLE_TRACES)
            frame.send(self._pid, VISIBLE_TRACES)
            overlapped = _running(session)
            deadline = time.monotonic() + _LEAVE_S
            while not (opened := bool(frame.panes_titled(self._pid, plot.name))):
                if time.monotonic() > deadline:
                    break
                time.sleep(0.02)  # timing: between two looks; what is waited for is the pane
            session._see_out()
            _close_all(frame, self._pid, plot.name)
            return overlapped, [enabled is True, opened]

        def knows_its_results() -> tuple[bool, list[bool]]:
            shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
            shutil.copyfile(results, plot)
            session = self._bridge()
            session.open_design(str(sheet))
            found = at_once(session)
            _close_all(frame, self._pid, sheet.name)
            return found

        def opened_again() -> tuple[bool, list[bool]]:
            shutil.copyfile(INPUTS / f"{EDITED}.asc", sheet)
            plot.unlink(missing_ok=True)
            session = self._bridge()
            session.open_design(str(sheet))
            shutil.copyfile(results, plot)
            session.bring_to_front(str(sheet))
            _told_to_close(frame, self._pid, sheet)
            session.open_design(str(sheet))
            found = at_once(session)
            _close_all(frame, self._pid, sheet.name)
            return found

        self._overlapping(
            "as the bridge that put a sheet in front is leaving, the sheet's Visible Traces "
            "is enabled and opens the results beside it",
            knows_its_results,
        )
        self._overlapping(
            "as the bridge that opened a closed sheet again is leaving, the sheet's Visible "
            "Traces is enabled and opens the results put beside it meanwhile",
            opened_again,
        )


#: A part of no symbol the inputs have beside them, as ``missing_symbol`` places it.
_UNFOUND = "nowhere_to_be_found"
#: How long an LTspice that was handed a sheet is watched before it is said to
#: still run.
_ALIVE_S = 5.0  # timing: that it still runs is only seen by watching
#: How long LTspice is given to write a file it was told to save, where it may
#: write none.
_WRITTEN_S = 5.0  # timing: that nothing is written is only seen by watching


#: How long the bridge is given for all that is asked of one such LTspice. It
#: goes on waiting for the answer of one that has ended.
_ASKED_S = 25.0  # timing: a bridge that never answers is what is recorded


def _only_started_here(started: Collection[int]) -> None:
    """Stop where an LTspice runs that this recording did not start: what
    follows ends LTspice on purpose, and must not do it to anyone's window."""
    if possible_windows() - set(started):
        raise RecorderError("an LTspice runs that this recording did not start; close it first")


class _ShownIncompletely:
    """What LTspice does with a sheet it shows only part of: one with several
    labels on one point, or with a part whose symbol it does not find.

    Being handed such a sheet can end LTspice, so each question is put to an
    LTspice of its own, attached to by the process id it was started with.
    Another one, with a sheet of its own, stays open beside them all.
    """

    def __init__(
        self,
        recording: _Recording,
        command: Sequence[str],
        desktop: HiddenDesktop,
        build: Build,
        ini: Path,
        work: Path,
    ) -> None:
        self._recording = recording
        self._command = command
        self._desktop = desktop
        self._exe = build.exe
        self._ini = ini
        self._work = work / "partly"
        self._scrub = _Scrub(work)
        self._frame = LtspiceFrame(desktop.windows)
        self._beside: set[int] = set()

    def record(self) -> None:
        _only_started_here(())
        with self._window(self._sheet("beside", self._with_r1())) as (_session, beside):
            self._beside = {beside.pid}
            for name in sorted(LOSES):
                self._saved(name)
                self._closed_and_opened(name)
            self._save_answered()
            self._symbol_put_beside_later()
            for name in ("two_labels_on_a_point", "labels_on_one_point"):
                self._handed_labels(name)
            self._handed_parts()
            self._recording.fact(
                "another LTspice on that desktop still runs after all of this",
                beside.poll() is None,
            )

    # -- the sheets ----------------------------------------------------------

    def _sheet(self, folder: str, text: str) -> Path:
        """``text`` as a sheet in a folder of its own, with the inputs' symbols beside it."""
        sheet = self._work / folder / "partly.asc"
        refuse_unread_settings(sheet, folder)
        sheet.parent.mkdir(parents=True)
        for symbol in input_symbols():
            shutil.copyfile(symbol, sheet.with_name(symbol.name))
        sheet.write_bytes(text.encode("cp1252"))
        return sheet

    @staticmethod
    def _input(name: str) -> str:
        return decode_spice_bytes((INPUTS / f"{name}.asc").read_bytes())

    def _with_r1(self, *parts: str) -> str:
        """The sheet of ``missing_symbol`` without the part LTspice does not
        find, and with one of each symbol of ``parts`` in its place."""
        kept = self._input("missing_symbol").split(f"SYMBOL {_UNFOUND}")[0]
        placed = (
            f"SYMBOL {name} {96 + 192 * n} 336 R0\nSYMATTR InstName X{n + 1}\n"
            for n, name in enumerate(parts)
        )
        return kept + "".join(placed)

    @contextlib.contextmanager
    def _window(self, sheet: Path) -> Iterator[tuple[BridgeSession, StartedProcess]]:
        """An LTspice of its own with ``sheet`` open, and a bridge attached to it.

        It is started on another sheet, and opens this one as the server has it
        open one: an LTspice started on a sheet with a symbol it does not find
        shows a box and offers no window to the bridge until that is answered.
        """
        _only_started_here(self._beside)
        first = sheet.with_name("first.asc")
        first.write_bytes(self._with_r1().encode("cp1252"))
        process = self._desktop.start([str(self._exe), str(first), "-ini", str(self._ini)])
        try:
            wait_for_window(self._command, self._desktop, process.pid, first)
            with BridgeSession(self._command, timeout=_ASKED_S) as session:
                session.attach(process.pid)
                session.open_design(str(sheet))
                yield session, process
        finally:
            process.kill()
            process.wait(timeout=30)
            process.close()
            _forget(process.pid)

    # -- what is asked -------------------------------------------------------

    def _state(self, process: StartedProcess) -> dict[str, Any]:
        """Whether LTspice still runs a while after what was done to it."""
        try:
            code = process.wait(timeout=_ALIVE_S)
        except subprocess.TimeoutExpired:
            boxes = _box_words(self._desktop, process.pid)
            return {
                "runs": True,
                **(
                    {"boxes": [[self._scrub.text(w) for w in box] for box in boxes]}
                    if boxes
                    else {}
                ),
            }
        return {"runs": False, "exit_code": code}

    def _save(
        self, session: BridgeSession, process: StartedProcess, sheet: Path
    ) -> dict[str, Any]:
        """Send the sheet its Save: whether the file was written, what it then
        lacks of what it held and has besides, and what LTspice asked."""
        before = sheet.read_bytes()
        stamp = sheet.stat().st_mtime_ns
        session.bring_to_front(str(sheet))
        self._frame.send(process.pid, SAVE)
        deadline = time.monotonic() + _WRITTEN_S
        while sheet.stat().st_mtime_ns == stamp and time.monotonic() < deadline:
            time.sleep(0.05)  # timing: between two looks; what is waited for is the write
        time.sleep(0.5)  # timing: for the write to end; the file says nothing of it
        return {
            "written": sheet.stat().st_mtime_ns != stamp,
            **_lines_changed(decode_spice_bytes(before), decode_spice_bytes(sheet.read_bytes())),
            **self._state(process),
        }

    def _saved(self, name: str) -> None:
        sheet = self._sheet(f"saved_{name}", self._input(name))
        with self._window(sheet) as (session, process):
            self._recording.fact(
                f"{name}, opened and saved with nothing changed",
                self._save(session, process, sheet),
            )
        sheet = self._sheet(f"changed_{name}", self._input(name))
        with self._window(sheet) as (session, process):
            held = session.design_text(str(sheet))
            session.replace_design_text(str(sheet), held + "TEXT 96 640 Left 2 ;a change\n")
            self._recording.fact(
                f"{name}, opened, given back its own copy with a comment more, and saved",
                self._save(session, process, sheet),
            )

    def _save_answered(self) -> None:
        """What each answer does to the question LTspice asks before it saves a
        sheet with a part whose symbol it did not find."""
        for button, answer in (("Cancel", _IDCANCEL), ("Yes", _IDYES)):
            sheet = self._sheet(f"answered_{button}", self._input("missing_symbol"))
            with self._window(sheet) as (session, process):
                asked = self._save(session, process, sheet)
                before = sheet.read_bytes()
                (box,) = _dialogs(self._desktop, process.pid)
                frame_on = takes_input(self._frame._frame(process.pid))
                post_command(box, answer)
                _until(lambda box=box: not self._frame.is_open(box), "taking the answer")
                time.sleep(1.0)  # timing: for a write, which may not come
                self._recording.fact(
                    f"missing_symbol, saved, and the question answered {button}",
                    {
                        "asked": bool(asked.get("boxes")),
                        "frame_on_while_asked": frame_on,
                        **_lines_changed(
                            decode_spice_bytes(before), decode_spice_bytes(sheet.read_bytes())
                        ),
                        **self._state(process),
                    },
                )

    def _closed_and_opened(self, name: str) -> None:
        sheet = self._sheet(f"again_{name}", self._input(name))
        with self._window(sheet) as (session, process):
            held = session.design_text(str(sheet))
            pane = _told_to_close(self._frame, process.pid, sheet)
            asked = self._frame.save_question(process.pid) is not None
            closed = not self._frame.is_open(pane)
            session.open_design(str(sheet))
            self._recording.fact(
                f"{name}, told to close and opened again",
                {
                    "closed": closed,
                    "asked": asked,
                    "same_copy": session.design_text(str(sheet)) == held,
                    "takes_input": self._frame.takes_input(process.pid),
                    **self._state(process),
                },
            )

    def _symbol_put_beside_later(self) -> None:
        sheet = self._sheet("later", self._input("missing_symbol"))
        with self._window(sheet) as (session, process):

            def shows_it() -> bool:
                return _UNFOUND in session.design_text(str(sheet))

            shown = [shows_it()]
            shutil.copyfile(INPUTS / "leg.asy", sheet.with_name(f"{_UNFOUND}.asy"))
            shown.append(shows_it())
            _told_to_close(self._frame, process.pid, sheet)
            session.open_design(str(sheet))
            shown.append(shows_it())
            self._recording.fact(
                "whether the window shows a part whose symbol was missing when the sheet was "
                "opened: then, with the symbol put beside the sheet, and closed and opened again",
                shown,
            )

    def _hand(
        self, session: BridgeSession, process: StartedProcess, sheet: Path, text: str
    ) -> dict[str, Any]:
        """Hand the window ``text``: what the bridge answered, whether LTspice
        still runs, and what the window then lacks of it and has besides."""
        try:
            reply = session.call("set_design_content", path=str(sheet), text=text)
        except BridgeError as error:
            said = (
                {"answered": False}
                if session._expired
                else {"error": self._scrub.text(str(error))}
            )
        else:
            said = {"reply": self._scrub(reply)}
        state = self._state(process)
        if not state["runs"]:
            # A bridge whose LTspice has gone turns to another one it finds.
            return {**said, **state}
        return {**said, **state, **_lines_changed(text, session.design_text(str(sheet)))}

    def _handed_labels(self, name: str) -> None:
        text = self._input(name)
        sheet = self._sheet(f"handed_{name}", text)
        changed = text + "TEXT 96 640 Left 2 ;a change\n"
        with self._window(sheet) as (session, process):
            handed = self._hand(session, process, sheet, changed)
            self._recording.fact(f"{name}, opened and handed its file with a comment more", handed)
            if handed["runs"]:
                sheet.write_bytes(changed.encode("cp1252"))
                self._recording.fact(
                    f"{name}, saved after that, over a file that holds what the window was handed",
                    self._save(session, process, sheet),
                )

    def _handed_parts(self) -> None:
        """Sheets with a part whose symbol LTspice may not find, by where the
        symbol was when the window was handed the sheet."""
        found = self._with_r1()
        unfound = self._with_r1(_UNFOUND)

        def put(sheet: Path, where: str = ".") -> None:
            folder = sheet.parent / where
            folder.mkdir(exist_ok=True)
            shutil.copyfile(INPUTS / "leg.asy", folder / f"{_UNFOUND}.asy")

        def take_away(sheet: Path) -> None:
            sheet.with_name(f"{_UNFOUND}.asy").unlink()

        def deleted_and_put_back(sheet: Path) -> None:
            take_away(sheet)
            put(sheet)

        def nothing(_sheet: Path) -> None: ...

        library = self._with_r1("res", "Misc\\\\battery")
        again = "handed that part again"
        cases: list[tuple[str, str, str, Callable[[Path], None], Callable[[Path], None]]] = [
            (
                f"open with a part whose symbol is nowhere, {again}",
                unfound,
                unfound,
                nothing,
                nothing,
            ),
            (
                "open without it, handed a part whose symbol is nowhere",
                found,
                unfound,
                nothing,
                nothing,
            ),
            (
                f"open with a part whose symbol was then deleted, {again}",
                *(unfound, unfound, put, take_away),
            ),
            (
                f"open with a part whose symbol was then deleted and put back, {again}",
                *(unfound, unfound, put, deleted_and_put_back),
            ),
            (
                "open without it, handed a part whose symbol is in a folder LTspice does not search",
                *(found, unfound, functools.partial(put, where="elsewhere"), nothing),
            ),
            (
                "open without it, handed a part whose symbol was beside the sheet all along",
                *(found, unfound, put, nothing),
            ),
            (
                "open without it, handed a part whose symbol was put beside the sheet since",
                *(found, unfound, nothing, put),
            ),
            (
                "open with a part whose symbol was nowhere and is beside the sheet since, "
                f"{again}",
                *(unfound, unfound, nothing, put),
            ),
            (
                "open without them, handed two parts of LTspice's own library, one in a folder of it",
                *(found, library, nothing, nothing),
            ),
        ]
        for n, (note, opened, handed, before, since) in enumerate(cases):
            sheet = self._sheet(f"parts_{n}", opened)
            before(sheet)
            with self._window(sheet) as (session, process):
                since(sheet)
                changed = handed.replace("SYMATTR Value 1k", "SYMATTR Value 2k")
                self._recording.fact(
                    f"a sheet {note}", self._hand(session, process, sheet, changed)
                )


def _lines_changed(before: str, after: str) -> dict[str, list[str]]:
    """The lines ``after`` lacks of ``before`` and those it has besides, but
    for the first line, a wire turned round, and the micro sign."""

    def lines(text: str) -> Counter[str]:
        return Counter(
            _wire_either_way(line).replace("\N{MICRO SIGN}", "u")
            for line in text.splitlines()
            if not line.startswith(("Version ", "SHEET "))
        )

    had, has = lines(before), lines(after)
    changed = {
        "lacks": sorted((had - has).elements()),
        "has_besides": sorted((has - had).elements()),
    }
    return {key: value for key, value in changed.items() if value}


def _wire_either_way(line: str) -> str:
    if not line.startswith("WIRE "):
        return line
    x1, y1, x2, y2 = line.split()[1:]
    return " ".join(["WIRE", *(word for end in sorted([(x1, y1), (x2, y2)]) for word in end)])


def reader_subjects() -> dict[str, list[str]]:
    """The results files LTspice's reader is asked about, by the build that wrote them.

    Every file with samples in a main recording's ``raw`` group: one of each
    layout the server reads.
    """
    subjects: dict[str, list[str]] = {}
    for label in ltspice_recorder.recorded_builds(ltspice_recorder.FIXTURES):
        directory = ltspice_recorder.FIXTURES / label / "raw"
        names = sorted(
            path.name.removesuffix(".raw")
            for path in directory.glob("*.raw")
            if path.stat().st_size
        )
        if names:
            subjects[label] = names
    return subjects


def reader_reply(build: str, written_by: str, name: str) -> dict[str, Any]:
    """What the reader of ``build`` said of the results file ``name`` that ``written_by`` wrote."""
    path = FIXTURES / build / READER / written_by / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _reader_replies(
    session: BridgeSession, frame: LtspiceFrame, pid: int, work: Path, scrub: _Scrub
) -> tuple[dict[str, bytes], dict[str, dict[str, str]]]:
    """What LTspice's own reader says of each results file in the main recordings.

    Each is copied with its log beside it, which is where the reader finds a
    stepped run's parameter values, and read whole. The pane a reading opens
    is closed after it: a window with a few hundred open opens no more
    ("Failed to create empty document"). Returns the files to record and the
    digest of each results file read.
    """
    files: dict[str, bytes] = {}
    digests: dict[str, dict[str, str]] = {}
    for label, names in reader_subjects().items():
        recorded = ltspice_recorder.FIXTURES / label / "raw"
        copies = work / "results" / label
        copies.mkdir(parents=True)
        for name in names:
            copy = copies / f"{name}.raw"
            shutil.copyfile(recorded / copy.name, copy)
            log = recorded / f"{name}.log"
            if log.is_file():
                shutil.copyfile(log, copies / log.name)
            try:
                info = session.call("get_raw_info", path=str(copy))
                said: dict[str, Any] = {
                    "info": info,
                    "read": session.call(
                        "read_raw_waveforms",
                        path=str(copy),
                        signals=info["signals"],
                        max_values=_READER_MAX_VALUES,
                    ),
                }
            except BridgeError as error:
                said = {"refused": scrub.text(str(error))}
            for pane in frame.panes_titled(pid, copy.name):
                _close_and_wait(frame, pane, "closing the results that were read")
            reply = json.dumps(scrub(said), separators=(",", ":"), ensure_ascii=False)
            files[f"{READER}/{label}/{name}.json"] = reply.encode("utf-8") + b"\n"
            digests.setdefault(label, {})[name] = sha256_bytes(copy.read_bytes())
    return files, digests


def _replies_recorded(
    directory: Path,
) -> tuple[dict[str, bytes], dict[str, dict[str, str]]]:
    """The reader's replies recorded in ``directory``, as ``_reader_replies`` gives them."""
    files = {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in (directory / READER).rglob("*.json")
    }
    return files, load_manifest(directory)["reader"]


def _lines_of(sheet: str, keyword: str) -> list[str]:
    return [line for line in sheet.splitlines() if line.startswith(f"{keyword} ")]


def _resistor_value(netlist: Path) -> str | None:
    """The value of R1 in the netlist a run in the window wrote beside its sheet.

    When the run is made the window holds ``2k`` and the file ``3k``, so this
    says which of the two LTspice simulated.
    """
    if not netlist.is_file():
        return None
    for line in decode_spice_bytes(netlist.read_bytes()).splitlines():
        words = line.split()
        if words and words[0] == "R1":
            return words[-1]
    return None


def _record(build: Build, out: Path, desktop: HiddenDesktop, *, keep_reader: bool) -> None:
    """The recording itself, with LTspice's window on ``desktop``."""
    command = bridge_command(build.exe)
    if command is None:
        raise RecorderError(f"{build.exe} has no bridge beside it")
    settings = build.settings_file
    assert settings is not None
    with tempfile.TemporaryDirectory(prefix="ltspice-bridge-rec-") as scratch:
        work = Path(scratch).resolve() / "sheets"
        work.mkdir()
        names = input_names()
        for name in names:
            shutil.copyfile(INPUTS / f"{name}.asc", work / f"{name}.asc")
        for symbol in input_symbols():
            shutil.copyfile(symbol, work / symbol.name)
        ini = work.parent / settings.name
        ini.write_bytes(neutral_settings(settings.read_bytes(), {}))
        scrub = _Scrub(work)
        recording = _Recording(scrub)
        sheets: dict[str, bytes] = {}
        first = work / f"{names[0]}.asc"
        refuse_unread_settings(first, names[0])

        _only_started_here(())
        _only_window(command, None)
        with BridgeSession(command) as session:
            recording.call(session, "no LTspice is running", "status")
            recording.call(
                session, "attach to a process that is not LTspice", "attach", pid=NOT_A_PROCESS
            )
            recording.call(
                session, "a request that needs LTspice, with none running", "list_open_designs"
            )

        ended = _started_with_no_document(recording, command, desktop, build, ini)
        _ended_ltspice_facts(recording, command, scrub, ended)
        _batch_run_facts(recording, command, desktop, build, ini, scrub, work)
        window = desktop.start([str(build.exe), str(first), "-ini", str(ini)])
        try:
            scrub.pid = window.pid
            scrub.port = wait_for_window(command, desktop, window.pid, first)
            with BridgeSession(command, timeout=_RECORDING_S) as session:
                recording.call(session, "one window is open", "status")
                recording.call(session, "attach to the window", "attach", pid=window.pid)
                recording.call(session, "attached", "status")
                for name in names[1:]:
                    recording.call(
                        session,
                        "open another sheet",
                        "open_design",
                        path=str(work / f"{name}.asc"),
                    )
                recording.call(session, "every sheet is open", "list_open_designs")
                recording.call(session, "the document in front", "get_active_design_path")
                recording.call(
                    session, "open a sheet that is already open", "open_design", path=str(first)
                )
                recording.call(session, "put it in front", "bring_to_front", path=str(first))
                recording.call(session, "the document in front now", "get_active_design_path")
                recording.call(
                    session,
                    "open a sheet that is not there",
                    "open_design",
                    path=str(work / "absent.asc"),
                )
                for name in names:
                    reply = recording.call(
                        session,
                        "the window's copy",
                        "get_design_content",
                        path=str(work / f"{name}.asc"),
                    )
                    sheets[f"sheets/{name}.asc"] = str(reply.get("text", "")).encode("utf-8")

                as_written = decode_spice_bytes((work / f"{TOOL_WRITTEN}.asc").read_bytes())
                recording.call(
                    session,
                    "hand the window a sheet as edit_schematic writes it",
                    "set_design_content",
                    path=str(work / f"{TOOL_WRITTEN}.asc"),
                    text=as_written,
                )
                handed = session.design_text(str(work / f"{TOOL_WRITTEN}.asc"))
                recording.fact(
                    "the window then holds each wire of it as it was handed",
                    _lines_of(handed, "WIRE") == _lines_of(as_written, "WIRE"),
                )
                # Between the two pins of R1, and on nothing.
                left_out = ["WIRE 96 96 96 192", "WIRE 640 640 640 640"]
                recording.call(
                    session,
                    "hand the window a sheet with wires LTspice leaves out of a file it opens",
                    "set_design_content",
                    path=str(work / f"{TOOL_WRITTEN}.asc"),
                    text=as_written + "".join(f"{wire}\n" for wire in left_out),
                )
                handed = session.design_text(str(work / f"{TOOL_WRITTEN}.asc"))
                recording.fact(
                    "of a wire straight between two pins of one part and one of no length, "
                    "the window then holds these",
                    [wire for wire in left_out if wire in _lines_of(handed, "WIRE")],
                )

                edited = work / f"{EDITED}.asc"
                on_disk = edited.read_bytes()
                held = sheets[f"sheets/{EDITED}.asc"].decode("utf-8")
                recording.call(
                    session,
                    "replace a sheet with the text it already holds",
                    "set_design_content",
                    path=str(edited),
                    text=held,
                )
                changed = held.replace("SYMATTR Value 1k", "SYMATTR Value 2k")
                recording.call(
                    session,
                    "replace a sheet with a changed one",
                    "set_design_content",
                    path=str(edited),
                    text=changed,
                )
                recording.fact(
                    "the window then reads back exactly what it was given",
                    session.design_text(str(edited)) == changed,
                )
                recording.fact("the file is as it was", edited.read_bytes() == on_disk)
                rewritten = on_disk.replace(b"SYMATTR Value 1k", b"SYMATTR Value 3k")
                edited.write_bytes(rewritten)
                recording.fact(
                    "after the file is rewritten the window still holds its own copy",
                    session.design_text(str(edited)) == changed,
                )
                recording.call(
                    session,
                    "a file no window has open",
                    "get_design_content",
                    path=str(work / "not_open.asc"),
                )
                recording.call(
                    session,
                    "replace a file no window has open",
                    "set_design_content",
                    path=str(work / "not_open.asc"),
                    text=held,
                )

                results = _run_in_window(session, recording, edited)
                recording.fact(
                    "a run in the window is of the window's copy and not of the file",
                    _resistor_value(edited.with_suffix(".net")),
                )
                recording.fact("the run did not write the sheet", edited.read_bytes() == rewritten)
                recording.fact(
                    "what the run left beside the sheet",
                    sorted(path.name[len(EDITED) :] for path in work.glob(f"{EDITED}.*")),
                )
                recording.call(session, "open a results file", "get_raw_info", path=str(results))
                recording.call(session, "put it in front", "bring_to_front", path=str(results))
                recording.fact(
                    "the results file is then the one LTspice has in front",
                    session.call("get_raw_info").get("path") == str(results),
                )
                recording.call(
                    session,
                    "a results file that is not there",
                    "get_raw_info",
                    path=str(work / "absent.raw"),
                )
                placed = _frame_facts(recording, session, desktop, window.pid, first, results)
                _results_pane_facts(
                    recording,
                    session,
                    desktop,
                    build,
                    window.pid,
                    placed,
                    newer=ltspice_recorder.FIXTURES / build.label / "raw" / "tran_double.raw",
                )
                _results_alone_facts(
                    recording, session, desktop, build, window.pid, first, results
                )
                _sheet_close_facts(recording, session, desktop, scrub, window.pid, work, results)
                _tie_and_menu_facts(recording, session, desktop, build, window.pid, work, results)
                _beside_a_circuit_facts(
                    recording, session, desktop, build, window.pid, work, results
                )
                _save_facts(recording, session, desktop, scrub, window.pid, work)
                _discard_facts(recording, session, desktop, window.pid, work)
                _two_windows_facts(
                    recording, session, desktop, command, build.exe, ini, window.pid, work
                )
                reader_files, results_read = (
                    _replies_recorded(out)
                    if keep_reader
                    else _reader_replies(
                        session, LtspiceFrame(desktop.windows), window.pid, work, scrub
                    )
                )

                window.kill()
                window.wait(timeout=30)
                recording.call(session, "the window has closed", "list_open_designs")
                recording.call(session, "the window has closed", "status")
                # This bridge has no LTspice of its own: one it had started
                # would be the one it is bound to.
                recording.fact(
                    "no LTspice was started in its place",
                    not session.call("status").get("current", {}).get("backendPid"),
                )
        finally:
            window.close()
            _forget(window.pid)
        _leaving_facts(recording, command, desktop, build, ini, work, results)
        _ShownIncompletely(recording, command, desktop, build, ini, work).record()

    conversation = (
        json.dumps(recording.steps, indent=1, ensure_ascii=False).encode("utf-8") + b"\n"
    )
    files = {CONVERSATION: conversation, **sheets, **reader_files}
    assert_private(files, private_strings())
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "build": {
            "label": build.label,
            "file_version": build.file_version,
            "generation": build.generation,
        },
        "bridge": {
            "size": Path(command[0]).stat().st_size,
            "sha256": sha256_bytes(Path(command[0]).read_bytes()),
        },
        "inputs": {name: sha256_bytes((INPUTS / f"{name}.asc").read_bytes()) for name in names},
        "symbols": {path.name: sha256_bytes(path.read_bytes()) for path in input_symbols()},
        "reference": reference_record(build),
        "sheet_commands": {
            label: menu_command(build.exe, label) for label in (VISIBLE_TRACES, SAVE)
        },
        # The results files the reader was handed, as the main recordings held them then.
        "reader": results_read,
        "files": {name: sha256_bytes(data) for name, data in sorted(files.items())},
    }
    if out.exists():
        shutil.rmtree(out)
    for name, data in files.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


def reference_record(build: Build) -> dict[str, Any] | None:
    """The reference documents ``build`` installs: their names and the keys of
    their front matter. The documents are the vendor's and are not recorded."""
    library = build.library_root
    directory = library.parent / "reference" if library is not None else None
    if directory is None or not directory.is_dir():
        return None
    keys: set[str] = set()
    names: list[str] = []
    for path in sorted(directory.iterdir(), key=lambda entry: entry.name.casefold()):
        if path.is_file():
            names.append(path.name)
            head = path.read_bytes().decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
            keys |= set(split_front_matter(head)[0])
    return {"directory": directory.name, "files": names, "front_matter": sorted(keys)}


def bridge_builds() -> list[Build]:
    """The installed builds that ship a bridge."""
    return [build for build in discover_builds() if bridge_command(build.exe) is not None]


def record(build: Build, out: Path, *, keep_reader: bool = False) -> None:
    """Record ``build`` into ``out``, its window on a desktop of its own. With
    ``keep_reader`` the reader is asked nothing, and its replies in ``out`` stay."""
    reason = unavailable_reason(build)
    if reason:
        raise RecorderError(reason)
    with HiddenDesktop(f"ltspice-bridge-recorder-{os.getpid()}") as desktop:
        if not desktop.available:
            raise RecorderError(
                "Windows gave no desktop to record on; not starting LTspice on this one"
            )
        _record(build, out, desktop, keep_reader=keep_reader)


def main() -> int:
    parser = argparse.ArgumentParser(description="Record what LTspice's MCP bridge does.")
    parser.add_argument(
        "--keep-reader",
        action="store_true",
        help="keep the recorded replies of LTspice's results reader, for a change to the rest",
    )
    keep_reader = parser.parse_args().keep_reader
    builds = bridge_builds()
    if not builds:
        print("No installed LTspice has ltspice-mcp-bridge.exe beside it (26.1 or later).")
        return 1
    for build in builds:
        record(build, FIXTURES / build.label, keep_reader=keep_reader)
        print(f"recorded {build.label} ({build.file_version}) into {FIXTURES / build.label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
