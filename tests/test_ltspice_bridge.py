"""The client for LTspice's own MCP bridge, and what it models about a window.

Everything LTspice-specific here is held to recordings of LTspice 26.1.1
(``tests/fixtures/ltspice_bridge_recorded``, made by
``tests/ltspice_bridge_recorder.py``): how a window's copy of a sheet differs
from the file it read, and what the bridge answers to each call the server
makes. The stand-in bridge the rest of the suite uses is replayed against the
same recording, so a test that passes against it passes for a recorded reason.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import psutil
import pytest

from ltspice_mcp.lib import hidden_desktop, ltspice_bridge, ltspice_window, windows_job
from ltspice_mcp.lib.encoding import decode_spice_bytes
from ltspice_mcp.lib.ltspice_bridge import (
    BRIDGE_NAME,
    LEAVING_THREAD,
    BridgeError,
    BridgeSession,
    Instance,
    Leaving,
    bridge_command,
)
from ltspice_mcp.lib.ltspice_window import (
    Difference,
    Earlier,
    LackedWire,
    NoWindow,
    OpenDesign,
    OpenSheet,
    OpenWindows,
    WindowsUnavailable,
    WindowUpdate,
    compare_content,
    content_difference,
    possible_windows,
    sheet_content,
)
from ltspice_mcp.lib.ltspice_windows import start_in_view
from ltspice_mcp.lib.symbol_library import SymbolLibrary
from ltspice_mcp.tools._base import lines_of
from tests._ltspice_window import (
    STARTED_PID,
    FakeStart,
    LeavingBridge,
    LeavingBridges,
    a_window,
    fake_command,
    lost_of,
    read_world,
    stand_in,
    write_world,
)
from tests.conftest import LIVENESS_S, wait_until
from tests.fake_ltspice_bridge import calls_of
from tests.ltspice_bridge_recorder import (
    FIXTURES,
    INPUTS,
    LOSES,
    NEUTRAL_DIR,
    NEUTRAL_PID,
    input_names,
    input_symbols,
    load_conversation,
    load_manifest,
    observed,
    recorded_builds,
    sha256_bytes,
)
from tests.test_hidden_desktop import own_desktop, windows_only

BUILDS = recorded_builds()
#: The symbols the recorded sheets place, found beside them as LTspice found them.
SYMBOLS = SymbolLibrary().for_sheet(INPUTS / "any.asc")
#: The calls the server makes. The recorder also runs a sheet in the window, which it never does.
SERVER_CALLS = {
    "status",
    "attach",
    "list_open_designs",
    "get_active_design_path",
    "get_design_content",
    "set_design_content",
    "get_raw_info",
    "bring_to_front",
    "open_design",
}

#: The lines of ``labels_on_one_point`` a window that opened it lacks: every
#: label of a point but the last in the file, and every port line there.
LOST_LABELS = [
    "FLAG 224 224 GND",
    "FLAG 224 352 both_ports",
    "FLAG 224 96 0",
    "FLAG 352 224 port_first",
    "FLAG 352 96 before_ground",
    "FLAG 480 224 plain_first",
    "FLAG 480 96 B",
    "FLAG 608 224 same_port",
    "FLAG 608 96 c",
    "FLAG 736 224 other_port",
    "FLAG 96 224 GND",
    "FLAG 96 352 again",
    "FLAG 96 352 between",
    "FLAG 96 512 pin_one",
    "FLAG 96 96 one",
    "FLAG 96 96 two",
    "IOPIN 224 352 In",
    "IOPIN 224 352 In",
    "IOPIN 352 224 In",
    "IOPIN 480 224 Out",
    "IOPIN 608 224 BiDir",
    "IOPIN 736 224 BiDir",
]
#: The lines of the part of ``missing_symbol`` whose symbol LTspice does not find,
#: with the attribute it drops as the symbol's own.
LOST_PART = [
    "SYMATTR InstName X1",
    "SYMATTR Value 1k",
    "SYMATTR Value sub",
    "SYMBOL nowhere_to_be_found 96 336 R0",
]


def recorded_sheet(build: str, name: str) -> str:
    return (FIXTURES / build / "sheets" / f"{name}.asc").read_text(encoding="utf-8")


def input_sheet(name: str) -> str:
    return decode_spice_bytes((INPUTS / f"{name}.asc").read_bytes())


# ---------------------------------------------------------------------------
# The recordings themselves
# ---------------------------------------------------------------------------


def test_a_build_with_a_bridge_is_recorded():
    assert BUILDS, "no bridge recording is committed"


@pytest.mark.parametrize("build", BUILDS)
class TestRecording:
    def test_every_recorded_file_is_present_and_unchanged(self, build: str):
        directory = FIXTURES / build
        manifest = load_manifest(directory)
        on_disk = {
            path.relative_to(directory).as_posix(): sha256_bytes(path.read_bytes())
            for path in directory.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        }
        assert on_disk == manifest["files"]

    def test_every_sheet_was_recorded_from_the_input_that_is_committed(self, build: str):
        manifest = load_manifest(FIXTURES / build)
        assert manifest["inputs"] == {
            name: sha256_bytes((INPUTS / f"{name}.asc").read_bytes()) for name in input_names()
        }
        assert manifest["symbols"] == {
            symbol.name: sha256_bytes(symbol.read_bytes()) for symbol in input_symbols()
        }

    def test_a_bridge_has_the_time_to_exit_that_was_recorded_as_enough(self, build: str):
        exits = [fact for fact in observed(build) if "a bridge exits by itself" in fact]
        allowed = f"within the {ltspice_bridge._LEAVES_S:g} s the server allows it"
        assert exits
        assert [fact for fact in exits if allowed not in fact] == []

    def test_what_the_recording_observed(self, build: str):
        """The facts the server relies on, as LTspice showed them."""
        assert observed(build) == {
            # What OpenWindows relies on when it starts LTspice.
            "an LTspice started with no document is offered to the bridge as a window": True,
            "it has no document open and none in front": [[], None],
            # What OpenWindows keeps from being taken for a window: the file
            # of one that was ended outlives it (the bridge lists it again
            # once another program has its process id; the conversation).
            "an LTspice that was ended leaves its file behind, and is not listed": True,
            # Nor is one running a deck in batch mode, as the server's runs do.
            "asked until the run ended, the bridge never listed it, and it left no file "
            "for the bridge": [True, True, True],
            "the window then reads back exactly what it was given": True,
            "the window then holds each wire of it as it was handed": True,
            # Opened from a file it holds neither (``LEFT_OUT_ON_OPENING`` and
            # the recorded ``wires`` and ``wires_and_pins``).
            "of a wire straight between two pins of one part and one of no length, "
            "the window then holds these": ["WIRE 96 96 96 192", "WIRE 640 640 640 640"],
            "the file is as it was": True,
            "after the file is rewritten the window still holds its own copy": True,
            # The window held 2k and the file 3k when the run was made.
            "a run in the window is of the window's copy and not of the file": "2k",
            "the run did not write the sheet": True,
            "what the run left beside the sheet": [".asc", ".log", ".net", ".op.raw", ".raw"],
            "the results file is then the one LTspice has in front": True,
            # What the window's frame shows and does (lib/ltspice_frame.py).
            "the frame has a pane titled for an open sheet, and none for results "
            "it has not opened": [True, False],
            "results put beside a sheet that was already open are not opened by its command": True,
            "results beside a sheet when it is opened are opened by its command": True,
            "it asks nothing on the way": True,
            "with those results open the same command asks which traces to show": (
                "Select Visible Waveforms"
            ),
            # What makes it safe to close a results pane to show a newer run.
            "a results pane goes on holding what it read when its file is replaced": True,
            "a results pane told to close is closed, and LTspice asks nothing": True,
            "the sheet it was opened from stays open": True,
            "the precision of the results the pane held, and of those it holds "
            "once opened again": ["single", "double"],
            # Closed, no dialog, and no .plt beside the sheet.
            "with a trace added by hand it closes the same, and saves no plot settings": [
                True,
                True,
                False,
            ],
            # Results opened on their own read the plot settings beside them
            # as they open and never again, so they too are closed and opened
            # to draw other traces.
            "results opened on their own draw the traces the plot settings beside them name": [
                ["I(R1)"]
            ],
            # The settings named V(out) by then.
            "asked for again while open, they draw what they drew": [["I(R1)"]],
            "closed, they are not in front any more": True,
            "closed and opened again, they draw what the settings name now": [["V(out)"]],
            # Two runs of one deck: the results of each are found by path.
            "the results put in front, of two of one name": ["one", "other", "one"],
            "of two results panes of one title, the first found is the one in front": True,
            "with that one closed, the results left open are the other run's": "other",
            # What makes it safe to close a sheet so that it looks for results again.
            "the frame takes input while LTspice asks nothing": True,
            "a sheet nobody changed, told to close, is closed, and LTspice asks nothing": [
                True,
                True,
            ],
            "opened again, it opens the results put beside it while it was open": True,
            "the plot opened from a sheet closes with it": [True, True],
            "it then reads as its file does": True,
            "a sheet the window was handed is asked about before it closes, in these words": [
                ["&Yes", "&No", "Cancel", f"Save changes to {NEUTRAL_DIR}\\closing.asc?"]
            ],
            "the document the question names is the sheet": True,
            "the frame takes input while LTspice asks that": False,
            "answered Cancel, the sheet stays open, holds what it held, and the frame "
            "takes input": [True, True, True],
            "answered No, the sheet closes and its file is as it was": [True, True],
            "of two sheets of one title, the first pane found is the one in front": True,
            # How the server tells whether an open sheet knows of results.
            "Visible Traces is enabled for a sheet with no results, one with results put "
            "beside it after it was opened, one with results beside it when it was opened, "
            "and that one with its plot open": [False, False, True, True],
            # Only the sheet's own command ties a plot to it: the bridge, asked
            # by either path, opens a plot that ignores clicks on the sheet.
            "a plot opened by its sheet's Visible Traces plots what a click on the sheet "
            "lands on": True,
            "a plot of results opened by their own path does, for a sheet that knows of none": (
                False
            ),
            "asked about a sheet by its path, the bridge opens the results beside it": [
                "tie_late.raw",
                "tie_known.raw",
            ],
            "that plot does, for a sheet that knows of none and for one that knows of its "
            "results": [False, False],
            # A netlist's results: the command opens them as a sheet's, the plot
            # titled as the netlist and not tied to it; and results of another
            # run under another ending are never opened by it.
            "Visible Traces is enabled for a netlist with no results, one with results put beside it after it was opened, and one with results beside it when it was opened": [
                False,
                False,
                True,
            ],
            "the title of each pane the command opens for each of those three, and of each box": [
                [[], []],
                [[], []],
                [["beside_known.net"], []],
            ],
            "the plot opened from the netlist draws the traces the plot settings beside the results name": [
                ["I(R1)"]
            ],
            "with it open, the title of each pane the same command opens, and of each box": [
                [],
                ["Select Visible Waveforms"],
            ],
            "the plot opened from the netlist plots what a click on the netlist lands on": False,
            "that plot told to close is closed, nothing is asked, and the netlist stays open": [
                True,
                True,
                True,
            ],
            "a plot of results opened by their own path, beside a netlist, draws the traces the plot settings beside them name": [
                ["I(R1)"]
            ],
            "that plot plots what a click on the netlist lands on": False,
            "Visible Traces is enabled for a sheet opened with only another run's .op.raw beside it, and for one with a .raw beside that": [
                False,
                True,
            ],
            "the title of each pane the command opens for each, with another run's .op.raw beside a sheet, and of each box": [
                [[], []],
                [["beside_op_both.raw"], []],
            ],
            "Visible Traces is enabled for a sheet opened with only another run's .fra_1.raw beside it, and for one with a .raw beside that": [
                False,
                True,
            ],
            "the title of each pane the command opens for each, with another run's .fra_1.raw beside a sheet, and of each box": [
                [[], []],
                [["beside_fra_1_both.raw"], []],
            ],
            "Visible Traces is enabled for a netlist opened with only another run's .op.raw beside it, and for one with a .raw beside that": [
                False,
                True,
            ],
            "the title of each pane the command opens for each, with another run's .op.raw beside a netlist, and of each box": [
                [[], []],
                [["beside_op_both.net"], []],
            ],
            "Visible Traces is enabled for a netlist opened with only another run's .fra_1.raw beside it, and for one with a .raw beside that": [
                False,
                True,
            ],
            "the title of each pane the command opens for each, with another run's .fra_1.raw beside a netlist, and of each box": [
                [[], []],
                [["beside_fra_1_both.net"], []],
            ],
            # What open_window 'save' relies on: LTspice's own Save, sent from
            # outside, writes the window's copy and leaves nothing to ask.
            "Save writes the window's copy to the file, the first line as LTspice 26 writes it": [
                True,
                "Version 4.1",
            ],
            "Save asks nothing on the way": True,
            "saved, it closes without a question": [True, True],
            # A file it cannot write: a box with only OK, which Cancel closes.
            "Save of a write-protected sheet leaves the file as it was, takes no input "
            "and shows a box with these words": [
                True,
                False,
                [
                    f'Trouble writing schematic "{NEUTRAL_DIR}\\locked.asc"\n\nThe file is write protected.'
                ],
            ],
            "Cancel closes that box, and the window still holds its copy": [True, True],
            # What open_window 'discard' relies on.
            "a sheet whose window copy differs from the file is asked about before it closes": True,
            "answered No, it closes and its file is as it was": [True, True],
            "opened again, the window holds the file": True,
            # What window_pid relies on.
            "a second LTspice started with a sheet the first has open is a window of its "
            "own, and both have the sheet open": [True, True, True],
            "each window holds the copy it was handed": [True, True],
            "Save in the second writes its copy to the file, and the first still holds its own": [
                True,
                True,
            ],
            "no LTspice was started in its place": True,
            # What a bridge does once its input is closed, and what the next one finds meanwhile.
            "let go with no LTspice running, a bridge exits by itself within the 2 s the "
            "server allows it, with these exit codes, and neither adds nor removes a file that "
            "tells a bridge where an LTspice is": [True, [0], True],
            "let go with a window open and not attached to it, a bridge exits by itself within "
            "the 2 s the server allows it, with these exit codes, and neither adds nor removes "
            "a file that tells a bridge where an LTspice is": [True, [0], True],
            "let go after an attach, a bridge exits by itself within the 2 s the server allows "
            "it, with these exit codes, and neither adds nor removes a file that tells a "
            "bridge where an LTspice is": [True, [0], True],
            "let go after an attach and a read, a bridge exits by itself within the 2 s the "
            "server allows it, with these exit codes, and neither adds nor removes a file that "
            "tells a bridge where an LTspice is": [True, [0], True],
            "let go after an attach, a read and an edit, a bridge exits by itself within the 2 "
            "s the server allows it, with these exit codes, and neither adds nor removes a "
            "file that tells a bridge where an LTspice is": [True, [0], True],
            "while a bridge that read the sheet is leaving, the next one attaches and reads "
            "the same, its edit is taken, and once the first has gone it still answers and the "
            "window still holds the edit": [True, True, True],
            "while a bridge that edited the sheet is leaving, the next one reads that edit, "
            "and the window still holds it once the first has gone": [True, True],
            "a change made in the window while a bridge is leaving is what the next one reads": [
                True
            ],
            "of 10 pairs of bridges let go with no pause between them, each reads what the one "
            "before it left in the window": True,
            "of 30 pairs of bridges let go with no pause between them, each reads what the one "
            "before it left in the window": True,
            "after bridges ended by force right after an attach, a read and an edit, the next "
            "one attaches and reads what the window was last handed, LTspice still runs, and "
            "no file that tells a bridge where an LTspice is came or went": [True, True, True],
            "when a server exits with its bridge leaving, the bridge ends too, no other "
            "LTspice is left, and the window takes the next attach": [True, True, True],
            "when a server is ended by force with its bridge leaving, the bridge ends too, no "
            "other LTspice is left, and the window takes the next attach": [True, True, True],
            "as the bridge that put a sheet in front is leaving, the sheet's Visible Traces is "
            "enabled and opens the results beside it": [True, True],
            "as the bridge that opened a closed sheet again is leaving, the sheet's Visible "
            "Traces is enabled and opens the results put beside it meanwhile": [True, True],
            # What a window lost on opening a sheet, a Save from it takes out of the file.
            "labels_on_one_point, opened and saved with nothing changed": {
                "written": True,
                "lacks": LOST_LABELS,
                "runs": True,
            },
            "labels_on_one_point, opened, given back its own copy with a comment more, and saved": {
                "written": True,
                "lacks": LOST_LABELS,
                "has_besides": ["TEXT 96 640 Left 2 ;a change"],
                "runs": True,
            },
            "labels_on_one_point, told to close and opened again": {
                "closed": True,
                "asked": False,
                "same_copy": True,
                "takes_input": True,
                "runs": True,
            },
            # With a part lost and nothing changed since, LTspice asks first and writes
            # nothing until it is answered.
            "missing_symbol, opened and saved with nothing changed": {
                "written": False,
                "runs": True,
                "boxes": [
                    [
                        "&Yes",
                        "&No",
                        "Cancel",
                        "This schematic uses symbols that couldn't be found.  Saving it will remove all reference to these symbols from the schematic!\n\n          Do you wish to continue?",
                    ]
                ],
            },
            "missing_symbol, opened, given back its own copy with a comment more, and saved": {
                "written": True,
                "lacks": LOST_PART,
                "has_besides": ["TEXT 96 640 Left 2 ;a change"],
                "runs": True,
            },
            "missing_symbol, told to close and opened again": {
                "closed": True,
                "asked": False,
                "same_copy": True,
                "takes_input": True,
                "runs": True,
            },
            "two_labels_on_a_point, opened and saved with nothing changed": {
                "written": True,
                "lacks": [
                    "FLAG 224 224 gnd",
                    "FLAG 352 96 once",
                    "FLAG 96 224 GND",
                    "FLAG 96 96 first",
                ],
                "has_besides": ["FLAG 224 224 0", "FLAG 96 224 0"],
                "runs": True,
            },
            "two_labels_on_a_point, opened, given back its own copy with a comment more, and saved": {
                "written": True,
                "lacks": [
                    "FLAG 224 224 gnd",
                    "FLAG 352 96 once",
                    "FLAG 96 224 GND",
                    "FLAG 96 96 first",
                ],
                "has_besides": ["FLAG 224 224 0", "FLAG 96 224 0", "TEXT 96 640 Left 2 ;a change"],
                "runs": True,
            },
            "two_labels_on_a_point, told to close and opened again": {
                "closed": True,
                "asked": False,
                "same_copy": True,
                "takes_input": True,
                "runs": True,
            },
            # What _save_window answers.
            "missing_symbol, saved, and the question answered Cancel": {
                "asked": True,
                "frame_on_while_asked": True,
                "runs": True,
            },
            "missing_symbol, saved, and the question answered Yes": {
                "asked": True,
                "frame_on_while_asked": True,
                "lacks": LOST_PART,
                "runs": True,
            },
            # Why the part of an undecided refusal needs the sheet opened again.
            "whether the window shows a part whose symbol was missing when the sheet was opened: then, with the symbol put beside the sheet, and closed and opened again": [
                False,
                False,
                True,
            ],
            # A window handed a sheet holds every label of it, and a Save keeps them.
            "two_labels_on_a_point, opened and handed its file with a comment more": {
                "reply": {"message": "", "status": "ok", "unchanged": "false"},
                "runs": True,
                "lacks": ["FLAG 224 224 gnd", "FLAG 96 224 GND"],
                "has_besides": ["FLAG 224 224 0", "FLAG 96 224 0"],
            },
            "two_labels_on_a_point, saved after that, over a file that holds what the window was handed": {
                "written": True,
                "lacks": ["FLAG 224 224 gnd", "FLAG 96 224 GND"],
                "has_besides": ["FLAG 224 224 0", "FLAG 96 224 0"],
                "runs": True,
            },
            "labels_on_one_point, opened and handed its file with a comment more": {
                "reply": {"message": "", "status": "ok", "unchanged": "false"},
                "runs": True,
                "lacks": ["FLAG 224 224 GND", "FLAG 96 224 GND", "IOPIN 224 352 In"],
                "has_besides": ["FLAG 224 224 0", "FLAG 96 224 0"],
            },
            "labels_on_one_point, saved after that, over a file that holds what the window was handed": {
                "written": True,
                "lacks": ["FLAG 224 224 GND", "FLAG 96 224 GND", "IOPIN 224 352 In"],
                "has_besides": ["FLAG 224 224 0", "FLAG 96 224 0"],
                "runs": True,
            },
            # What OpenWindows.show never hands a window: LTspice ends on it.
            "a sheet open with a part whose symbol is nowhere, handed that part again": {
                "answered": False,
                "runs": False,
                "exit_code": 3221225477,
            },
            "a sheet open without it, handed a part whose symbol is nowhere": {
                "answered": False,
                "runs": False,
                "exit_code": 3221225477,
            },
            "a sheet open with a part whose symbol was then deleted, handed that part again": {
                "answered": False,
                "runs": False,
                "exit_code": 3221225477,
            },
            "a sheet open with a part whose symbol was then deleted and put back, handed that part again": {
                "reply": {"message": "", "status": "ok", "unchanged": "false"},
                "runs": True,
            },
            "a sheet open without it, handed a part whose symbol is in a folder LTspice does not search": {
                "answered": False,
                "runs": False,
                "exit_code": 3221225477,
            },
            "a sheet open without it, handed a part whose symbol was beside the sheet all along": {
                "reply": {"message": "", "status": "ok", "unchanged": "false"},
                "runs": True,
            },
            "a sheet open without it, handed a part whose symbol was put beside the sheet since": {
                "answered": False,
                "runs": False,
                "exit_code": 3221225477,
            },
            "a sheet open with a part whose symbol was nowhere and is beside the sheet since, handed that part again": {
                "answered": False,
                "runs": False,
                "exit_code": 3221225477,
            },
            "a sheet open without them, handed two parts of LTspice's own library, one in a folder of it": {
                "reply": {"message": "", "status": "ok", "unchanged": "false"},
                "runs": True,
            },
            "another LTspice on that desktop still runs after all of this": True,
        }


# ---------------------------------------------------------------------------
# A window's copy of a sheet against the file it read
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", BUILDS)
class TestSheetAsAWindowHoldsIt:
    @pytest.mark.parametrize("name", sorted({*input_names()} - LOSES))
    def test_a_sheet_ltspice_only_opened_has_the_files_content(self, build: str, name: str):
        assert content_difference(input_sheet(name), recorded_sheet(build, name), SYMBOLS) is None

    @pytest.mark.parametrize(
        ("name", "in_file", "in_window"),
        [
            ("older_version", "Version 4\n", "Version 4.1\n"),
            ("symbol_attributes", 'SYMATTR Value2 ""\n', "SYMATTR Value 4.7µ\n"),
            (
                "text_off_grid",
                "TEXT -20 532 Left 2 ;x-20 y532\n",
                "TEXT -24 536 Left 2 ;x-20 y532\n",
            ),
            ("micro_sign", "SYMATTR Value 1µ\n", "SYMATTR Value 1µ\n"),
            # Turned, joined, cut where another ends, a repeat, and a bare crossing.
            ("wires", "WIRE 0 0 128 0\n", "WIRE 128 0 0 0\n"),
            ("wires", "WIRE 384 0 384 64\n", "WIRE 384 64 384 0\n"),
            ("wires", "WIRE 0 64 128 64\nWIRE 128 64 256 64\n", "WIRE 256 64 0 64\n"),
            ("wires", "WIRE 0 128 160 128\nWIRE 96 128 256 128\n", "WIRE 256 128 0 128\n"),
            (
                "wires",
                "WIRE 640 320 896 320\nWIRE 768 256 768 320\n",
                "WIRE 768 320 640 320\nWIRE 896 320 768 320\n",
            ),
            ("wires", "WIRE 0 320 256 320\nWIRE 128 256 128 384\n", "WIRE 256 320 0 320\n"),
            (
                "wires",
                "WIRE 1216 320 1248 288\nWIRE 1248 288 1280 256\n",
                "WIRE 1216 320 1280 256\n",
            ),
            # Cut at a pin, at both of one part's, and at a label.
            ("wires_and_pins", "WIRE 0 96 192 96\n", "WIRE 96 96 0 96\nWIRE 192 96 96 96\n"),
            (
                "wires_and_pins",
                "WIRE 608 0 608 288\n",
                "WIRE 608 96 608 0\nWIRE 608 288 608 192\n",
            ),
            (
                "wires_and_pins",
                "WIRE 512 352 704 352\n",
                "WIRE 608 352 512 352\nWIRE 704 352 608 352\n",
            ),
            (
                "symbol_defaults",
                "SYMATTR Value 1k\n",
                "SYMBOL leg 96 144 R0\nSYMATTR InstName R1\n",
            ),
            ("symbol_defaults", "SYMBOL Misc\\battery ", "SYMBOL Misc\\\\battery "),
            ("symbol_defaults", "SYMATTR Value 3k\nSYMATTR Value 3.3k\n", "SYMATTR Value 3.3k\n"),
            # No value where the symbol has one is kept.
            (
                "symbol_defaults",
                'SYMATTR InstName R7\nSYMATTR Value ""\nSYMATTR Value2 ""\n',
                'SYMATTR InstName R7\nSYMATTR Value ""\nSYMBOL ',
            ),
            ("text_and_shapes", "TEXT 96 416 Left 9 ;", "TEXT 96 416 Left 7 ;"),
            ("two_labels_on_a_point", "FLAG 96 224 GND\n", "FLAG 96 224 0\n"),
            (
                "two_labels_on_a_point",
                "FLAG 352 96 once\nFLAG 352 96 once\n",
                "second\nFLAG 352 96 once\nFLAG 96 224",
            ),
        ],
    )
    def test_each_input_shows_the_rewriting_it_is_there_for(
        self, build: str, name: str, in_file: str, in_window: str
    ):
        """Without this a recording that came back unchanged would pass the test above."""
        assert in_file in input_sheet(name)
        assert in_window in recorded_sheet(build, name)
        if name != "micro_sign":
            assert input_sheet(name) != recorded_sheet(build, name)

    @pytest.mark.parametrize(
        ("name", "lost"),
        [
            ("two_labels_on_a_point", ["FLAG 96 96 first"]),
            ("labels_on_one_point", lost_of("labels_on_one_point")),
            (
                "missing_symbol",
                ["SYMBOL nowhere_to_be_found 96 336 R0\nSYMATTR InstName X1\nSYMATTR Value sub"],
            ),
        ],
    )
    def test_what_ltspice_loses_on_opening_a_sheet_is_named_and_is_no_difference(
        self, build: str, name: str, lost: list[str]
    ):
        """Of the labels on one point LTspice keeps the last, and it leaves out a
        part whose symbol it does not find. Nobody deleted them. They are named,
        since a save from the window takes them out of the file, and nothing
        LTspice only wrote in its own way is."""
        said = compare_content(input_sheet(name), recorded_sheet(build, name), SYMBOLS)
        assert said.difference is None
        assert lines_of(said.not_in_window) == lost
        assert said.undecided == ()

    @pytest.mark.parametrize("name", ["two_labels_on_a_point", "labels_on_one_point"])
    def test_a_label_the_window_held_before_was_deleted_there(self, build: str, name: str):
        """A window handed the sheet's text holds every label (recorded)."""
        text = input_sheet(name)
        held = Earlier(frozenset(sheet_content(text, SYMBOLS).left_out))
        said = compare_content(text, recorded_sheet(build, name), SYMBOLS, held)
        assert said.difference is not None
        assert said.not_in_window == ()

    def test_a_label_is_lost_only_where_the_window_has_the_last_of_its_point(self, build: str):
        held = recorded_sheet(build, "two_labels_on_a_point").replace(" second", " third")
        said = compare_content(input_sheet("two_labels_on_a_point"), held, SYMBOLS)
        assert said.difference == Difference(
            ("FLAG 96 96 third",),
            ("FLAG 96 96 first", "FLAG 96 96 second"),
        )
        assert said.not_in_window == ()

    def test_wires_come_back_in_another_order(self, build: str):
        wires = [
            line for line in input_sheet("older_version").split("\n") if line.startswith("WIRE")
        ]
        held = [
            line
            for line in recorded_sheet(build, "older_version").split("\n")
            if line.startswith("WIRE")
        ]
        assert wires != held
        assert sorted(wires) == sorted(held)

    def test_text_goes_to_the_nearest_grid_point_and_a_tie_away_from_zero(self, build: str):
        moved = {
            line.split(";")[1]: tuple(line.split()[1:3])
            for line in recorded_sheet(build, "text_off_grid").split("\n")
            if line.startswith("TEXT") and ";" in line
        }
        assert moved["x-418 y468"] == ("-416", "472")
        assert moved["x20 y500"] == ("24", "504")
        assert moved["x-20 y532"] == ("-24", "536")
        assert moved["x64 y-100"] == ("64", "-104")
        assert moved["x51 y596"] == ("48", "600")


class TestContentDifference:
    SHEET = input_sheet("older_version")

    def test_a_changed_value_is_named_on_both_sides(self):
        changed = self.SHEET.replace("SYMATTR Value 1k", "SYMATTR Value 2k")
        said = content_difference(self.SHEET, changed, SYMBOLS)
        assert said is not None
        assert said.summary() == (
            "only in the window: SYMBOL res 128 112 R90. only in the file: SYMBOL res 128 112 R90"
        )
        # In full, each side has the part with the value it holds.
        (in_window,), (in_file,) = said.only_in_window, said.only_in_file
        assert in_window.split("\n")[0] == in_file.split("\n")[0] == "SYMBOL res 128 112 R90"
        assert "SYMATTR Value 2k" in in_window.split("\n")
        assert "SYMATTR Value 1k" in in_file.split("\n")

    def test_an_added_wire_is_named(self):
        said = content_difference(self.SHEET, self.SHEET + "WIRE 336 128 240 128\n", SYMBOLS)
        assert said is not None
        assert said.summary() == "only in the window: WIRE 336 128 240 128"
        assert (said.only_in_window, said.only_in_file) == (("WIRE 336 128 240 128",), ())

    def test_a_long_difference_is_cut_and_counted(self):
        extra = "".join(f"WIRE {x} 16 {x} 0\n" for x in range(0, 160, 16))
        said = content_difference(self.SHEET, self.SHEET + extra, SYMBOLS)
        assert said is not None
        assert said.summary(limit=2) == (
            "only in the window: WIRE 0 16 0 0; WIRE 112 16 112 0; and 8 more"
        )
        # The sentence is cut; the difference itself holds every entry.
        assert len(said.only_in_window) == 10

    def test_line_endings_do_not_count(self):
        assert content_difference(self.SHEET, self.SHEET.replace("\n", "\r\n"), SYMBOLS) is None

    def test_a_moved_component_counts(self):
        moved = self.SHEET.replace("SYMBOL cap 224 144 R0", "SYMBOL cap 224 160 R0")
        assert content_difference(self.SHEET, moved, SYMBOLS) is not None

    def test_an_attribute_keeps_to_its_own_symbol(self):
        """Two symbols swapping values is a change, though the lines are the same set."""
        swapped = self.SHEET.replace("SYMATTR Value 1k", "SYMATTR Value TMP")
        swapped = swapped.replace("SYMATTR Value 100n", "SYMATTR Value 1k")
        swapped = swapped.replace("SYMATTR Value TMP", "SYMATTR Value 100n")
        assert sorted(swapped.split("\n")) == sorted(self.SHEET.split("\n"))
        assert content_difference(self.SHEET, swapped, SYMBOLS) is not None

    def test_a_blank_line_does_not_count(self):
        """Not between a symbol and its attributes either, whatever ends the lines."""
        for ending in ("\n", "\r\n", "\r"):
            spaced = self.SHEET.replace("\nSYMATTR", "\n\n \nSYMATTR").replace("\n", ending)
            assert ending * 2 in spaced
            assert content_difference(spaced, self.SHEET, SYMBOLS) is None

    def test_a_wire_between_two_pins_of_one_part_counts_where_only_the_window_has_it(self):
        """LTspice leaves it out of a file it opens (``wires_and_pins``), and a
        wire of no length too (``wires``), so the file may have it and the window
        not, but never the other way round. What the file has is named as the
        file writes it, and a difference as LTspice does."""
        sheet = input_sheet("written_by_the_tools")
        for wire, run, entry in (
            ("WIRE 96 96 96 192\n", ((96, 96), (96, 192)), "WIRE 96 192 96 96"),
            ("WIRE 640 640 640 640\n", ((640, 640), (640, 640)), "WIRE 640 640 640 640"),
        ):
            with_it = sheet + wire
            assert sheet_content(with_it, SYMBOLS).left_out == [entry]
            lacked = LackedWire(run, (wire.rstrip(),))
            assert lacked.is_one_line
            assert compare_content(with_it, sheet, SYMBOLS) == (None, (lacked,), ())
            assert compare_content(with_it, with_it, SYMBOLS) == (None, (), ())
            said = content_difference(sheet, with_it, SYMBOLS)
            assert said is not None
            assert (said.only_in_window, said.only_in_file) == ((entry,), ())

    def test_a_wire_ltspice_leaves_out_counts_where_the_window_held_it_before(self):
        """Then it was deleted there. The wire that goes on past both pins loses
        only the length between them, and what the window held before may have
        been written either way."""
        sheet = input_sheet("written_by_the_tools")
        beyond = "WIRE 96 192 96 288\n"
        assert sheet.count(beyond) == 1
        with_it = sheet.replace(beyond, "WIRE 96 96 96 288\n")
        between = ("WIRE 96 192 96 96",)
        for earlier in (with_it, sheet + "WIRE 96 192 96 96\n"):
            held = Earlier(frozenset(sheet_content(earlier, SYMBOLS).left_out))
            said = content_difference(with_it, sheet, SYMBOLS, held)
            assert said is not None
            assert (said.only_in_window, said.only_in_file) == ((), between)
        never = Earlier(frozenset(sheet_content(sheet, SYMBOLS).left_out))
        [lacked] = compare_content(with_it, sheet, SYMBOLS, never).not_in_window
        assert isinstance(lacked, LackedWire)
        assert lacked == LackedWire(((96, 96), (96, 192)), ("WIRE 96 96 96 288",), goes_on=True)
        assert not lacked.is_one_line

    def test_a_wire_the_window_may_never_have_held_is_told_apart_from_a_difference(self):
        sheet = input_sheet("written_by_the_tools")
        said = compare_content(
            sheet + "WIRE 96 96 96 192\n", sheet + "WIRE 640 640 656 640\n", SYMBOLS
        )
        assert said.difference == Difference(("WIRE 656 640 640 640",), ())
        assert lines_of(said.not_in_window) == ["WIRE 96 96 96 192"]

    def test_content_is_one_entry_per_symbol_and_per_other_line(self):
        # LTspice's library, which has the symbols of this sheet, is not read here.
        entries, without_a_symbol = sheet_content(self.SHEET, SYMBOLS)
        content = [*entries, *without_a_symbol]
        assert len([entry for entry in content if entry.startswith("SYMBOL")]) == 3
        assert not any(
            entry.startswith(("Version", "SHEET", "SYMATTR", "WINDOW")) for entry in content
        )


# ---------------------------------------------------------------------------
# The stand-in bridge against the recorded conversation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", BUILDS)
def test_the_stand_in_answers_as_ltspice_was_recorded_answering(build: str, tmp_path: Path):
    world = tmp_path / "world.json"
    # LTspice was started with the first sheet and asked to open the others.
    started_with, *opened_later = input_names()
    window = {
        "pid": NEUTRAL_PID,
        "version": next(
            step["reply"]["instances"][0]["version"]
            for step in load_conversation(FIXTURES / build)
            if step["note"] == "one window is open"
        ),
        "designs": {f"{NEUTRAL_DIR}\\{started_with}.asc": recorded_sheet(build, started_with)},
    }
    files = {f"{NEUTRAL_DIR}\\{name}.asc": recorded_sheet(build, name) for name in opened_later}
    # The sheet the recorder puts results beside and then opens, and the one it closes.
    for copy in ("placed", "closing", "saving"):
        files[f"{NEUTRAL_DIR}\\{copy}.asc"] = recorded_sheet(build, "older_version")
    steps = [
        step for step in load_conversation(FIXTURES / build) if step.get("call") in SERVER_CALLS
    ]
    # The recorder's five stretches: nothing running, an ended LTspice whose
    # process id another program has, an LTspice running a deck in batch mode,
    # a window, the window gone.
    first_ended = next(
        i
        for i, step in enumerate(steps)
        if step["note"] == "an ended LTspice whose process id another program has"
    )
    first_batch = next(
        i
        for i, step in enumerate(steps)
        if step["note"] == "an LTspice running a deck in batch mode"
    )
    first_with_window = next(
        i for i, step in enumerate(steps) if step["note"] == "one window is open"
    )
    first_after = next(
        i for i, step in enumerate(steps) if step["note"] == "the window has closed"
    )

    def replay(session: BridgeSession, step: dict[str, Any]) -> None:
        if "error" in step:
            with pytest.raises(BridgeError) as refused:
                session.call(step["call"], **step["arguments"])
            assert str(refused.value) == step["error"], step["note"]
            return
        reply: Any = session.call(step["call"], **step["arguments"])
        if isinstance(reply.get("text"), str):
            reply["text"] = f"<{len(reply['text'].splitlines())} lines>"
        assert reply == step["reply"], step["note"]

    write_world(world, [])
    with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
        for step in steps[:first_ended]:
            replay(session, step)
    write_world(world, [{**window, "designs": {}, "ended": True}])
    with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
        for step in steps[first_ended:first_batch]:
            replay(session, step)
    write_world(world, [])
    with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
        for step in steps[first_batch:first_with_window]:
            replay(session, step)
    results = [f"{NEUTRAL_DIR}\\older_version.raw", f"{NEUTRAL_DIR}\\runs\\one\\run.raw"]
    said = {
        step["arguments"]["path"]: step["reply"]["message"]
        for step in steps
        if step["call"] == "open_design" and "message" in step.get("reply", {})
    }
    assert list(said) == [f"{NEUTRAL_DIR}\\missing_symbol.asc"]
    write_world(world, [window], results=results, files=files, said_on_opening=said)
    with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
        for step in steps[first_with_window:first_after]:
            replay(session, step)
        write_world(world, [])
        for step in steps[first_after:]:
            replay(session, step)


# ---------------------------------------------------------------------------
# A session
# ---------------------------------------------------------------------------


@pytest.fixture
def world(tmp_path: Path) -> Path:
    path = tmp_path / "world.json"
    write_world(
        path,
        [{"pid": 4242, "version": "26.1.1", "designs": {"C:\\work\\a.asc": "Version 4.1\n"}}],
    )
    return path


class TestSession:
    def test_it_lists_the_windows_and_reads_one(self, world: Path):
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            assert session.instances() == [Instance(pid=4242, mode="gui", version="26.1.1")]
            session.attach(4242)
            assert session.open_designs() == ["C:\\work\\a.asc"]
            assert session.design_text("C:\\work\\a.asc") == "Version 4.1\n"

    def test_it_says_which_document_is_in_front(self, world: Path, tmp_path: Path):
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            session.attach(4242)
            assert session.active_design() == "C:\\work\\a.asc"

    def test_a_window_with_no_document_has_none_in_front(self, world: Path):
        write_world(world, [{"pid": 4242, "version": "26.1.1", "designs": {}}])
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            session.attach(4242)
            assert session.active_design() is None

    def test_replacing_a_sheet_says_whether_it_changed(self, world: Path):
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            session.attach(4242)
            assert session.replace_design_text("C:\\work\\a.asc", "Version 4.1\n") is False
            assert session.replace_design_text("C:\\work\\a.asc", "Version 4.1\nWIRE 0 0 16 0\n")
            assert session.design_text("C:\\work\\a.asc") == "Version 4.1\nWIRE 0 0 16 0\n"

    def test_text_with_a_nul_character_is_never_sent(self, world: Path):
        """LTspice 26.1.1 stops answering for good when it is handed such text
        (seen with a UTF-16 sheet read as an 8-bit one), and in a window that
        takes every open document with it."""
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            session.attach(4242)
            with pytest.raises(BridgeError, match="NUL character"):
                session.replace_design_text("C:\\work\\a.asc", "Version 4" + chr(0) + ".1\n")
            # By name too: the refusal is where every call passes.
            with pytest.raises(BridgeError, match="NUL character"):
                session.call("set_design_content", path="C:\\work\\a.asc", text=chr(0))
            assert session.design_text("C:\\work\\a.asc") == "Version 4.1\n"

    def test_a_window_that_is_not_there_cannot_be_attached_to(self, world: Path):
        with (
            BridgeSession(fake_command(world), timeout=LIVENESS_S) as session,
            pytest.raises(BridgeError, match="no live LTspice instance with that pid"),
        ):
            session.attach(1)

    def test_a_sheet_no_window_has_open_is_refused(self, world: Path):
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            session.attach(4242)
            with pytest.raises(BridgeError, match="document not found"):
                session.design_text("C:\\work\\other.asc")

    def test_a_bridge_that_stops_answering_is_ended_at_the_deadline(self, world: Path):
        write_world(world, [], silent_on="status")
        started: list[BridgeSession] = []

        def ask() -> None:
            with BridgeSession(  # timing: the deadline under test
                fake_command(world), timeout=0.5
            ) as session:
                started.append(session)
                session.instances()

        # The stand-in never answers, so what ends the wait is the deadline. It
        # is the whole session's, its start included, so on a loaded machine it
        # can fall before the request that is never answered: the same end.
        with pytest.raises(BridgeError, match=r"did not answer within 0\.5 s and was ended"):
            ask()
        for session in started:
            assert session._process.wait(timeout=LIVENESS_S) is not None

    def test_a_bridge_that_exits_is_reported(self, tmp_path: Path):
        with pytest.raises(BridgeError, match="closed before answering initialize"):
            BridgeSession([sys.executable, "-c", "pass"], timeout=LIVENESS_S)

    def test_a_bridge_that_has_exited_before_the_first_request_is_reported_the_same(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """Whether the bridge is gone before the session first writes to it, or
        goes a moment later, it closed before answering; the report used to
        depend on which, and called the first a broken pipe."""

        def exited_first(start: Any) -> Any:
            def run(*args: Any) -> Any:
                started = start(*args)
                assert started[0].wait(timeout=LIVENESS_S) is not None
                return started

            return run

        for name in ("_start_plain", "_start_hidden"):
            monkeypatch.setattr(ltspice_bridge, name, exited_first(getattr(ltspice_bridge, name)))
        with pytest.raises(BridgeError, match="closed before answering initialize"):
            BridgeSession([sys.executable, "-c", "pass"], timeout=LIVENESS_S)

    def test_a_bridge_that_cannot_be_started_is_reported(self, tmp_path: Path):
        with pytest.raises(BridgeError, match="could not be started"):
            BridgeSession([str(tmp_path / "absent.exe")], timeout=LIVENESS_S)

    def test_the_bridge_is_gone_once_the_session_is_closed(self, world: Path):
        session = BridgeSession(fake_command(world), timeout=LIVENESS_S)
        session.close()
        assert session._process.wait(timeout=LIVENESS_S) is not None


class TestLeaving:
    """A bridge takes about a second to exit once its input is closed (recorded:
    ``bridge-leaving``), and whoever closed the session is not kept for it."""

    @pytest.fixture
    def lingering(self, world: Path, leaving_bridges: LeavingBridges) -> list[str]:
        """The command of a bridge that waits to be let go before it exits."""
        write_world(world, [a_window()], lingers=leaving_bridges.port)
        return fake_command(world)

    def test_closing_returns_while_the_bridge_is_still_leaving(
        self, lingering: list[str], leaving_bridges: LeavingBridges
    ):
        leaving = Leaving()
        released: list[bool] = []
        with BridgeSession(lingering, timeout=LIVENESS_S, leaving=leaving) as session:
            session.instances()
            release = session._release
            session._release = lambda: (release(), released.append(True))[0]

        assert not released
        assert leaving_bridges.let_go() == [True]
        assert leaving.settle()
        # It exited by itself, and its process and job were let go of.
        assert session._process.wait(timeout=0) == 0
        assert released == [True]

    def test_settling_waits_for_every_bridge_that_is_leaving(
        self, lingering: list[str], leaving_bridges: LeavingBridges
    ):
        def waited_for() -> int:
            return sum(each.name == LEAVING_THREAD for each in threading.enumerate())

        leaving = Leaving()
        sessions: list[BridgeSession] = []
        bridges: list[LeavingBridge] = []
        for _ in range(3):
            sessions.append(BridgeSession(lingering, timeout=LIVENESS_S, leaving=leaving))
            sessions[-1].close()
            bridges.append(leaving_bridges.next())
        oldest, middle, newest = bridges

        # The newest has gone, and the ones before it are still there.
        assert newest.let_go()
        wait_until(lambda: waited_for() == 2, what="the newest to have gone")
        assert not leaving.settle(0)

        found: list[tuple[bool, list[bool]]] = []
        settling = threading.Thread(
            target=lambda: found.append((leaving.settle(), [each._ended for each in sessions]))
        )
        settling.start()
        assert oldest.let_go()
        wait_until(lambda: waited_for() == 1, what="the oldest to have gone")
        assert middle.let_go()
        settling.join(LIVENESS_S)
        assert found == [(True, [True, True, True])]

    def test_a_bridge_that_does_not_exit_is_ended(
        self,
        lingering: list[str],
        leaving_bridges: LeavingBridges,
        monkeypatch: pytest.MonkeyPatch,
    ):
        leaving = Leaving()
        session = BridgeSession(lingering, timeout=LIVENESS_S, leaving=leaving)
        # Let go, and there, before its time starts.
        session._let_go()
        bridge = leaving_bridges.next()
        # timing: the limit under test
        monkeypatch.setattr(ltspice_bridge, "_LEAVES_S", 0.2)
        session.close()

        assert bridge.ended()
        monkeypatch.setattr(ltspice_bridge, "_LEAVES_S", LIVENESS_S)
        assert leaving.settle()
        assert session._ended

    def test_where_no_thread_can_be_started_the_caller_waits(
        self, world: Path, monkeypatch: pytest.MonkeyPatch
    ):
        start = threading.Thread.start

        def refused(thread: threading.Thread) -> None:
            if thread.name == LEAVING_THREAD:
                raise RuntimeError("can't start new thread")
            start(thread)

        leaving = Leaving()
        session = BridgeSession(fake_command(world), timeout=LIVENESS_S, leaving=leaving)
        monkeypatch.setattr(threading.Thread, "start", refused)
        session.close()

        assert session._ended
        assert session._process.wait(timeout=0) == 0
        assert leaving.settle(0)

    @windows_only
    def test_one_still_leaving_ends_with_the_server(
        self, lingering: list[str], leaving_bridges: LeavingBridges
    ):
        """However the server ends: the job the bridge is in ends with it."""
        server = (
            "import os, sys\n"
            "from ltspice_mcp.lib import ltspice_bridge as bridge\n"
            f"bridge._LEAVES_S = {LIVENESS_S}\n"
            "leaving = bridge.Leaving()\n"
            "bridge.BridgeSession(sys.argv[1:], leaving=leaving).close()\n"
            "print(os.getpid(), flush=True)\n"
            "sys.stdin.read()\n"
        )
        with subprocess.Popen(
            [sys.executable, "-c", server, *lingering],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as started:
            assert started.stdout is not None
            # Its own word for its process: what was started may be a launcher.
            process = psutil.Process(int(started.stdout.readline()))
            bridge = leaving_bridges.next()
            process.kill()
            assert bridge.ended()


@windows_only
class TestWhereTheBridgeRuns:
    """The bridge starts an LTspice of its own when it has none to talk to. On
    the server's hidden desktop whatever it starts has its windows there too,
    where they cannot take the keyboard focus (the opt-in tier does that with
    the bridge itself: ``TestSheetOpenInAWindow``)."""

    def test_it_runs_on_the_servers_hidden_desktop(self, world: Path):
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            where = session.call("where_am_i")["desktop"]
        desktop = hidden_desktop.shared()
        assert desktop is not None
        assert where == desktop.name
        assert where != own_desktop()

    def test_with_that_desktop_turned_off_it_runs_on_the_callers(self, world: Path):
        hidden_desktop.configure(enabled=False)
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            assert session.call("where_am_i")["desktop"] == own_desktop()


class TestBridgeCommand:
    def test_a_build_with_no_bridge_beside_it_has_none(self, tmp_path: Path):
        assert bridge_command(tmp_path / "LTspice.exe") is None

    def test_the_command_names_an_ltspice_that_does_not_exist(self, tmp_path: Path):
        """Which makes the bridge's launch of one fail (the recording's 'a request
        that needs LTspice, with none running'). The second line of two: where
        the bridge runs is the first (``TestWhereTheBridgeRuns``)."""
        (tmp_path / BRIDGE_NAME).write_bytes(b"")
        command = bridge_command(tmp_path / "LTspice.exe")
        assert command is not None
        assert command[:2] == [str(tmp_path / BRIDGE_NAME), "--ltspice-path"]
        assert not Path(command[2]).exists()


# ---------------------------------------------------------------------------
# The windows a session keeps in step
# ---------------------------------------------------------------------------


class TestOpenWindows:
    def test_it_finds_the_window_holding_a_file(self, tmp_path: Path):
        sheet = tmp_path / "amp.asc"
        other = tmp_path / "other.asc"
        world = tmp_path / "world.json"
        write_world(
            world,
            [
                {"pid": 7, "version": "26.1.1", "designs": {str(other): "A\n"}},
                {"pid": 8, "version": "26.1.1", "designs": {str(sheet): "B\n", str(other): "A\n"}},
            ],
        )
        windows = stand_in(world, timeout=LIVENESS_S)
        assert windows.holding(sheet, SYMBOLS) == [
            OpenSheet(pid=8, version="26.1.1", path=str(sheet), text="B\n")
        ]
        assert [held.pid for held in windows.holding(other, SYMBOLS)] == [7, 8]
        assert windows.holding(tmp_path / "unopened.asc", SYMBOLS) == []

    @pytest.mark.skipif(sys.platform != "win32", reason="a Windows path is case-blind")
    def test_a_path_matches_in_any_case_and_either_separator(self, tmp_path: Path):
        sheet = tmp_path / "Amp.asc"
        world = tmp_path / "world.json"
        spelled = str(sheet).upper().replace("\\", "/")
        write_world(world, [{"pid": 8, "version": "26.1.1", "designs": {spelled: "B\n"}}])
        held = stand_in(world, timeout=LIVENESS_S).holding(sheet, SYMBOLS)
        assert [found.path for found in held] == [spelled]

    def test_it_lists_every_document_and_reads_only_the_ones_asked_for(self, tmp_path: Path):
        sheet, deck = tmp_path / "amp.asc", tmp_path / "amp.net"
        world = tmp_path / "world.json"
        write_world(
            world,
            [
                {
                    "pid": 8,
                    "version": "26.1.1",
                    "designs": {str(sheet): "B\n", str(deck): "* deck\n"},
                    "active": str(sheet),
                },
                {"pid": 9, "version": "26.1.1", "designs": {}},
            ],
        )
        windows = stand_in(world, timeout=LIVENESS_S)
        count, designs = windows.designs(
            lambda spelled: SYMBOLS if spelled.endswith(".asc") else None
        )
        assert count == 2
        assert designs == [
            OpenDesign(pid=8, version="26.1.1", path=str(sheet), active=True, text="B\n"),
            OpenDesign(pid=8, version="26.1.1", path=str(deck), active=False, text=None),
        ]

    def test_with_no_bridge_every_question_says_why_it_cannot_be_asked(self, tmp_path: Path):
        windows = OpenWindows(None, unavailable="because")
        assert not windows.available
        assert windows.unavailable == "because"
        sheet = tmp_path / "amp.asc"
        for ask in (
            windows.designs,
            lambda: windows.holding(sheet, SYMBOLS),
            lambda: windows.open_sheet(sheet, SYMBOLS),
            lambda: windows.show_results(sheet.with_suffix(".raw")),
        ):
            with pytest.raises(
                WindowsUnavailable, match="LTspice windows cannot be reached here: because"
            ):
                ask()

    def test_showing_a_sheet_replaces_what_that_window_holds(self, tmp_path: Path):
        sheet = tmp_path / "amp.asc"
        world = tmp_path / "world.json"
        write_world(world, [{"pid": 8, "version": "26.1.1", "designs": {str(sheet): "B\n"}}])
        windows = stand_in(world, timeout=LIVENESS_S)
        assert windows.show_each(windows.holding(sheet, SYMBOLS), "C\n", SYMBOLS) == [
            WindowUpdate()
        ]
        assert read_world(world)["windows"][0]["designs"][str(sheet)] == "C\n"

    def test_a_window_that_closed_in_between_is_an_answer_not_an_error(self, tmp_path: Path):
        sheet = tmp_path / "amp.asc"
        world = tmp_path / "world.json"
        write_world(world, [{"pid": 8, "version": "26.1.1", "designs": {str(sheet): "B\n"}}])
        windows = stand_in(world, timeout=LIVENESS_S)
        held = windows.holding(sheet, SYMBOLS)
        write_world(world, [])
        assert windows.show_each(held, "C\n", SYMBOLS) == [
            WindowUpdate("no live LTspice instance with that pid")
        ]

    def test_with_no_ltspice_running_no_bridge_is_started(self, tmp_path: Path):
        """A window is an LTspice program. With none running, each question is
        answered without the bridge, which spends seconds on the file an ended
        LTspice left behind once another program has its process id."""
        sheet = tmp_path / "amp.asc"
        world = tmp_path / "world.json"
        write_world(world, [{"pid": 7, "version": "26.1.1", "designs": {}, "ended": True}])
        windows = stand_in(world, timeout=LIVENESS_S)
        assert windows.holding(sheet, SYMBOLS) == []
        assert windows.designs() == (0, [])
        with pytest.raises(
            NoWindow, match=r"^no LTspice window is open, and none is started for this$"
        ):
            windows.open_sheet(sheet, SYMBOLS)
        assert not calls_of(world).exists()

    def test_an_ended_ltspice_the_bridge_lists_is_not_taken_for_a_window(self, tmp_path: Path):
        """Listed before the window, an ended LTspice would be asked first, and
        its refusal would hide the window's answer from every reader."""
        sheet = tmp_path / "amp.asc"
        world = tmp_path / "world.json"
        write_world(
            world,
            [
                {"pid": 7, "version": "26.1.1", "designs": {}, "ended": True},
                {"pid": 8, "version": "26.1.1", "designs": {str(sheet): "B\n"}},
            ],
        )
        windows = stand_in(world, timeout=LIVENESS_S)
        assert windows.holding(sheet, SYMBOLS) == [
            OpenSheet(pid=8, version="26.1.1", path=str(sheet), text="B\n")
        ]
        assert windows.designs() == (
            1,
            [OpenDesign(pid=8, version="26.1.1", path=str(sheet), active=True)],
        )
        assert windows.open_sheet(sheet, SYMBOLS).window.pid == 8
        asked = [json.loads(line) for line in calls_of(world).read_text("utf-8").splitlines()]
        attached = [
            call["params"]["arguments"]["pid"]
            for call in asked
            if call.get("params", {}).get("name") == "attach"
        ]
        assert attached == [8, 8, 8]

    def test_an_ltspice_that_ends_while_the_bridge_is_asked_is_not_taken_for_a_window(
        self, tmp_path: Path
    ):
        """The programs running are read again once the bridge has listed the
        instances: one read before would take the ended one for a window, and
        its refusal would hide the other window's answer."""
        sheet = tmp_path / "amp.asc"
        world = tmp_path / "world.json"
        write_world(
            world,
            [
                {"pid": 7, "version": "26.1.1", "designs": {}, "ended": True},
                {"pid": 8, "version": "26.1.1", "designs": {str(sheet): "B\n"}},
            ],
        )
        reads = [frozenset({7, 8}), frozenset({8})]
        windows = OpenWindows(
            fake_command(world),
            timeout=LIVENESS_S,
            running=lambda: reads.pop(0) if len(reads) > 1 else reads[0],
        )
        assert windows.holding(sheet, SYMBOLS) == [
            OpenSheet(pid=8, version="26.1.1", path=str(sheet), text="B\n")
        ]
        assert reads == [frozenset({8})]

    def test_programs_that_cannot_be_listed_are_a_question_the_bridge_cannot_answer(
        self, tmp_path: Path
    ):
        world = tmp_path / "world.json"
        write_world(world, [])

        def unreadable() -> frozenset[int]:
            raise psutil.AccessDenied(pid=4)

        windows = OpenWindows(fake_command(world), timeout=LIVENESS_S, running=unreadable)
        with pytest.raises(
            BridgeError, match=r"^the programs running here could not be listed \("
        ):
            windows.holding(tmp_path / "amp.asc", SYMBOLS)
        assert not calls_of(world).exists()

    def test_a_program_running_a_deck_in_batch_mode_cannot_be_a_window(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        """The bridge did not list an LTspice running with ``-b`` (recorded). A
        program's name is matched as Windows compares the names of files, and
        no other program has its arguments read: that read can take a second
        of a process that is starting or exiting."""
        read: list[str] = []
        names: dict[int, str] = {}
        naming: list[bool] = []
        name_of, cmdline = psutil.Process.name, psutil.Process.cmdline

        def named(process: psutil.Process) -> str:
            # On Linux psutil reads a long name from the arguments itself;
            # that read is part of reading the name, not the scan's.
            naming.append(True)
            try:
                names[process.pid] = name_of(process)
            finally:
                naming.pop()
            return names[process.pid]

        def reading(process: psutil.Process) -> list[str]:
            if not naming:
                read.append(names.get(process.pid, "a process not named first"))
            return cmdline(process)

        monkeypatch.setattr(psutil.Process, "name", named)
        monkeypatch.setattr(psutil.Process, "cmdline", reading)
        # The child says when it runs this code: a framework Python on macOS
        # starts as one program and goes on as another, so its name is read
        # only once it is the program that stays.
        waiting = [sys.executable, "-c", "import sys; print(flush=True); sys.stdin.read()"]
        with (
            subprocess.Popen(waiting, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as window,
            subprocess.Popen(
                [*waiting, "-b"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
            ) as batch,
        ):
            for started in (window, batch):
                assert started.stdout is not None
                started.stdout.readline()
            name = psutil.Process(window.pid).name()
            found = possible_windows(("elsewhere.exe", name.swapcase()))
            assert window.pid in found
            assert batch.pid not in found
            assert read and {each.casefold() for each in read} == {name.casefold()}
            read.clear()
            assert window.pid not in possible_windows((f"not-{name}",))
            assert read == []

    @pytest.mark.skipif(sys.platform != "win32", reason="the bridge is a Windows program")
    def test_a_window_of_an_ltspice_given_by_another_name_is_asked_about(self, tmp_path: Path):
        """A configured LTspice whose program has another name can be a
        window. This test's own program stands in for it: with the bridge
        beside it, the bridge is started (and fails, being empty); with no
        program of the names it knows running, it is not."""
        own = psutil.Process().name()
        if possible_windows():
            pytest.skip("an LTspice runs on this machine")
        (tmp_path / BRIDGE_NAME).write_bytes(b"")
        (tmp_path / "default").mkdir()
        (tmp_path / "default" / BRIDGE_NAME).write_bytes(b"")
        sheet = tmp_path / "amp.asc"
        unnamed = OpenWindows.detect([str(tmp_path / "default" / "LTspice.exe")])
        assert unnamed.holding(sheet, SYMBOLS) == []
        named = OpenWindows.detect(
            [str(tmp_path / "default" / "LTspice.exe"), str(tmp_path / own)]
        )
        with pytest.raises(BridgeError, match=r"could not be started"):
            named.holding(sheet, SYMBOLS)

    def test_the_setting_turns_it_off(self):
        windows = OpenWindows.detect(["C:\\anywhere\\LTspice.exe"], enabled=False)
        assert not windows.available
        assert windows.unavailable == "turned off by [schematic] sync_open_window"

    @pytest.mark.skipif(sys.platform == "win32", reason="off Windows there is no bridge to run")
    def test_off_windows_there_is_nothing_to_ask(self, tmp_path: Path):
        (tmp_path / BRIDGE_NAME).write_bytes(b"")
        windows = OpenWindows.detect([str(tmp_path / "LTspice.exe")])
        assert windows.unavailable == "needs the server to run on Windows itself"

    @pytest.mark.skipif(sys.platform != "win32", reason="the bridge is a Windows program")
    def test_on_windows_it_is_the_bridge_beside_a_detected_ltspice(self, tmp_path: Path):
        assert not OpenWindows.detect([str(tmp_path / "LTspice.exe")]).available
        (tmp_path / BRIDGE_NAME).write_bytes(b"")
        assert OpenWindows.detect([str(tmp_path / "LTspice.exe")]).available


# ---------------------------------------------------------------------------
# Starting LTspice for a caller asked to show something in it
# ---------------------------------------------------------------------------


class TestStartingLtspice:
    """Each of the three ways of showing something starts LTspice when no
    window is open; these go through the one that opens a results file."""

    def windows(self, world: Path, start: FakeStart | None) -> OpenWindows:
        return stand_in(world, timeout=LIVENESS_S, start=start)

    def results(self, tmp_path: Path) -> Path:
        results = tmp_path / "run.raw"
        results.write_bytes(b"results")
        return results

    def test_with_no_window_open_it_is_started_and_its_window_waited_for(self, tmp_path: Path):
        world = tmp_path / "world.json"
        write_world(world, [])
        start = FakeStart(world)
        windows = self.windows(world, start)
        assert windows.starts_ltspice
        shown = windows.show_results(self.results(tmp_path))
        assert shown.started
        assert shown.window.pid == STARTED_PID
        assert start.calls == 1
        # It is shown in the window that was started, which had nothing open.
        (window,) = read_world(world)["windows"]
        assert window["shown"] == [str(tmp_path / "run.raw")]
        assert window["designs"] == {}

    def test_an_ended_ltspice_the_bridge_lists_is_no_window_to_show_in(self, tmp_path: Path):
        """Taken for a window, it would be shown in, and its refusal would stop
        the showing instead of LTspice being started for it."""
        world = tmp_path / "world.json"
        write_world(world, [a_window(pid=7, ended=True)])
        start = FakeStart(world)
        shown = self.windows(world, start).show_results(self.results(tmp_path))
        assert shown.started
        assert shown.window.pid == STARTED_PID
        assert start.calls == 1

    @pytest.mark.parametrize("build", BUILDS)
    def test_the_stand_in_start_leaves_what_a_started_ltspice_was_recorded_leaving(
        self, build: str, tmp_path: Path
    ):
        facts = observed(build)
        assert facts["an LTspice started with no document is offered to the bridge as a window"]
        world = tmp_path / "world.json"
        write_world(world, [])
        FakeStart(world)()
        with BridgeSession(fake_command(world), timeout=LIVENESS_S) as session:
            assert [found.pid for found in session.instances()] == [STARTED_PID]
            session.attach(STARTED_PID)
            assert [session.open_designs(), session.active_design()] == facts[
                "it has no document open and none in front"
            ]

    def test_with_a_window_open_nothing_is_started(self, tmp_path: Path):
        world = tmp_path / "world.json"
        write_world(world, [a_window()])
        start = FakeStart(world)
        shown = self.windows(world, start).show_results(self.results(tmp_path))
        assert not shown.started
        assert start.calls == 0

    def test_where_starting_is_not_allowed_nothing_is_started(self, tmp_path: Path):
        world = tmp_path / "world.json"
        write_world(world, [])
        windows = self.windows(world, None)
        assert not windows.starts_ltspice
        with pytest.raises(NoWindow, match="no LTspice window is open, and none is started"):
            windows.show_results(self.results(tmp_path))
        assert read_world(world)["windows"] == []

    def test_a_start_that_fails_is_reported(self, tmp_path: Path):
        world = tmp_path / "world.json"
        write_world(world, [])
        windows = self.windows(world, FakeStart(world, error=OSError("access is denied")))
        with pytest.raises(BridgeError, match="LTspice could not be started: access is denied"):
            windows.show_results(self.results(tmp_path))

    def test_an_ltspice_that_opens_no_window_is_given_up_on(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(ltspice_window, "_STARTED_S", 0.3)  # timing: the wait under test
        world = tmp_path / "world.json"
        write_world(world, [])
        windows = self.windows(world, FakeStart(world, opens_window=False))
        with pytest.raises(BridgeError, match=r"did not open a window within 0\.3 s"):
            windows.show_results(self.results(tmp_path))

    def test_with_no_bridge_there_is_nothing_to_start_for(self, tmp_path: Path):
        started: list[bool] = []
        windows = OpenWindows(None, unavailable="because", start=lambda: started.append(True))
        assert not windows.starts_ltspice
        with pytest.raises(WindowsUnavailable):
            windows.show_results(self.results(tmp_path))
        assert not started

    @pytest.mark.skipif(sys.platform != "win32", reason="the bridge is a Windows program")
    def test_the_setting_decides_whether_the_detected_ltspice_is_started(self, tmp_path: Path):
        (tmp_path / BRIDGE_NAME).write_bytes(b"")
        executable = str(tmp_path / "LTspice.exe")
        assert not OpenWindows.detect([executable]).starts_ltspice
        assert OpenWindows.detect([executable], start_ltspice=True).starts_ltspice
        assert not OpenWindows.detect(
            [executable], enabled=False, start_ltspice=True
        ).starts_ltspice

    @pytest.mark.skipif(sys.platform != "win32", reason="a window is started through Windows")
    def test_the_start_is_of_the_program_alone_and_outside_the_servers_job(self, tmp_path: Path):
        """No document and no settings file are named, so LTspice opens as it
        does for the person; and it is asked for outside the server's job
        where that job lets a process leave, so that it does not end with a
        session. Nothing is started: the start is handed what would be."""
        started: list[tuple[list[str], int]] = []

        class Started:
            returncode: int | None = None

        def spawn(command: list[str], *, creationflags: int, **_streams: object) -> Started:
            started.append((command, creationflags))
            return Started()

        start_in_view(tmp_path / "LTspice.exe", spawn=spawn)
        apart = 0x00000008 | 0x00000200
        assert started == [
            ([str(tmp_path / "LTspice.exe")], apart | windows_job.detached_creation_flags())
        ]

    @pytest.mark.skipif(sys.platform == "win32", reason="off Windows there is no window to start")
    def test_off_windows_nothing_is_started(self, tmp_path: Path):
        with pytest.raises(OSError, match="started through Windows"):
            start_in_view(tmp_path / "LTspice.exe")
