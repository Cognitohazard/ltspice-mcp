"""A sheet someone has open in LTspice, kept in step with its file.

LTspice reads a sheet once. After that the window holds its own copy: a write
to the file changes nothing on screen, and the next save from the window puts
the old sheet back over the new file. An edit made by this server to a sheet
that is open would be invisible until the sheet was reopened and could be lost
without a word. ``OpenWindows`` is what closes that: it finds the windows that
have a file open (``holding``), and replaces what one shows with the committed
sheet (``show``), which LTspice records as one step of that window's undo
history. It reaches the windows through the bridge LTspice ships
(``BridgeSession``), attaching to instances that are already running. The
bridge is never let start one. ``open_sheet`` opens a sheet in a window and ``show_results``
a finished run's results file, each for a caller who was asked to show it
there; with a plot settings file beside it, the results open with its traces
drawn. A results file opened that way stands alone. ``results_from_sheet``
opens the results beside a sheet from the sheet, as a person does with its
Visible Traces command, and LTspice then ties the plot to the sheet: a click
on a net plots it. The bridge has no call for that, so the window's frame is
asked (``LtspiceFrame``).

LTspice reads a results file once and looks for a sheet's results once, as it
opens each. So showing a newer run means closing what is open and opening it
again, and both showings do that themselves instead of leaving it to a person:
a results pane closes without a question, and a sheet is closed only where the
window holds what its file does, so that nothing anyone did there can be lost.

Those three are for a caller who was asked to show something in LTspice, and
each of them, and nothing else, starts LTspice when no window is open
(``start_in_view``, kept with the other starts of LTspice on Windows): where a
person can see it, which is the one start of LTspice anywhere here that is
meant to be seen. What they hand back (``Shown``) says so. Keeping an open
sheet in step, and saying what is open, never start anything.

The file stays the record. Before an edit is committed, the window's copy is
compared with the file, and one that differs holds work nobody saved: the
edit is refused there, because committing it would leave two sheets, each
missing the other's changes. That comparison cannot be of text. LTspice hands
back its own writing of a sheet, and on 26.1.1 that differs from the file it
read in ways that change nothing (recorded from windows; see
``docs/TESTING.md``, "An open window and the bridge"):

- the first line of a sheet written by an older build becomes ``Version 4.1``,
  and the ``SHEET`` line's extent is worked out again;
- wires come back sorted, each from its lower end to its upper one and a level
  one from right to left;
- wires on one line that touch or overlap are one wire, cut wherever another
  wire's end, a pin or a label is on it, and a wire of no length is dropped;
- the wire straight between two pins of one part, which the netlist does not
  hold either, is dropped;
- a symbol's attributes come back in LTspice's own order, the last of one given
  twice, and an attribute or a window that says what the symbol says is dropped;
- a backslash in a symbol's name is doubled;
- a ``GND`` label becomes ``0``, and the same label twice on one point is one;
- a ``u`` multiplier is written as a micro sign;
- text placed off the grid of 8 is moved onto it, and text above size 7 is
  size 7.

``sheet_content`` reads a sheet past all of those, and two sheets are the same
when it reads them the same. Two more things LTspice does on loading a sheet
lose part of it, so the window's copy differs: of two labels on one point only
the last is kept, and a part whose symbol it does not find is left out.

A window that is handed a sheet keeps the wires it would have dropped on
loading it (recorded). So one that only the window has did not come from the
file, and one that only the file has was either dropped as the sheet was opened
or deleted in the window since. ``OpenWindows`` tells the two apart by the
sheet's pane, which is another one once the sheet is closed and opened again: a
wire the pane held at an earlier look was deleted. Where no earlier look shows
it, nothing says which it was (``Comparison.undecided``), and the reply names
the wire, as the file writes it (``LackedWire``), instead of refusing the edit.

LTspice 26.1.1 ends, with everything open in it, when it is handed a sheet with
a part whose symbol it has not loaded and does not find, and also when that
symbol was put beside the sheet after it opened the sheet (recorded). It opens
the same sheet from its file and only leaves the part out. So a window is
handed a sheet only where LTspice has each of its symbols: the window's own
copy places it, or LTspice's library holds it (``OpenWindows._not_loaded``).
Any other sheet is closed there and opened again from its file.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from typing import Literal, NamedTuple

import psutil

from ltspice_mcp.lib.asc_document import (
    Flag,
    Opaque,
    Record,
    SheetHeader,
    Symbol,
    Text,
    Version,
    Wire,
)
from ltspice_mcp.lib.connectivity import GROUND, is_ground
from ltspice_mcp.lib.encoding import decode_spice_bytes, decode_windows_1252
from ltspice_mcp.lib.ltspice_bridge import (
    DEFAULT_TIMEOUT_S,
    LTSPICE_PROGRAM,
    BridgeError,
    BridgeSession,
    Instance,
    Leaving,
    bridge_command,
)
from ltspice_mcp.lib.ltspice_frame import SAVE, VISIBLE_TRACES, LtspiceFrame, SaveQuestion
from ltspice_mcp.lib.ltspice_windows import start_in_view
from ltspice_mcp.lib.nets import Segment, point_on_segment, share_a_length
from ltspice_mcp.lib.proc_kill import running_processes
from ltspice_mcp.lib.sheet import Sheet, SheetPart, and_list, read_sheet_text
from ltspice_mcp.lib.simulator import LIBRARY_PLACE
from ltspice_mcp.lib.symbol_file import SymbolFile
from ltspice_mcp.lib.symbol_library import SymbolLibrary, SymbolResolver, spellings

# The lines that say how a sheet is stored and how far it extends, which
# LTspice writes for itself whatever the file said.
_STORAGE_LINES = frozenset({"Version", "SHEET"})
_MICRO_SIGNS = str.maketrans({"µ": "u", "μ": "u"})
_TEXT_GRID = 8
_LARGEST_TEXT = 7
# An attribute's value where it has none, as a sheet writes it.
_NO_VALUE = '""'
_BACKSLASHES = re.compile(r"\\+")
_BLANK_LINES = re.compile(r"(?:(?<=[\r\n])|^)[ \t]*(?:\r\n|\r|\n)")
_WINDOW = "gui"
_NO_WINDOW = "no LTspice window is open, and none is started for this"
_BATCH = "-b"
"""The argument that makes LTspice run a deck in batch mode, with no window."""
_STARTED_S = 20.0
"""How long a started LTspice is given to offer its window to the bridge. It
takes a second or two; this is a cap on one that never does."""
_OPENED_S = 5.0
"""How long LTspice is given to show the results it was asked to open. Opening
a results file is quick; this is a cap on a window that did nothing."""
_LOOKED_S = 2.0
"""How long a sheet that was already open is given to open its results where
its menu cannot say whether it knows of any. One that knows of them does it
in a fraction of a second however large they are, and one that knows of none
never does: this is how long it takes to tell."""
_SAVED_S = 5.0
"""How long LTspice is given to write a sheet it was told to save. Saving a
sheet is quick; this is a cap on a window that did not."""
_CLOSED_S = 2.0
"""How long LTspice is given to close a pane it was told to close, or to ask
about it. Either takes a moment; this is a cap on a window that did neither."""


class WindowsUnavailable(BridgeError):
    """There is no bridge to ask here: off Windows, turned off, or none installed."""


class ChooseWindow(BridgeError):
    """No one window was chosen to keep its copy of a sheet: more than one
    holds a copy that differs from the file, ``differing``, or the process
    chosen, ``pid``, holds none. Which to keep is the user's choice."""

    def __init__(
        self,
        differing: Sequence[tuple[OpenSheet, Difference]],
        pid: int | None = None,
        *,
        has_it: bool = False,
    ) -> None:
        count = len(differing)
        said = (
            f"{count} LTspice windows hold different copies"
            if count > 1
            else "one LTspice window holds a different copy"
        ) + f" ({copies_by_process(differing)})"
        if pid is not None:
            chosen = "holds the file's copy" if has_it else "does not have the sheet open"
            said = f"LTspice process {pid} {chosen}, and {said}"
        super().__init__(said)


class NotHandedOver(BridgeError):
    """A window was not handed a sheet, because LTspice may not find ``symbols``."""

    def __init__(self, symbols: Sequence[str]) -> None:
        named = and_list([f"'{symbol}'" for symbol in symbols])
        super().__init__(
            "not handed the sheet, because LTspice may not find symbol"
            f"{'s' if len(symbols) > 1 else ''} {named}"
        )


class NoWindow(BridgeError):
    """No LTspice window is open to show something in."""


def _within(seconds: float, every: float, happened: Callable[[], bool]) -> bool:
    """Whether ``happened`` comes true within ``seconds``, asked ``every`` so often.

    Blocks. For what LTspice does in its own time and tells no one of.
    """
    deadline = time.monotonic() + seconds
    while not happened():
        if time.monotonic() >= deadline:
            return False
        time.sleep(every)
    return True


def results_beside(sheet: Path) -> Path:
    """Where LTspice keeps a sheet's own results and looks for them: beside it, under its name."""
    return sheet.with_suffix(".raw")


def _on_text_grid(coordinate: int) -> int:
    # To the nearest grid point, and a coordinate half way between two goes to
    # the one further from zero: 20 becomes 24 and -20 becomes -24.
    steps = math.floor(abs(coordinate) / _TEXT_GRID + 0.5)
    return int(math.copysign(_TEXT_GRID * steps, coordinate))


def _wire_line(run: Segment) -> str:
    """A run of wire as LTspice writes it: from its lower end to its upper one,
    and a level one from right to left."""
    (x1, y1), (x2, y2) = sorted(run, key=lambda end: (end[1], end[0]), reverse=True)
    return Wire(x1, y1, x2, y2).format()[0]


def _kept_attribute(name: str, value: str, symbol: SymbolFile) -> bool:
    """Whether LTspice writes attribute ``name`` of a part back: not one that
    says what the part's symbol says. One with no text is the symbol's own, and
    one written ``""`` is no value, so it stays where the symbol has a value."""
    its_symbols = symbol.attr(name)
    if value == _NO_VALUE:
        return bool(its_symbols)
    return bool(value) and value.translate(_MICRO_SIGNS) != its_symbols.translate(_MICRO_SIGNS)


def _part_entry(part: SheetPart) -> str:
    """A part as one entry: its SYMBOL line, then the lines under it in a fixed
    order, without those that say what its symbol says. Where the server cannot
    use the symbol (``SheetPart.usable``), what it says is not known, and every
    line with a value stays."""
    record = part.record
    symbol = part.symbol.file if part.symbol is not None and part.usable else SymbolFile()
    # A window or an attribute given twice is the last one.
    its_windows = {window.number: window for window in symbol.windows}
    windows = {window.number: window for window in record.windows}
    under = [
        window.format() for window in windows.values() if window != its_windows.get(window.number)
    ]
    under += [
        f"SYMATTR {name} {value}"
        for name, value in record.attributes().items()
        if _kept_attribute(name, value, symbol)
    ]
    under += record.unread
    name = _BACKSLASHES.sub(r"\\\\", record.symbol)
    return "\n".join([f"SYMBOL {name} {record.x} {record.y} {record.rotation}", *sorted(under)])


def _record_lines(record: Record) -> tuple[str, ...]:
    """The entries of a record other than a wire or a part."""
    if isinstance(record, Version | SheetHeader):
        return ()
    if isinstance(record, Flag) and is_ground(record.name):
        record = record.changed(name=GROUND)
    elif isinstance(record, Text):
        record = record.changed(
            x=_on_text_grid(record.x),
            y=_on_text_grid(record.y),
            size=min(record.size, _LARGEST_TEXT),
        )
    elif isinstance(record, Opaque) and (not record.keyword or record.keyword in _STORAGE_LINES):
        return ()
    return tuple(line.rstrip() for line in record.format())


class SheetContent(NamedTuple):
    """What a sheet holds (``sheet_content``), as entries LTspice would write.

    ``left_out`` are the wires LTspice leaves out when it opens a file: each run
    straight between two pins of one part, and each wire of no length.
    ``entries`` are all the rest.
    Two sheets with equal ``entries`` netlist to the same circuit and, those
    runs aside, draw the same picture, whichever of them LTspice wrote.
    """

    entries: list[str]
    left_out: list[str]


def _read(text: str, symbols: SymbolResolver) -> Sheet:
    # A blank line holds nothing, and would part a symbol from its attributes.
    return read_sheet_text(_BLANK_LINES.sub("", text), symbols)


def _ends(wire: Wire) -> Segment:
    return (wire.x1, wire.y1), (wire.x2, wire.y2)


def _left_out(sheet: Sheet) -> set[Segment]:
    """The wires of ``sheet`` LTspice leaves out when it opens a file: each run
    straight between two pins of one part, and each wire of no length."""
    of_no_length = {ends for ends in map(_ends, sheet.document.wires) if ends[0] == ends[1]}
    return {run.segment for run in sheet.nets.dropped} | of_no_length


def left_out_wires(text: str, symbols: SymbolResolver) -> frozenset[str]:
    """The wires a sheet of ``text`` has that LTspice leaves out when it opens a
    file (``SheetContent.left_out``)."""
    return frozenset(_wire_line(run) for run in _left_out(_read(text, symbols)))


def sheet_content(text: str, symbols: SymbolResolver) -> SheetContent:
    """What a sheet holds, read past everything LTspice rewrites on loading it.

    One entry per symbol (with its attributes, in a fixed order), one per run
    of wire and one per other line, each as LTspice writes it. ``symbols``
    finds the sheet's symbols: a wire is cut at their pins, and an attribute
    that says what its symbol says is none.

    The runs are those LTspice nets the sheet by (``connectivity``), which are
    the wires it was recorded writing back.
    """
    sheet = _read(text, symbols)
    entries = [_wire_line(run) for run in sheet.nets.runs]
    entries += [_part_entry(part) for part in sheet.parts]
    labels: set[str] = set()
    for record in sheet.document.records:
        if isinstance(record, Wire | Symbol):
            continue
        lines = _record_lines(record)
        if isinstance(record, Flag):
            # The same label twice on one point is one.
            labels.add(lines[0])
            lines = lines[1:]
        entries += lines
    return SheetContent(
        [entry.translate(_MICRO_SIGNS) for entry in [*entries, *labels]],
        sorted(_wire_line(run) for run in _left_out(sheet)),
    )


@dataclass(frozen=True)
class Difference:
    """How a window's copy of a sheet differs from its file's.

    Each side holds the entries of ``sheet_content`` it has and the other
    lacks, sorted: a symbol with its attributes, a run of wire, or one other
    line. A part whose value changed is on both sides, once with each value.
    """

    only_in_window: tuple[str, ...]
    only_in_file: tuple[str, ...]

    def summary(self, limit: int = 3) -> str:
        """The difference in a sentence, naming up to ``limit`` entries a side.

        An entry is named by its first line, which is enough to recognise the
        change and short enough to put in a refusal.
        """

        def named(entries: tuple[str, ...]) -> str:
            shown = "; ".join(entry.split("\n", 1)[0] for entry in entries[:limit])
            more = len(entries) - limit
            return shown + (f"; and {more} more" if more > 0 else "")

        parts = []
        if self.only_in_window:
            parts.append(f"only in the window: {named(self.only_in_window)}")
        if self.only_in_file:
            parts.append(f"only in the file: {named(self.only_in_file)}")
        return ". ".join(parts)


class LackedWire(NamedTuple):
    """A wire of a file that a window lacks, of those LTspice leaves out when it
    opens the file.

    ``run`` is the wire as LTspice nets it, from pin to pin. ``lines`` are the
    file's own ``WIRE`` lines that draw it: often one with those ends, but it can
    be drawn in several pieces, or by a line that goes on past a pin
    (``goes_on``), which the window then lacks only in part.
    """

    run: Segment
    lines: tuple[str, ...]
    goes_on: bool = False

    @property
    def is_one_line(self) -> bool:
        """Whether one line of the file draws the wire, and nothing else."""
        first, last = self.run
        either_way = {Wire(*first, *last).format()[0], Wire(*last, *first).format()[0]}
        return len(self.lines) == 1 and self.lines[0] in either_way


def _drawn_through(sheet: Sheet, run: Segment) -> list[Wire]:
    """The wires of ``sheet`` as drawn that draw any of ``run``."""
    return [
        wire
        for wire in sheet.document.wires
        if _ends(wire) == run or share_a_length(_ends(wire), run)
    ]


def _lines(wires: Iterable[Wire]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(wire.format()[0] for wire in wires))


def _own_lines(sheet: Sheet, runs: Collection[str]) -> tuple[LackedWire, ...]:
    """``runs``, wires of ``sheet`` that LTspice leaves out, as ``left_out_wires``
    names them, each with the lines of the sheet that draw it."""
    lacked: list[LackedWire] = []
    for run in sorted(_left_out(sheet)):
        if _wire_line(run) in runs:
            drawn = _drawn_through(sheet, run)
            inside = all(point_on_segment(end, *run) for wire in drawn for end in _ends(wire))
            lacked.append(LackedWire(run, _lines(drawn), goes_on=not inside))
    return tuple(lacked)


class Comparison(NamedTuple):
    """A window's copy of a sheet held against its file.

    ``difference`` is how the two differ, or None where they are the same
    sheet. ``undecided`` are then the wires only the file has that LTspice may
    have left out as it opened the sheet, or someone may have deleted in the
    window since.
    """

    difference: Difference | None
    undecided: tuple[LackedWire, ...] = ()


def compare_content(
    file_text: str, window_text: str, symbols: SymbolResolver, earlier: Collection[str] = ()
) -> Comparison:
    """A window's sheet held against its file's (``sheet_content``).

    ``earlier`` are wires the same pane held before (``left_out_wires``). A wire
    LTspice leaves out when it opens the file is a difference where only the
    window has it, and, where only the file has it, if the pane held it earlier.
    Otherwise it is ``undecided``, and listed with the rest where the two differ
    anyway.
    """
    in_file = sheet_content(file_text, symbols)
    in_window = sheet_content(window_text, symbols)
    all_in_file = Counter([*in_file.entries, *in_file.left_out])
    all_in_window = Counter([*in_window.entries, *in_window.left_out])
    only_in_window = all_in_window - all_in_file
    only_in_file = all_in_file - all_in_window
    missing = Counter(in_file.left_out) - all_in_window
    if not only_in_window and only_in_file == missing:
        if not missing:
            return Comparison(None)
        if missing.keys().isdisjoint(earlier):
            return Comparison(None, _own_lines(_read(file_text, symbols), missing))
    return Comparison(
        Difference(
            only_in_window=tuple(sorted(only_in_window.elements())),
            only_in_file=tuple(sorted(only_in_file.elements())),
        )
    )


def content_difference(
    file_text: str, window_text: str, symbols: SymbolResolver, earlier: Collection[str] = ()
) -> Difference | None:
    """How a window's sheet differs from its file's, or None (``compare_content``)."""
    return compare_content(file_text, window_text, symbols, earlier).difference


class LackedSince(NamedTuple):
    """What an edit made of the wires a window lacked before it.

    LTspice would still leave ``left_out``, or part of each, out of the sheet it
    opens, and nets ``netted``: something was joined to them, or their part went.
    Both are drawn as they were, and ``remove_wire`` takes each alone. The rest
    are ``changed``, and named as they were before the edit: they may be drawn
    elsewhere or by other lines now, or ``remove_wire`` takes them only with
    more of the lines that draw them.
    """

    left_out: tuple[LackedWire, ...] = ()
    netted: tuple[LackedWire, ...] = ()
    changed: tuple[LackedWire, ...] = ()


def lacked_since(
    lacked: Collection[LackedWire], committed: str, symbols: SymbolResolver, *, moved: bool
) -> LackedSince:
    """What the edit that wrote ``committed`` made of ``lacked``, the wires a
    window was without before it (``Comparison.undecided``).

    ``moved`` says whether the edit moved anything drawn. Each wire is then
    ``changed``, because a line where one was can be another that landed there.
    Where the edit moved nothing, a wire no longer drawn was removed, and is left
    out of the answer.
    """
    if moved:
        return LackedSince(changed=tuple(lacked))
    sheet = _read(committed, symbols)
    now_left_out = _left_out(sheet)
    left_out: list[LackedWire] = []
    netted: list[LackedWire] = []
    changed: list[LackedWire] = []
    for wire in lacked:
        drawn = _drawn_through(sheet, wire.run)
        if not drawn:
            continue
        if {*_lines(drawn)} != {*wire.lines}:
            changed.append(wire)
        elif any(_wire_line(wire.run) == _wire_line(run) for run in now_left_out):
            left_out.append(wire)
        elif wire.goes_on or any(
            share_a_length(_ends(one), _ends(other)) for one, other in combinations(drawn, 2)
        ):
            changed.append(wire)
        else:
            # Each line draws a part of the wire no other does, and nothing else.
            for ends, lines in ((_ends(each), _lines([each])) for each in drawn):
                if any(share_a_length(ends, run) for run in now_left_out):
                    left_out.append(LackedWire(ends, lines, goes_on=True))
                else:
                    netted.append(LackedWire(ends, lines))
    return LackedSince(tuple(left_out), tuple(netted), tuple(changed))


def compare_with_file(
    on_disk: bytes, window_text: str, symbols: SymbolResolver, earlier: Collection[str] = ()
) -> Comparison:
    """A window's copy of a sheet held against the file's bytes (``compare_content``).

    The file is read both as this server reads it and as LTspice does, which
    differ for a sheet stored as UTF-8: a window showing either reading of the
    file holds nothing of its own. A window that differs has unsaved changes
    or was opened before the file last changed, and nothing tells which.
    ``symbols`` finds the sheet's symbols, which are read from disk: call off
    the event loop.
    """
    as_read_here = decode_spice_bytes(on_disk)
    compared = compare_content(as_read_here, window_text, symbols, earlier)
    as_ltspice_reads = decode_windows_1252(on_disk)
    if compared.difference is not None and as_ltspice_reads != as_read_here:
        as_there = compare_content(as_ltspice_reads, window_text, symbols, earlier)
        if as_there.difference is None:
            return as_there
    return compared


def file_difference(
    on_disk: bytes, window_text: str, symbols: SymbolResolver, earlier: Collection[str] = ()
) -> Difference | None:
    """How a window's copy of a sheet differs from the file's bytes, or None
    (``compare_with_file``)."""
    return compare_with_file(on_disk, window_text, symbols, earlier).difference


@dataclass(frozen=True)
class OpenDesign:
    """A document one LTspice window has open.

    ``path`` is as LTspice spells it. ``active`` says it is the document in
    front in that window. ``text`` is the window's copy, read only when the
    caller asked for this one, and None otherwise. ``earlier`` is as in
    ``OpenSheet``.
    """

    pid: int
    version: str
    path: str
    active: bool
    text: str | None = None
    earlier: frozenset[str] = frozenset()


@dataclass(frozen=True)
class OpenSheet:
    """A file as one LTspice window holds it.

    ``path`` is the path as LTspice spells it, which is what the bridge takes
    back; ``text`` is the window's copy, saved or not. ``earlier`` are the wires
    LTspice leaves out when it opens a file (``left_out_wires``) that the same
    pane is known to have held since it was last handed a sheet.
    """

    pid: int
    version: str
    path: str
    text: str
    earlier: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Shown:
    """Where something was shown, for a caller who was asked to show it there.

    ``window`` is the LTspice window it is in. ``held`` is that window's own
    copy of a sheet it already had open, and None where it opened the file:
    LTspice does not read a file again, so with the copy the caller can say
    whether what the person is shown is the file. ``closed`` is the copy it had
    of a sheet that was open, knew of no results, and was closed and opened
    again so that it would. ``earlier`` is as in ``OpenSheet``, of whichever of
    the two copies there is. ``started`` says LTspice was not running and was
    started for this. ``reopened`` says a plot of the same results was open and
    was closed to show these. ``tied`` says results were opened from their
    sheet, so the plot is tied to it.
    """

    window: Instance
    held: str | None = None
    earlier: frozenset[str] = frozenset()
    started: bool = False
    reopened: bool = False
    closed: str | None = None
    tied: bool = False


@dataclass(frozen=True)
class WindowUpdate:
    """What a window that had a committed sheet open shows after the commit.

    ``refusal`` says why it does not show the committed sheet, and is None
    where it does. ``reopened`` says it did not take the sheet and was closed
    and opened again from the file instead, and ``because`` why it was not even
    handed the sheet (``NotHandedOver``). ``saved`` says the file now holds
    this window's copy, which LTspice saved (``OpenWindows.save``). ``lacks``
    are the wires of the committed sheet it is without where it did not take the
    sheet and needed no other, since what it holds does not differ
    (``Comparison.undecided``).
    """

    refusal: str | None = None
    reopened: bool = False
    because: str | None = None
    saved: bool = False
    lacks: tuple[LackedWire, ...] = ()


@dataclass(frozen=True)
class Saved:
    """A sheet LTspice saved from a window.

    ``window`` is the window's copy as it was read, ``data`` the file LTspice
    wrote from it, and ``others`` each other window that had the sheet open,
    with what it shows after it was handed the saved sheet.
    """

    window: OpenSheet
    data: bytes
    others: list[tuple[OpenSheet, WindowUpdate]]


@dataclass(frozen=True)
class NothingDiffers:
    """The answer to a save or a discard where no window holds a sheet
    different from the file. ``lacking`` is each window that all the same does
    not have every wire of it, with those wires (``Comparison.undecided``)."""

    lacking: tuple[tuple[OpenSheet, tuple[LackedWire, ...]], ...] = ()


def compared_copies(
    sheets: Sequence[OpenSheet], on_disk: bytes, symbols: SymbolResolver
) -> tuple[list[tuple[OpenSheet, Difference]], list[tuple[OpenSheet, tuple[LackedWire, ...]]]]:
    """The windows of ``sheets`` whose copy differs from the file, ``on_disk``,
    each with how, and those whose copy does not and lacks wires of the file all
    the same, each with those (``Comparison.undecided``)."""
    differing: list[tuple[OpenSheet, Difference]] = []
    lacking: list[tuple[OpenSheet, tuple[LackedWire, ...]]] = []
    for each in sheets:
        compared = compare_with_file(on_disk, each.text, symbols, each.earlier)
        if compared.difference is not None:
            differing.append((each, compared.difference))
        elif compared.undecided:
            lacking.append((each, compared.undecided))
    return differing, lacking


def copies_by_process(differing: Sequence[tuple[OpenSheet, Difference]]) -> str:
    """How each window's copy differs from the file, by process, for a reply."""
    return "; ".join(
        f"process {each.pid}: {difference.summary()}" for each, difference in differing
    )


def _as_read(sheet: OpenSheet, symbols: SymbolResolver) -> Callable[[str], bool]:
    """Whether a window's copy is still what ``sheet`` held when it was read."""
    held = left_out_wires(sheet.text, symbols)
    return lambda text: content_difference(sheet.text, text, symbols, held) is None


def _reads_as(
    on_disk: bytes, symbols: SymbolResolver, earlier: Collection[str]
) -> Callable[[str], bool]:
    """Whether a window's copy reads as ``on_disk``, a sheet the file holds or
    held. ``earlier`` is what the window held before (``OpenSheet``)."""
    return lambda text: file_difference(on_disk, text, symbols, earlier) is None


def _same_file(ours: Path, theirs: str) -> bool:
    return os.path.normcase(os.path.abspath(theirs)) == os.path.normcase(os.path.abspath(ours))


def possible_windows(programs: Collection[str] = (LTSPICE_PROGRAM,)) -> frozenset[int]:
    """The process id of every process running here that can be an LTspice
    window: its program is named one of ``programs``, matched as Windows
    matches file names, and it is not running a deck in batch mode (``-b``
    among its arguments), which the bridge did not list (recorded). One whose
    arguments cannot be read is counted.

    Only a process of such a name has its arguments read: reading them can
    take a second of a process that is starting or exiting.
    """
    wanted = {program.casefold() for program in programs}
    found: set[int] = set()
    for process in running_processes(("name",)):
        if (process.info["name"] or "").casefold() not in wanted:
            continue
        try:
            arguments = process.cmdline()
        except (psutil.AccessDenied, psutil.ZombieProcess):
            arguments = []
        except psutil.NoSuchProcess:
            continue
        if _BATCH not in arguments:
            found.add(process.pid)
    return frozenset(found)


def shipped_library() -> SymbolLibrary:
    """The symbols that come with an LTspice that has a bridge: every such build
    keeps them in one place."""
    return SymbolLibrary(build_roots=[Path.home().joinpath(*LIBRARY_PLACE["current"])])


class _Look(NamedTuple):
    """What is remembered of a sheet open in a process: the panes of its title
    when it was last looked at, and the wires its pane has been seen to hold
    since it was last handed a sheet, of those LTspice leaves out when it opens
    a file (``left_out_wires``)."""

    panes: frozenset[int] = frozenset()
    wires: frozenset[str] = frozenset()


class OpenWindows:
    """The LTspice windows on this machine, as far as the bridge shows them.

    ``available`` is False where there is no bridge to ask, and every method
    then raises ``WindowsUnavailable``. ``unavailable`` says why, for
    ``inspect``'s ``capabilities`` query. ``start`` starts LTspice where a person
    can see it; without one, none is ever started. ``running`` gives the
    process ids of the programs running here that can be an LTspice window,
    by default ``possible_windows``. ``library`` holds the symbols that came
    with the LTspice of those windows; without it, none of them is known to be
    found there.
    """

    def __init__(
        self,
        command: Sequence[str] | None,
        *,
        unavailable: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        frame: LtspiceFrame | None = None,
        start: Callable[[], None] | None = None,
        running: Callable[[], Collection[int]] | None = None,
        library: SymbolLibrary | None = None,
    ) -> None:
        self._command = list(command) if command else None
        self.unavailable = None if self._command else (unavailable or "no bridge was found")
        self._timeout = timeout
        self._frame = frame or LtspiceFrame()
        self._start = start if self._command else None
        self._running = running or possible_windows
        self._library = library or SymbolLibrary()
        #: The last look at each sheet open in a process, by process and path.
        self._looks: dict[tuple[int, str], _Look] = {}
        self._looking = threading.Lock()
        self._leaving = Leaving()

    @property
    def starts_ltspice(self) -> bool:
        """Whether LTspice is started for a caller asked to show something in it."""
        return self._start is not None

    @property
    def available(self) -> bool:
        return self._command is not None

    @classmethod
    def detect(
        cls, executables: Iterable[str], *, enabled: bool = True, start_ltspice: bool = False
    ) -> OpenWindows:
        """The windows reachable through the bridge beside one of ``executables``.

        Any 26.1 bridge finds every running instance, so the first one found
        is used, and with ``start_ltspice`` the LTspice it stands beside is the
        one started when no window is open. Native Windows only: under WSL the
        bridge is a Windows program that names Windows paths, and nothing here
        translates them.
        """
        if not enabled:
            return cls(None, unavailable="turned off by [schematic] sync_open_window")
        if sys.platform != "win32":
            return cls(None, unavailable="needs the server to run on Windows itself")
        executables = list(executables)
        # Any configured LTspice with a bridge beside it can be a window,
        # whatever its program is named.
        programs = frozenset(
            {LTSPICE_PROGRAM, *(Path(each).name for each in executables if bridge_command(each))}
        )
        for executable in executables:
            command = bridge_command(executable)
            if command is not None:
                start = functools.partial(start_in_view, Path(executable))
                return cls(
                    command,
                    start=start if start_ltspice else None,
                    running=functools.partial(possible_windows, programs),
                    library=shipped_library(),
                )
        return cls(
            None,
            unavailable="no detected LTspice has ltspice-mcp-bridge.exe beside it (LTspice 26.1 or later)",
        )

    def check(self) -> None:
        """Raise ``WindowsUnavailable``, saying why, where there is no bridge to ask."""
        if self._command is None:
            raise WindowsUnavailable(f"LTspice windows cannot be reached here: {self.unavailable}")

    def _session(self, waits: float = 0.0) -> BridgeSession:
        """A bridge session, ended after the deadline plus ``waits``. Closing it
        does not wait for the bridge to exit (``settle`` does).

        The deadline is for a bridge that stopped answering. ``waits`` is the
        longest a caller waits inside the session on the window itself, for
        a pane to close or for LTspice's answer to a question, which is not
        the bridge's time.
        """
        self.check()
        assert self._command is not None
        return BridgeSession(self._command, timeout=self._timeout + waits, leaving=self._leaving)

    def settle(self) -> bool:
        """Wait until every bridge asked here has exited, and say whether they
        have. One that does not exit is ended, so False is one that Windows did
        not end. Blocks."""
        return self._leaving.settle()

    def _possible_windows(self) -> frozenset[int]:
        """``running``'s answer. Not being able to list the programs running
        here is a ``BridgeError``: whether a window is open cannot be said."""
        try:
            return frozenset(self._running())
        except (psutil.Error, OSError) as error:
            raise BridgeError(
                f"the programs running here could not be listed ({error})"
            ) from error

    @contextlib.contextmanager
    def _windows(self, waits: float = 0.0) -> Iterator[tuple[BridgeSession, list[Instance]]]:
        """A bridge session, ended as ``_session`` ends one, and the windows
        it finds: the instances a person has open.

        Never an instance a bridge started for itself, and never one whose
        process cannot be a window. The bridge lists an LTspice that has
        ended once another program has its process id (recorded), so where
        no process can be a window this raises ``NoWindow`` and starts no
        bridge. The processes are read again once the bridge has answered,
        for an LTspice that started or ended while it was asked.
        """
        self.check()
        self._forget_closed()
        if not self._possible_windows():
            raise NoWindow(_NO_WINDOW)
        with self._session(waits) as session:
            listed = session.instances()
            running = self._possible_windows()
            yield (
                session,
                [
                    instance
                    for instance in listed
                    if instance.mode == _WINDOW and instance.pid in running
                ],
            )

    def _forget_closed(self) -> None:
        """Drop what is remembered of each sheet whose pane is gone: closed, or
        gone with its process."""
        with self._looking:
            for sheet, look in list(self._looks.items()):
                try:
                    there = all(self._frame.is_open(pane) for pane in look.panes)
                except (BridgeError, OSError):
                    there = False
                if not there:
                    del self._looks[sheet]

    def _copy(
        self, session: BridgeSession, pid: int, spelled: str, symbols: SymbolResolver | None
    ) -> tuple[str, frozenset[str]]:
        """The copy the attached window ``pid`` holds of the document it spells
        ``spelled``, and what ``_looked`` says of a sheet, whose symbols
        ``symbols`` finds; None for a document that is no sheet."""
        text = session.design_text(spelled)
        if symbols is None:
            return text, frozenset()
        return text, self._looked(pid, spelled, left_out_wires(text, symbols))

    def _looked(
        self, pid: int, spelled: str, wires: frozenset[str], *, handed: bool = False
    ) -> frozenset[str]:
        """Note that process ``pid`` holds ``wires`` in ``spelled``, of those
        LTspice leaves out when it opens a file, and return the ones the same
        pane held at the looks before.

        A pane is known by its window, which goes when its sheet is closed. A
        title can be on the panes of two sheets, so all of its panes must be
        those of the look before. Where they are not, or cannot be asked for,
        nothing is known of before. A pane ``handed`` a sheet starts anew: what
        it held until then was settled by whoever handed it.
        """
        try:
            panes = frozenset(self._frame.panes_titled(pid, Path(spelled).name))
        except (BridgeError, OSError):
            panes = frozenset()
        sheet = pid, os.path.normcase(spelled)
        with self._looking:
            look = self._looks.pop(sheet, _Look())
            earlier = frozenset() if handed or panes != look.panes else look.wires
            if panes:
                self._looks[sheet] = _Look(panes, earlier | wires)
        return earlier

    @staticmethod
    def _spelling(session: BridgeSession, path: Path) -> str | None:
        """How the attached window spells ``path``, or None when it does not have it open."""
        return next((each for each in session.open_designs() if _same_file(path, each)), None)

    @classmethod
    def _having(
        cls, session: BridgeSession, windows: Sequence[Instance], path: Path
    ) -> Iterator[tuple[Instance, str]]:
        """Each of ``windows`` that has ``path`` open, with the path as it spells it.

        The session is attached to that window while the caller holds the pair.
        """
        for window in windows:
            session.attach(window.pid)
            spelled = cls._spelling(session, path)
            if spelled is not None:
                yield window, spelled

    @staticmethod
    def _to_show_in(windows: list[Instance]) -> list[Instance]:
        """``windows``, for a caller with something to show: raises ``NoWindow`` for none."""
        if not windows:
            raise NoWindow(_NO_WINDOW)
        return windows

    def _holder(
        self, session: BridgeSession, windows: list[Instance], path: Path
    ) -> tuple[Instance, str | None]:
        """The window of ``windows`` to show ``path`` in, and how it spells the
        path if it has it open.

        The first window that has the file open, else the first window and
        None; the session is left attached to it. Raises ``NoWindow`` for none.
        """
        windows = self._to_show_in(windows)
        for window, spelled in self._having(session, windows, path):
            return window, spelled
        if len(windows) > 1:
            session.attach(windows[0].pid)
        return windows[0], None

    def _starting(self, show: Callable[[], Shown]) -> Shown:
        """``show``, with LTspice started for it when no window is open.

        With a window open, or where starting LTspice is not allowed, this is
        ``show`` alone. Otherwise LTspice is started, its window is waited
        for, and ``show`` is asked again, so ``show`` must have done nothing
        when it raises ``NoWindow``. Raises ``BridgeError`` when LTspice
        cannot be started and when it opens no window in time.
        """
        try:
            return show()
        except NoWindow:
            if self._start is None:
                raise
        try:
            self._start()
        except OSError as error:
            raise BridgeError(f"LTspice could not be started: {error}") from error

        def offered() -> bool:
            # A bridge asked while LTspice is still coming up may not answer.
            with contextlib.suppress(BridgeError), self._windows() as (_session, windows):
                return bool(windows)
            return False

        if not _within(_STARTED_S, 0.5, offered):
            raise BridgeError(
                f"LTspice was started and did not open a window within {_STARTED_S:g} s"
            )
        return replace(show(), started=True)

    def holding(self, path: Path, symbols: SymbolResolver) -> list[OpenSheet]:
        """Every window that has the sheet ``path`` open, with the sheet as it
        holds it. ``symbols`` finds the sheet's symbols.

        Blocks for the bridge's answer. Raises ``BridgeError`` when the bridge
        cannot say, which is not the same answer as "no window has it".
        """
        try:
            with self._windows() as (session, windows):
                return [
                    OpenSheet(
                        window.pid,
                        window.version,
                        spelled,
                        *self._copy(session, window.pid, spelled, symbols),
                    )
                    for window, spelled in self._having(session, windows, path)
                ]
        except NoWindow:
            return []

    def designs(
        self, symbols_of: Callable[[str], SymbolResolver | None] = lambda _path: None
    ) -> tuple[int, list[OpenDesign]]:
        """How many windows there are, and every document open in them.

        The window's copy of a sheet is read where ``symbols_of`` gives, for its
        path, what finds its symbols, which is how a caller keeps to the files
        it may read.
        Blocks; raises ``BridgeError`` when there is no bridge to ask or it
        cannot say.
        """
        found: list[OpenDesign] = []
        try:
            with self._windows() as (session, windows):
                for window in windows:
                    session.attach(window.pid)
                    in_front = session.active_design()
                    for spelled in session.open_designs():
                        symbols = symbols_of(spelled)
                        text, earlier = (
                            (None, frozenset())
                            if symbols is None
                            else self._copy(session, window.pid, spelled, symbols)
                        )
                        found.append(
                            OpenDesign(
                                pid=window.pid,
                                version=window.version,
                                path=spelled,
                                active=in_front is not None
                                and _same_file(Path(in_front), spelled),
                                text=text,
                                earlier=earlier,
                            )
                        )
                return len(windows), found
        except NoWindow:
            return 0, []

    def open_sheet(self, path: Path, symbols: SymbolResolver | None) -> Shown:
        """Open a sheet or netlist in an LTspice window and put it in front.
        ``symbols`` finds a sheet's symbols, and is None for a netlist.

        A window that already has the file open shows the copy it holds, which
        is handed back; otherwise the first window opens it from the file.
        For a caller who was asked to show it, so LTspice is started when no
        window is open. Blocks; raises ``BridgeError`` when there is no
        bridge, when no window is open and none may be started, or when
        LTspice refuses the file.
        """

        def show() -> Shown:
            with self._windows() as (session, windows):
                window, spelled = self._holder(session, windows, path)
                held, earlier = None, frozenset()
                if spelled is None:
                    session.open_design(str(path))
                else:
                    held, earlier = self._copy(session, window.pid, spelled, symbols)
                session.bring_to_front(spelled or str(path))
                return Shown(window, held, earlier)

        return self._starting(show)

    def show_results(self, results: Path) -> Shown:
        """Open a results file in an LTspice window, in front, on its own.

        A window that already has the file open goes on showing what it read
        of it and of the plot settings beside it, so that pane is closed
        first and ``reopened`` says so; traces someone added to it by hand go
        with it. For a caller who was asked to show it, so LTspice is started
        when no window is open. Blocks; raises ``BridgeError`` when there is
        no bridge, when no window is open and none may be started, when the
        open pane does not close, or when LTspice refuses the file.
        """

        def show() -> Shown:
            with self._windows(waits=_CLOSED_S) as (session, windows):
                window = self._to_show_in(windows)[0]
                session.attach(window.pid)
                reopened = self._close_results(session, window.pid, results)
                session.show_results(str(results))
                return Shown(window, reopened=reopened)

        return self._starting(show)

    def _free(self, pid: int) -> None:
        """Raise ``BridgeError`` while LTspice process ``pid`` waits on a box of its own."""
        if not self._frame.takes_input(pid):
            raise BridgeError(
                "LTspice is waiting for an answer to a box of its own, so nothing was "
                "closed in it; answer that box and ask again"
            )

    def _pane_in_front(
        self,
        session: BridgeSession,
        pid: int,
        path: Path,
        spelled: str,
        in_front: Callable[[], str | None],
    ) -> int | None:
        """The pane of ``path`` in the attached window ``pid``, put in front; None
        when the window does not have it open.

        A pane is titled with its file's name, which the results of two runs
        of one deck share, and two sheets can, so the file is found by path:
        the bridge puts ``spelled`` in front, which does nothing with a file
        that is not open, and ``in_front`` asks it what is in front then.
        Where that is ``path``, the first pane of its title is the one
        (recorded). The frame is asked only then, so a file that is not open
        is shown where the frame cannot be reached.
        """
        session.bring_to_front(spelled)
        shown = in_front()
        if shown is None or not _same_file(path, shown):
            return None
        return self._frame.pane(pid, path.name)

    def _close_results(self, session: BridgeSession, pid: int, results: Path) -> bool:
        """Close the pane showing ``results`` in the attached window ``pid``.

        False when the window does not have that file open. Raises
        ``BridgeError`` when it is open and does not close.
        """
        pane = self._pane_in_front(session, pid, results, str(results), session.results_in_front)
        if pane is None:
            return False
        self._free(pid)
        self._frame.close(pane)
        # A pane closes in a moment, so this looks often.
        if not _within(_CLOSED_S, 0.02, lambda: not self._frame.is_open(pane)):
            raise BridgeError(
                f"LTspice has {results.name} open and did not close it within "
                f"{_CLOSED_S:g} s, so it goes on showing the results it read; close "
                "that plot there and ask again"
            )
        return True

    def results_from_sheet(
        self, sheet: Path, place: Callable[[bool], None], symbols: SymbolResolver
    ) -> Shown:
        """Open the results beside ``sheet`` from the sheet, tied to it. Blocks.

        ``place`` is called to put the results beside the sheet, and the
        sheet's Visible Traces command then opens them. It is told whether a
        pane of the results beside the sheet was closed for it (below), so a
        caller whose ``place`` raises still knows what the window lost. The window's own copy
        of the sheet is handed back when it already had the sheet open, as
        ``open_sheet`` does. For a caller who was asked to show them, so
        LTspice is started when no window is open.

        A window that already has those results open goes on showing what
        it read, and with them open its command asks the person which traces
        to show. So that pane is closed first, before ``place`` is called,
        which LTspice does without a question and without saving anything;
        traces someone added to it by hand go with it, and ``reopened`` says
        that it was done.

        LTspice looks for a sheet's results as it opens the sheet, and
        afterwards knows of none but those of a run it made there. So a sheet
        no window has open is opened only once ``place`` has been called. One
        that was open before it had any knows of none, which its menu shows
        by turning the command off (recorded), and is closed and opened
        again, and its copy handed back as ``closed``: its place in
        the window and its undo history go with it, and nothing else, because
        it is closed only where the window holds what the file does
        (``_close_sheet``), by ``symbols``, which finds the sheet's symbols.
        Where it holds anything else, the results are
        opened on their own instead: ``tied`` is False, and ``held`` is what
        the window holds.

        Raises ``BridgeError`` when a pane does not close, when there is no
        bridge, when no window is open and none may be started, when the
        sheet cannot be put in front, and when this build has no such
        command; what ``place`` raises is the caller's.
        """
        return self._starting(lambda: self._results_from_sheet(sheet, place, symbols))

    def _results_from_sheet(
        self, sheet: Path, place: Callable[[bool], None], symbols: SymbolResolver
    ) -> Shown:
        results = results_beside(sheet)
        with self._windows(waits=_CLOSED_S) as (session, windows):
            window, spelled = self._holder(session, windows, sheet)
            held, earlier = (
                (None, frozenset())
                if spelled is None
                else self._copy(session, window.pid, spelled, symbols)
            )
            reopened = self._close_results(session, window.pid, results)
        place(reopened)
        if held is None:
            if self._open_from_sheet(window.pid, sheet, _OPENED_S):
                return Shown(window, reopened=reopened, tied=True)
            raise BridgeError(f"LTspice did not open {results.name} within {_OPENED_S:g} s")
        with self._session() as session:
            session.attach(window.pid)
            self._sheet_in_front(session, sheet)
        # Where the menu cannot say, the command is tried and given a while.
        knows = self._frame.command_enabled(window.pid, VISIBLE_TRACES)
        if knows is not False and self._visible_traces(
            window.pid, sheet, _OPENED_S if knows else _LOOKED_S
        ):
            return Shown(window, held, earlier, reopened=reopened, tied=True)
        with self._session(waits=2 * _CLOSED_S) as session:
            session.attach(window.pid)
            spelled = self._spelling(session, sheet)
            known = earlier | left_out_wires(held, symbols)
            unsaved = (
                None
                if spelled is None  # closed by someone since
                else self._close_sheet(
                    session,
                    window.pid,
                    sheet,
                    spelled,
                    held,
                    may_lose=_reads_as(sheet.read_bytes(), symbols, known),
                )
            )
            if unsaved is not None:
                session.show_results(str(results))
                return Shown(window, unsaved, known, reopened=reopened)
            self._sheet_in_front(session, sheet)
        if self._visible_traces(window.pid, sheet, _OPENED_S):
            return Shown(window, None, earlier, reopened=reopened, closed=held, tied=True)
        raise BridgeError(
            f"LTspice opened {sheet.name} again and did not open {results.name} within "
            f"{_OPENED_S:g} s"
        )

    def _sheet_in_front(self, session: BridgeSession, sheet: Path) -> None:
        """Open ``sheet`` in the attached window where it is not open, and put it in front.

        Raises ``BridgeError`` when it is not in front then: the command that
        opens its results goes to whatever is.
        """
        spelled = self._spelling(session, sheet)
        if spelled is None:
            session.open_design(str(sheet))
        session.bring_to_front(spelled or str(sheet))
        in_front = session.active_design()
        if in_front is None or not _same_file(sheet, in_front):
            raise BridgeError(f"{sheet.name} could not be put in front in LTspice")

    def _visible_traces(self, pid: int, sheet: Path, seconds: float) -> bool:
        """Send the sheet in front in window ``pid`` its Visible Traces command:
        whether a pane of its results opened within ``seconds``.

        What is waited for is a pane of the results' name that was not there
        before, since the results of another run of that name may be open on
        their own.
        """
        results = results_beside(sheet).name
        before = set(self._frame.panes_titled(pid, results))
        self._frame.send(pid, VISIBLE_TRACES)
        return _within(
            seconds,
            0.05,
            lambda: any(pane not in before for pane in self._frame.panes_titled(pid, results)),
        )

    def _open_from_sheet(self, pid: int, sheet: Path, seconds: float) -> bool:
        """``_sheet_in_front`` and then ``_visible_traces``."""
        with self._session() as session:
            session.attach(pid)
            self._sheet_in_front(session, sheet)
        return self._visible_traces(pid, sheet, seconds)

    def _close_sheet(
        self,
        session: BridgeSession,
        pid: int,
        sheet: Path,
        spelled: str,
        held: str,
        *,
        may_lose: Callable[[str], bool],
    ) -> str | None:
        """Close ``sheet``, open in the attached window ``pid`` as ``spelled``, so
        that opened again it reads the file. Returns None once it is closed.

        Only where ``may_lose`` says of the window's copy that closing it
        without saving loses nothing the caller may not lose: ``held`` is what
        the window held when the caller last read it, and where it may not be
        lost the sheet is left open and what it holds is returned. LTspice
        asks whether to save a sheet it counts changed before closing it,
        which every sheet the bridge handed text to is, even one that reads as
        its file does (recorded). While it asks nobody can change the sheet
        and the bridge still reads it, so it is read again then: the answer is
        No where ``may_lose`` still says so, and otherwise Cancel, which leaves
        it as it was.
        """
        if not may_lose(held):
            return held
        pane = self._pane_in_front(session, pid, sheet, spelled, session.active_design)
        if pane is None:
            raise BridgeError(f"{sheet.name} could not be put in front in LTspice")
        self._free(pid)
        self._frame.close(pane)
        question: SaveQuestion | None = None

        def closed_or_asked() -> bool:
            nonlocal question
            question = self._frame.save_question(pid)
            return question is not None or not self._frame.is_open(pane)

        if not _within(_CLOSED_S, 0.02, closed_or_asked):
            raise BridgeError(f"LTspice did not close {sheet.name} within {_CLOSED_S:g} s")
        if question is None:
            return None
        now = session.design_text(spelled)
        keep = not _same_file(sheet, question.path) or not may_lose(now)
        self._frame.answer(question, discard=not keep)
        # Cancelled, the box goes; answered No, the sheet goes after it.
        gone = question.box if keep else pane
        if not _within(_CLOSED_S, 0.02, lambda: not self._frame.is_open(gone)):
            raise BridgeError(f"LTspice did not take its answer about {sheet.name}")
        return now if keep else None

    def save(
        self, sheet: Path, on_disk: bytes, symbols: SymbolResolver, pid: int | None = None
    ) -> Saved | NothingDiffers:
        """Have LTspice save ``sheet`` from the window whose copy differs from the
        file, ``on_disk``, as its Save command does. ``symbols`` finds the
        sheet's symbols. Blocks.

        Where more than one window holds a different copy, ``pid`` is the
        process of the one the user chose to keep. Where no window holds a
        copy different from the file nothing is saved, and it is
        ``NothingDiffers``. Each other window
        that has the sheet open is handed the saved sheet, as after a commit,
        and a window with a copy of its own loses it there, which the user's
        choice allows: a second LTspice keeps its copy when the first saves
        (recorded). LTspice writes the sheet in its own way, so the file's
        bytes change even where its content is the window's, and a sheet an
        older build wrote is saved as LTspice 26 writes one (recorded). Only
        for a caller whose user agreed to keep the changes made in that window.

        Raises ``ChooseWindow`` when ``pid`` is not given and more than one
        window holds a different copy, or when ``pid`` holds none, and
        ``BridgeError`` when there is no bridge, when the sheet cannot be put
        in front, while LTspice waits on a box of its own, and when the file
        does not come to hold the window's copy in time.
        """
        holding = self.holding(sheet, symbols)
        differing, lacking = compared_copies(holding, on_disk, symbols)
        if not differing:
            return NothingDiffers(tuple(lacking))
        chosen = [each for each, _ in differing if pid is None or each.pid == pid]
        if len(chosen) != 1:
            has_it = any(each.pid == pid for each in holding)
            raise ChooseWindow(differing, pid, has_it=has_it)
        (window,) = chosen
        data = self._save_window(window, on_disk, symbols)
        others = [each for each in holding if each is not window]
        updates = self.show_each(others, window.text, symbols)
        return Saved(window, data, list(zip(others, updates, strict=True)))

    def _save_window(self, sheet: OpenSheet, on_disk: bytes, symbols: SymbolResolver) -> bytes:
        """Send ``sheet``'s window the sheet menu's Save, and return the file
        once it holds the window's copy.

        A box LTspice shows instead, such as for a write-protected file, is
        quoted and answered with Cancel, which leaves the window's copy as it
        was (recorded).
        """
        path = Path(sheet.path)
        with self._session() as session:
            session.attach(sheet.pid)
            self._sheet_in_front(session, path)
            self._free(sheet.pid)
            self._frame.send(sheet.pid, SAVE)
        saved: list[bytes] = []

        def written() -> bool:
            try:
                now = path.read_bytes()
            except OSError:
                return False
            if now != on_disk and file_difference(now, sheet.text, symbols) is None:
                saved.append(now)
            return bool(saved)

        if not _within(
            _SAVED_S, 0.05, lambda: written() or not self._frame.takes_input(sheet.pid)
        ):
            raise BridgeError(f"LTspice did not save {path.name} within {_SAVED_S:g} s")
        if not saved:
            asked = " ".join(self._frame.dismiss_boxes(sheet.pid))
            raise BridgeError(f"LTspice did not save {path.name}; it showed a box: {asked}")
        return saved[-1]

    def discard(
        self, sheet: Path, on_disk: bytes, symbols: SymbolResolver
    ) -> list[tuple[OpenSheet, WindowUpdate]] | NothingDiffers:
        """Close ``sheet`` without saving in each window whose copy differs from
        the file, ``on_disk``, and open it there again from the file.
        ``symbols`` finds the sheet's symbols. Blocks.

        Returns each such window that still has the sheet open, with what it
        shows then; ``NothingDiffers`` when no window holds a different copy.
        Only for a
        caller whose user agreed to drop the changes made in those windows: a
        window whose copy changes before LTspice has asked about it is left
        open, with the reason. Raises ``BridgeError`` when the windows cannot
        be asked.
        """
        differing, lacking = compared_copies(self.holding(sheet, symbols), on_disk, symbols)
        if not differing:
            return NothingDiffers(tuple(lacking))
        updates = [(each, self._discarded(each, symbols)) for each, _ in differing]
        return [(each, update) for each, update in updates if update is not None]

    def _discarded(self, sheet: OpenSheet, symbols: SymbolResolver) -> WindowUpdate | None:
        """Close ``sheet`` in its window without saving, if it still holds the
        copy it held when read, and open it again from the file. None where
        the window no longer has it open, so holds nothing to drop."""
        try:
            came = self._closed_and_opened(sheet, _as_read(sheet, symbols))
        except BridgeError as error:
            return WindowUpdate(f"it could not be closed and opened again: {error}")
        if came == "gone":
            return None
        if came == "left open":
            return WindowUpdate("its copy changed after it was read, so it was left open")
        return WindowUpdate(reopened=True)

    def _closed_and_opened(
        self,
        sheet: OpenSheet,
        may_lose: Callable[[str], bool],
        *,
        settled: Callable[[str], bool] = lambda _held: False,
    ) -> Literal["gone", "settled", "left open", "reopened"]:
        """Close ``sheet`` in its window as ``_close_sheet`` does, with
        ``may_lose``, and open it there again from the file, in front.

        Says what came of it: the window no longer has the sheet open, it
        already holds what ``settled`` looks for, it was left open, or it was
        closed and opened again. Raises ``BridgeError``.
        """
        path = Path(sheet.path)
        with self._session(waits=2 * _CLOSED_S) as session:
            try:
                session.attach(sheet.pid)
            except BridgeError:
                return "gone"  # and its copy with it
            spelled = self._spelling(session, path)
            if spelled is None:
                return "gone"
            held = session.design_text(spelled)
            if settled(held):
                return "settled"
            if (
                self._close_sheet(session, sheet.pid, path, spelled, held, may_lose=may_lose)
                is not None
            ):
                return "left open"
            self._sheet_in_front(session, path)
        return "reopened"

    def show(self, sheet: OpenSheet, text: str, symbols: SymbolResolver) -> None:
        """Replace what ``sheet``'s window shows with ``text``. ``symbols`` finds
        the sheet's symbols. Blocks; raises ``BridgeError``. Where LTspice might
        end on the sheet that is ``NotHandedOver``, and it is asked nothing."""
        if missing := self._not_loaded(sheet.text, text, symbols):
            raise NotHandedOver(missing)
        with self._session() as session:
            session.attach(sheet.pid)
            session.replace_design_text(sheet.path, text)
            # The window has taken it, whatever comes of asking what it then holds.
            with contextlib.suppress(BridgeError):
                holds = left_out_wires(session.design_text(sheet.path), symbols)
                self._looked(sheet.pid, sheet.path, holds, handed=True)

    def _not_loaded(self, held: str, text: str, symbols: SymbolResolver) -> list[str]:
        """The symbols of a sheet of ``text`` that the LTspice whose window holds
        the sheet as ``held`` is not known to have: one the server does not find
        either, and one that ``held`` does not place and LTspice's library does
        not hold. One beside the sheet or in a folder the server was given may
        have come after LTspice opened the sheet, or be where it does not look."""

        def spelled(part: SheetPart) -> str:
            return spellings(part.symbol_name)[0].casefold()

        shipped = self._library.for_sheet(None)
        loaded = {spelled(part) for part in _read(held, symbols).parts}
        return list(
            dict.fromkeys(
                part.symbol_name
                for part in _read(text, symbols).parts
                if part.symbol is None
                or (spelled(part) not in loaded and shipped.load(part.symbol_name) is None)
            )
        )

    def show_each(
        self, sheets: Sequence[OpenSheet], text: str, symbols: SymbolResolver
    ) -> list[WindowUpdate]:
        """``show`` for every window, which ``text`` was written to the file
        over, and what each window shows then. ``symbols`` finds the sheet's
        symbols.

        In a window that does not take the sheet, or is not handed it, the sheet
        is closed and opened again from the file (``_reopened``), where the window
        still holds what it held when it was read. One that cannot be updated
        either way is an answer saying why, never an exception: the file is
        already committed when this runs, and a window left behind is a fact about
        that window.
        """
        updates: list[WindowUpdate] = []
        for sheet in sheets:
            try:
                self.show(sheet, text, symbols)
            except BridgeError as error:
                updates.append(self._reopened(sheet, text, error, symbols))
            else:
                updates.append(WindowUpdate())
        return updates

    def _reopened(
        self, sheet: OpenSheet, text: str, error: BridgeError, symbols: SymbolResolver
    ) -> WindowUpdate:
        """Close ``sheet`` in its window and open the file there, for a window
        that ``show`` did not hand ``text`` (``error``).

        What the window holds then decides it. ``text``: a request that timed
        out was carried out after all. What it held when it was read, which
        the caller may replace: it is closed and opened again. Anything else
        holds changes made there since, and is left open. A window that no
        longer has the sheet open shows no old copy and is left as it is.
        """
        lacks: tuple[LackedWire, ...] = ()

        def settled(held: str) -> bool:
            nonlocal lacks
            difference, lacks = compare_content(text, held, symbols)
            return difference is None

        try:
            came = self._closed_and_opened(sheet, _as_read(sheet, symbols), settled=settled)
        except BridgeError as again:
            return WindowUpdate(f"{error}; closing it and opening it again failed too: {again}")
        if came == "gone":
            return WindowUpdate(str(error))
        if came == "settled":
            return WindowUpdate(lacks=lacks)
        if came == "left open":
            return WindowUpdate(
                f"{error}; it was not closed and opened again, because it holds "
                "changes made there since"
            )
        because = str(error) if isinstance(error, NotHandedOver) else None
        return WindowUpdate(reopened=True, because=because)
