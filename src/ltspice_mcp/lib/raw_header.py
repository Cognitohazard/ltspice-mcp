"""Bounded, dependency-free preflight of a complete RAW snapshot.

This module validates every plot before a decoder can allocate trace arrays.
It preserves header facts without interpreting engineering units or axes.
The caller supplies finite budgets, an authorized immutable file, and any
known producing dialect. Capture, deadlines, worker memory, companion logs,
and dependency decoding belong to the caller. A successful preflight does
not make an inline third-party decoder safe.

Binary widths follow spicelib 1.5.1's PlotData trace construction: LTspice
uses an eight-byte first real variable and four-byte remaining variables
(all eight with ``double``); complex variables occupy sixteen bytes.
ngspice/Xyce use eight-byte real or sixteen-byte complex variables; in a
text payload ngspice can write one variable of a complex plot as real
numbers, which then take eight (``_Scanner.text_payload``). QSPICE
uses eight bytes for the first complex variable and sixteen for the rest.
FastAccess changes ordering, not total length. LTspice's layouts are checked
against files LTspice 26 and LTspice XVII wrote (the recorded fixtures
``docs/TESTING.md`` describes): every analysis below, stepped runs, double
precision, uncompressed, FastAccess and text. QSPICE and Xyce have
source-defined synthetic coverage; unrecognized flags, LTspice analysis
layouts and Xyce text footers refuse.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import BinaryIO, Literal

from ltspice_mcp.lib.encoding import eight_bit_codec


class RawHeaderError(ValueError):
    """The complete RAW input is malformed or unsupported."""


class RawHeaderRefused(RawHeaderError):
    """A header this reader refuses from its own check of the file's bytes:
    nothing outside the check ran, so the worker that read it stays as clean as
    a new one and its tree is kept. Raised only where the check is the reader's
    own; a check that wraps another library's error, or a fact of the file
    system rather than of the bytes, raises ``RawHeaderError`` itself. The
    caller is told of it as ``RawHeaderError``, as before."""

    parser_keeps = True
    parser_type_name = "RawHeaderError"


class RawHoldsNoPointError(RawHeaderError):
    """The results file holds no point: it is empty, or its first plot
    declares none. A simulator that stopped before its first solution writes
    either one (LTspice 26 an empty file, LTspice XVII a header of zero
    points), so the run's log, not the file, says what happened.

    ``parser_code`` is the code the parser worker reports it under.
    """

    parser_code = "raw_holds_no_point"
    parser_keeps = True
    #: The bytes after the plot's header, another plot's among them.
    held_bytes: int | None = None


class RawCountNotWrittenError(RawHoldsNoPointError):
    """The results file's first plot declares no point, a count LTspice
    writes until such a plot ends, and holds bytes after its header: a run
    stopped before the plot ended leaves it (recorded for an AC sweep on both
    LTspice builds, ``raw/ac_killed``). What LTspice's own reader reads of it
    is not recorded, so nothing is read; the message says what the file
    holds. So does the text (``Values:``) file of any writer whose plot
    declares no point and has content after its header, as ngspice leaves one
    for a run that did not end: its points are not read either. So does a file
    whose first plot declares none and that holds points no read counts
    (``parser_worker._preflight``).

    ``parser_code`` is the code the parser worker reports it under, so the
    caller can say where to learn whether the run ended; ``held_bytes``, the
    bytes after the header, crosses to the caller as a field of the refusal
    (``parser_facts``), not as text read back out of the message.
    """

    parser_code = "raw_count_not_written"

    @property
    def parser_facts(self) -> dict[str, int]:
        """The numbers the parser worker reports beside the message."""
        return {} if self.held_bytes is None else {"held_bytes": self.held_bytes}


class RawHoldsNoSignalError(RawHoldsNoPointError):
    """The results file's first plot declares no variable, so it holds no
    signal. LTspice 26 writes one for a ``.save`` of only a node the circuit
    lacks (``ltspice26/raw/save_only_missing``), and its log gives no reason;
    the file is whole, so the run's log, not the file, says what happened.
    """

    parser_code = "raw_holds_no_signal"
    # Inherits parser_keeps: like an empty plot, it is the file's answer, and
    # the worker that read it is as clean as before.


class RawLimitError(RawHeaderError):
    """A caller-supplied preflight budget was exceeded."""


class RawTooLargeError(RawLimitError):
    """The traces a read would keep hold more numbers than one read keeps.

    ``parser_code`` is the code the parser worker reports it under, so the
    caller can say what to do instead of only that the read failed.
    """

    parser_code = "too_large"
    parser_keeps = True

    def __init__(self, numeric_bytes: int, limit: int, *, chosen: bool) -> None:
        # A whole file's count stops at the plot that crosses the limit.
        traces = "the chosen traces hold" if chosen else "its traces hold at least"
        super().__init__(
            f"numeric_bytes limit exceeded: {traces} {_size(numeric_bytes)} of numbers "
            f"(at the widths the file stores them), over the {_size(limit)} one read keeps"
        )
        self.numeric_bytes = numeric_bytes
        self.limit = limit


class RawTooLargeToDecodeError(RawLimitError):
    """What a selective read keeps fits, but decoding it would hold more
    numbers than the decoder may (``raw_decode.numbers_held``): a plot stored
    a point at a time is decoded whole, and one in LTspice's Fast Access layout
    each kept trace whole, before a window cuts it. The message says which,
    and what reads less.

    ``parser_code`` is the code the parser worker reports it under.
    """

    parser_code = "too_large_to_decode"
    parser_keeps = True

    def __init__(self, held: int, limit: int, *, point_ordered: bool) -> None:
        if point_ordered:
            why = (
                "the file stores its numbers a point at a time, so reading any of its "
                f"traces decodes all of them: {_size(held)} of numbers, over the "
                f"{_size(limit)} a selective read may decode. If LTspice wrote it, convert "
                "it to LTspice's Fast Access layout, which stores each trace whole so that "
                "a read decodes only the traces it keeps: run LTspice with -FastAccess and "
                "the .raw file's path, then choose the signals you need"
            )
        else:
            why = (
                "each trace it keeps is decoded whole along the axis, before a window "
                f"cuts it: {_size(held)} of numbers, over the {_size(limit)} a selective "
                "read may decode. Choose fewer signals (signals=[...]), or read them in "
                "more than one load"
            )
        super().__init__(why)
        self.held = held
        self.limit = limit


def _size(count: int) -> str:
    """A byte count as a reader takes it in."""
    mib = 1024 * 1024
    return f"{count / mib:.0f} MiB" if count >= 10 * mib else f"{count:,} bytes"


class RawDialectError(RawHeaderError):
    """Dialect evidence is ambiguous or contradictory."""


class RawDialectNotNamedError(RawDialectError):
    """Nothing names the simulator that wrote the file: no ``dialect`` was
    given, no job produced it, its header has no ``Command:`` line naming one,
    and its layout matches no profile. ngspice writes such a header
    (``tests/fixtures/ngspice_runs/op_device_params.raw``). A caller who names
    the simulator with ``dialect`` reads the file.

    ``parser_code`` is the code the parser worker reports it under, so the
    caller is told the argument that makes the read work."""

    parser_code = "dialect_not_named"


class RawLayoutError(RawHeaderError):
    """A storage layout has no allowlisted byte formula."""


@dataclass(frozen=True)
class RawLimits:
    """Positive integer budgets; no production defaults or unlimited values.

    Input, header and numeric byte budgets cover the entire file. Header
    bytes include BOMs and line endings. Line bytes include line endings in
    headers and text payloads. Variables and points are per-plot maxima.
    Numeric bytes count all declared trace arrays at the decoder's scalar
    widths, including variable zero. They do not bound decoder temporaries,
    metadata objects, downstream dtype conversions, or process memory.
    """

    input_bytes: int
    header_bytes: int
    line_bytes: int
    plots: int
    variables: int
    points: int
    numeric_bytes: int

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a finite positive integer")


@dataclass(frozen=True)
class RawVariable:
    index: int
    name: str
    declared_type: str
    attributes: tuple[str, ...]


@dataclass(frozen=True)
class RawPlotHeader:
    index: int
    header_offset: int
    encoding: str
    #: The codec the header's text reads with (``header_text_codec``):
    #: ``encoding``, or ``WHOLE_BYTE_CP1252`` for an 8-bit header that is not
    #: UTF-8. The payload is read with ``encoding`` either way.
    text_codec: str
    fields: tuple[tuple[str, str], ...]
    plot_name: str
    flags: tuple[str, ...]
    variable_count: int
    point_count: int
    variables: tuple[RawVariable, ...]
    dialect: str
    dialect_evidence: tuple[str, ...]
    storage: str
    storage_order: str
    value_bytes: tuple[int, ...]
    payload_offset: int
    payload_end: int
    payload_bytes: int
    numeric_bytes: int
    #: The count of points the plot's header declares, where the points read
    #: (``point_count``) are not that count alone: bytes follow the points
    #: read (``bytes_not_read``), or the count differs from them
    #: (:func:`readable_points`). None where the plot is its count, whole.
    declared_points: int | None = None
    #: The bytes after the points read, to the end of the file, that were not
    #: read (:func:`readable_points`); only the plot a file ends in has any.
    bytes_not_read: int = 0

    @property
    def declared_count(self) -> int:
        """The count of points the plot's header declares, whatever was read."""
        return self.point_count if self.declared_points is None else self.declared_points

    @property
    def names_writer(self) -> bool:
        """Whether the plot has a ``Command:`` line, as one LTspice XVII or
        ngspice 44 or later wrote has."""
        return any(name.casefold() == "command" for name, _ in self.fields)

    @property
    def stepped(self) -> bool:
        """The writer marked the plot as holding a ``.step`` run's steps."""
        return any(flag.casefold() == "stepped" for flag in self.flags)

    @property
    def first_type(self) -> str:
        """The declared type of the plot's first variable, empty with none."""
        return self.variables[0].declared_type if self.variables else ""


#: The declared types of a stepped value: LTspice declares a stepped parameter
#: ``param``, a stepped temperature ``temperature``, and the axis of a run
#: stepped over a diode's model parameter with the model's kind, ``d``
#: (recorded: ``raw/step_ac_one_freq``, ``raw/step_temp_op``,
#: ``raw/layout_grid_op_model``). ``trace_names.DECLARED_TYPES`` reads a trace
#: of each as a stepped value with no unit.
STEPPED_VALUE_TYPES = ("param", "temperature", "d")


def leading_parameters(plot: RawPlotHeader) -> list[int]:
    """The variables a stepped plot opens with that hold the stepped parameters
    (those of a type in :data:`STEPPED_VALUE_TYPES`)."""
    leading: list[int] = []
    for variable in plot.variables:
        if variable.declared_type.casefold() not in STEPPED_VALUE_TYPES:
            break
        leading.append(variable.index)
    return leading


#: What a stepped temperature is called: the deck steps it as ``.step temp``
#: and LTspice's log names each step ``.step temp=-40°``, while the raw of a
#: run that stores a point a step declares the same values as a variable
#: ``temperature`` of type ``temperature`` (the recorded ``raw/step_temp`` and
#: ``raw/step_temp_op``, on both builds).
STEPPED_TEMPERATURE = "temp"


def step_parameter_name(variable: RawVariable) -> str:
    """The name a leading parameter variable's values are stepped under, as
    the deck's ``.step`` spells it (:data:`STEPPED_TEMPERATURE`).

    A step over a model's parameter keeps the raw's name, the parameter
    alone (``is``), though the log of a run that stores a sweep a step names
    it by model too (``dm(is)``): the raw does not say which model it steps,
    and the log of a run that stores one point a step has no ``.step`` line
    to say it (recorded: ``raw/layout_grid_op_model``). Either name selects
    the step (``step_values.step_axis_key``)."""
    if variable.declared_type.casefold() == "temperature":
        return STEPPED_TEMPERATURE
    return variable.name


@dataclass(frozen=True)
class RawHeader:
    size_bytes: int
    header_bytes: int
    numeric_bytes: int
    plots: tuple[RawPlotHeader, ...]


#: How a plot header may open: a byte-order mark, if any, and the encoding.
_PLOT_OPENINGS = (
    (b"\xff\xfe", "utf-16-le"),
    (b"\xfe\xff", "utf-16-be"),
    (b"\xef\xbb\xbf", "utf-8"),
    (b"", "utf-16-le"),
    (b"", "utf-16-be"),
    (b"", "utf-8"),
)


@dataclass(frozen=True)
class ReadablePoints:
    """The points of a plot that are read, the bytes after them to the end
    of the file that are not, and the offset of the plot that follows when
    one does (:func:`readable_points`)."""

    points: int
    bytes_not_read: int
    next_plot: int | None = None


@dataclass(frozen=True)
class PointsNotRead:
    """Why a plot whose count is 0 and that holds bytes after its header is
    not read (:func:`readable_points`): ``count_not_written`` for an LTspice
    plot, ``writer_not_named`` for one whose writer nothing names."""

    reason: Literal["count_not_written", "writer_not_named"]
    held_bytes: int


#: The ``Title:`` that opens a plot header, in each encoding a plot is read in.
_TITLES = tuple(dict.fromkeys("Title:".encode(encoding) for _, encoding in _PLOT_OPENINGS))
#: Bytes searched at a time for a plot header after a plot's points.
_TITLE_SEARCH_BLOCK = 1 << 20


def plot_opening_at(handle: BinaryIO, offset: int, size: int) -> tuple[int, str] | None:
    """The byte-order mark's length and the encoding of the plot header that
    opens at ``offset`` (its ``Title:``, in any encoding a plot is read in),
    or None when none opens there; the handle is left where it was. The one
    answer to where a plot starts, for the preflight and for the job's
    progress (``raw_parser``)."""
    resume = handle.tell()
    handle.seek(offset)
    prefix = handle.read(min(14, max(0, size - offset)))
    handle.seek(resume)
    for bom, encoding in _PLOT_OPENINGS:
        if prefix.startswith(bom + "Title:".encode(encoding)):
            return len(bom), encoding
    return None


def plot_opens_in(handle: BinaryIO, start: int, end: int) -> bool:
    """Whether a plot header's ``Title:``, in any encoding a plot is read in,
    lies in the bytes from ``start`` to ``end``; the handle is left where it
    was."""
    resume = handle.tell()
    overlap = max(len(title) for title in _TITLES) - 1
    position = start
    carry = b""
    try:
        while position < end:
            handle.seek(position)
            block = handle.read(min(_TITLE_SEARCH_BLOCK, end - position))
            if not block:
                return False
            window = carry + block
            if any(title in window for title in _TITLES):
                return True
            carry = window[-overlap:]
            position += len(block)
        return False
    finally:
        handle.seek(resume)


def readable_points(
    handle: BinaryIO,
    *,
    data_start: int,
    size: int,
    dialect: str | None,
    storage: str,
    order: str,
    declared: int,
    record_bytes: int,
    header_names_writer: bool = False,
    cut: bool = False,
) -> ReadablePoints | PointsNotRead | None:
    """Which points of a plot are read: the one answer for every read of a
    file (``preflight_raw``) and for the job's cut of a stopped run's raw
    (``raw_parser._progress_of_plot``). The plot's data starts at
    ``data_start``; ``declared`` is the count its header declares and
    ``record_bytes`` the bytes one point takes (0 when its writer is not
    known). None when the file is not read as this rule reads it, so a read
    refuses it as it refuses any file whose bytes do not match its count.

    - The declared points end the file, or another plot's header opens right
      after them: the declared points (with ``next_plot``).
    - A plot header opens anywhere else in the bytes after the declared
      points: None, so no later plot is left out with only a byte count (a
      read; the cut does not search, as it did not before).
    - LTspice, binary, a point at a time, with the header's own
      ``Command:`` naming LTspice (``header_names_writer``): the declared
      points, and the bytes after them are not read. A run stopped part way
      leaves records past the count (recorded: ``raw/tran_killed`` on both
      builds, each header naming its build). A count of 0 with bytes after
      the header is ``count_not_written``: what LTspice reads of it is not
      recorded (``raw/ac_killed``). Named LTspice by the caller alone, such
      a file is not read so: no recording shows one whose header does not
      name LTspice, and a file of another writer read with LTspice's widths
      would give wrong values.
    - ngspice, binary: ngspice writes the count only when a plot ends, so a
      count of 0 holds every whole record after the header
      (``ngspice_runs/tran_killed``); a count above 0, the declared points.
    - A count of 0 with bytes after the header and no writer named:
      ``writer_not_named``, since what such a file holds depends on its
      writer and no recording shows an unnamed writer's.
    - Anything else: None.

    The job's cut (``cut`` true) keeps what it kept before this rule was
    one: an LTspice plot keeps its declared points, or its whole records
    where it holds fewer (the cut rewrites the count to them); an ngspice
    plot keeps every whole record, past a count above 0 too; any other
    writer, storage or order is not cut. No recording shows a stopped run of
    another writer, nor an ngspice count above 0 with records after it
    (``test_the_cut_of_a_file_of_another_writer_no_recording_shows_is_not_made``,
    ``test_the_cut_of_an_ngspice_count_above_0_no_recording_shows_keeps_every_whole_record``).

    Only the preflight, the job's cut and what a failed run left
    (``run_end.left_by_run``, which asks what the preflight answers) call it."""
    held = size - data_start
    if held < 0 or declared < 0 or record_bytes < 0:
        return None
    following = data_start + declared * record_bytes
    if following < size and plot_opening_at(handle, following, size) is not None:
        return ReadablePoints(declared, 0, next_plot=following)
    known = storage == "binary" and order == "point" and dialect in ("ltspice", "ngspice")
    if cut and not known:
        return None
    if following == size and record_bytes > 0:
        return ReadablePoints(declared, 0)
    if not cut and plot_opens_in(handle, min(following, size), size):
        return None
    if not cut and dialect == "ltspice" and not header_names_writer:
        return None
    if not known:
        if not cut and dialect is None and storage == "binary" and declared == 0 and held > 0:
            return PointsNotRead("writer_not_named", held)
        return None
    whole = held // record_bytes
    if cut:
        kept = min(declared, whole) if dialect == "ltspice" else whole
        return ReadablePoints(kept, held - kept * record_bytes) if kept > 0 else None
    if declared == 0:
        if dialect == "ltspice":
            return PointsNotRead("count_not_written", held) if held > 0 else None
        return ReadablePoints(whole, held - whole * record_bytes) if whole > 0 else None
    if whole < declared:
        return None
    return ReadablePoints(declared, held - declared * record_bytes)


_DIALECTS = ("ltspice", "ngspice", "qspice", "xyce")
# A writer's name opens a word of the Command field, and a build number or
# word may follow it ("QSPICE64", "ngspice-46", "LTspice XVII").
_WRITER = re.compile(r"(?<![a-z0-9_])(ltspice|ngspice|qspice|xyce)", re.I)


def command_writer(command: str) -> str | None:
    """The simulator a raw's ``Command`` field names, or None when it names
    none. The one reading of the field, for every reader of a raw.

    Raises:
        RawDialectError: The field names more than one simulator.
    """
    writers = {name.lower() for name in _WRITER.findall(command)}
    if len(writers) > 1:
        raise RawDialectError("ambiguous header Command: names multiple writers")
    return next(iter(writers), None)


_INTEGER = re.compile(r"[0-9]+\Z")
_NUMBER = re.compile(
    r"[+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|inf(?:inity)?|nan)\Z",
    re.I,
)
# ``nocompression`` is what LTspice adds under ``.options plotwinsize=0``. It
# says the samples were not thinned; where each one sits is unchanged.
_FLAGS = {
    "real",
    "complex",
    "forward",
    "log",
    "linear",
    "stepped",
    "double",
    "fastaccess",
    "nocompression",
}
# A frequency response analysis writes its results file (``<deck>.fra_1.raw``)
# in the AC layout: every value a complex double, the frequency included (the
# recorded raw/fra.fra_1, both builds that run it).
_LT_COMPLEX_PLOTS = {"ac analysis", "frequency response analysis"}
_LT_REAL_PLOTS = {
    "transient analysis",
    "dc transfer characteristic",
    "operating point",
    "transfer function",
    "noise spectral density - (v/hz½ or a/hz½)",
}
# Header fields a writer may give more than once. LTspice 24 and later write
# one ``Backannotation:`` line for each subcircuit instance in the deck.
_REPEATED_FIELDS = frozenset({"backannotation"})


_UTF16 = ("utf-16-le", "utf-16-be")
#: The line that ends a plot header and starts its payload.
_DATA_MARKER = re.compile(rb"(?im)^(?:binary|values):")
#: Bytes read at a time while looking for the end of a header: a header is a
#: few lines plus one per variable, so most end inside the first read.
_HEADER_PEEK_BYTES = 8 * 1024


def _undecodable(encoding: str, header: bool, exc: UnicodeDecodeError) -> str:
    """Why a line of a raw cannot be read as text, and what makes it readable."""
    if encoding in _UTF16:
        return (
            f"invalid header/text payload encoding: the line is not well-formed "
            f"{encoding.upper()} ({exc.reason}), so the file is damaged; run the "
            "simulation again to write it afresh"
        )
    if header:
        return (
            f"invalid header/text payload encoding: the file starts with a UTF-8 "
            f"byte-order mark but its header is not UTF-8 ({exc.reason}); no "
            "supported simulator writes such a file, so it was damaged or edited "
            "after the run; run the simulation again to write it afresh"
        )
    return (
        f"invalid header/text payload encoding: a Values: payload line holds a "
        f"byte that is not text ({exc.reason}), so the file is damaged; run the "
        "simulation again to write it afresh"
    )


#: How a plot header opens: a byte-order mark, if any, then ``Title:`` in
#: the plot's encoding, tried in this order.


class _Scanner:
    def __init__(self, handle: BinaryIO, size: int, limits: RawLimits) -> None:
        self.handle = handle
        self.size = size
        self.limits = limits
        self.plot_index = 0
        self.header_bytes = 0
        self.numeric_bytes = 0

    def error(self, cls: type[RawHeaderError], message: str) -> RawHeaderError:
        return cls(f"RAW plot {self.plot_index}, byte {self.handle.tell()}: {message}")

    def check_limit(self, name: str, value: int) -> None:
        if value > getattr(self.limits, name):
            raise self.error(RawLimitError, f"{name} limit exceeded ({value})")

    def encoding(self) -> str:
        start = self.handle.tell()
        opening = plot_opening_at(self.handle, start, self.size)
        if opening is None:
            raise self.error(RawHeaderRefused, "invalid encoding or missing Title: at plot boundary")
        bom, encoding = opening
        self.handle.seek(start + bom)
        self.header_bytes += bom
        self.check_limit("header_bytes", self.header_bytes)
        return encoding

    def header_text_codec(self, start: int, encoding: str) -> str:
        """The codec the text of the plot header that starts at ``start`` reads
        with, the scanner left where it was.

        A header is text the simulator copied from the deck (ngspice's
        ``Title:`` is the deck's first line; XVII's ``Plotname`` of a noise
        analysis holds 0xBD), so it is read as a deck holding the same bytes
        is (``encoding.eight_bit_codec``): UTF-8 where all of it
        is, else every byte as Windows-1252 reads it. The whole header up to
        its ``Binary:``/``Values:`` line is judged at once, as a deck is, and
        never the payload after it. A UTF-16 header and one behind a UTF-8
        mark keep ``encoding``, as a deck with that mark does.
        """
        if encoding != "utf-8":
            return encoding
        resume = self.handle.tell()
        room = self.limits.header_bytes - self.header_bytes + (resume - start)
        self.handle.seek(start)
        window = bytearray()
        end = None
        while len(window) < room:
            chunk = self.handle.read(min(_HEADER_PEEK_BYTES, room - len(window)))
            if not chunk:
                break
            searched = max(0, len(window) - len(b"values:"))
            window += chunk
            found = _DATA_MARKER.search(window, searched)
            if found is not None:
                end = found.start()
                break
        self.handle.seek(resume)
        if end is None:
            # The header goes on past what may be read: its complete lines
            # decide, and the header limit refuses the rest.
            end = window.rfind(b"\n") + 1
        return eight_bit_codec(bytes(window[:end]), encoding)

    def line(self, encoding: str, *, header: bool = False) -> str:
        budget = self.limits.line_bytes
        if header:
            budget = min(budget, self.limits.header_bytes - self.header_bytes)
        if encoding not in _UTF16:
            data = self.handle.readline(min(budget + 1, self.size - self.handle.tell()))
        else:
            # Read code units, not text-mode lines: UTF-16 LE's LF ends in
            # a NUL byte, and BE can contain LF bytes within another unit.
            data = bytearray()
            newline = "\n".encode(encoding)
            while len(data) <= budget:
                unit = self.handle.read(min(2, self.size - self.handle.tell()))
                data.extend(unit)
                if not unit or unit == newline:
                    break
        self.check_limit("line_bytes", len(data))
        if header:
            self.header_bytes += len(data)
            self.check_limit("header_bytes", self.header_bytes)
        if not data or not data.endswith("\n".encode(encoding)):
            raise self.error(RawHeaderRefused, "truncated line or missing line ending")
        try:
            text = data.decode(encoding).removesuffix("\n").removesuffix("\r")
        except UnicodeDecodeError as exc:
            raise self.error(RawHeaderError, _undecodable(encoding, header, exc)) from exc
        if any(ord(char) < 32 and char != "\t" for char in text):
            raise self.error(RawHeaderRefused, "invalid control character in header/text payload")
        return text

    def integer(self, text: str, name: str, maximum: int, *, positive: bool = True) -> int:
        if not _INTEGER.fullmatch(text):
            raise self.error(RawHeaderRefused, f"invalid {name}: expected decimal integer")
        digits = text.lstrip("0") or "0"
        bound = str(maximum)
        if len(digits) > len(bound) or (len(digits) == len(bound) and digits > bound):
            raise self.error(RawLimitError, f"{name} limit exceeded")
        value = int(digits)
        if positive and value == 0:
            raise self.error(RawHeaderRefused, f"invalid {name}: expected positive count")
        return value

    def text_payload(
        self,
        encoding: str,
        points: int,
        widths: tuple[int, ...],
        dialect: str,
        variables: tuple[RawVariable, ...],
    ) -> tuple[int, ...]:
        """Check a text payload, and return the width each variable's values
        take as the file holds them.

        In a complex plot ngspice writes a variable that holds real values,
        such as a device parameter (``.save @m1[vth]``), as one number a point,
        though nothing in the header says so; its binary writer stores the
        same values as complex numbers with a zero imaginary part. Such a
        variable is read as the real numbers the file holds (eight bytes a
        value), so no reader is handed an imaginary part the file does not
        hold. A variable that is real at one point and complex at another is
        refused. No other writer has been seen to write this shape, so in
        their files it is refused, saying so.
        """
        real_at: list[int | None] = [None] * len(widths)
        complex_at: list[int | None] = [None] * len(widths)
        for point in range(points):
            for index, width in enumerate(widths):
                line = self.line(encoding).strip()
                while not line:
                    line = self.line(encoding).strip()
                if index == 0:
                    number, sep, line = line.partition("\t")
                    if (
                        not sep
                        or self.integer(number, "point index", points, positive=False) != point
                    ):
                        raise self.error(RawHeaderRefused, "invalid text payload point index")
                    line = line.strip()
                parts = line.split(",")
                expected = 2 if width == 16 else 1
                if any(not _NUMBER.fullmatch(p.strip()) for p in parts) or (
                    len(parts) != expected and not (width == 16 and len(parts) == 1)
                ):
                    raise self.error(
                        RawHeaderRefused,
                        f"invalid numeric text payload at point {point}, variable {index}: "
                        f"{line[:60]!r}",
                    )
                if width != 16:
                    continue
                if len(parts) == 2:
                    complex_at[index] = point if complex_at[index] is None else complex_at[index]
                    continue
                name = variables[index].name
                if dialect != "ngspice":
                    raise self.error(
                        RawLayoutError,
                        f"variable {index} ({name}) of this complex plot holds a real "
                        f"value at point {point}: {line[:60]!r}. A real variable in a "
                        f"complex text plot is established only for ngspice's raw files, "
                        f"not for {dialect}'s",
                    )
                real_at[index] = point if real_at[index] is None else real_at[index]
        for index, (real, complex_) in enumerate(zip(real_at, complex_at, strict=True)):
            if real is not None and complex_ is not None:
                raise self.error(
                    RawHeaderRefused,
                    f"variable {index} ({variables[index].name}) of this complex plot is "
                    f"real at point {real} and complex at point {complex_}",
                )
        return tuple(
            8 if real is not None else width for real, width in zip(real_at, widths, strict=True)
        )

    def skip_text_separators(self, encoding: str) -> None:
        separators = {char.encode(encoding) for char in " \t\r\n"}
        unit_bytes = 1 if encoding == "utf-8" else 2
        while self.handle.tell() < self.size:
            start = self.handle.tell()
            unit = self.handle.read(unit_bytes)
            self.handle.seek(start)
            # The next plot can use a different encoding. Only interpret
            # actual separator lines with the preceding payload's codec.
            if unit not in separators:
                return
            line = self.line(encoding)
            if line.strip():
                self.handle.seek(start)
                return


def _dialect_argument(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in _DIALECTS:
        raise RawDialectError(f"invalid {name}; expected one of {', '.join(_DIALECTS)}")
    return value.lower()


def _resolve_dialect(
    scanner: _Scanner,
    fields: dict[str, str],
    variables: tuple[RawVariable, ...],
    encoding: str,
    explicit: str | None,
    producing: str | None,
    previous: str | None,
) -> tuple[str, tuple[str, ...]]:
    try:
        writer = command_writer(fields.get("command", ""))
    except RawDialectError as exc:
        raise scanner.error(RawDialectError, str(exc)) from None
    facts = [
        ("explicit_dialect", explicit),
        ("producing_dialect", producing),
        ("header:Command", writer),
    ]
    candidates = {value for _, value in facts if value is not None}
    if previous is not None:
        candidates.add(previous)
    if len(candidates) > 1:
        raise scanner.error(
            RawDialectError,
            "dialect conflict between explicit, producing, header or previous plot evidence",
        )
    if candidates:
        evidence = tuple(label for label, value in facts if value is not None)
        return next(iter(candidates)), evidence or ("previous_plot",)
    # Narrow compatibility profiles, labelled as inference rather than writer
    # declarations. Neither ASCII nor UTF-16 alone establishes a dialect.
    if "command" not in fields:
        flags = fields["flags"].lower().split()
        if encoding.startswith("utf-16") and "offset" in fields and "forward" in flags:
            return "ltspice", ("legacy:utf16-offset-forward",)
        if (
            encoding == "utf-8"
            and fields["plotname"] == "Noise Spectral Density Curves"
            and flags == ["real"]
            and variables
            and variables[0].name == "frequency"
            and "grid=3" in variables[0].attributes
            and any(v.declared_type == "voltage-density" for v in variables[1:])
        ):
            return "ngspice", ("legacy:ngspice-noise-grid",)
    raise scanner.error(
        RawDialectNotNamedError, "ambiguous dialect; supply explicit or producing dialect"
    )


def _layout(
    scanner: _Scanner, dialect: str, fields: dict[str, str], storage: str, count: int
) -> tuple[tuple[int, ...], str]:
    flags = fields["flags"].lower().split()
    flag_set = set(flags)
    if len(flags) != len(flag_set) or len(flag_set & {"real", "complex"}) != 1:
        raise scanner.error(
            RawHeaderRefused,
            "invalid Flags: require exactly one of real/complex, without duplicates",
        )
    unknown = flag_set - _FLAGS
    if unknown:
        raise scanner.error(
            RawLayoutError, f"unsupported layout flags: {', '.join(sorted(unknown))}"
        )
    if "log" in flags and "linear" in flags:
        raise scanner.error(RawHeaderRefused, "invalid Flags: log and linear conflict")
    plot = fields["plotname"].lower()
    # Under .options numdgt above 6 LTspice also marks an AC plot double, and
    # stores it as it stores any complex plot, 16 bytes a value (recorded as
    # raw/ac_numdgt7 and raw/step_ac_one_freq_numdgt7). No other complex plot
    # has been recorded with the flag.
    double_ac = plot == "ac analysis" and "fastaccess" not in flags
    if "double" in flags and (dialect != "ltspice" or ("complex" in flags and not double_ac)):
        raise scanner.error(RawLayoutError, "unsupported double flag for this layout")
    if "fastaccess" in flags and (dialect != "ltspice" or storage != "binary"):
        raise scanner.error(RawLayoutError, "unsupported fastaccess flag for this layout")
    if "stepped" in flags and dialect != "ltspice":
        raise scanner.error(RawLayoutError, "unsupported stepped flag for this layout")
    if plot == "ac analysis" and "complex" not in flags:
        raise scanner.error(RawLayoutError, "AC Analysis requires a complex layout")
    if dialect == "ltspice" and storage == "binary":
        supported = plot in _LT_COMPLEX_PLOTS if "complex" in flags else plot in _LT_REAL_PLOTS
        if not supported:
            raise scanner.error(
                RawLayoutError,
                "unsupported LTspice binary analysis layout; no validated byte formula",
            )
    if "complex" in flags:
        # Every variable of a binary complex plot is stored complex, a real one
        # with a zero imaginary part; a text payload can narrow a variable to
        # the real numbers it holds (_Scanner.text_payload).
        widths = ((8,) + (16,) * (count - 1)) if dialect == "qspice" else (16,) * count
    elif dialect == "ltspice" and "double" not in flags:
        widths = (8,) + (4,) * (count - 1)
    else:
        widths = (8,) * count
    return widths, "trace" if "fastaccess" in flags else "point"


def _read_variables(
    scanner: _Scanner, encoding: str, count: int
) -> tuple[list[RawVariable], str]:
    """The ``count`` variable rows after ``Variables:`` and the storage the
    marker after them names (``binary`` or ``values``)."""
    variables: list[RawVariable] = []
    names: set[str] = set()
    for index in range(count):
        parts = scanner.line(encoding, header=True).lstrip().split("\t")
        if len(parts) < 3 or not parts[1] or not parts[2]:
            raise scanner.error(RawHeaderRefused, f"invalid variable row {index}")
        if scanner.integer(parts[0], "variable index", count, positive=False) != index:
            raise scanner.error(RawHeaderRefused, f"inconsistent variable index at row {index}")
        if parts[1] in names:
            raise scanner.error(RawHeaderRefused, f"duplicate variable name at row {index}")
        names.add(parts[1])
        variables.append(RawVariable(index, parts[1], parts[2], tuple(parts[3:])))
    marker = scanner.line(encoding, header=True).lower()
    if marker not in ("binary:", "values:"):
        raise scanner.error(
            RawHeaderRefused, "variable count mismatch or missing Binary:/Values: marker"
        )
    return variables, marker[:-1]


def _points_read(
    scanner: _Scanner,
    dialect: str | None,
    storage: str,
    order: str,
    declared: int,
    record_bytes: int,
    header_names_writer: bool,
) -> tuple[int, int]:
    """The points of the binary plot whose data starts where the scanner
    stands that are read, and the bytes after them that are not, as
    :func:`readable_points` answers; a plot it does not read keeps its
    declared count, which the checks after it refuse where the bytes do not
    match it.

    Raises:
        RawCountNotWrittenError: An LTspice plot declares no point and
            holds bytes after its header.
        RawDialectNotNamedError: A plot declares no point and holds bytes
            after its header, and nothing names its writer.
    """
    readable = readable_points(
        scanner.handle,
        data_start=scanner.handle.tell(),
        size=scanner.size,
        dialect=dialect,
        storage=storage,
        order=order,
        declared=declared,
        record_bytes=record_bytes,
        header_names_writer=header_names_writer,
    )
    if isinstance(readable, ReadablePoints):
        return readable.points, readable.bytes_not_read
    if readable is None:
        return declared, 0
    held = readable.held_bytes
    if readable.reason == "count_not_written":
        refusal = scanner.error(
            RawCountNotWrittenError,
            f"the first plot declares no point (No. Points: 0) and holds {held} "
            "bytes after its header. LTspice writes this count when such a plot "
            "ends, and a run stopped before then leaves this file (recorded for an "
            "AC sweep on both LTspice builds). Nothing was read",
        )
        assert isinstance(refusal, RawCountNotWrittenError)
        refusal.held_bytes = held
        raise refusal
    raise scanner.error(
        RawDialectNotNamedError,
        # That nothing names the writer is said once, by the refusal's way on
        # (``pointers`` ``dialect_not_named``).
        f"the first plot declares no point (No. Points: 0) and holds {held} bytes "
        "after its header; ngspice writes this count when a plot ends, so what the "
        "bytes hold depends on the simulator that wrote them. Nothing was read",
    )


def _text_body_held(scanner: _Scanner, encoding: str) -> int:
    """The bytes after the header of the text plot whose data starts where the
    scanner stands, or 0 when they are blank or open another plot; the scanner
    is left where it was."""
    start = scanner.handle.tell()
    scanner.skip_text_separators(encoding)
    content = scanner.handle.tell()
    scanner.handle.seek(start)
    if content >= scanner.size or plot_opening_at(scanner.handle, content, scanner.size):
        return 0
    return scanner.size - start


def _read_plot(
    scanner: _Scanner, explicit: str | None, producing: str | None, previous: str | None
) -> RawPlotHeader:
    start = scanner.handle.tell()
    encoding = scanner.encoding()
    text_codec = scanner.header_text_codec(start, encoding)
    original_fields: list[tuple[str, str]] = []
    header: dict[str, str] = {}
    while True:
        line = scanner.line(text_codec, header=True)
        key, sep, value = line.partition(":")
        key = key.strip()
        normalized = key.lower()
        if not sep or not key or (normalized in header and normalized not in _REPEATED_FIELDS):
            raise scanner.error(RawHeaderRefused, "invalid or duplicate header field")
        if not header and key != "Title":
            raise scanner.error(RawHeaderRefused, "missing Title: at plot boundary")
        header[normalized] = value.strip()
        if normalized == "variables":
            if value.strip():
                raise scanner.error(
                    RawHeaderRefused, "Variables: must introduce indexed variable rows"
                )
            break
        original_fields.append((key, value.strip()))
    for required in ("title", "plotname", "flags", "no. variables", "no. points"):
        if required not in header or (required != "title" and not header[required]):
            raise scanner.error(RawHeaderRefused, f"missing or empty header field {required}")
    count = scanner.integer(
        header["no. variables"],
        "No. Variables / variables",
        scanner.limits.variables,
        positive=scanner.plot_index > 0,
    )
    if count == 0:
        raise scanner.error(
            RawHoldsNoSignalError,
            "the first plot declares no variable (No. Variables: 0): it holds no signal",
        )
    # A count past the points limit is still read here, so that a plot too long
    # for one read is refused below by the numbers it holds, which says what
    # reads less; the limit on points is held after that.
    points = scanner.integer(
        header["no. points"],
        "No. Points / points",
        max(scanner.limits.points, scanner.limits.numeric_bytes),
        positive=scanner.plot_index > 0,
    )
    # A count of 0 is said where nothing else is read of the plot: the file
    # holds no point at all, as far as anything can be told of it.
    no_point = (
        scanner.error(RawHoldsNoPointError, "the first plot declares no point (No. Points: 0)")
        if points == 0
        else None
    )
    if isinstance(no_point, RawHoldsNoPointError):
        no_point.held_bytes = scanner.size - scanner.handle.tell()
    storage = ""
    try:
        variables, storage = _read_variables(scanner, text_codec, count)
        if isinstance(no_point, RawHoldsNoPointError):
            no_point.held_bytes = scanner.size - scanner.handle.tell()
        if no_point is not None and storage == "values":
            held = _text_body_held(scanner, encoding)
            if held:
                no_point = scanner.error(
                    RawCountNotWrittenError,
                    f"the first plot declares no point (No. Points: 0) and holds {held} "
                    "bytes of text after its header, as a run stopped before the plot "
                    "ended leaves it. Nothing was read",
                )
                assert isinstance(no_point, RawCountNotWrittenError)
                no_point.held_bytes = held
        resolved, evidence = _resolve_dialect(
            scanner, header, tuple(variables), encoding, explicit, producing, previous
        )
        widths, order = _layout(scanner, resolved, header, storage, count)
    except RawDialectNotNamedError:
        if no_point is None:
            raise
        # Read as the rule reads it: what a count of 0 holds depends on the
        # writer, which nothing names.
        _points_read(scanner, None, storage, "point", 0, 0, header_names_writer=False)
        raise no_point from None
    except RawHeaderError:
        if no_point is not None:
            raise no_point from None
        raise
    payload_offset = scanner.handle.tell()
    declared = points
    bytes_not_read = 0
    if storage == "binary":
        points, bytes_not_read = _points_read(
            scanner,
            resolved,
            storage,
            order,
            points,
            sum(widths),
            header_names_writer="header:Command" in evidence,
        )
    if no_point is not None and points == 0:
        raise no_point
    numeric_bytes = points * sum(widths)
    scanner.numeric_bytes += numeric_bytes
    if scanner.numeric_bytes > scanner.limits.numeric_bytes:
        raise RawTooLargeError(scanner.numeric_bytes, scanner.limits.numeric_bytes, chosen=False)
    if points > scanner.limits.points:
        raise scanner.error(RawLimitError, "No. Points / points limit exceeded")
    if storage == "binary":
        end = payload_offset + numeric_bytes
        if end > scanner.size:
            raise scanner.error(
                RawHeaderRefused, "truncated binary payload; declared layout exceeds input bytes"
            )
        # Bytes the rule leaves unread end the file: the scan goes on after them.
        scanner.handle.seek(end + bytes_not_read)
        payload_end = end
    else:
        # A text payload can hold a variable narrower than the header's flags
        # say (text_payload); the budget above was held at the wider width.
        widths = scanner.text_payload(encoding, points, widths, resolved, tuple(variables))
        scanner.numeric_bytes -= numeric_bytes - points * sum(widths)
        numeric_bytes = points * sum(widths)
        payload_end = scanner.handle.tell()
    return RawPlotHeader(
        index=scanner.plot_index,
        header_offset=start,
        encoding=encoding,
        text_codec=text_codec,
        fields=tuple(original_fields),
        plot_name=header["plotname"],
        flags=tuple(header["flags"].split()),
        variable_count=count,
        point_count=points,
        variables=tuple(variables),
        dialect=resolved,
        dialect_evidence=evidence,
        storage=storage,
        storage_order=order,
        value_bytes=widths,
        payload_offset=payload_offset,
        payload_end=payload_end,
        payload_bytes=payload_end - payload_offset,
        numeric_bytes=numeric_bytes,
        declared_points=declared if (declared != points or bytes_not_read) else None,
        bytes_not_read=bytes_not_read,
    )


def preflight_raw(
    path: str | Path,
    *,
    limits: RawLimits,
    dialect: str | None = None,
    producing_dialect: str | None = None,
) -> RawHeader:
    """Validate all plots of an authorized complete snapshot, without decoding.

    Offsets are absolute bytes; payload_end is exclusive and excludes any
    inter-plot text blank lines. Binary payloads are skipped by an allowlisted
    formula, never scanned for metadata. Text values are checked one bounded
    line at a time, retaining no samples. Numeric budgets are checked before
    walking payloads. Dialect arguments and each plot's Command must agree;
    narrow legacy profiles are used only in the absence of declared evidence.

    Raises RawHeaderError (or its limit/dialect/layout subclasses) for invalid
    input. Filesystem errors remain OSError. Reading uses binary file handles
    on all platforms. A size/mtime change is refused, but same-size rewrite
    races require the caller's immutable capture; this is not a snapshotter.
    """
    explicit = _dialect_argument(dialect, "dialect")
    producing = _dialect_argument(producing_dialect, "producing_dialect")
    path = Path(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise RawHeaderError("RAW input must be a regular file")
    if before.st_size > limits.input_bytes:
        raise RawLimitError("input_bytes limit exceeded")
    with path.open("rb") as handle:
        initial = os.fstat(handle.fileno())
        if not stat.S_ISREG(initial.st_mode):
            raise RawHeaderError("RAW input must be a regular file")
        scanner = _Scanner(handle, initial.st_size, limits)
        scanner.check_limit("input_bytes", initial.st_size)
        if initial.st_size == 0:
            raise RawHoldsNoPointError("RAW input is empty: it holds no point")
        plots: list[RawPlotHeader] = []
        while handle.tell() < initial.st_size:
            scanner.plot_index = len(plots)
            scanner.check_limit("plots", len(plots) + 1)
            plot = _read_plot(scanner, explicit, producing, plots[-1].dialect if plots else None)
            plots.append(plot)
            if plot.storage == "values":
                scanner.skip_text_separators(plot.encoding)
        if not plots:
            raise RawHeaderRefused("RAW input contains no complete plots")
        final = os.fstat(handle.fileno())
        if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
            raise RawHeaderError("RAW input changed during preflight; use an immutable snapshot")
    return RawHeader(initial.st_size, scanner.header_bytes, scanner.numeric_bytes, tuple(plots))


def first_plot_names(
    path: str | Path,
    *,
    limits: RawLimits,
    dialect: str | None = None,
    producing_dialect: str | None = None,
) -> tuple[str, str | None]:
    """The run a raw's first plot names (its ``Title:``) and the simulator that
    wrote it, read from the first plot's header fields alone, within
    ``limits.header_bytes``: what a read of the log beside a raw needs to ask
    whether that log is the raw's (``log_pairing.pair_log``) without decoding
    the raw. The simulator is the one a decoding read of the raw takes
    (``_resolve_dialect``, from the arguments, the ``Command`` field or the
    layout of the first plot), None when that cannot be told: the variable
    rows cannot be read, or nothing names one simulator.

    Raises:
        RawHeaderError: The file opens with no readable ``Title:`` line, or
            its header ends before the ``Variables:`` line.
        OSError: The file cannot be read.
    """
    explicit = _dialect_argument(dialect, "dialect")
    producing = _dialect_argument(producing_dialect, "producing_dialect")
    with Path(path).open("rb") as handle:
        scanner = _Scanner(handle, os.fstat(handle.fileno()).st_size, limits)
        if scanner.size == 0:
            raise RawHoldsNoPointError("RAW input is empty: it holds no point")
        encoding = scanner.encoding()
        text_codec = scanner.header_text_codec(0, encoding)
        fields: dict[str, str] = {}
        while True:
            line = scanner.line(text_codec, header=True)
            key, _, value = line.partition(":")
            normalized = key.strip().lower()
            if normalized == "variables":
                break
            fields.setdefault(normalized, value.strip())
        # The rows matter only to a layout profile; a header whose rows cannot
        # be read still names its writer in ``Command``.
        variables: list[RawVariable] = []
        try:
            count = scanner.integer(
                fields.get("no. variables", ""), "No. Variables", scanner.limits.variables
            )
            variables, _ = _read_variables(scanner, text_codec, count)
        except RawHeaderError:
            pass
        try:
            resolved, _ = _resolve_dialect(
                scanner, fields, tuple(variables), encoding, explicit, producing, None
            )
        except (RawHeaderError, KeyError):
            # The title is read; which simulator wrote the raw is not told.
            return fields["title"], None
    return fields["title"], resolved


def select_traces(header: RawHeader, kept: Sequence[Sequence[int]]) -> RawHeader:
    """``header`` with each plot cut to the traces at the positions ``kept``
    names for it, in file order and numbered anew from 0, and their numbers
    counted again. What the file itself states (its size, its header bytes, a
    plot's fields and payload span) stays the file's.

    The header a read of chosen traces decodes and the parent admits: every
    variable it lists has its one array, as a whole-file read's does.
    """
    plots = []
    for plot, keep in zip(header.plots, kept, strict=True):
        order = sorted(set(keep))
        if not order or order[0] < 0 or order[-1] >= plot.variable_count:
            raise ValueError("Chosen traces must be positions of the plot's own variables")
        widths = tuple(plot.value_bytes[position] for position in order)
        plots.append(
            replace(
                plot,
                variable_count=len(order),
                variables=tuple(
                    replace(plot.variables[position], index=index)
                    for index, position in enumerate(order)
                ),
                value_bytes=widths,
                numeric_bytes=plot.point_count * sum(widths),
            )
        )
    return replace(
        header, numeric_bytes=sum(plot.numeric_bytes for plot in plots), plots=tuple(plots)
    )
