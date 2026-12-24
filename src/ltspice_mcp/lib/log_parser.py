"""Log file (.log) parsing: error extraction, success summaries, measurements, Fourier.

For .raw file parsing (waveform data, statistics), see raw_parser.py.
"""

from __future__ import annotations

import cmath
import contextlib
import io
import logging
import math
import re
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple
from uuid import uuid4

from spicelib.log.ltsteps import LTSpiceLogReader  # noqa: TID251 - spicelib's reader of LTspice .log measurements and steps
from spicelib.log.semi_dev_op_reader import opLogReader  # noqa: TID251 - spicelib's reader of a log's device operating points

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.device_names import fold_name
from ltspice_mcp.lib.encoding import decode_spice_bytes, read_spice_text
from ltspice_mcp.lib.log_conditions import (
    PRINTED_REAL,
    classify_channels,
    log_lines,
    rules_for,
    runs_beside_a_failed_one,
    save_refused,
    severity_word,
)
from ltspice_mcp.lib.log_types import LogDiagnostics as LogDiagnostics
from ltspice_mcp.lib.log_types import MeasErrorEntry as MeasErrorEntry
from ltspice_mcp.lib.log_types import MeasurementEntry as MeasurementEntry
from ltspice_mcp.lib.log_types import MeasurementsOutput as MeasurementsOutput
from ltspice_mcp.lib.log_types import PrintedOnce
from ltspice_mcp.lib.log_types import result_unreadable as result_unreadable
from ltspice_mcp.lib.simulator_build import Producer, log_banner_build, which_ltspice
from ltspice_mcp.lib.spice_validator import validate_directive
from ltspice_mcp.lib.store import parser_file_in

logger = logging.getLogger(__name__)


# Cap on how much of a log ``extract_error_context`` reads (total bytes; half
# head, half tail). The excerpt only ever needs the head (parse errors) and the
# tail (abort/convergence dump), and a pathological abort log — a .control loop
# echoing per step, a runaway node-voltage dump — can reach hundreds of MB.
_ERROR_CONTEXT_READ_CAP = 8 * 1024 * 1024

# Error keywords to search for in log files (case-insensitive). The trailing
# entries are LTspice convergence-abort phrases (the one-word "Timestep too
# small", the failing-node line, and the "Last Node Voltages" dump) that name
# the actual failure and land at the very END of the log.
_ERROR_KEYWORDS = [
    "error",
    "fatal",
    "failed",
    "singular matrix",
    "convergence",
    "time step too small",
    "timestep too small",
    "trouble with node",
    "last node voltages",
    "missing",
    "can't find",
    # Fatal lines observed to fall out of excerpts without an anchor: a bad
    # .include/.lib path and a colliding .param both abort the run with these
    # phrases and no "error" prefix.
    "file not found",
    "already defined",
    # LTspice's two unsolvable-topology wordings, neither of which contains
    # "singular matrix" (see _RE_UNSOLVABLE_MATRIX).
    "matrix is singular",
    "over-defined circuit matrix",
]

# --- Structured log diagnostic extraction ---

# filepath(line): message — LTspice parse errors (.meas, .param, behavioral sources)
_RE_FILE_ERROR = re.compile(r"^.+\(\d+\):\s+.+")
# ^^^ caret pointer (follows a source line in a parse error block)
_RE_CARET = re.compile(r"^\s*\^+\s*$")
# "Error on line N :" — component-level errors after subcircuit expansion
_RE_LINE_ERROR = re.compile(r"^Error on line \d+", re.IGNORECASE)
# "Fatal Error:" — missing subcircuits/models
_RE_FATAL = re.compile(r"^Fatal Error:", re.IGNORECASE)
# Explicit warning prefix — LTspice "Warning:" and ngspice "Warning --".
_RE_WARNING = re.compile(r"^(?:Warning|WARNING)\s*(?:--|:)", re.IGNORECASE)
# Explicit error prefix — LTspice "ERROR: Node ... is floating", ngspice
# "Error: circuit not parsed.". Distinct from _RE_FATAL (^Fatal Error:) and
# _RE_LINE_ERROR (^Error on line N), both of which are matched earlier so the
# more specific rules win. Without this rule a hard ERROR line falls through and
# a failed-physics run (e.g. a 1e9 V floating node) reports as a clean success.
_RE_ERROR = re.compile(r"^(?:Error|ERROR)\s*:", re.IGNORECASE)
# ngspice reports convergence FAILURES under a "Warning:" / "Warning --" prefix,
# so without special handling _RE_WARNING would downgrade a run that produced no
# usable data (a floating node prints "gmin stepping failed" + "source stepping
# failed", the raw is numerical noise, and ngspice still exits 0). These phrases
# are terminal, so classify them as errors regardless of any Warning prefix.
# A transient "singular matrix" note is deliberately NOT listed —
# ngspice may still recover from it via gmin/source stepping. Matched as a
# case-insensitive substring, so any "Warning:" prefix is ignored without a
# separate strip.
#
# Gmin/source stepping are split out because they are ALSO the intermediate
# rungs of LTspice's OP-solve escalation ladder: LTspice prints
# "<method> stepping failed to find operating point" before trying the next
# method, then a success line when one converges. They are terminal only when
# no later success line exists (see the converged-check in
# extract_log_diagnostics). ngspice's genuine no-data run prints no success
# line, so those still classify as errors.
_OP_STEPPING_FAILURE_PHRASES = (
    "gmin stepping failed",
    "source stepping failed",
)


def is_op_stepping_failure(text: str) -> bool:
    """Whether ``text`` is an OP-solve stepping-failure rung (gmin/source).

    These are the recoverable rungs of the bias-point escalation ladder — a
    later method may still converge. Public so the summary builder can gate
    such an error on raw validity (a recovered run left finite data; a genuine
    no-data run left NaN/rail-pinned data). Always-terminal convergence
    failures (iteration limit) are deliberately excluded.
    """
    lowered = text.lower()
    return any(phrase in lowered for phrase in _OP_STEPPING_FAILURE_PHRASES)


def op_ladder_exhausted(errors: list[str]) -> bool:
    """Whether EVERY OP stepping rung failed — ngspice's genuine no-solution mark.

    A single failed rung (only ``gmin stepping failed``) is a recoverable
    mid-ladder step; ngspice tries the next method. All rungs failing (both gmin
    AND source stepping) is the floating-node/no-bias-point signature the log-only
    path (no raw to gate on) uses to keep such a run classified as failed, while
    a lone rung is treated as recovered.
    """
    blob = " ".join(errors).lower()
    return all(phrase in blob for phrase in _OP_STEPPING_FAILURE_PHRASES)


# Always-terminal convergence failures — no later success rescues these.
_CONVERGENCE_FAILURE_PHRASES = ("iteration limit reached",)
# Bare convergence / runtime messages with no prefix.
# These are matched anchored to the start of a (stripped) line so we don't
# false-positive on phrases that merely *contain* one of these substrings
# (e.g. "the singular matrix decomposition succeeded").
_BARE_ERROR_PHRASES = [
    "singular matrix",
    "time step too small",
    "no convergence",
    "questionable use of curly braces",
    # LTspice 26 refuses a deck with these on a line of their own, where XVII
    # writes "Fatal Error:" in front of them (recorded on both).
    "no analysis specified.",
    "more than one analysis specified.",
]
# LTspice 26 refuses a component's value on a bare line naming the component
# ("R1: Resistance must not be zero."); XVII puts "Fatal Error:" in front.
_RE_COMPONENT_REFUSAL = re.compile(r"^[A-Za-z][\w.:§]*: [A-Za-z][\w ]* must not be zero\.$")
# LTspice names an unsolvable matrix two ways that the bare phrase above
# cannot reach: a source/inductor loop reports "…matrix is singular" and
# paralleled ideal sources report an "over-defined circuit matrix", both
# mid-sentence after the offending component names. Unlike "singular matrix",
# neither wording can appear in a success narration, so neither needs the
# start-of-line anchor. Same physical cause, so they classify alike.
_RE_UNSOLVABLE_MATRIX = re.compile(
    r"matrix is singular|over-defined circuit matrix", re.IGNORECASE
)
# ngspice-specific diagnostic patterns (not matched by the LTspice rules above).
_RE_NGSPICE_MEAS_BLOCKED = re.compile(r"No \.measure possible in batch mode", re.IGNORECASE)
_RE_NGSPICE_UNIMPLEMENTED = re.compile(r"unimplemented dot command '([^']+)'", re.IGNORECASE)
# ngspice skips .four/.fourier when run with -r rawfile (same batch-mode
# limitation as .meas). It prints this note and produces no Fourier block;
# without surfacing it the user asks for Fourier and silently gets nothing.
_RE_NGSPICE_FOUR_BLOCKED = re.compile(r"\.fourier line ignored", re.IGNORECASE)
# ngspice "Note:" lines carry per-component diagnostics (e.g. "v1: has
# no value, DC 0 assumed"). Exclude the preamble "Compatibility modes"
# note which is just informational noise.
_RE_NGSPICE_NOTE = re.compile(r"^Note:\s+(.+)", re.IGNORECASE)
_NGSPICE_NOTE_SKIP = {"compatibility modes selected"}
# ngspice echoes the deck title on a ``Circuit: <title>`` line. spicelib's
# LTspice-shaped log reader misparses that as a measurement named "circuit",
# scraping the first number out of the title text as its "value" — a fabricated
# .meas result on every ngspice run. It is never a real measurement name, so it
# is dropped before it can pollute measurement_stats / the observation surfacer.
_NGSPICE_TITLE_PSEUDO_MEAS = "circuit"

# LTspice writes one ``.step <name>=<value>[, ...]`` line per iteration of a
# .step parametric run — useful when the .raw lacks an axis (e.g. .step param
# RVAL + .tran) and ``RawRead.get_steps()`` returns nothing.
_RE_STEP_LINE = re.compile(r"^\.step\s+(.+)$", re.IGNORECASE)
# A value runs to the next comma or space. A stepped temperature carries its
# unit after the number: LTspice 24 and later write ``.step temp=-40°``,
# LTspice XVII ``.step temp=-40°C``. A stepped model parameter is named with
# its model, ``.step dm(is)=1e-14`` (both builds, recorded:
# ``raw/step_grid_list_model``), so a name may end in one parenthesised word.
_RE_STEP_KV = re.compile(r"([A-Za-z_]\w*(?:\([^()=,\s]*\))?)\s*=\s*([^,\s]+)")


@dataclass(frozen=True)
class StepParameter:
    """One stepped value of a ``.step`` line: its name, the token as printed,
    and the number it reads as (a temperature's unit left off), or None for a
    token that is not a number."""

    name: str
    token: str
    number: float | None


@dataclass(frozen=True)
class StepLine:
    """The stepped values one ``.step`` line of a log names, and whether the
    line holds anything but ``name=value`` pairs."""

    parameters: tuple[StepParameter, ...]
    only_parameters: bool


def read_step_line(line: str) -> StepLine | None:
    """A log line's ``.step`` values, or None for a line that is not a
    ``.step`` line. The one reading of the line, for the log's own step rows
    and for the steps of the raw beside it."""
    match = _RE_STEP_LINE.match(line.strip())
    if match is None:
        return None
    parameters = []
    for pair in _RE_STEP_KV.finditer(match[1]):
        token = pair[2]
        try:
            number: float | None = float(token.partition("°")[0])
        except ValueError:
            number = None
        parameters.append(StepParameter(pair[1], token, number))
    rest = _RE_STEP_KV.sub("", match[1]).strip(" \t,")
    return StepLine(tuple(parameters), not rest)


def _step_row(line: str) -> dict[str, float] | None:
    """The numbers a ``.step`` line names, by parameter; None for any other
    line or one that names no number."""
    step = read_step_line(line)
    if step is None:
        return None
    row = {p.name: p.number for p in step.parameters if p.number is not None}
    return row or None


# Stepped ``.op`` runs don't write ``.step name=val`` markers. LTspice 24 and
# later log one of these per step instead, and counting them is the only sign
# in the log that the bias point ran more than once. LTspice XVII words the
# line "Direct Newton iteration for .op point succeeded." and prints it once
# however many steps there are.
_RE_OP_ITERATION = re.compile(
    r"^\s*Direct Newton iteration (?:succeeded in finding operating point"
    r"|for \.op point succeeded)",
    re.IGNORECASE,
)
# Terminal success line of an OP-solve escalation ladder. Any of these means
# the bias point WAS found (possibly via a fallback method), so the earlier
# "<method> stepping failed" rungs are benign. Covers LTspice's Direct Newton /
# Gmin / Source stepping ("... succeeded in finding operating point") and its
# pseudo-transient fallback ("Pseudo Transient succeeded at <t>", which omits
# "operating point"), and ngspice's rungs, which ngspice 42 ends with "Note:
# Source stepping completed" once one finds the bias point
# (tests/fixtures/ngspice_runs/op_source_stepping.log).
#
# ngspice's last rung, "Note: Transient op finished successfully", is no such
# line: ngspice 42 prints it for a circuit with no DC solution, such as a node
# reached only through a capacitor (op_device_params.log there), and takes
# the transient's last point for the bias point. Its stepping failures stay
# errors, which the raw's node voltages may then clear (raw_parser).
_RE_OP_SOLVE_SUCCEEDED = re.compile(
    r"succeeded in finding (?:the )?operating point"
    r"|pseudo[- ]?transient succeeded"
    r"|stepping (?:succeeded|completed)",
    re.IGNORECASE,
)
# Start of an OP-solve block. LTspice prints one "Direct Newton iteration ..."
# line at the top of every operating-point solve — including each step of a
# stepped .op — so the NEXT such line after a stepping-failure marks the next
# solve block. Used to scope the converged-check per block: a converged step
# must not suppress a genuinely failed later step.
_RE_OP_SOLVE_ATTEMPT = re.compile(r"^\s*Direct Newton iteration", re.IGNORECASE)

# Ambient / nominal temperature echoed in the log header. LTspice writes two
# lowercase ``key = value`` lines (``temp = 27`` / ``tnom = 27``); ngspice
# writes one combined ``Doing analysis at TEMP = 27.000000 and TNOM = ...``
# line per analysis. The two phrasings are disjoint. ``^`` anchoring on the
# LTspice patterns is load-bearing: it avoids matching ``.step temp=-40°``
# step lines (they begin ``.step``) or a B-source ``temp=x`` mid-line param.
_RE_LT_TEMP = re.compile(r"^temp\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE | re.MULTILINE)
_RE_LT_TNOM = re.compile(r"^tnom\s*=\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE | re.MULTILINE)
_RE_NG_TEMP = re.compile(
    r"analysis at TEMP\s*=\s*([-+]?\d+(?:\.\d+)?)\s+and\s+TNOM\s*=\s*([-+]?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


# Missing .MODEL — appears in log as:
#   Error on line 2 : s1 n003 n001 n002 0 sw Unable to find definition of model "sw"
# (rarer GUI-dialog phrasing "Can't find definition of model" is also tolerated).
_RE_MISSING_MODEL = re.compile(
    r'(?:Unable to find|Can\'?t find) definition of model\s+"([^"]+)"',
    re.IGNORECASE,
)
# ngspice phrasing for an unresolved model reference, e.g.:
#   Error: undefined model 2n2222
# The name is the next token, with or without surrounding quotes.
_RE_MISSING_MODEL_NGSPICE = re.compile(
    r'undefined model\s*:?\s+"?([A-Za-z0-9_.\-]+)"?',
    re.IGNORECASE,
)
# Missing .SUBCKT — appears in log as:
#   Fatal Error: Unknown subcircuit called in: xu1 n004 n001 vcc 0 lm741
# The missing subcircuit name is the LAST token of the instance line. LTspice
# XVII puts that line on the next line of the log, indented; the extraction
# joins the two, so one pattern reads both.
_RE_MISSING_SUBCKT = re.compile(
    r"Unknown subcircuit called in:\s+(.+?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
# LTspice 24 and later report it as a located error with the card beneath:
#   deck.cir(4): This sub-circuit name is not defined.
#   X1 b 0 nosuchsub
#          ^^^^^^^^^
# The card is the second line of the block.
_RE_MISSING_SUBCKT_LOCATED = re.compile(
    r"\(\d+\):[ \t]*This sub-?circuit name is not defined\.[ \t]*\n[ \t]*(\S[^\r\n]*)",
    re.IGNORECASE,
)
# ngspice phrasing for a missing subcircuit, e.g.:
#   Error: unable to find subcircuit named 'lm741'
# The name is captured directly (group 1), so it joins the model-name loop
# rather than the LTspice last-token path — without it, an ngspice missing
# subcircuit produced no structured missing-ref and no find_model recovery hint.
_RE_MISSING_SUBCKT_NGSPICE = re.compile(
    r"unable to find subcircuit named\s+['\"]?([A-Za-z0-9_.\-]+)['\"]?",
    re.IGNORECASE,
)
# An .include / .lib the simulator could not open, e.g.:
#   Error: Could not find include file tt                          (ngspice)
#   Can't find .include file corners.lib                           (LTspice)
#   Fatal Error: Could not open include file "nosuchfile.lib"      (LTspice XVII)
#   Fatal Error: Could not open library file "nosuchfile.lib"      (LTspice XVII)
# The file it named follows: all of a quoted name, else the next word. XVII
# quotes it, and the quotes matter: it reads ``.lib corners.lib tt`` as a file
# called "corners.lib tt".
_RE_MISSING_INCLUDE = re.compile(
    r"(?:could not|couldn'?t|cannot|can'?t)\s+(?:find|open)\s+(?:the\s+)?"
    r"(?:\.?include|library)\s+file\s*:?\s*(?:\"([^\"\r\n]+)\"|(\S+))",
    re.IGNORECASE,
)
# LTspice 24 and later report it as a located error with the directive beneath:
#   deck.cir(2): File not found.
#   .include nosuchfile.lib
#            ^^^^^^^^^^^^^^
# What follows the directive word is what it looked for.
_RE_MISSING_INCLUDE_LOCATED = re.compile(
    r"\(\d+\):[ \t]*File not found\.[ \t]*\n[ \t]*\.(?:include|inc|lib)[ \t]+([^\r\n]+)",
    re.IGNORECASE,
)


def missing_includes_from_text(text: str) -> list[str]:
    """The include/library files a log says could not be opened, in order."""
    seen: set[str] = set()
    names: list[str] = []
    found = [
        (match.start(), match.group(1) or match.group(2))
        for match in _RE_MISSING_INCLUDE.finditer(text)
    ]
    found += [
        (match.start(), match.group(1)) for match in _RE_MISSING_INCLUDE_LOCATED.finditer(text)
    ]
    for _, raw in sorted(found):
        name = raw.strip().strip("\"'")
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


# Logs are normally KB to low-MB; even a huge stepped .op run stays well under
# this. A log past the cap is pathological or adversarial, so bound the read:
# the log text feeds ~24 diagnostic regexes, and an unbounded read would let a
# giant/malformed log OOM the process or make those scans grind for seconds on
# the shared thread. Read only the head (setup/parse errors appear early); an
# up-front size guard is the place to reject a legitimately oversized run.
_LOG_READ_CAP_BYTES = 64 * 1024 * 1024


def log_read_limit() -> int:
    """Maximum full-file bytes the shared text helper can read without truncation."""
    return _LOG_READ_CAP_BYTES


def read_log_text(log_path: Path) -> str:
    """Read a log file, returning empty string on I/O failure.

    Public so callers (e.g. ``raw_parser.build_simulation_summary``) can
    pre-read the log buffer once and pass the text to every parser that
    needs it instead of triggering one syscall per parser.

    Bounded at ``_LOG_READ_CAP_BYTES`` — a log past that is parsed head-only so
    a pathological file can't OOM or stall the diagnostic regex scans.
    """
    try:
        # Decode through the same BOM/UTF-16/cp1252 sniffer the netlist and
        # library reads use. LTspice 24 and later write a log as UTF-8.
        # LTspice XVII writes UTF-16 while it runs and rewrites the log as
        # 8-bit text when the run completes, so the log of a run that failed
        # or was stopped stays UTF-16, as does a finished log holding an
        # Arabic-Indic digit (recorded: deck/number_grid_nonascii_digit_suffix;
        # no other character is recorded doing so); any other finished log
        # recorded carries cp1252 bytes (° in ".step temp=-40°C"). The sniffer
        # reads each form whatever the run's outcome. A plain read_text() decodes those
        # with the platform default, garbling the degree/step lines so step
        # detection finds no temperature steps and temp/tnom parsing comes
        # back empty.
        if log_path.stat().st_size > _LOG_READ_CAP_BYTES:
            with log_path.open("rb") as fh:
                head = fh.read(_LOG_READ_CAP_BYTES)
            logger.warning(
                "log %s exceeds the %d-byte parse cap; reading head only",
                log_path,
                _LOG_READ_CAP_BYTES,
            )
            return decode_spice_bytes(head)
        return read_spice_text(log_path)
    except OSError:
        return ""


@contextlib.contextmanager
def normalized_log(text: str, scratch_dir: Path | None) -> Iterator[Path]:
    """Close normalized UTF-8 input before a dependency reopens it on Windows."""
    if scratch_dir is None:
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".log", delete=False, encoding="utf-8", newline=""
        ) as tmp:
            tmp.write(text)
            path = Path(tmp.name)
    else:
        path = parser_file_in(scratch_dir, f"normalized-{uuid4().hex}.log")
        with path.open("x", encoding="utf-8", newline="") as handle:
            handle.write(text)
    try:
        yield path
    finally:
        with contextlib.suppress(OSError):
            path.unlink()


#: Significant digits in each value of LTspice's device operating-point
#: table: three on both builds, whatever ``.options numdgt`` says
#: (``log/device_op``, ``log/device_op_numdgt``).
DEVICE_OP_TABLE_DIGITS = 3

#: The line each build opens the device operating-point table with.
DEVICE_OP_HEADER = "Semiconductor Device Operating Points:"
DEVICE_OP_TITLE = re.compile(r"^\s*--- .* ---\s*$")


def device_op_table(text: str) -> str:
    """The lines of a log's device operating-point table, from its header
    line to its end, with their line breaks; empty when the log has none.

    The table is the header, then one section per kind of device (a
    ``--- MOSFET Transistors ---`` title over its rows), each section in
    groups of devices, each group opened by a ``Name:`` row (XVII prints at
    most five devices a group), with one empty line between two groups or two
    sections. It ends at the first
    line after an empty line that opens neither a section nor a group: on
    XVII the footer's ``Date:`` after three empty lines, on LTspice 26
    ``Total elapsed time:`` after two (``log/device_op``,
    ``log/device_op_off``, ``deck/mos_delvto_bsim3``, ``log/mos_charges_op*``),
    or at the end of the text.
    """
    table: list[str] = []
    after_empty = False
    for line in io.StringIO(text):
        if not table:
            if line.startswith(DEVICE_OP_HEADER):
                table.append(line)
            continue
        words = line.split()
        if not words:
            after_empty = True
        elif after_empty:
            if not (DEVICE_OP_TITLE.match(line) or words[0] == "Name:"):
                break
            after_empty = False
        table.append(line)
    return "".join(table)


def read_device_op_points(
    log_path: Path, *, scratch_dir: Path | None = None, strict: bool = False
) -> dict[str, float]:
    """Per-device small-signal op-point params from an LTspice ``.log``.

    LTspice writes the operating point of each semiconductor (gm, gds, vth,
    vdsat, terminal currents, junction caps) into the ``Semiconductor Device
    Operating Points:`` block of the log — but only when the deck carries
    ``.options logopinfo`` (and only for ``.op`` runs). ngspice exposes the
    same data as ``@dev[param]`` raw traces instead, so this reader is for the
    LTspice path.

    Returns the flattened block keyed in the ``@dev[param]`` form (e.g.
    ``@m1[gm]``, lowercased), so callers can fold it straight into
    ``device_op_points`` and address top-level devices by the ``m1.gm``
    shorthand. A semiconductor inside a subcircuit keeps the name the build
    printed (``@xa:xin:mtail[gm]`` on LTspice 26, ``@m:a:in:tail[gm]`` on
    XVII); ``device_names`` reads either back to its path, by which
    ``operating_point(device=...)`` and the ``xa.xin.mtail.gm`` shorthand find
    it. Non-numeric fields (the ``Model:`` row) are dropped. Only the lines of
    the table (``device_op_table``) are read, so a later line of the log that
    has the shape of a row is not taken for one. Empty dict when the block is
    absent or unparseable.

    ``scratch_dir`` puts normalized input under the supplied parser directory.
    ``strict`` preserves read/parse failures for worker section status.
    """
    out: dict[str, float] = {}
    # opLogReader reads the file by path with spicelib's own encoding detection,
    # which misfires on a cp1252 log carrying a high byte (° / µ / ±): it tries
    # utf-8 first, fails on the byte, then misdetects utf-16 (ASCII-as-utf-16
    # doesn't raise) and garbles the whole block → no device params, and
    # operating_point wrongly reports "no small-signal device params". Normalize
    # through our own BOM/UTF-16/cp1252 decoder to a utf-8 temp file first so the
    # block always parses (UTF-16 logs already work, but this covers them too).
    # spicelib's reader reads from the header to the end of the file, so it
    # is handed the table alone (docs/spicelib_bugs.md).
    try:
        table = device_op_table(read_spice_text(log_path))
    except OSError:
        if strict:
            raise
        return out
    if not table:
        return out
    try:
        with normalized_log(table, scratch_dir) as tmp_path:
            parsed = opLogReader(str(tmp_path))
    except (OSError, ValueError):
        if strict:
            raise
        return out
    for devices in parsed.values():  # categories: 'mosfet transistors', 'diodes', …
        for dev, params in devices.items():
            for pname, pval in params.items():
                if not isinstance(pval, (int, float)):
                    if strict and pname.lower() != "model":
                        raise ResultError(f"Device operating-point field {pname!r} is not numeric")
                    continue  # skip the 'Model:' string row (opLogReader yields float | str)
                out[device_key(dev, pname)] = float(pval)
    return out


def device_key(device: str, param: str) -> str:
    """The key ``read_device_op_points`` files a device parameter under:
    ``@m1[gm]``, folded (``device_names.fold_name``)."""
    return f"@{fold_name(device)}[{fold_name(param)}]"


def _resolve_log_text(log_path: Path | None, text: str | None) -> str:
    """Resolve ``(log_path, text)`` to a text buffer, preferring an
    explicit ``text`` over re-reading the file. Empty string on missing
    inputs / I/O failure.
    """
    if text is not None:
        return text
    if log_path is None:
        return ""
    return read_log_text(log_path)


def parse_temperatures(
    log_path: Path | None = None, *, text: str | None = None
) -> tuple[float | None, float | None]:
    """``(temp_c, tnom_c)`` ambient/nominal temperature from the log header.

    Reads the value both LTspice (``temp = 27`` / ``tnom = 27``) and ngspice
    (``Doing analysis at TEMP = 27.0 and TNOM = 27.0``) print by default;
    ``None`` for either value when the log doesn't carry it. On a stepped-
    temperature run the header holds one step's temperature, not the run's:
    LTspice 26 prints the first step's before the run and LTspice XVII the
    last step's after it (the recorded ``raw/step_temp``). It is returned as
    printed; a step's own temperature is in that step's values.
    """
    body = _resolve_log_text(log_path, text)
    ng = _RE_NG_TEMP.search(body)
    if ng:
        return float(ng.group(1)), float(ng.group(2))
    t = _RE_LT_TEMP.search(body)
    n = _RE_LT_TNOM.search(body)
    return (float(t.group(1)) if t else None, float(n.group(1)) if n else None)


def parse_step_iterations(
    log_path: Path | None = None, *, text: str | None = None
) -> list[dict[str, float]]:
    """Parse ``.step name=value[, ...]`` lines from an LTspice log.

    Returns one dict per step iteration, in the order they appeared.
    Empty list if the log has no .step lines (i.e. unstepped run) or
    can't be read.

    Used as a fallback by ``query_value(step_axis=…)`` when ``.step param NAME`` runs leave
    spicelib's ``RawRead.get_steps()`` empty — the parameter→step mapping
    is recorded in the log even when it's absent from the .raw header.

    Pass ``text`` to parse a pre-read log buffer (avoids a second read in
    callers that already have the contents). When both ``log_path`` and
    ``text`` are given, ``text`` wins.

    Non-numeric values (e.g. ``5k``) are silently dropped from a row;
    LTspice always writes already-evaluated floats, so this only matters
    for hand-crafted test fixtures.
    """
    return [
        row
        for line in log_lines(_resolve_log_text(log_path, text))
        if (row := _step_row(line)) is not None
    ]


def count_op_iterations(log_path: Path | None = None, *, text: str | None = None) -> int:
    """Count "Direct Newton iteration succeeded" lines in an LTspice log.

    LTspice 26 prints one such line for each bias point a stepped ``.op``
    solves, and LTspice XVII prints one for the whole run, so the count says
    how many solves the log records, not how many steps the run has: a
    stepped ``.op``'s steps and values are read from its raw. The count is
    of this log alone, whichever run wrote it: whether a log beside a raw is
    that raw's run is decided by ``log_pairing.pair_log``.

    See :func:`parse_step_iterations` for the ``text`` keyword usage.
    """
    text = _resolve_log_text(log_path, text)
    return sum(1 for line in log_lines(text) if _RE_OP_ITERATION.match(line))


def scan_op_step_log(
    log_path: Path | None = None, *, text: str | None = None
) -> tuple[list[dict[str, float]], int]:
    """Single-pass stepped-``.op`` scan. Returns ``(iterations, op_solve_count)``.

    ``iterations`` are the ``.step name=value`` parameter maps; ``op_solve_count``
    is the number of bias-point solve blocks — each opens with a "Direct Newton
    iteration" line whether it converges OR fails. Counting *attempts* (not just
    successes) is deliberate: a stepped ``.op`` whose later step fails emits no
    success line for that step, so a success-only count would miss it and let the
    raw-validity demote in :func:`build_simulation_summary` mask a genuinely
    unsolved bias point. LTspice XVII prints one solve line for a whole
    stepped ``.op``, so a count of 1 does not say the run was unstepped; its
    steps and their values are read from the raw. Both lists are of this log
    alone, whichever run wrote it: whether a log beside a raw is that raw's
    run is decided by ``log_pairing.pair_log``.
    """
    iterations: list[dict[str, float]] = []
    op_solve_count = 0
    for line in log_lines(_resolve_log_text(log_path, text)):
        if _RE_OP_SOLVE_ATTEMPT.match(line):
            op_solve_count += 1
        elif (row := _step_row(line)) is not None:
            iterations.append(row)
    return iterations, op_solve_count


def missing_refs_from_text(text: str) -> list[str]:
    """Scan log text for missing .MODEL / .SUBCKT names, de-duplicated in order."""
    seen: set[str] = set()
    refs: list[str] = []

    for regex in (_RE_MISSING_MODEL, _RE_MISSING_MODEL_NGSPICE, _RE_MISSING_SUBCKT_NGSPICE):
        for m in regex.finditer(text):
            name = m.group(1)
            if name and name not in seen:
                seen.add(name)
                refs.append(name)

    for regex in (_RE_MISSING_SUBCKT, _RE_MISSING_SUBCKT_LOCATED):
        for m in regex.finditer(text):
            name = _called_subcircuit(m.group(1))
            if name and name not in seen:
                seen.add(name)
                refs.append(name)

    return refs


def _called_subcircuit(card: str) -> str | None:
    """The subcircuit an ``X`` card calls: the last word before its parameters."""
    words: list[str] = []
    for word in card.split():
        if "=" in word or word.casefold() == "params:":
            break
        words.append(word)
    return words[-1] if len(words) > 1 else None


# Phrases every simulator we support prints when the solver gave up. Grouped
# with the OP-solve rung wording because a bias point that no method could find
# IS a convergence failure — it just fails before the analysis starts.
_CONVERGENCE_CODE_PHRASES = (
    "time step too small",
    "timestep too small",
    "iteration limit reached",
    "no convergence",
    "trouble with node",
    "failed to find operating point",
)


def classify_failure_code(errors: list[str]) -> tuple[str, dict[str, list[str]] | None]:
    """Name the physics cause behind a failed run's log errors, with evidence.

    Returns one of ``missing_include`` / ``missing_model`` /
    ``singular_matrix`` / ``convergence_failed`` / ``execution_failed`` (the
    fallback for a failure whose log says nothing we recognize) plus any
    evidence the classification itself produced. Every cause used to arrive as one code, so a caller could
    not tell an unresolved model from a convergence abort without reading
    prose — and the phrase tables that CAN tell them apart were already being
    run on the failing log and discarded.

    Classifies off the diagnostics-extracted error lines rather than the whole
    log so the anchoring those rules apply (a bare phrase must start its line)
    carries over: a log narrating "the singular matrix decomposition succeeded"
    must not classify as a singular matrix. Most specific cause first — a deck
    that cannot resolve a model never reaches the solver, so any convergence
    noise beneath it is downstream of the real failure.
    """
    blob = "\n".join(errors)
    # Ahead of the model check: an include the simulator never opened is why
    # the models inside it are missing, so reporting the models would name a
    # symptom and hide the cause.
    includes = missing_includes_from_text(blob)
    if includes:
        return "missing_include", {"missing_includes": includes}
    refs = missing_refs_from_text(blob)
    if refs:
        return "missing_model", {"missing_refs": refs}
    lowered = blob.lower()
    if "singular matrix" in lowered or _RE_UNSOLVABLE_MATRIX.search(blob):
        return "singular_matrix", None
    if any(phrase in lowered for phrase in _CONVERGENCE_CODE_PHRASES):
        return "convergence_failed", None
    return "execution_failed", None


def _op_block_recovered(lines: Sequence[str], idx: int) -> bool:
    """Whether the OP-solve block holding a stepping-failure at ``idx`` converged.

    LTspice escalates within one solve (Direct Newton -> Gmin -> Source stepping
    -> pseudo-transient) and prints a success line if a fallback works. Scanning
    forward from the failure: a success before the next solve-block start means
    this block was rescued (benign rung); reaching the next block's
    "Direct Newton iteration" line first means this block never converged (the
    failure is real). Scoped per block — not whole-log — so a converged step in
    a stepped .op cannot mask a genuinely failed later step. A genuine ngspice
    no-data run has no success line at all, so it stays classified as an error.
    """
    for j in range(idx + 1, len(lines)):
        line = lines[j]
        # Boundary check FIRST: "Direct Newton iteration succeeded ..." both
        # starts the next block AND matches the success pattern, but that success
        # belongs to the NEXT solve, not this one. Within a ladder that used
        # stepping, the rescue is a pseudo-transient / stepping "succeeded" line,
        # never a "Direct Newton iteration" line — so a Direct-Newton line here
        # is always the next block.
        if _RE_OP_SOLVE_ATTEMPT.match(line):
            return False
        if _RE_OP_SOLVE_SUCCEEDED.search(line):
            return True
    return False


class LineReading(NamedTuple):
    """What the line classifier reads at one line of a log: ``kind`` the list
    it puts the text in (None for neither), ``text`` as listed, and ``taken``
    how many lines it consumed."""

    kind: Literal["error", "warning"] | None
    text: str
    taken: int


def classify_line(lines: Sequence[str], i: int) -> LineReading:
    """The line classifier's reading of ``lines[i]`` and the lines it takes
    with it: the one place its patterns are applied. :func:`extract_log_diagnostics`
    lists by it, and ``log_conditions`` reads a log by it for a simulator whose
    wording has no recordings (the ``unverified`` rule set)."""
    line = lines[i]
    stripped = line.strip()

    # filepath(line): message — collect the block (source line + caret)
    if _RE_FILE_ERROR.match(line):
        block = [stripped]
        # Grab following source line + caret if present
        j = i + 1
        while j < len(lines) and j <= i + 2:
            next_stripped = lines[j].strip()
            if not next_stripped:
                break
            block.append(next_stripped)
            if _RE_CARET.match(lines[j]):
                j += 1
                break
            j += 1
        return LineReading("error", "\n".join(block), j - i)

    # Fatal Error:
    if _RE_FATAL.match(stripped):
        # LTspice XVII ends "Unknown subcircuit called in:" with the colon
        # and gives the card on the next line; the two are one message.
        follows = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if stripped.endswith(":") and follows:
            return LineReading("error", f"{stripped} {follows}", 2)
        return LineReading("error", stripped, 1)

    # Error on line N:, and a bare "Error:" / "ERROR:" prefix (floating node,
    # circuit-not-parsed, ...)
    if _RE_LINE_ERROR.match(stripped) or _RE_ERROR.match(stripped):
        return LineReading("error", stripped, 1)

    # ngspice convergence FAILURES arrive "Warning:"-prefixed; classify the
    # terminal ones as errors (substring match, so the prefix is ignored)
    # before the generic warning rule below would downgrade a no-data run.
    stripped_lower = stripped.lower()
    # Gmin/source stepping "failed" is an intermediate escalation rung on
    # LTspice — drop it when THIS solve block later converged; keep it as an
    # error otherwise (ngspice no-data run, or a step that never converged).
    if is_op_stepping_failure(stripped):
        recovered = _op_block_recovered(lines, i)
        return LineReading(None if recovered else "error", stripped, 1)
    if any(phrase in stripped_lower for phrase in _CONVERGENCE_FAILURE_PHRASES):
        return LineReading("error", stripped, 1)

    # Warning: / WARNING: / Warning --
    if _RE_WARNING.match(stripped):
        return LineReading("warning", stripped, 1)

    # Bare convergence / runtime phrases — anchored at start of line to
    # avoid false positives on lines that merely contain the phrase as a
    # substring (e.g., "the singular matrix decomposition succeeded").
    if any(stripped_lower.startswith(phrase) for phrase in _BARE_ERROR_PHRASES):
        return LineReading("error", stripped, 1)
    if _RE_UNSOLVABLE_MATRIX.search(stripped) or _RE_COMPONENT_REFUSAL.match(stripped):
        return LineReading("error", stripped, 1)

    # ngspice-specific diagnostics
    if _RE_NGSPICE_MEAS_BLOCKED.search(stripped):
        return LineReading(
            "warning",
            stripped + " Use the analyze_results 'signal_stats' or 'value' "
            "recipes for post-processing.",
            1,
        )
    if _RE_NGSPICE_FOUR_BLOCKED.search(stripped):
        return LineReading(
            "warning",
            stripped + " ngspice skips .four when writing a rawfile; the "
            "analyze_results 'tone' and 'thd' recipes read harmonics from the raw.",
            1,
        )
    if _RE_NGSPICE_UNIMPLEMENTED.search(stripped):
        return LineReading("error", stripped, 1)
    m_note = _RE_NGSPICE_NOTE.match(stripped)
    if m_note:
        note_body = m_note.group(1).strip()
        if not any(skip in note_body.lower() for skip in _NGSPICE_NOTE_SKIP):
            return LineReading("warning", stripped, 1)
    return LineReading(None, stripped, 1)


def extract_log_diagnostics(log_path: Path) -> LogDiagnostics:
    """Extract structured warnings and errors from a simulator log file.

    ``conditions`` is what the log and its console capture say under every set
    of rules ``log_conditions`` has, without knowing who wrote them; a reader
    picks its producer's set with ``log_conditions.run_diagnostics``.

    How severe the simulator called a line, as any reply shows it, is the
    conditions' answer (``log_conditions.said_as``): the ``summary`` recipe's
    errors, warnings and ``meas_errors`` and its relays read them. The
    ``errors`` and ``warnings`` lists here are kept for readers that ask
    something else of the lines, each named in
    ``tests/test_summary_says_what_the_run_row_says.py``: whether a run failed
    (``runner_base.collect_run_outcome``), whether the simulator refused the
    deck before it ran (``log_decode.decode_logs``, ``empty_measurements``),
    and which lines name a failed solve or an unrecognized variable
    (``services.solve_failure_lines``, ``metrics.read_log_warnings``).

    Detects all known LTspice diagnostic patterns:
    - filepath(line): message + source line + ^^^ caret blocks
    - "Error on line N:" component errors
    - "Fatal Error:" messages
    - "Warning:"/"WARNING:" prefixed lines
    - Bare convergence/runtime messages (e.g., "Singular matrix")

    Returns:
        {
          "warnings": [str, ...],
          "errors": [str, ...],
          "meas_errors": [{"directive": str, "raw_block": str,
                           "suggestion": str | None}, ...],
        }

    ``meas_errors`` is a structured slice of ``errors`` covering .MEAS parse
    failures specifically, with the offending directive extracted and an
    optional suggestion when the failure pattern is in the
    spice_validator blocklist (e.g. ``vdb()`` in .MEAS).
    """
    warnings: list[str] = []
    errors: list[str] = []
    meas_errors: list[MeasErrorEntry] = []

    # read_log_text can't raise (it swallows OSError and the decoder always
    # falls back to errors="replace"); a missing/unreadable log yields "" here,
    # which parses to the same empty result the old failure branch returned.
    content = read_log_text(log_path)

    # Some simulators (notably ngspice) print analysis diagnostics — e.g.
    # "doAnalyses: ..." / "analysis not run" — to stdout while exiting 0 and
    # writing only results to the ``-o`` log. When the runner captured that
    # stream (``exe_log=True``) into a sibling ``.exe.log``, fold its lines in
    # so the classifiers below surface them too. Quiet runs (LTspice batch)
    # leave it empty/absent, so this is a no-op there.
    exe_content = read_log_text(log_path.with_suffix(".exe.log"))
    # Classified before the fold below, each stream apart: a reader says which
    # one a line came from.
    conditions, run_end_line = classify_channels(content, exe_content)
    banner = log_banner_build(content)
    refused_a_save = save_refused(content)
    failed_runs = runs_beside_a_failed_one(content)
    if exe_content.strip():
        # Fold in only lines not already in the -o log (some builds mirror a
        # diagnostic to both streams; avoid double-reporting), separated by a
        # blank line so the parse-error block lookahead below can't stitch a
        # caret/source block across the two-file boundary.
        seen = set(log_lines(content))
        extra = [ln for ln in log_lines(exe_content) if ln not in seen]
        if extra:
            content = content + "\n\n" + "\n".join(extra)

    lines = log_lines(content)
    i = 0
    while i < len(lines):
        reading = classify_line(lines, i)
        head = lines[i]
        i += reading.taken
        if reading.kind == "warning":
            warnings.append(reading.text)
        elif reading.kind == "error":
            errors.append(reading.text)
            # A ``filepath(line): message`` block whose source line is a .MEAS
            # directive is a meas_error, with a suggestion when the failure
            # matches a known pattern (the source line is the block's second).
            block = reading.text.split("\n")
            if _RE_FILE_ERROR.match(head) and len(block) >= 2:
                source_line = block[1].lstrip()
                if source_line.lower().startswith(".meas"):
                    val_err = validate_directive(source_line, simulator="LTspice")
                    meas_errors.append(
                        {
                            "directive": source_line,
                            "raw_block": reading.text,
                            "suggestion": val_err.suggestion if val_err else None,
                        }
                    )

    found: LogDiagnostics = {
        "warnings": _collapse_repeats(warnings),
        "errors": _collapse_repeats(errors),
        "meas_errors": meas_errors,
        "conditions": conditions,
        "run_end_line": run_end_line,
    }
    if banner is not None:
        found["printed_by"] = banner
    if refused_a_save:
        found["save_refused"] = True
    if failed_runs is not None:
        found["failed_runs"] = failed_runs
    return found


# A ``filepath(line): message`` diagnostic (matches the same shape _RE_FILE_ERROR
# classifies). The line number varies per model parameter while the file and
# message are identical, so a PDK model library emits the same complaint at
# dozens of different lines. Grouping on (file, message) — ignoring the line
# number and the source/caret block — lets a whole such family collapse to one
# entry; the line numbers survive as a bounded manifest. The path group is
# non-greedy so it binds the FIRST ``(N):`` — the real file:line prefix — and
# a message that embeds another ``(N):`` (a nested-include note) stays whole in
# ``msg`` instead of splitting the manifest at the wrong number.
_RE_FILE_LINE_PREFIX = re.compile(r"^(?P<path>.+?)\((?P<line>\d+)\):\s+(?P<msg>.+)$")

# How many distinguishing line numbers to list in a collapsed family before
# truncating with a ``(+N more)`` tail, so a huge family's manifest stays
# bounded.
_FAMILY_EXAMPLE_CAP = 12


def _file_line_family(item: str) -> tuple[str, str] | None:
    """The ``(path, message)`` family of a ``filepath(line):`` diagnostic block.

    ``None`` for any diagnostic that isn't a file-line block (bare warnings,
    convergence phrases, etc.), so those never group with each other. Matched
    on the block's first line only — the source/caret lines that follow vary
    with the line number and are not part of the family key.
    """
    m = _RE_FILE_LINE_PREFIX.match(item.split("\n", 1)[0])
    if m is None:
        return None
    return (m.group("path"), m.group("msg"))


# A whole numeric token: integer, decimal or exponent form, optionally signed.
# The boundary guards are what keep it from eating the digits INSIDE an
# identifier — ``2N3904`` and ``V(n001)`` carry no varying number, and folding
# their digits would merge two different part numbers or two different nodes.
_RE_NUMERIC_TOKEN = re.compile(
    r"(?<![0-9A-Za-z_.])[-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?(?![0-9A-Za-z_])"
)


def diagnostic_collapse_key(text: str) -> str:
    """The grouping key for diagnostics that say the same thing about a run.

    A convergence abort carries the run's own numeric state — the abort time,
    the timestep, the node-voltage dump — so in a sweep or Monte Carlo, where
    every case has different component values, no two cases write a
    byte-identical excerpt and a verbatim key groups nothing. Folding whole
    numeric tokens to a placeholder makes the cause the key and the numbers
    incidental, which is what lets a caller be told "this happened N times"
    instead of being handed N kilobytes of it.

    Only numbers fold. Quoted spans in a SPICE diagnostic are usually the model
    or subcircuit name (``Unable to find definition of model "mystery"``), which
    is the one fact that distinguishes two unresolved-reference failures from
    each other; folding those would merge them and drop a name.
    """
    return _RE_NUMERIC_TOKEN.sub("<n>", text)


def _render_file_line_family(members: list[str], counts: Counter[str]) -> str:
    """Render a near-duplicate ``filepath(line):`` family as one entry.

    Shows the first block verbatim (one representative, with its source/caret
    context), then appends the total occurrence count and a bounded list of the
    distinct line numbers the message fired on — so no location is dropped
    silently. No severity is added: the representative block is relayed exactly
    as the simulator wrote it.
    """
    total = sum(counts[m] for m in members)
    line_numbers: list[str] = []
    seen: set[str] = set()
    for m in members:
        pm = _RE_FILE_LINE_PREFIX.match(m.split("\n", 1)[0])
        if pm is None:
            continue
        ln = pm.group("line")
        if ln not in seen:
            seen.add(ln)
            line_numbers.append(ln)
    shown = ", ".join(line_numbers[:_FAMILY_EXAMPLE_CAP])
    if len(line_numbers) > _FAMILY_EXAMPLE_CAP:
        shown += f", +{len(line_numbers) - _FAMILY_EXAMPLE_CAP} more"
    return f"{members[0]}\n(same message at lines {shown}; {total} occurrences total)"


_REPEATED = re.compile(r" \(repeated \d+ times\)$")


def repeated_line(item: str) -> str:
    """The line an entry of a ``LogDiagnostics`` error or warning list names,
    without the count :func:`_collapse_repeats` adds to a line written more
    than once."""
    return _REPEATED.sub("", item)


def _collapse_repeats(items: list[str]) -> list[str]:
    """Collapse repeated diagnostic lines into one entry with a count.

    A PDK deck repeats a benign model-parameter complaint dozens of times per
    run; without collapsing them the one fatal line is buried in the relay.
    Two shapes are compressed:

    - Exact duplicates (identical line/block) → first occurrence keeps its
      position, annotated ``(repeated N times)``.
    - Near-duplicate ``filepath(line): message`` blocks that share the same file
      and message but point at different lines (one per unknown model
      parameter) → collapsed to the first block plus a bounded manifest of the
      other line numbers and a total count. Grouping is keyed on (file,
      message), so genuinely distinct messages are never merged and no location
      is dropped silently.
    """
    counts = Counter(items)

    # First-seen order of distinct items, and the file-line family of each.
    order: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            seen.add(item)
            order.append(item)

    members: dict[tuple[str, str], list[str]] = {}
    for item in order:
        fam = _file_line_family(item)
        if fam is not None:
            members.setdefault(fam, []).append(item)

    out: list[str] = []
    emitted_families: set[tuple[str, str]] = set()
    for item in order:
        fam = _file_line_family(item)
        # Non file-line diagnostics, and single-member families, keep the
        # exact-duplicate behavior: emit once with a repeat count.
        if fam is None or len(members[fam]) == 1:
            n = counts[item]
            out.append(item if n == 1 else f"{item} (repeated {n} times)")
            continue
        if fam in emitted_families:
            continue
        emitted_families.add(fam)
        out.append(_render_file_line_family(members[fam], counts))
    return out


def extract_error_context(log_file: Path, max_lines: int = 20) -> str:
    """Extract relevant error context from simulation log file.

    Searches for error keywords and returns surrounding lines.
    If no errors found, returns the last N lines of the log.

    Args:
        log_file: Path to simulation log file
        max_lines: Maximum number of lines to return

    Returns:
        String containing relevant log excerpt with context around errors,
        or "(Log file not found)" if the file doesn't exist
    """
    if not log_file.exists():
        return "(Log file not found)"

    try:
        # Read directly (not read_log_text, which swallows OSError) so a genuine
        # read failure reaches the except below and is reported, not hidden as an
        # empty log. read_spice_text gives the same BOM/UTF-16/cp1252 handling.
        # Beyond the cap, read only the head and tail slices: the excerpt only
        # ever shows parse errors (head) and the abort/convergence dump (tail),
        # and a runaway abort log can reach hundreds of MB.
        size = log_file.stat().st_size
        if size > _ERROR_CONTEXT_READ_CAP:
            half = _ERROR_CONTEXT_READ_CAP // 2
            with open(log_file, "rb") as fh:
                head = fh.read(half)
                # Even seek offset keeps a UTF-16 tail slice byte-aligned.
                fh.seek((size - half) & ~1)
                tail = fh.read()
            content = (
                decode_spice_bytes(head)
                + f"\n... (log truncated for excerpt: {size} bytes total) ...\n"
                + decode_spice_bytes(tail)
            )
        else:
            content = read_spice_text(log_file)
        lines = [line.rstrip() for line in log_lines(content)]

        if not lines:
            return "(Empty log file)"

        error_indices = []
        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(kw in line_lower for kw in _ERROR_KEYWORDS):
                error_indices.append(i)

        if not error_indices:
            start_line = max(0, len(lines) - max_lines)
            excerpt = lines[start_line:]
            if start_line > 0:
                excerpt.insert(0, "...")
            return "\n".join(excerpt)

        # Anchor a [center-3, center+7] context window on both the FIRST and
        # the LAST keyword hit. The first hit captures a parse error's caret
        # block; the last captures the convergence-abort tail (failing node,
        # "Last Node Voltages") an LTspice run writes at the very end — which a
        # first-only anchor dropped whenever an earlier benign keyword line
        # (e.g. "Missing parameter") came first.
        def _window(center: int) -> tuple[int, int]:
            return max(0, center - 3), min(len(lines), center + 7)

        head_start, head_end = _window(error_indices[0])
        tail_start, tail_end = _window(error_indices[-1])

        if tail_start <= head_end:
            # First and last windows touch/overlap — render one contiguous
            # slice spanning both, capped at max_lines.
            start = head_start
            end = max(head_end, tail_end)
            if end - start > max_lines:
                end = start + max_lines
            excerpt = lines[start:end]
            if start > 0:
                excerpt.insert(0, "...")
            if end < len(lines):
                excerpt.append("...")
            return "\n".join(excerpt)

        # Disjoint head and tail — show both, joined by an ellipsis, splitting
        # the line budget so neither dominates.
        head_budget = max_lines // 2
        head_slice = lines[head_start : min(head_end, head_start + head_budget)]
        tail_slice = lines[max(tail_start, tail_end - (max_lines - head_budget)) : tail_end]

        excerpt = []
        if head_start > 0:
            excerpt.append("...")
        excerpt.extend(head_slice)
        excerpt.append("...")
        excerpt.extend(tail_slice)
        if tail_end < len(lines):
            excerpt.append("...")
        return "\n".join(excerpt)

    except Exception as e:
        logger.error(f"Error reading log file {log_file}: {e}")
        return f"(Error reading log file: {e})"


# Suffixes that spicelib's LTSpiceLogReader peels off into separate flat
# measurements alongside the parent .MEAS name (e.g. ``v_rms`` →
# ``v_rms_from`` and ``v_rms_to`` for FROM/TO window bounds, ``v_rms_at``
# for AT/WHEN). These are metadata, not measurements — we fold them into
# the parent's :class:`MeasurementEntry` and never surface them as their
# own entries.
_MEAS_METADATA_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_from", "range_from"),
    ("_to", "range_to"),
    ("_at", "at"),
)

# Patterns we sanitize out of LTspice .FOUR blocks before handing them to
# spicelib's LTSpiceLogReader. Upstream regex (``r"\d+.\d+"`` in
# ``ltsteps.py:354``) does not match ``-nan`` / ``inf`` and crashes with
# ``'NoneType' object has no attribute 'group'``. Replacing with ``0.0``
# preserves the rest of the log so .MEAS results, errors, and any other
# Fourier blocks survive.
# Pattern for FAIL'ed .MEAS results. Spicelib's LTSpiceLogReader filters
# these out of get_measure_names() — we re-extract them from the raw log
# text so callers can distinguish "did not trigger" from "did not parse"
# rather than seeing a silent absence.
_RE_MEAS_FAILED = re.compile(r"Measurement\s+\"([^\"]+)\"\s+FAIL[''`]?ed", re.IGNORECASE)

# A measurement's name as a log prints it: as the deck wrote it, a dot
# included on both builds and a dash on XVII (recorded: log/meas_name_dot,
# log/meas_name_dash; LTspice 26 refuses a dash), on a line where ``: ``
# follows the name, and on a TRIG/TARG's line, where ``=`` follows it and
# ``FROM <a> TO <b>`` ends the line (``t.bare=0.00022 FROM 1.1e-05 TO 0.00023``,
# recorded: log/meas_grid_name_dot, log/meas_grid_name_dash). spicelib's reader
# reads neither (docs/spicelib_bugs.md, Bug 44). A name holding either is taken
# only there: a Fourier block's ``N-Period=1`` is no measurement.
_MEAS_NAME = r"(?:\w+|\w[\w.\-]*(?=:[ \t]|=[^\r\n]*?[ \t]FROM[ \t]))"

# AT/WHEN crossing line, e.g. ``tcross: V(out)=0.5  AT 0.000693147672285``.
# spicelib's LTSpiceLogReader matches the AT clause with a literal single-space
# `` at `` pattern (ltsteps.py — case-insensitive, but the spaces are literal),
# so a WHEN line padded with extra whitespace (a double space, or a tab) loses
# its crossing time: the value comes back as the trigger level with no ``at``.
# We re-extract it here, whitespace-tolerant, and fold it in when spicelib left
# ``at`` unset. ``.*?`` stops at the first ``=`` so the level is the value and
# the trailing number after AT is the crossing point.
_RE_MEAS_AT_LINE = re.compile(
    rf"^\s*(?P<name>{_MEAS_NAME}):\s+.*?=\s*\S+\s+at\s+(?P<at>[-+]?[\d.][\d.eE+-]*)",
    re.IGNORECASE | re.MULTILINE,
)

# A number in the FROM/TO or AT clause of a result line.
_MEAS_CLAUSE_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?"

# A measurement's result line in the log of a run with no .step: its name,
# then ``: <expression>=<value>`` (``=<value>`` alone for a TRIG/TARG), and the
# ``FROM <a> TO <b>`` of an interval or the ``AT <x>`` of a point. A value
# followed by such a clause may be any text, since a WHEN's threshold is
# printed as the deck writes it (LTspice 26 keeps a braced one's braces:
# ``t_braced: V(out)={vth} AT 6.98e-05``, recorded as
# log/meas_when_threshold_tran); a value with no clause after it is one word
# (a PARAM's number). The expression ends at the first ``=`` a value can
# follow. A warning such as ``Warning: Pd = 0 is less than W.`` is neither.
_RE_MEAS_RESULT_LINE = re.compile(
    rf"^(?P<name>{_MEAS_NAME})(?::[ \t]+[^\r\n]*?)?="
    r"(?:(?P<value>\S[^\r\n]*?)[ \t]+"
    rf"(?:FROM[ \t]+{_MEAS_CLAUSE_NUMBER}[ \t]+TO[ \t]+{_MEAS_CLAUSE_NUMBER}"
    rf"|AT[ \t]+{_MEAS_CLAUSE_NUMBER})"
    r"|(?P<word>\S+))[ \t]*\r?$",
    re.IGNORECASE | re.MULTILINE,
)


# The heading of a stepped run's table for one measurement.
_RE_MEAS_HEADING = re.compile(r"^Measurement:[ \t]*(?P<name>\S+)")
# The line under a heading naming the table's columns: ``step``, then the rest
# by tab.
_RE_TABLE_COLUMNS = re.compile(r"^[ \t]*step\t(?P<columns>.*?)[ \t]*$")


@dataclass(frozen=True)
class PrintedMeasurement:
    """A measurement as a log printed it: the line that printed it and, for a
    result line, the text printed after ``=`` (None for a stepped table's
    heading or a FAIL'ed line); for a stepped table, the headings of its
    columns after ``step``."""

    line: str
    value: str | None = None
    columns: tuple[str, ...] = ()


def _printed_on(line: str) -> tuple[str, PrintedMeasurement] | None:
    """The measurement ``line`` prints a result of or heads a stepped run's
    table of, by its name as printed, or None. The table's columns are left
    to :func:`printed_measurements`, which has the next line."""
    result = _RE_MEAS_RESULT_LINE.match(line)
    if (
        result is not None
        and result["name"].lower() != _NGSPICE_TITLE_PSEUDO_MEAS
        # A diagnostic such as XVII's ``WARNING: Can't resolve .param ...``
        # (recorded: deck/pow_neg_base_cube_root) is no measurement's result.
        and severity_word(line) is None
    ):
        return result["name"], PrintedMeasurement(
            result[0].strip(), result["value"] or result["word"]
        )
    heading = _RE_MEAS_HEADING.match(line)
    if heading is not None:
        return heading["name"], PrintedMeasurement(line.strip())
    return None


def prints_measurement(line: str) -> bool:
    """Whether a log's ``line`` prints a measurement's result or heads a
    stepped run's table of one: a line :func:`printed_measurements` reads a
    measurement from, apart from a ``Measurement "name" FAIL'ed`` line, which
    says that one failed. The log classifier asks this of a line rather than
    keeping a pattern of its own (``log_conditions``)."""
    return _printed_on(line) is not None


def failed_measurement_on(line: str) -> str | None:
    """The measurement a log's ``line`` says LTspice could not take, as
    printed (``Measurement "name" FAIL'ed``), or None. The one reading of
    such a line: :func:`printed_measurements` and the log classifier
    (``log_conditions``) both ask it."""
    failed = _RE_MEAS_FAILED.search(line)
    return failed[1] if failed is not None else None


def printed_measurements(text: str) -> dict[str, PrintedMeasurement]:
    """Every measurement a log printed, by name in lower case, in the order
    printed: each result line of a run with no ``.step``, each table heading
    of a stepped run, and each ``Measurement "name" FAIL'ed`` line.

    The one answer to which measurements a run printed:
    :func:`parse_measurements` gives each of them an entry, and the log
    decoder refuses a table that lacks one. The ``Circuit:`` line that names
    the deck is not a measurement, whatever its title holds. The lines are
    those every reader of a log's conditions reads (``log_conditions.log_lines``).
    """
    measurements: dict[str, PrintedMeasurement] = {}
    lines = log_lines(text)
    for index, line in enumerate(lines):
        printed = _printed_on(line)
        if printed is not None:
            name, found = printed
            if _RE_MEAS_HEADING.match(line):
                following = lines[index + 1] if index + 1 < len(lines) else ""
                columns = _RE_TABLE_COLUMNS.match(following)
                if columns is not None:
                    found = PrintedMeasurement(
                        found.line, columns=tuple(columns["columns"].split("\t"))
                    )
        elif (failed := failed_measurement_on(line)) is not None:
            name, found = failed, PrintedMeasurement(line.strip())
        else:
            continue
        measurements.setdefault(name.lower(), found)
    return measurements


#: How a log printed a measurement, as :func:`printed_form` names it. For a
#: result line of a run with no ``.step``: ``line_AT`` (``name: expr=value AT
#: x``), ``line_at`` (``... at x``), ``line_from_to`` (``... FROM a TO b``) and
#: ``line`` (no clause). For a stepped run's table, by the columns it heads
#: after ``step``: ``table_level`` (a WHEN's ``expr=level`` alone),
#: ``table_at`` (an expression, then ``at``), ``table_from_to`` (an
#: expression, ``FROM`` and ``TO``) and ``table`` (an expression alone). And
#: ``failed`` for a ``Measurement "name" FAIL'ed`` line.
PrintedForm = Literal[
    "line_AT",
    "line_at",
    "line_from_to",
    "line",
    "table_level",
    "table_at",
    "table_from_to",
    "table",
    "failed",
]

# The clause after a result line's value: AT or at as printed, case kept.
_RE_POINT_CLAUSE = re.compile(rf"[ \t](?P<word>AT|at)[ \t]+{_MEAS_CLAUSE_NUMBER}[ \t]*\r?$")
_RE_RANGE_CLAUSE = re.compile(
    rf"[ \t]FROM[ \t]+{_MEAS_CLAUSE_NUMBER}[ \t]+TO[ \t]+{_MEAS_CLAUSE_NUMBER}[ \t]*\r?$",
    re.IGNORECASE,
)


def _table_form(columns: tuple[str, ...]) -> PrintedForm | None:
    if not columns:
        return None
    label, *rest = columns
    if not rest:
        return "table_level" if "=" in label else "table"
    if "=" in label:
        return None  # a WHEN's level beside more columns: no recording shows one
    if rest == ["at"]:
        return "table_at"
    if rest == ["FROM", "TO"]:
        return "table_from_to"
    return None


def printed_form(printed: PrintedMeasurement | None) -> PrintedForm | None:
    """How the log printed a measurement (:func:`printed_measurements`): a
    :data:`PrintedForm`, or None for a form no recording shows, such as a
    point clause spelled other than ``AT`` or ``at``, or a table whose
    heading holds a WHEN's level beside an ``at`` column."""
    if printed is None:
        return None
    if _RE_MEAS_HEADING.match(printed.line):
        return _table_form(printed.columns)
    if printed.value is None:
        return "failed"
    point = _RE_POINT_CLAUSE.search(printed.line)
    if point is not None:
        return "line_AT" if point["word"] == "AT" else "line_at"
    if _RE_RANGE_CLAUSE.search(printed.line):
        return "line_from_to"
    if re.search(r"[ \t]at[ \t]", printed.line, re.IGNORECASE):
        return None
    return "line"


#: The field holding a measurement's result: its ``values``, or its ``at``.
AnswerField = Literal["value", "at"]

#: What a measurement's card says it is, as ``MeasCard`` reads it
#: (:func:`measurement_cards`): ``when`` for a WHEN with no FIND and no DERIV
#: (``MeasCard.bare_when``), ``value`` for any other. A DERIV ... WHEN is a
#: ``value``: both builds print it as a DERIV ... AT (recorded:
#: log/meas_deriv_when, log/meas_deriv_when_step).
CardKind = Literal["when", "value"]


@dataclass(frozen=True)
class _Reading:
    """What a printed form means to a producer's rules: the field holding the
    result, and the kinds of card that print it."""

    answer: AnswerField
    cards: frozenset[str]


_WHEN = frozenset({"when"})
_OTHER = frozenset({"value"})

#: The readings of each recorded producer's rules (``log_conditions.rules_for``),
#: by printed form. LTspice 26 and XVII, recorded (``log/meas_forms``,
#: ``log/meas_ac``, ``log/meas_db``, ``log/meas_when_threshold_*``,
#: ``log/meas_step``, ``raw/ac``, ``raw/step_*``): a WHEN with no FIND prints
#: the level it searched for after ``=`` and the crossing after an uppercase
#: ``AT``; a FIND, a DERIV ... AT, a DERIV ... WHEN and a FIND ... WHEN print
#: the result after ``=`` and their point after a lowercase ``at``. A stepped table prints each
#: step's result in its first column: a WHEN's crossing under a heading of its
#: ``expr=level`` alone, a FIND's value beside an ``at`` column. A form a set
#: lacks is not one its producer prints: ngspice prints ``name = value`` with
#: the result after ``=`` (checked live, ``tests/test_measurement_answer.py``)
#: and the decoder reads no such line, so its set holds none.
_LTSPICE_READING: dict[str, _Reading] = {
    "line_AT": _Reading("at", _WHEN),
    "line_at": _Reading("value", _OTHER),
    "line_from_to": _Reading("value", _OTHER),
    "line": _Reading("value", _OTHER),
    "table_level": _Reading("value", _WHEN),
    "table_at": _Reading("value", _OTHER),
    "table_from_to": _Reading("value", _OTHER),
    "table": _Reading("value", _OTHER),
}
_READINGS: dict[str, dict[str, _Reading]] = {
    "ltspice26": _LTSPICE_READING,
    "ltspice17": _LTSPICE_READING,
    "ngspice": {},
}
#: The recorded readings a set of rules reads a log with: its own, or for a
#: build or a producer that is not recorded, every recorded one it may be.
_READING_SETS: dict[str, tuple[str, ...]] = {
    "ltspice26": ("ltspice26",),
    "ltspice17": ("ltspice17",),
    "ltspice": ("ltspice26", "ltspice17"),
    "ngspice": ("ngspice",),
    "wording": tuple(_READINGS),
    "unverified": (),
}


@dataclass(frozen=True)
class MeasurementAnswer:
    """Which field holds a measurement's result (``field``), or why that is
    not known (``unknown``); exactly one is set."""

    field: AnswerField | None
    unknown: str | None = None


def measurement_answer(
    form: str | None,
    producer: Producer,
    card: CardKind | None = None,
) -> MeasurementAnswer:
    """Which field of a measurement holds its result: the one answer to "what
    does this printed measurement line answer", which every reader of a
    measurement asks.

    ``form`` is how the log printed it (:func:`printed_form`, carried on the
    decoded entry as ``printed_form``), ``producer`` who wrote the log, and
    ``card`` what the run's deck says the measurement is, where the deck is
    known (:func:`measurement_cards`). The printed form decides, read with the
    producer's recorded rules (``log_conditions.rules_for``); a producer or
    build that is not recorded reads it with every recorded producer that
    prints that form, when they agree. A card the form contradicts makes the
    answer unknown, as does a form or a producer with no recording.

    A measurement printed ``FAIL'ed`` holds no number in either field, and
    reads as ``value``.
    """
    if form == "failed":
        return MeasurementAnswer("value")
    rules, _coverage = rules_for(producer)
    sets = _READING_SETS.get(rules, ())
    if not sets:
        return MeasurementAnswer(
            None,
            f"the server has no recording of how {producer.family or 'this simulator'} "
            "prints a measurement",
        )
    if form is None:
        return MeasurementAnswer(
            None, "the log printed it in a form no recording of its simulator shows"
        )
    readings = {_READINGS[name][form] for name in sets if form in _READINGS[name]}
    if not readings:
        return MeasurementAnswer(
            None, "the log printed it in a form no recording of its simulator shows"
        )
    if len({reading.answer for reading in readings}) > 1:
        return MeasurementAnswer(
            None, "the recorded builds that may have written the log read its form differently"
        )
    (reading, *_rest) = readings
    if card is not None and card not in reading.cards:
        described = "a WHEN with no FIND" if card == "when" else "not a WHEN with no FIND"
        return MeasurementAnswer(
            None,
            f"the deck's card is {described}, which the recordings never show printed "
            "as the log printed it",
        )
    return MeasurementAnswer(reading.answer)


def measurement_cards(netlist: Path | None) -> dict[str, CardKind]:
    """What each ``.meas`` card of a deck says its measurement is, by
    lowercase name (:data:`CardKind`); empty for no deck or one that cannot be
    read. The cards are the ones the simulator reads (``spice_lex.lex_deck``):
    a ``.meas`` in the title or after ``.END`` is never measured. A name
    defined inside an include, or on a card no rule reads, is absent."""
    if netlist is None:
        return {}
    try:
        from ltspice_mcp.lib.spice_lex import lex_deck

        cards = lex_deck(read_spice_text(netlist)).cards
    except Exception:
        return {}
    from ltspice_mcp.lib.spice_lex import SpiceLexError
    from ltspice_mcp.lib.spice_lex_views import MeasCard

    kinds: dict[str, CardKind] = {}
    for card in cards:
        if card.kind != "meas":
            continue
        try:
            meas = MeasCard.from_card(card)
        except SpiceLexError:
            continue
        kinds[meas.name.lower()] = "when" if meas.bare_when else "value"
    return kinds


def _zero_steps_reason(producer: Producer, form: str) -> str | None:
    """Why a 0 in a row of a stepped table printed in ``form`` is not
    established as a result, when the log may have been written by LTspice
    XVII; None when it cannot have been.

    XVII prints 0 in a stepped WHEN's row (``table_level``) both for a step
    where it finds no crossing (log/meas_when_step_fails, log/meas_step) and
    for a crossing at 0 s (log/meas_when_step_forms, ``w_expr``), where
    LTspice 26 prints ``failed`` for the first. No recording shows how XVII
    prints a failed step of any other table, so a 0 there is not established
    either. Which generation wrote the log is :func:`which_ltspice`'s answer:
    a current build (24 and later) prints ``failed``; XVII, IV (a build before
    24 no recording shows) or a log no evidence names may print 0."""
    if producer.family not in (None, "ltspice"):
        return None
    found = which_ltspice(producer.program, producer.build)
    if found is not None and found.generation == "current":
        return None
    if found is None:
        who = "the log may have been written by LTspice XVII, which prints 0 in a step's row"
    elif found.generation == "xvii":
        who = "LTspice XVII printed 0 in this step's row"
    else:
        return (
            "LTspice IV, which no recording shows, printed 0 in this step's row; XVII, "
            "the recorded build before 24, prints 0 both for a failed WHEN step and for "
            "a crossing at 0 s, so a 0 here is not established as a result"
        )
    if form == "table_level":
        return (
            f"{who}, as it does both for a step where a WHEN finds no crossing and for "
            "a crossing at 0 s, so a failure and a result of 0 read the same"
        )
    return (
        f"{who}; XVII prints 0 for a step where a WHEN finds no crossing, and no "
        "recording shows how it prints a failed step of this kind, so a 0 here is not "
        "established as a result"
    )


def _other_steps(solves: int) -> str:
    """Where the values of a stepped .op's other steps are, which its log
    does not hold (:func:`_printed_once`, :func:`printed_once_refusal`)."""
    return (
        f"The values of the other {solves - 1} steps are not in the log: read each "
        "step's from the run's results, with the 'value' recipe and all_steps=true "
        "for a trace, or a recipe over the measurement's own expression."
    )


def printed_once_refusal(table: Mapping[str, Any], asked: str) -> str | None:
    """Why a request for one step (``asked``, as the caller wrote it) of a
    log's measurements cannot be read, where the log printed each of them
    once for a run of several steps (``printed_once``,
    :func:`answered_measurements`); None for any other log.

    The refusal takes its answer from the entries' own statement: how many
    steps the run had, which step the printed value is where a recording
    establishes it, and how to read the others. Every route that takes a
    step for a measurement asks it, so none says the run has one step."""
    once = next(
        (
            entry["printed_once"]
            for entry in table.get("measurements", {}).values()
            if "printed_once" in entry
        ),
        None,
    )
    if once is None:
        return None
    count = once["step_count"]
    which = (
        f"It is step {once['step']}'s value, the first"
        if "step" in once
        else "Which step's value it is is not established"
    )
    return (
        f"{asked} cannot be read from this log: it printed one value for each "
        f"measurement of a run of {count} steps, with no .step line to choose a step "
        f"by. {which}; read it with no step chosen. {_other_steps(count)}"
    )


def _printed_once(producer: Producer, solves: int) -> PrintedOnce:
    """What a measurement printed on one line of a log whose run solved its
    operating point ``solves`` times, with no ``.step`` line, says of its
    step: a stepped ``.op``.

    LTspice 26 prints one line for each measurement of a stepped ``.op``
    (recorded: log/meas_step_op, three steps). The line of a FIND with no
    point holds the first step's value: raw/step_op runs the same divider
    over the same steps, and its results file holds V(out) 0.8, 1.6 and 2.4,
    where the log printed 0.800000011921. A FIND or DERIV with AT is
    measured over the stepped parameter instead, on both builds
    (log/meas_grid_op_step_find_at), so its line holds no one step's value.
    Which build wrote the log is :func:`which_ltspice`'s
    answer. Only LTspice 26 is recorded printing a FIND with no point here,
    so the step is established for it alone: for another current release
    (24, 25 or later), XVII, which printed no line for that measurement in
    log/meas_step_op, IV, and a log no evidence names, it is not. The values
    of the other steps are not in the log either way."""
    others = _other_steps(solves)
    found = which_ltspice(producer.program, producer.build)
    if found is not None and found.generation == "current" and found.major == 26:
        return {
            "step_count": solves,
            "step": 0,
            "reason": (
                f"The log printed this value once for a run of {solves} steps (its "
                f"operating point was solved {solves} times, with no .step line). It "
                "is the first step's: LTspice 26 prints the first step's value of a "
                "stepped .op (recorded: log/meas_step_op, compared with the results "
                f"file of raw/step_op). {others}"
            ),
        }
    if found is None:
        who = (
            "the log does not show which LTspice wrote it, and a recording "
            "establishes the step for LTspice 26 alone"
        )
    elif found.generation == "current":
        release = f"LTspice {found.major}" if found.major is not None else "An LTspice 24 or later"
        who = (
            f"{release} wrote it, and a recording establishes the step for "
            "LTspice 26 alone"
        )
    else:
        who = (
            f"LTspice {'XVII' if found.generation == 'xvii' else 'IV'} wrote it, and "
            "no recording shows which step's value that build prints for a stepped .op"
        )
    return {
        "step_count": solves,
        "reason": (
            f"The log printed this value once for a run of {solves} steps (its "
            f"operating point was solved {solves} times, with no .step line), and "
            f"which step's value it is is not established: {who}. {others}"
        ),
    }


def answered_measurements(
    table: MeasurementsOutput, producer: Producer, cards: Mapping[str, CardKind] | None = None
) -> MeasurementsOutput:
    """A log's measurement ``table`` as every reader returns it: each entry
    with ``answer``, the field holding its result, or ``answer_unknown``, why
    that is not known (:func:`measurement_answer`), in place of the
    ``printed_form`` the decoder found. One unknown costs only its own entry.

    Where the log may have been written by LTspice XVII, which prints 0 in a
    stepped table's row for a step whose measurement failed, a 0 in a row is
    not taken as the result: the value at that step is null, and the entry's
    ``not_established`` gives the steps, from 0, and why. A step it names is
    not in ``failed_measurements``, which means the log printed ``failed``.

    Where the log printed its measurements on lines for a run whose
    operating point it solved more than once, with no ``.step`` line (a
    stepped ``.op``: ``op_solves``), each line's entry says so in
    ``printed_once``: how many steps the run had, the step whose value the
    line holds where a recording establishes it (:func:`_printed_once`), and
    how to read the others. This is the one answer to which step such a
    value belongs to.

    A ``producer`` that names no build is read with the build the log's own
    first line names (``printed_by``), as the run named itself there; the
    decoder read it in the parser's process, so a reader of the log alone
    opens no source file for it."""
    banner = table.get("printed_by")
    if banner is not None and producer.build is None:
        producer = Producer(producer.family or "ltspice", banner, producer.program)
    solves = table.get("op_solves")
    once = (
        _printed_once(producer, solves)
        if solves is not None and producer.family in (None, "ltspice")
        else None
    )
    entries: dict[str, MeasurementEntry] = {}
    # Why a 0 is not established, by printed form, read once per table.
    zero_reasons: dict[str, str | None] = {}
    for name, entry in table.get("measurements", {}).items():
        form = entry.get("printed_form")
        answered: dict[str, Any] = {k: v for k, v in entry.items() if k != "printed_form"}
        answer = measurement_answer(form, producer, (cards or {}).get(name.lower()))
        if answer.field is not None:
            answered["answer"] = answer.field
        else:
            answered["answer_unknown"] = answer.unknown
        zeros = [step for step, value in enumerate(entry["values"]) if value == 0]
        if zeros and answer.field == "value" and str(form).startswith("table"):
            if str(form) not in zero_reasons:
                zero_reasons[str(form)] = _zero_steps_reason(producer, str(form))
            reason = zero_reasons[str(form)]
            if reason is not None:
                answered["values"] = [None if v == 0 else v for v in entry["values"]]
                answered["not_established"] = {"steps": zeros, "reason": reason}
        if once is not None and str(form).startswith("line"):
            answered["printed_once"] = once
        entries[name] = answered  # type: ignore[assignment]
    answered_table: dict[str, Any] = {
        key: value for key, value in table.items() if key not in ("printed_by", "op_solves")
    }
    return {**answered_table, "measurements": entries}  # type: ignore[typeddict-item]


_RE_FOURIER_NAN = re.compile(
    r"^(Total Harmonic Distortion|Partial Harmonic Distortion):\s*[-+]?(?:nan|inf)%?",
    re.IGNORECASE | re.MULTILINE,
)


# LTspice 26 prints a step that failed in a stepped measurement table as
# ``failed`` alone, even when the table's header names a FROM and a TO column
# (the recorded log/meas_grid_dc_step_value: ``     2\tfailed`` under
# ``  step\ttrig_targ_v\tFROM\tTO``). spicelib indexes every row to the
# header's width and fails on the whole log.
_RE_MEAS_TABLE = re.compile(
    r"^Measurement: [^\r\n]*\r?\n(?P<header>[ \t]*step\t[^\r\n]*)\r?\n"
    r"(?P<rows>(?:[ \t]*\d+\t[^\r\n]*(?:\r?\n|$))*)",
    re.MULTILINE,
)
_RE_TABLE_ROW = re.compile(r"^(?P<row>[ \t]*\d+\t[^\r\n]*)(?=\r?\n|\Z)", re.MULTILINE)


def _pad_failed_table_rows(content: str) -> str:
    """Fill a stepped table's row that is shorter than its header with
    ``failed``, the word the row already gives for the step's value, so the
    bounds beside it read as failed too."""

    def _table(match: re.Match[str]) -> str:
        width = len(match["header"].split("\t"))

        def _row(row: re.Match[str]) -> str:
            cells = row["row"].split("\t")
            if len(cells) >= width or cells[-1].strip().lower() != "failed":
                return row["row"]
            return "\t".join(cells + ["failed"] * (width - len(cells)))

        rows = _RE_TABLE_ROW.sub(_row, match["rows"])
        return match[0][: match.start("rows") - match.start()] + rows

    return _RE_MEAS_TABLE.sub(_table, content)


def _sanitize_log_for_reader(content: str) -> str:
    """Replace ``-nan``/``inf`` THD/PHD lines with ``0.0%`` and fill a failed
    step's short table row, so spicelib parses."""

    def _sub(match: re.Match[str]) -> str:
        return f"{match.group(1)}: 0.0%"

    return _pad_failed_table_rows(_RE_FOURIER_NAN.sub(_sub, content))


def _preprocess_ngspice_log(content: str) -> str | None:
    """Strip ngspice preamble so ``LTSpiceLogReader``'s regex can match.

    ngspice prepends ``Note: Compatibility modes selected: ...`` and
    possibly blank lines before the ``Circuit:`` line that spicelib
    expects near the top. Returns the trimmed content if a ``Circuit:``
    line was found, else ``None``.
    """
    idx = content.find("\nCircuit:")
    if idx == -1:
        idx = content.find("Circuit:")
        if idx == 0:
            return None  # already at the start — no preprocessing needed
        if idx == -1:
            return None
    return content[idx:].lstrip("\n")


def make_log_reader(log_path: Path, *, scratch_dir: Path | None = None) -> LTSpiceLogReader:
    """Build an LTSpiceLogReader, sanitizing known crash patterns on retry.

    Spicelib's Fourier-block parser crashes on ``-nan``/``inf`` THD values
    — common when the analysed signal is identically zero — and its
    stepped-table reader on a failed step's row that is shorter than the
    table's header. We retry with a sanitized copy in a temp file before
    giving up.

    Also preprocesses ngspice logs whose preamble trips up spicelib's
    start-of-file regex.

    ``scratch_dir`` keeps retry normalization in the supplied parser directory.
    """
    try:
        return LTSpiceLogReader(str(log_path))
    except ResultError:
        raise
    except Exception as first_err:
        try:
            content = read_spice_text(log_path)
        except OSError as e:
            raise ResultError(f"Could not parse log file: {first_err}") from e

        # Try ngspice preamble stripping, then -nan sanitization, then both.
        candidates: list[str] = []
        preprocessed = _preprocess_ngspice_log(content)
        sanitized = _sanitize_log_for_reader(content)
        if preprocessed is not None:
            candidates.append(preprocessed)
            candidates.append(_sanitize_log_for_reader(preprocessed))
        if sanitized != content:
            candidates.append(sanitized)
        # Last, the log as it is, re-encoded: spicelib tries a fixed list of
        # codecs and gives up on an 8-bit log holding a byte none of them
        # defines. LTspice XVII writes one when the deck's title holds text
        # in a double-byte code page.
        if has_circuit_line(content):
            candidates.append(content)

        for candidate in candidates:
            with normalized_log(candidate, scratch_dir) as tmp_path:
                try:
                    return LTSpiceLogReader(str(tmp_path))
                except Exception:
                    continue
        raise ResultError(f"Could not parse log file: {first_err}") from first_err


#: How far from the real axis a printed angle of 0 or 180 degrees lands once
#: spicelib has turned it into a complex number (sin(pi) is not exactly 0).
_REAL_ANGLE_TOLERANCE = 1e-9

# LTspice 26 prints a stepped frequency response analysis's margins in its
# measurement table with their units: a phase margin as ``90.6295°``, and a
# gain margin whose phase never crosses as ``infdB`` (the recorded
# raw/fra_step). spicelib keeps such a value as text.
_RE_PRINTED_WITH_UNIT = re.compile(
    r"(?P<number>[-+]?(?:inf|(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?))(?:°|dB)", re.IGNORECASE
)

# LTspice XVII prints a number that is not finite as its C runtime spells
# one: ``-1.#INF`` and ``-1.#IND``. An AC result keeps its
# ``(<magnitude>dB,<angle>°)`` form, which spicelib then leaves as text: a
# result of 0 is ``(-1.#INFdB,0°)``, one that is not a number
# ``(-1.#INDdB,-1.#IND°)`` (the recorded log/meas_grid_ac_step_step_outcomes;
# LTspice 26 prints the first as ``(-infdB,0°)``, which spicelib reads).
_RUNTIME_NOT_FINITE = {"#INF": math.inf, "#IND": math.nan}
_PRINTED_REAL = PRINTED_REAL
_RE_PRINTED_POLAR = re.compile(
    rf"\((?P<db>{_PRINTED_REAL})dB,(?P<angle>{_PRINTED_REAL})°?\)", re.IGNORECASE
)


def _printed_real(text: str) -> float:
    """A real number as LTspice printed it, its C runtime's spellings of a
    number that is not finite included."""
    _, hash_, kind = text.partition("#")
    if not hash_:
        return float(text)
    value = _RUNTIME_NOT_FINITE["#" + kind.upper()]
    return -value if text.startswith("-") else value


#: The line LTspice 26 prints at the end of an unstepped frequency response
#: analysis's log, one per analyzer (the recorded raw/fra):
#: ``FRA Instance @1: F(0dB) = 15.900 kHz, Phase Margin = 90.6 degrees, ...``.
#: The gain margin that follows is not read: no recording shows a finite one.
#: A line cut before the comma after ``degrees`` is not in this form.
_RE_FRA_RESULT = re.compile(
    r"^FRA Instance (?P<analyzer>@[^\s:]+): F\(0dB\) = (?P<crossover>\d+(?:\.\d*)?) "
    r"(?P<unit>\w+), Phase Margin = (?P<margin>-?\d+(?:\.\d*)?) degrees,"
)
#: The same line where LTspice found no crossover (the recorded raw/fra_reversed).
_RE_FRA_NOT_FINITE = re.compile(
    r"^FRA Instance (?P<analyzer>@[^\s:]+): F\(0dB\) = inf Megahertz, "
    r"Phase Margin = inf degrees,"
)
#: The unit words the line is recorded with (raw/fra_crossover_hz, raw/fra,
#: raw/fra_crossover_mhz). A line with another is not read, never guessed at.
_FRA_UNIT_HZ = {"Hz": 1.0, "kHz": 1e3, "Megahertz": 1e6}
#: The analyzer a line in another form names, if it names one.
_RE_FRA_ANALYZER = re.compile(r"@[^\s:]+")
#: A stepped run prints a table per analyzer instead (the recorded
#: raw/fra_step): ``Measurement: PhaseMargin_1``, a ``step PhaseMargin at``
#: heading, then one row a step, ``     1<TAB>90.6295°<TAB>15900.4``. Every
#: recorded row ends with a line end, so one that ends the log without it may
#: be cut inside a number.
_RE_FRA_TABLE = re.compile(r"^Measurement: PhaseMargin_(?P<analyzer>\S+)$")
_FRA_COLUMNS = "  step\tPhaseMargin\tat"
_RE_FRA_ROW = re.compile(
    r"^ *(?P<step>[1-9]\d*)\t(?P<margin>-?\d+(?:\.\d*)?)°\t(?P<crossover>\d+(?:\.\d*)?)$"
)
#: A row of a step with no crossover (the recorded raw/layout_grid_fra_temp).
_RE_FRA_ROW_NOT_FINITE = re.compile(r"^ *(?P<step>[1-9]\d*)\tinf°\tinf$")
#: A line that starts with a step's number, in any spacing.
_RE_FRA_ROW_STEP = re.compile(r"^\s*(?P<step>[1-9]\d*)(?=\s)")
#: A stepped measurement of the deck's own, whose name LTspice prints in lower
#: case (the recorded log/meas_grid_* and raw/step_* decks): its heading, then
#: its columns, the text it measures and, for some kinds, where.
_RE_OWN_TABLE = re.compile(r"^Measurement: (?P<name>\S+)$")
_RE_OWN_COLUMNS = re.compile(r"^  step\t(?P<measured>[^\t]+)(?:\tat|\tFROM\tTO)?$")
#: A table's analyzer where its heading is in another form.
_RE_FRA_TABLE_ANALYZER = re.compile(r"margin\s*_\s*(\S+)", re.IGNORECASE)


def _last_digit(printed: str) -> float:
    """The value of one unit in the last digit of a number as printed."""
    _, dot, fraction = printed.partition(".")
    return 10.0 ** -len(fraction) if dot else 1.0


def _fra_entry(analyzer: str | None, step: int | None, **said: Any) -> dict[str, Any]:
    numbers = ("crossover_hz", "crossover_digit_hz", "phase_margin_deg", "phase_margin_digit_deg")
    return {"analyzer": analyzer, "step": step, **dict.fromkeys(numbers), **said}


def _fra_margin(
    analyzer: str, step: int, crossover: str, scale: float, margin: str
) -> dict[str, Any]:
    return _fra_entry(
        analyzer,
        step,
        crossover_hz=float(crossover) * scale,
        crossover_digit_hz=_last_digit(crossover) * scale,
        phase_margin_deg=float(margin),
        phase_margin_digit_deg=_last_digit(margin),
    )


def _fra_line(line: str) -> dict[str, Any]:
    """The entry of an unstepped run's line."""
    if (match := _RE_FRA_RESULT.match(line)) is not None and match["unit"] in _FRA_UNIT_HZ:
        scale = _FRA_UNIT_HZ[match["unit"]]
        return _fra_margin(match["analyzer"], 0, match["crossover"], scale, match["margin"])
    if (match := _RE_FRA_NOT_FINITE.match(line)) is not None:
        return _fra_entry(match["analyzer"], 0, not_finite=True)
    named = _RE_FRA_ANALYZER.search(line)
    return _fra_entry(named[0] if named else None, None, unread=line.strip())


class _FraTable:
    """The table of one analyzer's phase margins, read line by line. Its rows
    are read only while every line of it so far is in the recorded form. One in
    the form of the deck's own measurement, which can have LTspice's name in
    lower case, holds no margin and has no entries."""

    def __init__(self, heading: str) -> None:
        match = _RE_FRA_TABLE.match(heading)
        named = match["analyzer"] if match else None
        if match is None and (loose := _RE_FRA_TABLE_ANALYZER.search(heading)) is not None:
            named = loose[1]
        self.analyzer = f"@{named}" if named else None
        self.recorded = match is not None
        own = _RE_OWN_TABLE.match(heading)
        self.own_heading = own is not None and own["name"] == own["name"].lower()
        self.own = False
        self.columns = False
        self.blank = False
        self.entries: list[dict[str, Any]] = []
        self.heading = heading.strip()

    def _unread(self, step: int | None, line: str) -> None:
        self.entries.append(_fra_entry(self.analyzer, step, unread=line.strip()))

    def take(self, line: str, ended: bool) -> bool:
        """Read ``line``, which ``ended`` says has its line end; False when it
        is past the table."""
        if not line.strip():
            self.blank = True
            return not self.own
        if self.own:
            return True
        columns = line.split(None, 1)[0].lower() == "step"
        numbered = _RE_FRA_ROW_STEP.match(line)
        if self.blank:
            # LTspice's tables end at a blank line and hold none: rows below
            # one can still be this table's, in a form that is not recorded.
            if not columns and numbered is None:
                return False
            self.recorded = False
        elif self.own_heading and columns and not self.entries:
            named = _RE_OWN_COLUMNS.match(line)
            self.own = named is not None and named["measured"].lower() != "phasemargin"
            if self.own:
                return True
        if columns:
            if line == _FRA_COLUMNS and not self.columns:
                self.columns = True
            else:
                self.recorded = False
                self._unread(None, line)
            return True
        if self.recorded and self.columns and ended and self.analyzer is not None:
            if (match := _RE_FRA_ROW.match(line)) is not None:
                step = int(match["step"]) - 1
                self.entries.append(
                    _fra_margin(self.analyzer, step, match["crossover"], 1.0, match["margin"])
                )
                return True
            if (match := _RE_FRA_ROW_NOT_FINITE.match(line)) is not None:
                step = int(match["step"]) - 1
                self.entries.append(_fra_entry(self.analyzer, step, not_finite=True))
                return True
        self._unread(int(numbered["step"]) - 1 if numbered else None, line)
        return True

    def close(self) -> list[dict[str, Any]]:
        """Its entries; a table with none, cut before its first row, has its
        heading as the text not read."""
        if not self.entries and not self.own:
            self._unread(None, self.heading)
        return self.entries


def _starts_fra_line(squashed: str) -> bool:
    """Whether a line, in lower case with its blanks taken out, is an analyzer's
    line, or one cut inside the words that start it."""
    words = "frainstance"
    return squashed.startswith(words) or (len(squashed) >= 3 and words.startswith(squashed))


def _starts_fra_table(squashed: str, ended: bool) -> bool:
    """The same of a phase margin table's heading. A heading is taken as cut
    only at the end of the log: ``Measurement: phase`` is a name of the
    deck's own."""
    words = "measurement:phasemargin"
    cut = not ended and len(squashed) > len("measurement:") and words.startswith(squashed)
    return cut or squashed.startswith(words)


def printed_fra_margins(text: str) -> list[dict[str, Any]]:
    """The crossover and phase margin LTspice printed for each analyzer and
    step of a frequency response analysis, as printed: each with the size of
    the last digit it was printed to (``crossover_digit_hz``,
    ``phase_margin_digit_deg``), which is how far a value that agrees with it
    can differ.

    An unstepped run prints one line per analyzer (step 0); a stepped one a
    ``PhaseMargin_<analyzer>`` table with a row a step, its ``at`` column the
    crossover. A margin and crossover both printed as inf, in the two recorded
    forms, have null numbers and ``not_finite`` true. A line or a row that is
    recognisably one of these, in any letter case and spacing, but not in a
    form a recording shows (another unit word, an exponent, one of the two inf,
    a cut line) is not read: its entry has null numbers and ``unread``, the
    text printed, with a null analyzer or step where the text does not name
    one. A table of the deck's own measurement has no entry, whatever its name.
    """
    found: list[dict[str, Any]] = []
    table: _FraTable | None = None
    for raw_line in io.StringIO(text):
        ended = raw_line.endswith("\n")
        line = raw_line.rstrip("\r\n")
        # Only a line that starts with one of these letters can start either.
        squashed = "".join(line.split()).lower() if line.lstrip()[:1] in "FfMm" else ""
        if squashed.startswith("measurement:") or _starts_fra_line(squashed):
            if table is not None:
                found += table.close()
                table = None
            if _starts_fra_line(squashed):
                found.append(_fra_line(line))
            elif _starts_fra_table(squashed, ended):
                table = _FraTable(line)
        elif table is not None and not table.take(line, ended):
            found += table.close()
            table = None
    if table is not None:
        found += table.close()
    return found


class ReadMeasurement(NamedTuple):
    """The number read from what the log printed for a result, and the angle
    in degrees of a complex one, whose magnitude the number is; None for a
    real one, whose sign the number carries."""

    value: float
    angle_deg: float | None = None


def printed_measurement(value: str) -> ReadMeasurement | None:
    """A measurement LTspice printed as a number with its unit, read as the
    number (``90.6295°`` is 90.6295, ``infdB`` infinite), or as an AC result
    spicelib left as text, read as :func:`_complex_measurement` reads one
    (``(-1.#INFdB,0°)`` is 0, ``(-1.#INDdB,-1.#IND°)`` not a number); None
    for any other text."""
    text = value.strip()
    if match := _RE_PRINTED_POLAR.fullmatch(text):
        magnitude = 10 ** (_printed_real(match["db"]) / 20)
        angle = _printed_real(match["angle"])
        if not (math.isfinite(magnitude) and math.isfinite(angle)):
            infinite = math.isinf(magnitude) and math.isfinite(angle)
            return ReadMeasurement(magnitude if infinite else math.nan)
        return _complex_measurement(cmath.rect(magnitude, math.radians(angle)))
    match = _RE_PRINTED_WITH_UNIT.fullmatch(text)
    return ReadMeasurement(float(match["number"])) if match else None


def _complex_measurement(value: complex) -> ReadMeasurement:
    """One AC .meas result, which LTspice prints as ``(<magnitude>dB,<angle>°)``.

    A real result (``ph()``, ``re()``, ``im()``) is printed at 0 or 180
    degrees, and a negative one has its absolute value for a magnitude: the
    angle is its sign, so it is read as the signed real number. Any other
    angle is a complex result, read as its magnitude, with its angle beside
    it. The one place that tells the two apart.
    """
    magnitude = abs(value)
    if abs(value.imag) <= _REAL_ANGLE_TOLERANCE * magnitude:
        return ReadMeasurement(float(value.real))
    # Rounded past the last digit LTspice prints, so -45° is not read back as
    # -44.99999999999999.
    return ReadMeasurement(float(magnitude), round(math.degrees(cmath.phase(value)), 12))


def has_circuit_line(text: str) -> bool:
    """``text`` has the ``Circuit:`` line a log of a run that began opens with.

    A run the simulator refused before it began has none.
    """
    return text.startswith("Circuit:") or "\nCircuit:" in text


def empty_measurements(
    diagnostics: Mapping[str, Any], failed: Sequence[str] = ()
) -> MeasurementsOutput:
    """The table of a log with no measurement results.

    The log's errors and warnings say why, and a FAIL'ed measurement is listed
    with no value rather than left out, so its absence is never silent.
    """
    return {
        "measurements": {name: {"values": [None], "printed_form": "failed"} for name in failed},
        "step_count": 0,
        "errors": diagnostics.get("errors") or None,
        "warnings": diagnostics.get("warnings") or None,
        "failed_measurements": list(failed),
    }


def parse_measurements(
    log_path: Path, reader: LTSpiceLogReader | None = None
) -> MeasurementsOutput:
    """Parse .MEAS measurement results from simulation log file.

    The flat ``name_from`` / ``name_to`` / ``name_at`` keys that spicelib
    emits as side-effects of ``FROM``/``TO``/``AT`` arguments are folded
    into the parent measurement's :class:`MeasurementEntry` rather than
    surfaced as standalone entries.

    Every measurement the log printed (:func:`printed_measurements`) gets an
    entry: its value, or, for a value that is not a number, null with
    ``unreadable`` giving the line and the reason. That holds for a result
    line spicelib's reader does not match too (``docs/spicelib_bugs.md``,
    Bug 38).

    This is where the question "which measurements did LTspice print as
    failed" is answered: ``failed_measurements`` names each one printed
    ``Measurement "name" FAIL'ed``, null at every step, and each whose stepped
    table printed ``failed`` in a row, null at those steps, which its entry
    lists in ``failed_steps`` (:func:`~ltspice_mcp.lib.log_types.measurement_failed`
    reads it per step). A value null for another reason is not listed.

    Args:
        log_path: Path to .log file
        reader: Optional pre-built LTSpiceLogReader (avoids re-parsing)

    Returns:
        :class:`MeasurementsOutput` with structured measurements.

    Raises:
        ResultError: If log file cannot be parsed
    """
    if reader is None:
        reader = make_log_reader(log_path)

    # Pull FAIL'ed measurements from the raw log text. Spicelib's reader
    # filters them out, so without this pass they appear as a silent
    # absence — indistinguishable from a measurement that wasn't parsed.
    failed_names: list[str] = []
    # read_log_text (not read_spice_text): the FAIL scan below is a regex over
    # the whole log, so it must inherit the same head-only parse cap.
    log_text = read_log_text(log_path)
    try:
        # Preserve discovery order, drop duplicates (spicelib reports
        # FAIL'ed once per step, but the name is the same).
        seen: set[str] = set()
        for match in _RE_MEAS_FAILED.finditer(log_text):
            name = match.group(1)
            if name not in seen:
                seen.add(name)
                failed_names.append(name)
    except OSError:
        pass

    # Drop ngspice's title-echo pseudo-measurement (see _NGSPICE_TITLE_PSEUDO_MEAS).
    measure_names = [
        n for n in reader.get_measure_names() if n.lower() != _NGSPICE_TITLE_PSEUDO_MEAS
    ]
    # A result line spicelib's reader skips whole (docs/spicelib_bugs.md,
    # Bug 38): its value pattern lacks '{', so LTspice 26's braced WHEN
    # threshold (``t_braced: V(out)={vth} AT ...``) leaves no trace in its
    # dataset. Name -> what the line printed after '=', read below like a
    # value the reader kept, and placed in the log's order among the others.
    logged = printed_measurements(log_text)
    kept = {name.lower() for name in measure_names}
    skipped = {
        name: line.value
        for name, line in logged.items()
        if line.value is not None and name not in kept
    }
    order = {name: index for index, name in enumerate(logged)}
    pending = list(skipped)
    names: list[str] = []
    for name in measure_names:
        index = order.get(name.lower())
        while pending and index is not None and order[pending[0]] < index:
            names.append(pending.pop(0))
        names.append(name)
    names.extend(pending)
    if not names:
        # Surface any errors AND warnings from the log that explain why
        # measurements are missing. ngspice's "No .measure possible in batch
        # mode" is a *warning*-class diagnostic; without carrying it, callers
        # (e.g. measurement_stats) report "no diagnostics" while every other
        # tool surfaces the reason.
        table = empty_measurements(extract_log_diagnostics(log_path), failed_names)
        # A stepped run whose every measurement failed at every step prints
        # one FAIL'ed line for each and no table (log/meas_grid_tran_step_failed),
        # so its '.step' lines are the only count of its steps. Each failed
        # measurement holds one null per step, so every step reads as failed
        # instead of being out of range.
        steps = reader.step_count or 0
        if failed_names and steps > 1:
            table["step_count"] = steps
            for entry in table["measurements"].values():
                entry["values"] = [None] * steps
        return table

    # A value LTspice printed that is not a number fails its own entry, not
    # the table: a WHEN's threshold written as a parameter, an expression or a
    # braced expression, and a number that is not finite, which no reply can
    # carry (LTspice 26 prints a stepped .fra run's gain margin as 'infdB'
    # where the loop's phase never crosses: raw/fra_step). This is the one
    # place that says why such a value is null: name (as the reader keys it)
    # -> the text it printed, whether that text is a number that is not
    # finite, and the steps, from 0, it was printed at.
    unreadable: dict[str, str] = {}
    not_finite: set[str] = set()
    unreadable_steps: dict[str, list[int]] = {}
    # The rows of a stepped table where LTspice 24 and later print 'failed'
    # (recorded: log/meas_step): name -> the steps, from 0.
    failed_rows: dict[str, list[int]] = {}
    # The angle of each complex result: name -> step, from 0 -> degrees.
    angles: dict[str, dict[int, float]] = {}

    def _unread(name: str, index: int, printed: str, *, finite_text: bool) -> None:
        unreadable.setdefault(name, printed)
        if not finite_text:
            not_finite.add(name)
        unreadable_steps.setdefault(name, []).append(index)

    def _coerce(values: list, name: str, *, metadata: bool = False) -> list[float | None]:
        out: list[float | None] = []
        for index, val in enumerate(values):
            number: float
            angle: float | None = None
            if isinstance(val, str) and val.upper() == "FAILED":
                failed_rows.setdefault(name, []).append(index)
                out.append(None)
                continue
            if val is None:
                out.append(None)
                continue
            if isinstance(val, complex):
                number, angle = _complex_measurement(val)
            elif hasattr(val, "item") and not isinstance(val, str):
                number = float(val.item())  # numpy scalar
            elif isinstance(val, str) and (read := printed_measurement(val)) is not None:
                number, angle = read
            else:
                try:
                    number = float(val)
                except (TypeError, ValueError):
                    _unread(name, index, str(val), finite_text=True)
                    out.append(None)
                    continue
            # A point or bound beside the result (``at``, ``from``, ``to``) that
            # is not finite is not the result: it is kept as read, and the log
            # section holds it as null and counts it, as before.
            if not math.isfinite(number) and not metadata:
                _unread(name, index, str(val), finite_text=False)
                out.append(None)
                continue
            if angle is not None and not metadata:
                angles.setdefault(name, {})[index] = angle
            out.append(number)
        return out

    # Pass 1: split flat names into parent + metadata-suffix.
    measure_name_set = set(measure_names)
    parents: dict[str, list[float | None]] = {}
    metadata: dict[str, dict[str, float | list[float | None] | None]] = {}
    for name in names:
        if name in skipped:
            parents[name] = _coerce([skipped[name]], name)
            continue
        suffix_match = next(
            ((suffix, key) for suffix, key in _MEAS_METADATA_SUFFIXES if name.endswith(suffix)),
            None,
        )
        coerced = _coerce(
            reader.dataset.get(name.lower(), []),
            name,
            metadata=suffix_match is not None
            and name[: -len(suffix_match[0])] in measure_name_set,
        )
        if suffix_match:
            suffix, meta_key = suffix_match
            parent_name = name[: -len(suffix)]
            if parent_name in measure_name_set:
                # Literal FROM/TO bounds are constants → collapse to a scalar.
                # TRIG/TARG marker times vary per step → keep the per-step list
                # so the user can correlate each rise time with the marker
                # times that produced it.
                non_none = [v for v in coerced if v is not None]
                if not non_none:
                    folded: float | list[float | None] | None = None
                elif all(v == non_none[0] for v in non_none) and len(coerced) == len(non_none):
                    folded = non_none[0]
                else:
                    folded = coerced
                metadata.setdefault(parent_name, {})[meta_key] = folded
                continue
        parents[name] = coerced

    # AT/WHEN crossing times spicelib's single-space ` at ` pattern missed on
    # whitespace-padded lines (see _RE_MEAS_AT_LINE): name (lowercased) → times,
    # folded into ``at`` below when spicelib left it unset. Scanned here — past
    # the no-measurement early return — so an empty run never pays for it.
    # ``None`` in the type matches the invariant MeasurementEntry["at"] list.
    at_overrides: dict[str, list[float | None]] = {}
    for at_match in _RE_MEAS_AT_LINE.finditer(log_text):
        try:
            at_overrides.setdefault(at_match.group("name").lower(), []).append(
                float(at_match.group("at"))
            )
        except ValueError:
            continue

    measurements: dict[str, MeasurementEntry] = {}
    for name, values in parents.items():
        entry: MeasurementEntry = {"values": values}
        if name in angles:
            entry["angle_deg"] = [angles[name].get(step) for step in range(len(values))]
        for meta_key, meta_val in metadata.get(name, {}).items():
            entry[meta_key] = meta_val  # type: ignore[literal-required]
        # Backfill an AT/WHEN crossing time spicelib dropped (extra whitespace
        # around ``AT``). Constant across steps → scalar, else list, matching
        # the FROM/TO/at fold above.
        if "at" not in entry:
            override = at_overrides.get(name.lower())
            if override:
                entry["at"] = override[0] if all(v == override[0] for v in override) else override
        shown = logged.get(name.lower())
        # The text quoted is the log's own: spicelib cuts a value short at a
        # character its pattern lacks (docs/spicelib_bugs.md, Bug 38), reading
        # ``vth^2`` as ``vth``, so a result line's value is taken from what it
        # printed. A stepped table's cell or a metadata value has no such text,
        # and is quoted as the reader holds it.
        unread_as = (
            name
            if name in unreadable
            else next(
                (
                    meta
                    for suffix, _key in _MEAS_METADATA_SUFFIXES
                    if (meta := name + suffix) in unreadable
                ),
                None,
            )
        )
        if unread_as is not None:
            printed = (
                shown.value
                if unread_as == name and shown is not None and shown.value is not None
                else unreadable[unread_as]
            )
            entry["unreadable"] = {
                "line": shown.line if shown is not None else None,
                "reason": (
                    f"the log gives {printed!r}, a number that is not finite, which a "
                    "reply carries as null"
                    if unread_as in not_finite
                    else f"the log gives {printed!r} where a number belongs"
                ),
            }
            steps = unreadable_steps[unread_as]
            if unread_as == name and len(steps) < len(values):
                entry["unreadable"]["steps"] = steps
        if name in failed_rows:
            entry["failed_steps"] = failed_rows[name]
        form = printed_form(shown)
        if form is not None:
            entry["printed_form"] = form
        measurements[name] = entry

    step_count = len(next(iter(parents.values()))) if parents else 0

    # Merge FAIL'ed names that aren't already in measurements. Use
    # ``values: [None] * step_count`` so consumers can branch on it the
    # same way they do for any other None entry, and the per-step shape
    # matches successful measurements.
    for fname in failed_names:
        if fname in measurements:
            continue
        measurements[fname] = {"values": [None] * max(step_count, 1), "printed_form": "failed"}

    # Every measurement LTspice printed as failed, FAIL'ed as a whole or in a
    # row of its table, in the order the log printed them.
    failed = [
        *failed_names,
        *(name for name in measurements if "failed_steps" in measurements[name]),
    ]
    failed = sorted(dict.fromkeys(failed), key=lambda name: order.get(name.lower(), len(order)))
    table: MeasurementsOutput = {
        "measurements": measurements,
        "step_count": step_count,
        "errors": None,
        "warnings": None,
        "failed_measurements": failed,
    }
    banner = log_banner_build(log_text)
    if banner is not None:
        table["printed_by"] = banner
    # A stepped .op writes no '.step' line, and LTspice 26 prints one line for
    # each of its measurements, not a table (log/meas_step_op). The bias-point
    # solves the log records (one each step: scan_op_step_log) are its only
    # count of the steps.
    step_rows, solves = scan_op_step_log(text=log_text)
    if not step_rows and solves > 1 and step_count == 1:
        table["op_solves"] = solves
    return table


def parse_fourier_data(
    log_path: Path, reader: LTSpiceLogReader | None = None, *, strict: bool = False
) -> list[dict]:
    """Extract Fourier analysis (.FOUR) results from log file.

    Args:
        log_path: Path to .log file
        reader: Optional pre-built LTSpiceLogReader (avoids re-parsing)

    Returns:
        List of dicts, each containing signal name, THD, fundamental frequency,
        and list of harmonics (number, frequency, magnitude, phase).
        All values are Python float.

    ``strict`` propagates parse/conversion failures instead of returning empty
    or partially extracted data; worker section status depends on that fact.
    """
    if reader is None:
        try:
            reader = make_log_reader(log_path)
        except Exception:
            if strict:
                raise
            # If log parsing fails, return empty (graceful degradation)
            return []

    if not hasattr(reader, "fourier") or not reader.fourier:
        return []

    # ``reader.fourier`` is ``dict[signal, list[FourierData]]`` — one
    # FourierData entry per .step iteration (length 1 for unstepped runs).
    # We flatten and emit one result dict per FourierData.
    results = []
    try:
        for signal_name, fourier_list in reader.fourier.items():
            for fourier_data in fourier_list:
                thd = (
                    float(fourier_data.thd)
                    if getattr(fourier_data, "thd", None) is not None
                    else None
                )
                # Spicelib's FourierData doesn't have a `.fundamental_frequency`
                # field; the fundamental is the first harmonic's frequency.
                fundamental_freq = None
                harmonics_raw = getattr(fourier_data, "harmonics", None) or []
                if harmonics_raw:
                    first = harmonics_raw[0]
                    if hasattr(first, "frequency"):
                        fundamental_freq = float(first.frequency)

                harmonics = []
                for h in harmonics_raw:
                    harmonics.append(
                        {
                            "number": int(h.harmonic_number)
                            if hasattr(h, "harmonic_number")
                            else None,
                            "frequency": float(h.frequency) if hasattr(h, "frequency") else None,
                            "magnitude": (
                                float(h.fourier_component)
                                if hasattr(h, "fourier_component")
                                else None
                            ),
                            "phase": float(h.phase) if hasattr(h, "phase") else None,
                        }
                    )

                results.append(
                    {
                        "signal": signal_name,
                        "thd": thd,
                        "thd_unit": "%",  # thd is a percentage (LTspice "23.95%"), not a ratio
                        "fundamental_frequency": fundamental_freq,
                        "harmonics": harmonics,
                    }
                )
    except Exception:
        if strict:
            raise
        # Graceful degradation - return partial data if format is unexpected
        pass

    return results
