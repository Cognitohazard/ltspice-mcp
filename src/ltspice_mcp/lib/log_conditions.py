"""What a simulator said about a run: its log and console lines, classified.

One answer to "what did the simulator say about this run", for every reader:
the run rows of ``run_experiments`` and ``jobs``, the ``summary`` recipe and
the Python API. A diagnostic is data, ``{code, count, first_text, channel}``,
plus ``severity`` only where the simulator wrote one (the strongest over its
occurrences): ``code`` is the server's name for the condition, ``severity`` the
simulator's own word, kept apart
because LTspice XVII calls an ignored model parameter an error on a run that
finished.

The wording differs by simulator and by build, so the rules are chosen by the
run's producer (``simulator_build.Producer``). Each set of rules is built from logs the
simulator wrote (``tests/fixtures/ltspice_recorded`` for LTspice 26 and XVII,
the ngspice fixtures and a live ngspice run), and every line outside a known
condition and outside the producer's routine output (banners, settings,
timing, step lines, solver statistics, and the result blocks other readers
decode) is counted under ``unclassified`` with the first one as written, so a
line the server does not recognise is never dropped.

The parser worker runs every set over a captured log (:func:`classify_channels`)
without knowing who wrote it, so the decoded facts stay a function of the
captured bytes. A reader picks the set for its producer
(:func:`run_diagnostics`), which takes the producer as a required argument.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ltspice_mcp.lib.format import cap_note
from ltspice_mcp.lib.log_types import FailedRun, FailedRuns, LogCondition, WrittenLine

if TYPE_CHECKING:
    # Only named here, for annotations: the readers construct it.
    from ltspice_mcp.lib.simulator_build import Producer

Channel = Literal["log", "console"]

#: The code of a line no rule of the producer's set recognises.
UNCLASSIFIED = "unclassified"


#: Why a run's diagnostics are not its producer's own recorded reading, by the
#: value a reply carries; a reply without one was read with that reading.
COVERAGE: dict[str, str] = {
    "producer_unknown": (
        "the simulator that wrote the log is not known, so it was read with the "
        "wording of every simulator the server has recordings of"
    ),
    "build_unrecorded": (
        "the run named no build of its simulator that the server has recordings of, "
        "so its log was read with the wording of every recorded build"
    ),
    "unverified": (
        "the server has no recordings of this simulator's log wording, so its lines "
        "were read with the generic patterns the server used before it had "
        "recordings: a line they read as an error or a warning is counted under "
        "'simulator_error' or 'simulator_warning', every other line "
        "under 'unclassified'"
    ),
    "log_unread": "the run's log could not be read, so nothing it said is reported",
    "log_of_another_run": (
        "the log beside the results is another run's, so nothing it said is reported"
    ),
    "not_classified": (
        "the run was recorded before the server classified simulator logs, or its "
        "log was not read when it finished"
    ),
}


#: What the simulator said about one run, as :func:`run_diagnostics` answers:
#: ``{"diagnostics": [LogCondition, ...], "coverage": <a COVERAGE key>}``, each
#: key only when it says something.
RunDiagnostics = dict[str, Any]


# --- Rules -----------------------------------------------------------------

_LT26 = "ltspice26"
_LT17 = "ltspice17"
_NG = "ngspice"

_Follow = Callable[[Sequence[str], int], int]
_Head = re.Pattern[str] | Callable[[Sequence[str], int], bool]


def _no_follow(_lines: Sequence[str], _index: int) -> int:
    return 0


@dataclass(frozen=True)
class _Rule:
    """A line (``head``) and the lines after it that belong to it (``follow``,
    which returns how many). ``code`` None is routine output. A rule with
    ``needs_follow`` applies only when ``follow`` took a line."""

    code: str | None
    head: _Head
    builds: frozenset[str]
    follow: _Follow = _no_follow
    needs_follow: bool = False
    #: The line ends a run: every recorded run that ran its analyses to
    #: their end writes it, and a run the simulator refused, or that was
    #: killed or stopped, has none (:func:`classify_log`).
    ends_run: bool = False
    #: The occurrences that end an analysis on a failure, by their first
    #: line: the simulator wrote no later point of that analysis
    #: (``LogCondition.ends_analysis``).
    ends_analysis: re.Pattern[str] | None = None
    #: The occurrences LTspice writes once for each operating point it gave up
    #: on: the last rung of its search failed
    #: (``LogCondition.points_not_found``).
    point_not_found: re.Pattern[str] | None = None
    #: A setting LTspice 26 writes once it has read a deck: every recorded
    #: LTspice 26 log beside a results file holds at least one, and the log
    #: of a run it refused before it solved anything holds none
    #: (:func:`run_wrote_no_results`).
    run_settings: bool = False

    def ends_an_analysis(self, block: Sequence[str]) -> bool:
        return self.ends_analysis is not None and bool(
            self.ends_analysis.search(block[0].strip())
        )

    def starts(self, lines: Sequence[str], index: int) -> bool:
        if isinstance(self.head, re.Pattern):
            return self.head.search(lines[index].strip()) is not None
        return self.head(lines, index)


def _stripped(lines: Sequence[str], index: int) -> str:
    return lines[index].strip() if 0 <= index < len(lines) else ""


_CARET = re.compile(r"^\s*\^+\s*$")


def _source_and_caret(source: re.Pattern[str] | None = None) -> _Follow:
    """LTspice 26's ``file(N): message`` block: the card it names and a caret
    line under the word, after at most one blank line, or a caret alone. With
    ``source``, the block belongs only when the card matches it."""

    def follow(lines: Sequence[str], index: int) -> int:
        start = index + 1 if not _stripped(lines, index) else index
        if start < len(lines) - 1 and _CARET.match(lines[start + 1]) and _stripped(lines, start):
            if source is not None and not source.search(_stripped(lines, start)):
                return 0
            return start + 2 - index
        if source is None and index < len(lines) and _CARET.match(lines[index]):
            return 1
        return 0

    return follow


def _next(*patterns: re.Pattern[str]) -> _Follow:
    """The following lines, each matching the next of ``patterns``; stops at the
    first that does not."""

    def follow(lines: Sequence[str], index: int) -> int:
        taken = 0
        for pattern in patterns:
            if not pattern.search(_stripped(lines, index + taken)):
                break
            taken += 1
        return taken

    return follow


def _while(pattern: re.Pattern[str]) -> _Follow:
    """Every following line that matches ``pattern``."""

    def follow(lines: Sequence[str], index: int) -> int:
        taken = 0
        while index + taken < len(lines) and pattern.search(lines[index + taken]):
            taken += 1
        return taken

    return follow


def _until_blank(lines: Sequence[str], index: int) -> int:
    taken = 0
    while _stripped(lines, index + taken):
        taken += 1
    return taken


def _re(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern)


_BOTH_LT = frozenset({_LT26, _LT17})
_ONLY_26 = frozenset({_LT26})
_ONLY_17 = frozenset({_LT17})
_ONLY_NG = frozenset({_NG})

#: LTspice 26's ``<deck>(<line>): <message>`` diagnostic.
_FILE_LINE = r"^.+\(\d+\):\s+"
#: What LTspice XVII prints for a ``.save`` it cannot read, which it then runs without.
_SAVE_REFUSED = r"Invalid \.save command\."
#: LTspice XVII's ``Error on line <n> : <card>``, which the next line explains.
_LINE_ERROR = _re(r"^Error on line \d+ : ")

#: A real number as LTspice prints one: ``inf`` for an infinite one (LTspice
#: 26, recorded: raw/fra_step), and LTspice XVII's C runtime spellings
#: ``-1.#INF`` and ``-1.#IND`` of one that is not finite (recorded:
#: log/meas_grid_ac_step_step_outcomes). The log parser reads a printed
#: measurement with the same form.
PRINTED_REAL = r"[-+]?(?:inf|1\.#(?:INF|IND)|(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)"
# A number as LTspice and ngspice print it in a table row: with a unit tail
# (dB, a degree sign, a percent sign), or the word a failed one is.
_NUMBER = rf"(?:{PRINTED_REAL})(?:dB|°|%)?|failed"
_FLOAT = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?"
_ROW = _re(rf"^\(?(?:{_NUMBER})\)?(?:[\s,]+\(?(?:{_NUMBER})\)?)*,?$")
_KEYED_NUMBERS = _re(rf"^[A-Za-z]\w*:?(?:\s+(?:{_NUMBER}))+$")


def _step_line(lines: Sequence[str], index: int) -> bool:
    """A ``.step`` line, as the log parser reads one (``read_step_line``)."""
    # Imported here: the log parser imports this module.
    from ltspice_mcp.lib.log_parser import read_step_line

    return read_step_line(lines[index]) is not None


_PRINTS_MEASUREMENT: list[Callable[[str], bool]] = []


def _printed_measurement(lines: Sequence[str], index: int) -> bool:
    """A line the measurement reader reads a measurement from
    (``log_parser.prints_measurement``), as written: the classifier keeps no
    pattern of its own for one."""
    if not _PRINTS_MEASUREMENT:
        # Imported on first use: the log parser imports this module.
        from ltspice_mcp.lib.log_parser import prints_measurement

        _PRINTS_MEASUREMENT.append(prints_measurement)
    return _PRINTS_MEASUREMENT[0](lines[index])


_FAILED_MEASUREMENT: list[Callable[[str], str | None]] = []


def _failed_measurement(lines: Sequence[str], index: int) -> bool:
    """A line that says a measurement failed, as the measurement reader reads
    one (``log_parser.failed_measurement_on``): the classifier keeps no
    pattern of its own for it."""
    if not _FAILED_MEASUREMENT:
        # Imported on first use: the log parser imports this module.
        from ltspice_mcp.lib.log_parser import failed_measurement_on

        _FAILED_MEASUREMENT.append(failed_measurement_on)
    return _FAILED_MEASUREMENT[0](lines[index]) is not None


def _native_print_header(lines: Sequence[str], index: int) -> bool:
    """The head of an ngspice ``print`` table: two title lines over a ruled
    ``Index`` header."""
    return (
        bool(_stripped(lines, index))
        and re.fullmatch(r"-{20,}", _stripped(lines, index + 2)) is not None
        and _stripped(lines, index + 3).startswith("Index")
        and re.fullmatch(r"-{20,}", _stripped(lines, index + 4)) is not None
    )


def _native_print_rest(_lines: Sequence[str], _index: int) -> int:
    return 4


#: ngspice's line for the error that ended an analysis.
_NGSPICE_ANALYSIS_ENDED = _re(r"^doAnalyses: ")

# The order matters: the first rule whose head matches a line takes it, so a
# condition comes before the generic rule its wording would also match, and
# every condition comes before routine output.
_RULES: tuple[_Rule, ...] = (
    # An unknown model parameter, which every simulator ignores and runs on.
    _Rule(
        "unknown_model_parameter",
        _re(_FILE_LINE + r"Ignoring unknown model parameter\."),
        _ONLY_26,
        _source_and_caret(),
    ),
    _Rule(
        "unknown_model_parameter",
        _LINE_ERROR,
        _ONLY_17,
        # XVII writes one such line for each parameter of the card it ignores
        # (recorded: deck/decl_grid_model).
        _while(_re(r'^\s*\* Unrecognized parameter ".*" -- ignored\s*$')),
        needs_follow=True,
    ),
    _Rule(
        "unknown_model_parameter",
        _re(r"^Warning: Model issue on line \d+ :"),
        _ONLY_NG,
        _next(_re(r"^\.model\s"), _re(r"^unrecognized parameter \(.*\) - ignored$")),
        needs_follow=True,
    ),
    # A parameter an instance card does not take.
    _Rule(
        "unknown_instance_parameter",
        _re(_FILE_LINE + r"Unknown parameter$"),
        _ONLY_26,
        _source_and_caret(),
    ),
    _Rule(
        "unknown_instance_parameter",
        _LINE_ERROR,
        _ONLY_17,
        _next(_re(r'^Unknown parameter ".*"$')),
        needs_follow=True,
    ),
    _Rule(
        "unknown_directive",
        _LINE_ERROR,
        _ONLY_17,
        _next(_re(r"^Unknown control card$")),
        needs_follow=True,
    ),
    # A file an .include or .lib names that the simulator could not open.
    _Rule(
        "missing_include", _re(_FILE_LINE + r"File not found\.$"), _ONLY_26, _source_and_caret()
    ),
    _Rule(
        "missing_include", _re(r"^Fatal Error: Could not open (?:include|library) file "), _ONLY_17
    ),
    # A model or subcircuit the deck uses and does not define.
    _Rule(
        "missing_model",
        _re(_FILE_LINE + r'(?:Undefined model ".*"\.|This sub-circuit name is not defined\.)$'),
        _ONLY_26,
        _source_and_caret(),
    ),
    _Rule("missing_model", _re(r'^Fatal Error:\s+Unable to find definition of model "'), _ONLY_17),
    _Rule(
        "missing_model",
        _re(r"^Fatal Error: Unknown subcircuit called in:$"),
        _ONLY_17,
        _next(_re(r"\S")),
    ),
    # A parameter an expression uses and nothing defines.
    _Rule(
        "undefined_parameter",
        _re(_FILE_LINE + r"No such parameter defined\.$"),
        _ONLY_26,
        _source_and_caret(),
    ),
    _Rule(
        "undefined_parameter",
        _re(r'^Questionable use of curly braces in ".*"$'),
        _ONLY_17,
        _next(_re(r'^Error: undefined symbol in: ".*"$')),
        needs_follow=True,
    ),
    # A .meas the simulator could not read, and one it could not take.
    _Rule(
        "measurement_error",
        _re(_FILE_LINE),
        _ONLY_26,
        _source_and_caret(_re(r"^(?i:\.meas)")),
        needs_follow=True,
    ),
    _Rule(
        "measurement_error",
        _re(r"^(?i:\.meas)"),
        _ONLY_17,
        _next(_re(r"^Error: ")),
        needs_follow=True,
    ),
    _Rule("measurement_failed", _failed_measurement, _BOTH_LT),
    _Rule("floating_node", _re(r"^ERROR: Node \S+ is floating and connected to "), _BOTH_LT),
    _Rule(
        "singular_matrix",
        _re(r"^(?:Fatal Error: )?.+ are paralleled making an over-defined circuit matrix\.$"),
        _BOTH_LT,
        _next(_re(r"^You will need to correct the circuit or add some series resistance\.$")),
    ),
    _Rule("singular_matrix", _re(r"^Warning: singular matrix:\s+check node \S+$"), _ONLY_NG),
    # The rungs of the bias-point search past its first try; a run that needed
    # them may still have found one.
    _Rule(
        "operating_point_fallback",
        _re(
            r"^(?:Direct Newton iteration failed to find operating point\."
            r"|Starting Gmin stepping"
            r"|Gmin stepping (?:level \d+ )?failed to find operating point\."
            r"|Gmin stepping succeeded in finding the operating point\.$"
            r"|Starting source stepping with srcstepmethod="
            r"|Source stepping (?:level \d+ )?failed to find operating point\."
            r"|Pseudo Transient (?:level \d+ )?failed to find the operating point at )"
        ),
        _ONLY_26,
        # Once for each of the five values log/dc_sweep_fails_part_way does
        # not solve; the line with no level comes before it, and is not the last.
        point_not_found=_re(r"^Pseudo Transient level 2 failed to find the operating point at "),
    ),
    _Rule(
        "operating_point_fallback",
        _re(
            r"^(?:Direct Newton iteration failed to find \.op point\."
            r"|Starting Gmin stepping$"
            r"|Gmin stepping (?:failed|succeeded in finding the operating point\.)$"
            r"|Starting source stepping with srcstepmethod=\d+$"
            r"|Source stepping failed$"
            r"|Pseudo Transient failed in finding the operating point at )"
        ),
        _ONLY_17,
        # Once for each of the five values of the same sweep.
        point_not_found=_re(r"^Pseudo Transient failed in finding the operating point at "),
    ),
    _Rule(
        "operating_point_fallback",
        _re(
            r"^(?:Note: Starting (?:dynamic gmin|true gmin|source) stepping$"
            r"|Warning: (?:Dynamic gmin|True gmin|source) stepping failed$"
            r"|Note: Source stepping completed$"
            r"|Note: Transient op (?:started|finished successfully)$)"
        ),
        _ONLY_NG,
    ),
    _Rule(
        "convergence_failed",
        _re(
            r"^(?:Convergence Failure:\s+Time step too small"
            r"|Fatal Error: Analysis:\s+Time step too small"
            r"|Simulation Failed: Iteration limit reached$"
            r"|Trouble finding operating point\.\.\.\.skipping operating point )"
        ),
        _BOTH_LT,
        # The lines after which LTspice wrote no later point of the analysis:
        # in log/timestep_collapse_mid both builds stop at 5 us of a 10 us
        # transient, and its raw holds no point after it. LTspice goes on
        # after "Trouble finding operating point" (log/err_timestep).
        ends_analysis=_re(
            r"^(?:Convergence Failure:\s+Time step too small"
            r"|Fatal Error: Analysis:\s+Time step too small"
            r"|Simulation Failed: Iteration limit reached$)"
        ),
    ),
    # The line with which ngspice ends an analysis, after which it wrote no
    # later point of it: ``doAnalyses: TRAN:  Timestep too small; ...``, in the
    # same words from 42 and 47 for .tran, .dc and .op
    # (tests/fixtures/ngspice_runs).
    _Rule(
        "convergence_failed",
        _re(r"^doAnalyses: .*(?i:timestep too small|iteration limit reached)"),
        _ONLY_NG,
        ends_analysis=_NGSPICE_ANALYSIS_ENDED,
    ),
    _Rule(
        "simulator_error",
        _NGSPICE_ANALYSIS_ENDED,
        _ONLY_NG,
        ends_analysis=_NGSPICE_ANALYSIS_ENDED,
    ),
    _Rule(
        "device_size_warning",
        _re(
            r'^(?:Instance ".*": (?:Length shorter|Width narrower) than recommended for a '
            r"level \d+ MOSFET\.|Warning: P[ds] = \S+ is less than W\.)$"
        ),
        _BOTH_LT,
    ),
    _Rule("shorted_element", _re(r"^\S+: both pins shorted together -- ignoring\.$"), _ONLY_17),
    _Rule(
        "dangling_node",
        _re(r"^WARNING: Less than two connections to node \S+\s+This node is used by \S+$"),
        _ONLY_17,
    ),
    _Rule("source_value_assumed", _re(r"^Note: \S+: has no value, DC 0 assumed$"), _ONLY_NG),
    # ngspice run with a rawfile in batch mode evaluates no top-level .meas
    # and no .four, and says so with no word for how severe (ngspice-42,
    # measured: "No .measure possible in batch mode (-b) with -r rawfile
    # set!", ".fourier line ignored since rawfile was produced.").
    _Rule("measurement_skipped_batch", _re(r"^No \.measure possible in batch mode\b"), _ONLY_NG),
    _Rule(
        "fourier_skipped_batch",
        _re(r"^\.fourier line ignored\b"),
        _ONLY_NG,
    ),
    _Rule(
        "simulator_note",
        _re(r"^lossy: using linear interpolation because trytocompact option specified$"),
        _BOTH_LT,
    ),
    # Anything else a deck had that the simulator refused or ignored.
    _Rule("deck_error", _re(_FILE_LINE + r"\S"), _ONLY_26, _source_and_caret()),
    _Rule(
        "deck_error",
        _re(
            r"^(?:No analysis specified\.|More than one analysis specified\.)$"
            r"|^[A-Za-z][\w.:§]*: [A-Za-z][\w ]* must not be zero\.$"
            r"|^\.options? \w+ should be "
        ),
        _ONLY_26,
    ),
    _Rule("deck_error", _LINE_ERROR, _ONLY_17),
    # A card XVII ignores or completes: a .save it cannot read (save_refused), a
    # .ends that closes no subcircuit, and a source with no value, which it runs
    # at 0 V as LTspice 26 does under the rule above (recorded: deck/card_grid_ends_orphan,
    # deck/card_grid_end_in_subckt, deck/element_grid_nothing_v).
    _Rule(
        "deck_error",
        _re(
            rf'^(?:{_SAVE_REFUSED}|Stray "\.ends" card: )'
            r"|^\S+: Missing value, assumed 0V @ DC$"
        ),
        _ONLY_17,
    ),
    # ngspice's preamble names the compatibility mode in the form of a note.
    _Rule(
        None,
        _re(r"^Note: (?:Compatibility modes selected: .+|No compatibility mode selected!)$"),
        _ONLY_NG,
    ),
    # Lines in the simulator's own diagnostic form whose condition has no name here.
    _Rule("simulator_error", _re(r"^(?:Fatal Error|Error|ERROR)\s*:"), _BOTH_LT | _ONLY_NG),
    _Rule("simulator_warning", _re(r"^(?:Warning|WARNING)\s*:"), _BOTH_LT | _ONLY_NG),
    _Rule("simulator_note", _re(r"^Note: "), _ONLY_NG),
    # --- Routine output -----------------------------------------------------
    _Rule(None, _re(r"^LTspice [\d.]+ for Windows$"), _ONLY_26),
    _Rule(None, _re(r"^Start Time: "), _ONLY_26),
    _Rule(None, _re(r"^Circuit: "), _BOTH_LT | _ONLY_NG),
    _Rule(None, _re(r"^Files loaded:$"), _ONLY_26, _until_blank),
    _Rule(None, _re(r"^Date: "), _ONLY_17),
    _Rule(
        None,
        _re(
            r"^(?:\.OP point found by inspection\."
            r"|Direct Newton iteration succeeded in finding operating point\."
            r"|Per \.tran options, skipping operating point for transient analysis\.)$"
        ),
        _ONLY_26,
    ),
    _Rule(
        None,
        _re(
            r"^(?:\.OP point found by inspection\."
            r"|Direct Newton iteration for \.op point succeeded\."
            r"|Per \.tran options, skipping operating point for transient analysis\.)$"
        ),
        _ONLY_17,
    ),
    # Settings and solver statistics.
    _Rule(None, _re(r"^Options:\S"), _ONLY_26, run_settings=True),
    _Rule(None, _re(r"^Maximum thread count: \d+$"), _ONLY_26, run_settings=True),
    _Rule(None, _re(r"^\w+ = (?:true|false)$"), _ONLY_26),
    _Rule(None, _re(r"^(?:tnom|temp) = \S+$"), _BOTH_LT, run_settings=True),
    _Rule(None, _re(r"^method = (?:trap|modified trap|Gear)$"), _BOTH_LT, run_settings=True),
    _Rule(None, _re(r"^solver = (?:Normal|Alternate)$"), _BOTH_LT, run_settings=True),
    # Every recorded LTspice run, of both builds, that ran its analyses to
    # their end writes it, whether they succeeded or not; a run LTspice
    # refused, or that was killed (raw/tran_killed) or stopped, has none.
    # The line is known by its words alone: whatever stands between them is
    # not part of the rule, since every recording was made with a decimal
    # point and none shows what a regional format writes there (a decimal
    # comma, or digits grouped with a blank or a no-break space).
    _Rule(None, _re(r"^Total elapsed time: .+ seconds\.$"), _BOTH_LT, ends_run=True),
    _Rule(None, _re(r"^Total iterations: \d+$"), _ONLY_26),
    _Rule(
        None,
        _re(r"^(?:totiter|traniter|tranpoints|accept|rejected|matrix size|fillins) = \d+$"),
        _ONLY_17,
    ),
    _Rule(None, _re(r"^Matrix Compiler\d: "), _ONLY_17),
    # Progress lines of a time step or bias-point search.
    _Rule(None, _re(r"^Changing Tseed to \S+$"), _BOTH_LT),
    # XVII's progress of a transient it is struggling with, read apart from
    # the error it writes on the same line (log_lines).
    _Rule(None, _re(r"^Heightened Def Con from \S+ \+*$"), _ONLY_17),
    _Rule(
        None,
        _re(
            r"^(?:Gmin = \S+|vernier = \S+|Source Step = \S+%"
            r"|Increasing initial diagonal Gmin to \S+)$"
        ),
        _ONLY_17,
    ),
    # Step lines and the result blocks the measurement, Fourier, device
    # operating-point and frequency-response readers decode.
    _Rule(None, _step_line, _BOTH_LT),
    # A measurement's result, or the heading of a stepped run's table of one,
    # as the measurement reader reads it, and the columns under that heading.
    _Rule(None, _printed_measurement, _BOTH_LT),
    _Rule(None, _re(r"^step\t"), _BOTH_LT),
    _Rule(None, _re(r"^Semiconductor Device Operating Points:$"), _BOTH_LT),
    _Rule(None, _re(r"^--- .+ ---$"), _BOTH_LT),
    _Rule(None, _re(r"^(?:Name|Model):(?:\s+\S+)+$"), _BOTH_LT),
    _Rule(None, _KEYED_NUMBERS, _BOTH_LT),
    _Rule(None, _re(r"^Fourier components of \S"), _BOTH_LT),
    _Rule(None, _re(r"^(?:N-Period=\S+|DC component:\S+)$"), _BOTH_LT),
    _Rule(None, _re(r"^Harmonic\tFrequency\t"), _BOTH_LT),
    _Rule(None, _re(r"^Number \t"), _BOTH_LT),
    _Rule(None, _re(r"^(?:Total|Partial) Harmonic Distortion:\s*\S+$"), _BOTH_LT),
    _Rule(None, _re(r"^FRA @\S+ - Simultaneous frequencies "), _ONLY_26),
    _Rule(None, _re(r"^FRA Instance @\S+: "), _ONLY_26),
    _Rule(None, _ROW, _BOTH_LT | _ONLY_NG),
    # ngspice's preamble, run statistics and printed tables.
    _Rule(
        None,
        _re(
            r'^(?:(?:binary|ASCII) raw file ".*"'
            r"|Doing analysis at TEMP = \S+ and TNOM = \S+"
            r"|Using SPARSE 1\.3 as Direct Linear Solver"
            r"|No\. of Data (?:Columns|Rows) : \d+"
            r"|Total (?:analysis|elapsed) time \(seconds\) = \S+"
            r"|(?:Total DRAM|DRAM currently) available = \S+ MB\."
            r"|(?:Maximum|Current) ngspice program size = \s*\S+ MB\."
            r"|(?:Shared ngspice|Text \(code\)|Library) pages = \s*\S+ MB\."
            r"|Stack = \d+ bytes\."
            r"|ngspice-\S+ done)$"
        ),
        _ONLY_NG,
    ),
    _Rule(
        None,
        _re(r"^List of plots available:$"),
        _ONLY_NG,
        _while(_re(r"^(?:Current \S|\t\S|\s*$)")),
    ),
    _Rule(None, _native_print_header, _ONLY_NG, _native_print_rest),
    # The banner and file notes ngspice writes to its console in batch mode.
    _Rule(None, _re(r"^\*{6}$|^\*\* "), _ONLY_NG),
    _Rule(
        None,
        _re(
            r"^(?:Batch mode|Simulation output goes to rawfile: .+"
            r"|Comments and warnings go to log-file: .+)$"
        ),
        _ONLY_NG,
    ),
    # A value ngspice's print command wrote: a name and a real or complex number.
    _Rule(None, _re(rf"^\S+ = {_FLOAT}(?:,{_FLOAT})?$"), _ONLY_NG),
)

_SEVERITY = re.compile(r"^(Fatal Error|Error|ERROR|Warning|WARNING|Note)\b")


def severity_word(line: str) -> str | None:
    """The severity word a simulator's own diagnostic line starts with, in the
    case it prints it (``WARNING``, ``Error``, ``Fatal Error``...), or None for
    a line that starts with none. The match is case-sensitive: both LTspice
    builds print a measurement's name in lower case on its result line
    (recorded: log/meas_grid_name_upper, where T_UP prints as t_up), so a
    measurement named ``error`` is no diagnostic."""
    m = _SEVERITY.match(line.strip())
    return None if m is None else m[1]

#: How strong each word ``_SEVERITY`` reads is, for a condition written with
#: more than one: its severity is the strongest.
_SEVERITY_RANK: dict[str, int] = {
    "Note": 0,
    "warning": 1,
    "error": 2,
    "Warning": 1,
    "WARNING": 1,
    "Error": 2,
    "ERROR": 2,
    "Fatal Error": 3,
}


class _RuleSet:
    """One set of rules, ready to find the first that starts at a line.

    Each run of consecutive regex heads is compiled into one alternation,
    every head anchored at the line's start, so the first alternative that
    matches is the first rule of the run whose head matches: the regex engine
    tries them in order, not Python. A callable head is tried on its own.
    """

    def __init__(self, rules: Sequence[_Rule]) -> None:
        self.rules = tuple(rules)
        self._runs: list[tuple[int, int, re.Pattern[str] | None]] = []
        start = 0
        while start < len(self.rules):
            end = start
            while end < len(self.rules) and isinstance(self.rules[end].head, re.Pattern):
                end += 1
            if end == start:
                self._runs.append((start, start + 1, None))
                start += 1
                continue
            heads = "|".join(
                f"(?P<r{index}>{self.rules[index].head.pattern})"  # type: ignore[union-attr]
                for index in range(start, end)
            )
            self._runs.append((start, end, re.compile(heads)))
            start = end

    def first(self, lines: Sequence[str], index: int, after: int = 0) -> int | None:
        """The position of the first rule from ``after`` on whose head starts at
        ``lines[index]``, or None."""
        stripped = lines[index].strip()
        for start, end, combined in self._runs:
            if end <= after:
                continue
            if combined is not None and start >= after:
                match = combined.match(stripped)
                if match is not None:
                    return int(match.lastgroup[1:])  # type: ignore[index]
                continue
            for position in range(max(start, after), end):
                if self.rules[position].starts(lines, index):
                    return position
        return None


_READINGS = threading.local()


def _line_reading(lines: Sequence[str], index: int) -> Any:
    """The line classifier's reading at ``index`` (``log_parser.classify_line``),
    worked out once per line of the log being read: both rule heads and the
    follow ask it of the same line."""
    # Imported here: the log parser imports this module.
    from ltspice_mcp.lib.log_parser import classify_line

    if getattr(_READINGS, "lines", None) is not lines:
        _READINGS.lines = lines
        _READINGS.found = {}
    found: dict[int, Any] = _READINGS.found
    if index not in found:
        found[index] = classify_line(lines, index)
    return found[index]


def _read_as(kind: str) -> tuple[_Head, _Follow]:
    def head(lines: Sequence[str], index: int) -> bool:
        return _line_reading(lines, index).kind == kind

    def follow(lines: Sequence[str], index: int) -> int:
        return _line_reading(lines, index - 1).taken - 1

    return head, follow


#: For a simulator with no recorded wording (the ``unverified`` rules), the
#: code a line the line classifier reads as an error or a warning is counted
#: under, by that reading: the generic codes of a line in a simulator's own
#: diagnostic form, which need no code of their own. There is no word of the
#: simulator's own to prefer, so the reading the server gave before it had
#: recordings lists the line until a recording replaces it. It is kept as the
#: line's ``read_as``, never as its ``severity``, which is only ever the
#: simulator's own word.
READ_AS: dict[str, str] = {"error": "simulator_error", "warning": "simulator_warning"}

#: The ``unverified`` set: only the line classifier's two readings, so no line
#: it lists as an error or a warning goes unlisted for QSPICE or Xyce.
_UNVERIFIED_RULES: tuple[_Rule, ...] = tuple(
    _Rule(code, head, frozenset(), follow)
    for code, (head, follow) in ((code, _read_as(kind)) for kind, code in READ_AS.items())
)


def _rules_of(*builds: str) -> tuple[_Rule, ...]:
    return tuple(rule for rule in _RULES if rule.builds & set(builds))


#: Each set of rules a log can be read with, by name. ``ltspice`` is every
#: recorded LTspice build's, ``wording`` every recorded simulator's, and
#: ``unverified`` only the rules for a line in the form ``Error: …`` or
#: ``Warning: …``: a simulator with no recordings is still read for the words
#: it wrote itself, so a reply says which of its lines it called errors.
_CLASSIFIERS: dict[str, _RuleSet] = {
    _LT26: _RuleSet(_rules_of(_LT26)),
    _LT17: _RuleSet(_rules_of(_LT17)),
    "ltspice": _RuleSet(_rules_of(_LT26, _LT17)),
    _NG: _RuleSet(_rules_of(_NG)),
    "wording": _RuleSet(_RULES),
    "unverified": _RuleSet(_UNVERIFIED_RULES),
}
CLASSIFIERS: tuple[str, ...] = tuple(_CLASSIFIERS)


#: LTspice XVII writes the collapse of a time step after its operating point on
#: the line of its "Heightened Def Con" progress, with no line break between
#: them: ``Heightened Def Con from 5e-006 ++++...++Fatal Error: Analysis:  Time
#: step too small; ...`` (recorded: log/timestep_collapse_mid). LTspice 26
#: writes the same failure on a line of its own.
_PROGRESS_THEN_ERROR = re.compile(r"^(\s*Heightened Def Con from \S+ \+*)(Fatal Error:.*)$")


#: A line break in a log. A form feed, and the other separators
#: ``str.splitlines`` breaks at, are no line break: LTspice 26 writes a card
#: that holds a form feed on one line, with its caret under it (recorded:
#: deck/card_grid_form_feed).
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def log_lines(text: str) -> list[str]:
    """The lines of a simulator's log, as every reader of its conditions reads
    them: ``text`` split at its line breaks (:data:`_LINE_BREAK`, with no empty
    line after a final break), and a line on which LTspice XVII wrote an error
    straight after its progress split where the error starts, so the error is
    read as the line it would have been."""
    parts = _LINE_BREAK.split(text)
    if parts[-1] == "":
        parts.pop()
    lines: list[str] = []
    for line in parts:
        glued = _PROGRESS_THEN_ERROR.match(line)
        if glued is None:
            lines.append(line)
        else:
            lines.extend(glued.groups())
    return lines


def _walk(text: str, rules: _RuleSet) -> Iterator[tuple[_Rule | None, list[str]]]:
    """Each rule that applies to ``text``, routine output included, with its
    lines as written, in order; None for a line no rule recognises."""
    lines = log_lines(text)
    index = 0
    while index < len(lines):
        if not lines[index].strip():
            index += 1
            continue
        after = 0
        while (position := rules.first(lines, index, after)) is not None:
            rule = rules.rules[position]
            taken = rule.follow(lines, index + 1)
            if rule.needs_follow and not taken:
                after = position + 1
                continue
            yield rule, lines[index : index + 1 + taken]
            index += 1 + taken
            break
        else:
            yield None, [lines[index]]
            index += 1


def _coded(
    text: str, rules: _RuleSet
) -> Iterator[tuple[_Rule | None, str | None, list[str]]]:
    """:func:`_walk`, with the code each occurrence is counted under:
    :data:`UNCLASSIFIED` for a line no rule recognises, None for routine
    output."""
    for rule, block in _walk(text, rules):
        yield rule, UNCLASSIFIED if rule is None else rule.code, block


def _occurrences(text: str, rules: _RuleSet) -> list[tuple[str, list[str]]]:
    """Each condition ``text`` names, with its lines as written, in order."""
    return [(code, block) for _, code, block in _coded(text, rules) if code is not None]


#: How much of a first occurrence an entry holds; the run's log holds all of it.
FIRST_TEXT_CHARS = 600


def _held(text: str) -> str:
    """``text`` as written, cut at :data:`FIRST_TEXT_CHARS`, saying its whole length
    and where the rest is."""
    if len(text) <= FIRST_TEXT_CHARS:
        return text
    note = cap_note(FIRST_TEXT_CHARS, len(text), "characters", "the run's log holds the rest")
    return f"{text[:FIRST_TEXT_CHARS]}… ({note})"


def classify(channels: Mapping[Channel, str], rules_name: str) -> list[LogCondition]:
    """The conditions the ``channels``' text names under one set of rules: one
    entry per code and channel, in the order each first appears, log before
    console. ``severity`` is the strongest word the simulator wrote on any line
    of any occurrence (of ``unclassified``, whose lines are unrelated, the first
    one's), as it spelled it: never a word the server chose.

    ``written`` holds each distinct occurrence that is an error or a warning
    (:func:`said_as`), with the strongest word on it and, under the
    ``unverified`` rules, the line classifier's reading (``read_as``), up to :data:`WRITTEN_KEPT`, and ``written_left_out``
    how many more there were: every line the simulator gave a word reaches a
    reader that lists them (:func:`said_lines`), or is counted."""
    return _classified(channels, rules_name)[0]


def _classified(
    channels: Mapping[Channel, str], rules_name: str
) -> tuple[list[LogCondition], bool]:
    """:func:`classify`, and whether the log channel holds a line that ends a
    run (:attr:`_Rule.ends_run`)."""
    rules = _CLASSIFIERS[rules_name]
    entries: dict[tuple[str, Channel], LogCondition] = {}
    left_out: dict[tuple[str, Channel], set[str]] = {}
    run_ended = False
    channel: Channel
    for channel in ("log", "console"):
        for rule, code, block in _coded(channels.get(channel) or "", rules):
            if code is None:
                run_ended = run_ended or (rule is not None and rule.ends_run and channel == "log")
                continue
            words = [word for line in block if (word := severity_word(line)) is not None]
            strongest = max(words, key=_SEVERITY_RANK.__getitem__, default=None)
            text = _held("\n".join(block))
            entry = entries.get((code, channel))
            if entry is None:
                entry = LogCondition(code=code, count=0, first_text=text, channel=channel)
                if strongest is not None:
                    entry["severity"] = strongest
                entries[(code, channel)] = entry
            elif (
                code != UNCLASSIFIED
                and strongest is not None
                and _SEVERITY_RANK[strongest] > _SEVERITY_RANK.get(entry.get("severity", ""), -1)
            ):
                entry["severity"] = strongest
            entry["count"] += 1
            if rule is not None and rule.ends_an_analysis(block):
                ending = entry.setdefault("ends_analysis", [])
                whole = "\n".join(block)
                if whole not in ending and len(ending) < WRITTEN_KEPT:
                    ending.append(whole)
            if (
                rule is not None
                and rule.point_not_found is not None
                and rule.point_not_found.search(block[0].strip())
            ):
                entry["points_not_found"] = entry.get("points_not_found", 0) + 1
            line: WrittenLine = {"text": text}
            if strongest is not None:
                line["severity"] = strongest
            if rules_name == "unverified" and code != UNCLASSIFIED:
                line["read_as"] = "error" if code == READ_AS["error"] else "warning"
            if said_as(line) is None:
                continue
            kept = entry.setdefault("written", [])
            if any(seen["text"] == text for seen in kept):
                continue
            if len(kept) < WRITTEN_KEPT:
                kept.append(line)
            else:
                left_out.setdefault((code, channel), set()).add(text)
    for key, texts in left_out.items():
        entries[key]["written_left_out"] = len(texts)
    # The line classifier's readings were for this log only.
    _READINGS.__dict__.clear()
    return list(entries.values()), run_ended


#: How many distinct worded occurrences one condition keeps (``written``); a
#: reader that lists them says how many more there were.
WRITTEN_KEPT = 50


def classify_channels(
    log_text: str, console_text: str
) -> tuple[dict[str, list[LogCondition]], bool]:
    """What a captured log and console capture say, under every set of rules,
    leaving out a set that found nothing, and whether the log holds LTspice's
    line that ends a run (``Total elapsed time: … seconds.``). The parser
    worker's half: it runs without knowing who wrote the log, and
    :func:`run_diagnostics` picks the producer's set."""
    channels: dict[Channel, str] = {"log": log_text, "console": console_text}
    result: dict[str, list[LogCondition]] = {}
    run_ended = False
    for name in _CLASSIFIERS:
        found, ended = _classified(channels, name)
        if found:
            result[name] = found
        if name == "ltspice":
            run_ended = ended
    return result, run_ended


_LTSPICE_26 = re.compile(r"^LTspice 26\.")


#: A line with which LTspice XVII refuses a deck before it solves anything:
#: ``Fatal Error:`` other than an analysis that stopped (``Fatal Error:
#: Analysis:``) or an internal error, whose run may have written results
#: first. Of the recorded XVII logs beside a results file, only that of a
#: refused rerun (``raw/rerun_refused``) holds one.
_XVII_REFUSED_DECK = re.compile(r"^Fatal Error:(?!\s*Analysis:)(?!\s+--- Internal Error)")


def save_refused(text: str) -> bool:
    """Whether a log says that LTspice refused a ``.save`` of the deck and
    saved as if it were not there: ``Invalid .save command.  Just saving
    everything...`` (the recorded raw/save_subckt_wildcard on XVII)."""
    return any(re.match(_SAVE_REFUSED, line.strip()) for line in log_lines(text))


#: The line that opens each ``run`` of an ngspice log, and the count ngspice
#: writes in it as a plot ends.
_NGSPICE_RUN_OPENS = _re(r"^Doing analysis at TEMP\b")
_NGSPICE_ROWS = _re(r"^No\. of Data Rows\s*:\s*(\d+)$")
#: What ngspice writes as a transient starts from its first solution, or from
#: the initial conditions with ``uic``; no other analysis writes either.
_NGSPICE_TRANSIENT_STARTS = _re(
    r"^(?:Initial Transient Solution$|Operating point simulation skipped by 'uic')"
)


def runs_beside_a_failed_one(text: str) -> FailedRuns | None:
    """The runs an ngspice log holds, when at least one failed and another did
    not, or failed on another line; None for any other log, whose one failure
    is that of whatever results are beside it.

    ngspice opens each ``run`` with ``Doing analysis at TEMP``, writes ``No.
    of Data Rows`` as each plot ends, and names a failure once, after all the
    run's analyses (``ngspice_runs/retry``, ``optran``). It writes the failure
    to the standard error and the rest to the standard output, which a C
    library that does not buffer by the line (Windows') can put in the log
    late: a failure that no run was opened for, or that has a row count after
    it in its own run, shows that (``in_order``)."""
    runs: list[tuple[list[int], str | None]] = []
    failures = 0
    in_order = True
    transient_uncounted = False
    counted_before = False
    transient_counts: set[int] = set()
    in_transient = False
    for line in map(str.strip, log_lines(text)):
        if not line:
            continue
        rows = _NGSPICE_ROWS.match(line)
        if _NGSPICE_RUN_OPENS.match(line):
            runs.append(([], None))
            in_transient = False
        elif rows:
            if not runs or runs[-1][1] is not None:
                in_order = False
            else:
                runs[-1][0].append(int(rows[1]))
                if in_transient:
                    transient_counts.add(int(rows[1]))
            in_transient = False
        elif _NGSPICE_TRANSIENT_STARTS.match(line):
            in_transient = True
        elif _NGSPICE_ANALYSIS_ENDED.match(line):
            failures += 1
            if line.startswith("doAnalyses: TRAN:") and not counted_before:
                transient_uncounted = True
            if not runs or runs[-1][1] is not None:
                in_order = False
            else:
                runs[-1] = (runs[-1][0], line)
        counted_before = rows is not None
    # A script can run a deck thousands of times: what is alike is kept once.
    failed: list[FailedRun] = []
    for counts, line in runs:
        if line is not None and (one := FailedRun(line=line, counts=counts)) not in failed:
            failed.append(one)
    others = [counts for counts, line in runs if line is None]
    beside_another = len(runs) > failures or (
        in_order and len({run["line"] for run in failed}) > 1
    )
    if not failures or not beside_another:
        return None
    counts = {count for counts in others for count in counts}
    return {
        "counts": sorted(counts),
        "transient_counts": sorted(counts & transient_counts),
        "failed": failed,
        "unfinished": any(not counts for counts in others),
        "in_order": in_order,
        "transient_uncounted": transient_uncounted,
    }


def run_wrote_no_results(text: str) -> bool:
    """Whether an LTspice log shows that its run wrote no results file: the
    simulator refused the deck before it solved anything. An LTspice 26 log
    (opened by its banner) shows it by holding none of the settings LTspice
    26 writes once it has read a deck (``_Rule.run_settings``); an LTspice
    XVII log (no banner) by a line that refuses the deck
    (:data:`_XVII_REFUSED_DECK`). A log of another build says nothing: none
    is recorded. Recorded: ``raw/rerun_refused`` on both builds, against
    every recorded log beside a results file."""
    # Here rather than at the top, as in rules_for.
    from ltspice_mcp.lib.simulator_build import log_banner_build

    lines = [line.strip() for line in log_lines(text)]
    banner = log_banner_build(text)
    if banner is not None:
        if not _LTSPICE_26.match(banner):
            return False
        settings = [
            rule.head for rule in _RULES if rule.run_settings and isinstance(rule.head, re.Pattern)
        ]
        return not any(head.search(line) for head in settings for line in lines)
    return any(_XVII_REFUSED_DECK.search(line) for line in lines)


def rules_for(producer: Producer) -> tuple[str, str | None]:
    """The set of rules ``producer``'s log is read with, and the
    :data:`COVERAGE` key that says why it is not the producer's own, if so."""
    # Here rather than at the top: the parser worker imports this module, and
    # the build check would bring the raw reader into it.
    from ltspice_mcp.lib.simulator_build import which_ltspice

    if producer.family is None:
        return "wording", "producer_unknown"
    if producer.family == "ltspice":
        # Of the builds before 24, only XVII is recorded: IV reads with every
        # recorded build's wording, as a build after 26 does.
        found = which_ltspice(producer.program, producer.build)
        if found is not None and found.generation == "xvii":
            return _LT17, None
        if producer.build is not None and _LTSPICE_26.match(producer.build):
            return _LT26, None
        return "ltspice", "build_unrecorded"
    if producer.family == "ngspice":
        return _NG, None
    return "unverified", "unverified"


def run_diagnostics(
    conditions: Mapping[str, Sequence[LogCondition]] | None,
    producer: Producer,
    *,
    unread: bool = False,
    lines: bool = False,
) -> RunDiagnostics:
    """What ``producer``'s run said, from the ``conditions`` a log decode
    found (the ``conditions`` of its ``diagnostics`` section). ``unread`` (or
    no ``conditions``) says the log could not be read.

    Each condition is ``code``, ``count``, ``first_text``, ``channel`` and
    ``severity``, as a run row keeps it. ``lines`` keeps each condition's
    ``written`` lines too, for a reader that lists them (the summary): they
    stay off the row, which the summary reads them beside from the log."""
    if unread or conditions is None:
        return {"coverage": "log_unread"}
    name, coverage = rules_for(producer)
    result: RunDiagnostics = {}
    found = [
        {
            k: v
            for k, v in entry.items()
            if k not in _DECODED_KEYS and (lines or k not in _WRITTEN_KEYS)
        }
        for entry in conditions.get(name, ())
    ]
    if found:
        result["diagnostics"] = found
    if coverage is not None:
        result["coverage"] = coverage
    return result


def decoded_run_diagnostics(
    logs: Any, producer: Producer, *, unread: bool = False
) -> RunDiagnostics:
    """:func:`run_diagnostics` over a ``DecodedLog``: the conditions of its
    ``diagnostics`` section, ``log_of_another_run`` when the log names another
    run than the raw beside it, or ``log_unread`` when that section was not
    read."""
    if logs is None or unread:
        return {"coverage": "log_unread"}
    if logs.pairing.status == "other_run":
        return {"coverage": "log_of_another_run"}
    section = logs.section("diagnostics")
    if section["status"] != "parsed":
        return {"coverage": "log_unread"}
    return run_diagnostics(section["value"]["conditions"], producer)


#: The words a simulator writes on a line (``severity``), by what a reader of
#: its conditions calls the line: the one decision whether a line is an error
#: or a warning. A condition whose line carries no such word, or a ``Note``, is
#: neither.
_SAID_AS: dict[str, Literal["error", "warning"]] = {
    "fatal error": "error",
    "error": "error",
    "warning": "warning",
}


def said_as(condition: Mapping[str, Any]) -> Literal["error", "warning"] | None:
    """Whether ``condition`` (a :class:`LogCondition`, or one of its
    :func:`said_lines`) is an error or a warning: for a simulator with no
    recorded wording, by the line classifier's reading (``read_as``), which
    stands as it did before there were recordings (it lists a ``Warning:``
    convergence failure as an error); otherwise by the word the simulator
    wrote on it. None for neither. Every reader that lists a run's errors or
    warnings asks this, so none decides it otherwise."""
    read_as = condition.get("read_as")
    if read_as in ("error", "warning"):
        return read_as
    severity = condition.get("severity")
    return _SAID_AS.get(severity.casefold()) if isinstance(severity, str) else None


#: The keys of a condition that hold its worded lines, kept off a run row.
_WRITTEN_KEYS = frozenset({"written", "written_left_out"})
#: The keys of a condition kept off every reading of it: the lines that end an
#: analysis are read through :func:`analysis_end_lines`, and the count of the
#: operating points not found through :func:`operating_points_not_found`.
_DECODED_KEYS = frozenset({"ends_analysis", "points_not_found"})


def said_lines(condition: Mapping[str, Any]) -> list[dict[str, str]]:
    """Each distinct line of ``condition`` (a :class:`LogCondition`) that
    carries a word, with that word (``{"text", "severity"}``), in order: the one
    answer to which lines of a condition the simulator called what. A reader
    that lists a run's errors or warnings lists these, and says the
    condition's ``written_left_out`` beside them. ``severity`` is the
    simulator's own word and is absent where it wrote none; ``read_as`` is the
    line classifier's reading for a simulator with no recorded wording. A
    condition decoded before lines were kept gives its first text with its
    severity."""
    if "written" in condition:
        return [dict(line) for line in condition["written"]]
    if said_as(condition) is not None:
        return [{"text": str(condition["first_text"]), "severity": condition["severity"]}]
    return []


def diagnostic_codes() -> frozenset[str]:
    """Every code a diagnostic can carry: each rule's, and :data:`UNCLASSIFIED`."""
    return frozenset(
        {rule.code for rule in _RULES if rule.code} | {UNCLASSIFIED}
    )


def reply_fields(found: Mapping[str, Any]) -> dict[str, Any]:
    """A :class:`RunDiagnostics` as the fields a run row or a summary carries:
    ``diagnostics`` and ``diagnostics_coverage``, each only when it says
    something."""
    fields: dict[str, Any] = {}
    if found.get("diagnostics"):
        fields["diagnostics"] = [dict(entry) for entry in found["diagnostics"]]
    if found.get("coverage"):
        fields["diagnostics_coverage"] = found["coverage"]
    return fields


def analysis_end_lines(
    conditions: Mapping[str, Sequence[LogCondition]], rules_name: str
) -> list[str]:
    """The lines of the log, read with the rules ``rules_name``, after which
    the simulator wrote no later point of an analysis (``ends_analysis``), in
    the order their conditions first appear: the one answer to whether a run
    was stopped on a failure, which ``run_end.logged_run_end`` asks."""
    return [
        line
        for entry in conditions.get(rules_name, ())
        if entry["channel"] == "log"
        for line in entry.get("ends_analysis", ())
    ]


def operating_points_not_found(
    conditions: Mapping[str, Sequence[LogCondition]], rules_name: str
) -> int:
    """How many operating points the log, read with the rules ``rules_name``,
    says LTspice gave up on (``points_not_found``). Of a DC sweep that ended
    each is a value with no point in its results
    (``log/dc_sweep_fails_part_way`` on LTspice 26 and XVII), which
    ``result_observations.sweep_values_missing`` answers."""
    return sum(
        entry.get("points_not_found", 0)
        for entry in conditions.get(rules_name, ())
        if entry["channel"] == "log"
    )
