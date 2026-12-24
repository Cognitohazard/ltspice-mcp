"""Log result shapes shared without importing dependency parsers."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Literal, NamedTuple, NotRequired, get_args

from typing_extensions import TypedDict

#: The sections a captured log decodes into, in the order the decoder writes
#: them: the one list the decoder and the validated view share.
LogSectionName = Literal[
    "diagnostics",
    "measurements",
    "device_op",
    "steps",
    "op_iterations",
    "temperatures",
    "fourier",
    "native_tables",
    "fra_margins",
    "error_context",
]
LOG_SECTIONS: tuple[LogSectionName, ...] = get_args(LogSectionName)


class LogDecodeError(ValueError):
    """A captured log identity or parsed section is invalid."""


class LogLimitError(LogDecodeError):
    """A log cannot be decoded completely within the supplied finite limits."""


@dataclass(frozen=True)
class LogLimits:
    log_bytes: int
    line_bytes: int
    lines: int
    section_entries: int
    metadata_bytes: int

    def __post_init__(self) -> None:
        for field in fields(self):
            if type(value := getattr(self, field.name)) is not int or value <= 0:
                raise ValueError(f"{field.name} must be a finite positive integer")


def log_section(
    operation: Callable[[], Any], limits: LogLimits, *, present: bool = True
) -> dict[str, Any]:
    """Convert one bounded section to plain facts with explicit errors/nulls."""
    nonfinite = 0
    entries = 0

    def plain(value: Any) -> Any:
        nonlocal nonfinite, entries
        entries += 1
        if entries > limits.section_entries:
            raise LogLimitError("section_entries limit exceeded")
        if value is None or type(value) in (str, bool, int):
            return value
        if type(value) is float:
            if not math.isfinite(value):
                nonfinite += 1
                return None
            return value
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, dict) and all(type(key) is str for key in value):
            return {key: plain(item) for key, item in value.items()}
        raise LogDecodeError("Log section contains a non-JSON value")

    try:
        value = plain(operation())
    except LogLimitError:
        raise
    except Exception as exc:
        return {
            "status": "error",
            "value": None,
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "nonfinite_count": nonfinite,
        }
    return {
        "status": "parsed" if present else "absent",
        "value": value,
        "error": None,
        "nonfinite_count": nonfinite,
    }


NativeRepresentation = Literal["real", "complex"]
NativeAnalysisLabel = Literal[
    "Sensitivity Analysis",
    "DISTORTION - 2nd harmonic",
    "DISTORTION - 3rd harmonic",
    "DISTORTION - IM: f1+f2",
    "DISTORTION - IM: f1-f2",
    "DISTORTION - IM: 2f1-f2",
]


class NativeListing(TypedDict):
    id: str
    analysis_label: str
    line: int


class _NativeBlock(TypedDict):
    ordinal: int
    line_start: int
    line_end: int
    printed_analysis_label: NativeAnalysisLabel | None
    printed_title_line: str | None
    listing_current: NativeListing | None
    closed_by: Literal["form_feed", "next_print_header", "ngspice_done"]
    analysis_extent: Literal["unknown"]


class NativeScalarEntry(TypedDict):
    line: int
    label: str
    representation: NativeRepresentation
    real: float | None
    imag: float | None
    unit: None


class NativeScalarBlock(_NativeBlock):
    layout: Literal["scalar_print"]
    axis: None
    entries: list[NativeScalarEntry]


class NativeCoordinate(TypedDict):
    label: Literal["frequency"]
    unit: None
    convention: Literal["printed"]


class NativeColumn(TypedDict):
    label: str
    representation: NativeRepresentation
    unit: None


class NativeFrequencyRow(TypedDict):
    line: int
    index: int
    frequency: float | None
    real: float | None
    imag: float | None


class NativeFrequencyBlock(_NativeBlock):
    layout: Literal["frequency_table"]
    coordinate: NativeCoordinate
    column: NativeColumn
    rows: list[NativeFrequencyRow]


NativeTableBlock = NativeScalarBlock | NativeFrequencyBlock


class MeasErrorEntry(TypedDict):
    """One .MEAS parse failure with an optional fix suggestion."""

    directive: str
    raw_block: str
    suggestion: str | None


class LogCondition(TypedDict):
    """One condition a run's output named, counted under one set of rules
    (``log_conditions``)."""

    code: str
    count: int
    first_text: str
    channel: Literal["log", "console"]
    severity: NotRequired[str]
    #: Each distinct occurrence that carries a word, with its word, in order,
    #: at most ``log_conditions.WRITTEN_KEPT``; ``written_left_out`` counts the
    #: rest. Kept on the decoded log for the summary, never on a run row
    #: (``log_conditions.run_diagnostics``).
    written: NotRequired[list[WrittenLine]]
    written_left_out: NotRequired[int]
    #: Each distinct occurrence after which the simulator wrote no later
    #: point of its analysis, whole as written (not cut as ``first_text``
    #: is), in order, at most ``log_conditions.WRITTEN_KEPT``
    #: (``log_conditions.analysis_end_lines``). Never on a run row.
    ends_analysis: NotRequired[list[str]]
    #: How many of the occurrences say LTspice gave up on an operating point
    #: (``log_conditions.operating_points_not_found``). Never on a run row.
    points_not_found: NotRequired[int]


class WrittenLine(TypedDict):
    """One distinct occurrence of a condition that is an error or a warning:
    its text as written, the simulator's word on it, and the line classifier's
    reading where the simulator's wording has no recordings
    (``LogCondition.written``)."""

    text: str
    severity: NotRequired[str]
    read_as: NotRequired[str]


class FailedRuns(TypedDict):
    """The runs an ngspice log holds, when some failed and others did not, or
    they failed on different lines (``log_conditions.runs_beside_a_failed_one``). A run is one ``run``: a
    ``.control`` script makes several, each of all the deck's analyses."""

    #: The row counts the runs that did not fail logged, one per analysis.
    counts: list[int]
    #: Those of ``counts`` that a transient logged.
    transient_counts: list[int]
    #: Each failed run's line, with the row counts it logged.
    failed: list[FailedRun]
    #: Whether a run logged neither a failure nor a count, as a killed one.
    unfinished: bool
    #: Whether the lines stand in the order they were written.
    in_order: bool
    #: Whether a transient failed with no count of its rows logged: every
    #: one does before ngspice 44, and from 44 on none.
    transient_uncounted: bool


class FailedRun(TypedDict):
    """One failed run of :class:`FailedRuns`."""

    line: str
    counts: list[int]


class LogDiagnostics(TypedDict):
    """Return shape of :func:`extract_log_diagnostics`."""

    warnings: list[str]
    errors: list[str]
    meas_errors: list[MeasErrorEntry]
    #: What the log and console say under each set of rules that found
    #: anything, by the set's name (``log_conditions.classify_channels``).
    conditions: dict[str, list[LogCondition]]
    #: Whether the log holds LTspice's line that ends a run (``Total elapsed
    #: time: … seconds.``), which every recorded build writes once a run is
    #: over and a killed run's log lacks (``run_end.logged_run_end``).
    run_end_line: bool
    #: The LTspice build the log's first line names
    #: (``simulator_build.log_banner_build``), absent where it names none: the
    #: build a log read by its path is answered for (``run_end.logged_run_end``),
    #: which no reader opens the log again to find.
    printed_by: NotRequired[str]
    #: True where the log says LTspice refused a ``.save`` of the deck
    #: (``log_conditions.save_refused``), else absent. The conditions keep the
    #: first line of each code, so another refusal can stand in its place there.
    save_refused: NotRequired[bool]
    #: The runs of an ngspice log that holds a failed one and another that did
    #: not fail or failed on another line.
    failed_runs: NotRequired[FailedRuns]


class UnreadableValue(TypedDict):
    """Why a measurement's printed value was not read: the log line that
    printed it (None where no line names it) and the reason, which quotes
    what the log printed. ``steps`` names the steps, from 0, of a stepped
    table whose value it was, where that is not every step."""

    line: str | None
    reason: str
    steps: NotRequired[list[int]]


class PrintedOnce(TypedDict):
    """A measurement the log printed once for a run of several steps
    (``log_parser.answered_measurements``): how many steps the run had,
    the step, from 0, whose value the line holds where a recording
    establishes it, and a reason that says so and how to read the others."""

    step_count: int
    step: NotRequired[int]
    reason: str


class NotEstablished(TypedDict):
    """The steps of a measurement whose printed value is not established as
    its result, from 0, and why."""

    steps: list[int]
    reason: str


class _MeasurementMetadata(TypedDict, total=False):
    """Optional metadata folded into a .MEAS result.

    Each metadata field is either a scalar (when the value is constant
    across .step iterations — e.g. a literal ``FROM=2m``) or a list of
    per-step values (when LTspice computed a different marker per step,
    e.g. TRIG/TARG times of a per-step rise time).
    """

    range_from: float | list[float | None] | None
    range_to: float | list[float | None] | None
    at: float | list[float | None] | None
    #: The angle in degrees of each complex result, one per ``values`` entry
    #: and null beside a real one; absent when every result is real.
    angle_deg: list[float | None]
    unreadable: UnreadableValue
    failed_steps: list[int]
    #: How the log printed the measurement (``log_parser.PrintedForm``), as the
    #: decoder found it; a reader turns it into ``answer`` or
    #: ``answer_unknown`` (``log_parser.answered_measurements``) and never
    #: passes it on.
    printed_form: str
    #: The field holding the measurement's result, ``"value"`` (its
    #: ``values``) or ``"at"``, as ``log_parser.measurement_answer`` decides.
    answer: str
    #: Why the field holding the result is not known, where it is not.
    answer_unknown: str
    #: The steps, from 0, whose printed value is not established as the
    #: result, and why (``log_parser.answered_measurements``): their values
    #: are null.
    not_established: NotEstablished
    #: The log printed this measurement once for a run of several steps
    #: (``log_parser.answered_measurements``).
    printed_once: PrintedOnce


class MeasurementEntry(_MeasurementMetadata):
    """One .MEAS result, with optional range/at metadata folded in.

    ``values`` is one entry per .step iteration (length 1 for unstepped runs).
    ``range_from`` / ``range_to`` carry the FROM/TO bounds for windowed measurements.
    ``at`` carries the AT/WHEN time/freq for point measurements. Missing when
    not applicable (use ``.get`` rather than ``[]`` to access). When the
    underlying value varies per .step, the field is a list aligned with
    ``values`` rather than a single scalar. ``angle_deg`` is set when a result
    was complex (an AC ``.meas`` of a phasor): its ``values`` entry is then the
    magnitude. ``unreadable`` is set when the log
    printed something other than a number for the value, such as a WHEN's
    threshold written as a parameter or an expression: the value is null, and
    only this entry fails. ``failed_steps`` lists the steps, from 0, whose row
    of a stepped table LTspice printed ``failed``; their values are null
    (:func:`measurement_failed`). ``answer`` names the field holding the
    result: ``at`` for a WHEN with no FIND printed on its own line, whose
    ``values`` hold the level it searched for, and ``value`` otherwise;
    ``answer_unknown`` says why it is not known in its place.
    ``not_established`` names the steps whose printed value is not
    established as the result (XVII prints 0 for a failed step), null in
    ``values``.
    """

    values: list[float | None]


def measurement_named(name: str, names: Iterable[str]) -> str | None:
    """Which of a log's measurement ``names`` a caller's ``name`` refers to,
    or None for none of them.

    The log reader holds a measurement under the name lower-cased, whatever
    case the deck gave it, so a name is matched ignoring case; one held
    exactly as spelled is preferred.
    """
    held = names if isinstance(names, Collection) else list(names)
    if name in held:
        return name
    folded = name.casefold()
    return next((key for key in held if key.casefold() == folded), None)


class MeasurementsOutput(TypedDict):
    """Return shape of :func:`parse_measurements`.

    ``errors`` is populated only on the empty-measurements path (the log
    had no .MEAS results and the parser surfaced why). Always present in
    the return value — ``None`` when the measurement parse succeeded.

    ``measurements`` is keyed by .meas name; each entry is a structured
    :class:`MeasurementEntry` with ``values`` plus folded-in ``range_from``,
    ``range_to``, and ``at`` metadata. The flat ``name_from`` / ``name_to`` /
    ``name_at`` keys that spicelib emits are not surfaced separately.

    ``failed_measurements`` names, in the order the log printed them, the
    measurements LTspice printed as failed: ``Measurement "name" FAIL'ed``, or
    ``failed`` in a row of the measurement's stepped table. It means that and
    nothing else; a value that is null for another reason (``unreadable``,
    which a number that is not finite is too) is not listed.
    """

    measurements: dict[str, MeasurementEntry]
    step_count: int
    errors: list[str] | None
    warnings: list[str] | None
    failed_measurements: list[str]
    #: The LTspice build the log's first line names, as the decoder found it
    #: (``simulator_build.log_banner_build``); a reader turns it into the
    #: producer its entries are answered for
    #: (``log_parser.answered_measurements``) and never passes it on.
    printed_by: NotRequired[str]
    #: How many times a log that prints its measurements on lines, with no
    #: ``.step`` line, solved its operating point, where more than once: a
    #: stepped ``.op`` (``log_parser.parse_measurements``). A reader turns it
    #: into each entry's ``printed_once`` and never passes it on.
    op_solves: NotRequired[int]


def measurement_failed(table: Mapping[str, Any], name: str, step: int | None = None) -> bool:
    """Whether LTspice printed the measurement ``name`` of a log's measurement
    ``table`` (:class:`MeasurementsOutput`) as failed: at ``step`` (from 0),
    or with no step at every step it was taken.

    The one reading of the log decoder's answer. A name ``failed_measurements``
    lists failed at the steps its entry's ``failed_steps`` gives, where its
    stepped table printed ``failed``; without them, LTspice printed it
    ``FAIL'ed`` as a whole and it failed at every step.
    """
    if name not in (table.get("failed_measurements") or ()):
        return False
    entry = (table.get("measurements") or {}).get(name)
    if not isinstance(entry, Mapping) or entry.get("failed_steps") is None:
        return True
    steps = entry["failed_steps"]
    if step is not None:
        return step in steps
    return set(range(len(entry.get("values") or ()))) <= set(steps)


def result_unreadable(entry: Mapping[str, Any]) -> Any:
    """Why an answered measurement entry's result could not be read, or None.

    An entry's ``unreadable`` says its ``values`` were printed as other than a
    number. That is its result unless ``answer`` names ``at``: a WHEN with no
    FIND printed its threshold there, the level it searched for, and its
    result is the crossing, which reads. An entry whose answer is not known
    is named by ``answer_unknown`` alone, so each null has one reason."""
    if entry.get("answer") == "at" or "answer_unknown" in entry:
        return None
    return entry.get("unreadable")


def result_numbers(entry: Mapping[str, Any]) -> list[float | None]:
    """The results of an answered measurement entry
    (``log_parser.answered_measurements``), one per step: the numbers of the
    field its ``answer`` names (``at`` for a WHEN with no FIND printed on its
    own line, else ``values``), and nulls for an entry that names none
    (``answer_unknown``). The one answer to "which numbers are this
    measurement's results", which the statistics read."""
    values = list(entry.get("values", []))
    field = entry.get("answer")
    if field == "value":
        return values
    if field == "at":
        at = entry.get("at")
        return list(at) if isinstance(at, list) else [at] * len(values)
    return [None] * len(values)


class NoNumber(NamedTuple):
    """One reason the log decoder gives for a step of a measurement holding
    no number. ``field`` is the name a measurements row gives the reason
    under beside its statistics (``metrics.measurement_rows``), and the name
    the statistics count such steps under
    (``signal_analysis.compute_measurement_stats``); ``holds`` says whether
    it is the reason at a step, from 0, given the log's answered measurement
    table, the measurement's name and its entry; ``counted`` is the sentence
    the statistics' schema says a count of such steps means."""

    field: str
    holds: Callable[[Mapping[str, Any], str, Mapping[str, Any], int], bool]
    counted: str


def _unreadable_at(
    table: Mapping[str, Any], name: str, entry: Mapping[str, Any], step: int
) -> bool:
    reason = result_unreadable(entry)
    return reason is not None and step in reason.get("steps", (step,))


#: Why a step of a measurement has no number, as the log decoder decides it
#: (``log_parser.parse_measurements`` and ``log_parser.answered_measurements``),
#: in the order they are asked; the first that holds is the step's reason. The
#: one list: the row's reason fields and the statistics' counts are both read
#: from it, so a reason added here reaches both. ``printed_once`` is not one:
#: a value printed once for a run of several steps is a number.
NO_NUMBER_REASONS: tuple[NoNumber, ...] = (
    # The simulator printed it failed: FAIL'ed, or 'failed' in a table's row.
    NoNumber(
        "failed_measurements",
        lambda table, name, _entry, step: measurement_failed(table, name, step),
        "Steps the simulator printed failed: FAIL'ed, or 'failed' in a stepped table's row.",
    ),
    # Which printed field holds the result is not known: no step has a number.
    NoNumber(
        "answer_unknown",
        lambda _table, _name, entry, _step: "answer_unknown" in entry,
        "Steps with no number because which printed field holds the result is not known.",
    ),
    # The log printed something other than a finite number for the result.
    NoNumber(
        "unreadable",
        _unreadable_at,
        "Steps where the log printed something other than a finite number for the result.",
    ),
    # What the log printed is not established as the result (XVII's 0).
    NoNumber(
        "not_established",
        lambda _table, _name, entry, step: (
            step in entry.get("not_established", {}).get("steps", ())
        ),
        "Steps whose printed value is not established as the result, such as a 0 LTspice "
        "XVII prints for a failed step: each may be a failure or a real 0, so "
        "failure_count is a lower bound while this count is present.",
    ),
)

#: The reason the simulator said the measurement failed, which alone is
#: counted as a failure, wherever it stands in the list.
FAILED = "failed_measurements"
assert FAILED in {reason.field for reason in NO_NUMBER_REASONS}


def no_number_reasons(table: Mapping[str, Any], name: str) -> list[str | None]:
    """Why each step, from 0, of the measurement ``name`` of a log's answered
    measurement ``table`` holds no number: the ``field`` of the first of
    :data:`NO_NUMBER_REASONS` that holds there, or None where none does. A
    reason is read only where the step has no number: an entry's statement
    may cover steps that hold one (an ``unreadable`` that names no steps
    covers every step), so a caller pairs the reasons with the entry's
    :func:`result_numbers`. The one answer to "why has this step
    of a measurement no number", which the statistics ask
    (``metrics.measurement_rows``)."""
    entry = (table.get("measurements") or {}).get(name)
    if not isinstance(entry, Mapping):
        return []
    return [
        next(
            (
                reason.field
                for reason in NO_NUMBER_REASONS
                if reason.holds(table, name, entry, step)
            ),
            None,
        )
        for step in range(len(entry.get("values") or ()))
    ]


#: Why a run's log says nothing of its measurements that can be trusted, by
#: the reason ``services.measurements_unread`` gives, as every reader that
#: says so words it: the run row (``measurements_coverage``), the ``summary``
#: recipe, the ``measurements`` recipe and the Python API's ``measurements``.
MEASUREMENTS_UNREAD: dict[str, str] = {
    "simulator_unsupported": (
        "the server reads .meas results only from LTspice and ngspice logs, and does "
        "not read this simulator's measure output"
    ),
    "log_unread": (
        "the run's log was not captured, or its measurements section could not be decoded"
    ),
    "log_of_another_run": (
        # Why it is another run's is said beside this, by the one wording
        # (``LogPairing.other_run_facts``): the names can differ or agree.
        "the log beside the results file is another run's, so nothing is read from it"
    ),
}

#: The error type of every section of a log that is another run's
#: (``log_pairing.pair_log``): nothing in it is the raw's.
LOG_OF_ANOTHER_RUN = "LogOfAnotherRun"


def measurements_printed(table: Mapping[str, Any]) -> bool:
    """Whether a log's answered measurement ``table`` holds at least one
    measurement: the one answer to "does the ``measurements`` recipe read
    this run's log". The recipe refuses a log whose table holds none
    (``metrics.aggregate_log_measurements``), and a reply names the route to
    the recipe only where it answers (``receipts._recovery_routes``,
    ``result_observations.measurements_failed_in_every_run``). LTspice 26
    prints no measurement on ``deck/save_omits_meas``, where XVII prints the
    failed one (recorded)."""
    return bool(table.get("measurements"))


def run_measurement_facts(
    table: Mapping[str, Any], requested: Sequence[str] | None
) -> dict[str, Any]:
    """What one run's measurement ``table`` (the log's, answered by
    ``log_parser.answered_measurements`` where it was) says the run did not
    give of the ``.meas`` its deck requests (``requested``, from
    ``result_observations.parse_requested_outputs``; None where the deck was
    not read), as a run keeps it.

    ``failed``: the names LTspice printed as failed (:func:`measurement_failed`),
    in the order the log printed them. ``failed_steps``: for a name that
    failed at some steps of a stepped run only, those steps from 0.
    ``not_established``: for a name whose printed value is not established as
    its result at some steps (XVII prints 0 for a failed step), those steps.
    ``not_printed``: each requested name the log printed nothing for, not
    even a failure (LTspice 26 on ``deck/save_omits_meas``; ngspice skips a
    top-level ``.meas`` in batch mode). Each only when it names something, so
    facts without them say every requested ``.meas`` was given. ``requested``
    is kept whenever the deck's own text requests a ``.meas``: for
    :func:`given_no_value`'s callers to say whether a failure is every one
    the deck requests, and for a receipt to say the deck has ``.meas`` cards
    without reading it again. ``printed`` is :func:`measurements_printed`,
    always kept, so a record written before it was kept says that is not
    known."""
    facts: dict[str, Any] = {"printed": measurements_printed(table)}
    failed = list(table.get("failed_measurements") or ())
    entries = table.get("measurements") or {}
    if failed:
        facts["failed"] = failed
        partly = {
            name: list(entries[name]["failed_steps"])
            for name in failed
            if not measurement_failed(table, name)
        }
        if partly:
            facts["failed_steps"] = partly
    unestablished = {
        name: list(entry["not_established"]["steps"])
        for name, entry in entries.items()
        if isinstance(entry, Mapping) and entry.get("not_established")
    }
    if unestablished:
        facts["not_established"] = unestablished
    printed = list(entries)
    missing = [name for name in requested or () if measurement_named(name, printed) is None]
    if missing:
        facts["not_printed"] = missing
    if requested:
        facts["requested"] = list(requested)
    return facts


def given_no_value(facts: Mapping[str, Any]) -> list[str]:
    """The names a run's :func:`run_measurement_facts` say it gave no value
    for at any step: printed failed at every step, or not printed at all."""
    partly = facts.get("failed_steps") or {}
    return [
        *(name for name in facts.get("failed") or () if name not in partly),
        *(facts.get("not_printed") or ()),
    ]
