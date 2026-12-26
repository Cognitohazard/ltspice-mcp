"""The way on from every reply: one table of pointers, and how each code goes on.

A reply that ends a path names the way on: a refused argument, a raised error,
a failure in an envelope, a finding, a coverage observation, an empty answer.
This module holds the two tables that say how.

:data:`POINTERS` holds every sentence a reply says to point the caller on,
with the scope it is said once in (:class:`Pointer`): a ``reply`` pointer is
part of the reply's facts and always sent; a ``job`` pointer is a standing
note about one job; a ``session`` pointer holds no fact of the reply, so it is
one note across jobs and sheets. Answer code renders a pointer with
:func:`say`, which also records the use for the presenter: on MCP a job or
session pointer the session was already sent in full goes out in its short
form or not at all (``lib/said_once.py``); the Python API's automatic mode
gets every pointer in full. A pointer that names a route is said only where
the function the route itself uses to refuse says yes.

:data:`WAY_ON` classifies every code a reply can carry (every error,
failure and observation code, every lint rule id and every sheet rule id)
by how its reply goes on (:class:`Way`). ``tests/test_pointers_ways_on.py``
holds the table to the codes the package emits, and the reply check holds
every reply of the suite to it.

The call that reads a page of a cut reply is written by
``lib/continuation.page_call``; its wording stays there, and the
``page_call`` pointer here references it.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final, Literal

from ltspice_mcp.lib import lint_rules, sheet_findings
from ltspice_mcp.lib.continuation import (
    PAGE_CALL,
    Unfilled,
    call_again_with,
    cancel_call,
    inspect_call,
    mcp_call,
    python_call,
)
from ltspice_mcp.lib.log_pairing import LogPairing
from ltspice_mcp.lib.sheet import SYMBOLS_CALL

#: The scope a session pointer is remembered under, in place of a job id.
SESSION: Final = "session"

Scope = Literal["reply", "job", "session"]


def _no_calls(**_facts: Any) -> tuple[str, ...]:
    return ()


@dataclass(frozen=True)
class Pointer:
    """One sentence that points a caller on.

    ``text`` renders the full sentence from the reply's facts; ``short`` is
    what a repeat sends once the session was sent it in full, rendered from
    the same facts when it is a function, and None leaves it out; ``calls``
    gives every call the sentence writes, which the tests validate and
    follow. A session pointer's text holds no fact of the reply, only facts
    of the session: a call that needs one writes a placeholder (``<the job's
    id>``).
    """

    code: str
    scope: Scope
    text: Callable[..., str]
    short: str | Callable[..., str] | None = None
    calls: Callable[..., tuple[str, ...]] = _no_calls


def _measurements_call(job_id: str) -> str:
    """The call that reads every ``.meas`` value of a job's runs."""
    return mcp_call(
        "analyze_results",
        {"sources": [{"job_id": job_id}], "recipes": [{"key": "meas", "metric": "measurements"}]},
    )


def _measurements_route(job_id: str, **_facts: Any) -> str:
    return (
        "A run row names a .meas that gave no value (failed_measurements, "
        "measurements_not_established, measurements_not_printed); read every value "
        f"with {_measurements_call(job_id)}, or api.analyze_results in Python."
    )


def _measurements_cards_route(job_id: str, **_facts: Any) -> str:
    return (
        f"The deck has .meas cards; read their values with {_measurements_call(job_id)}, "
        "or api.analyze_results in Python."
    )


def _status_call(job_id: str) -> str:
    """The call that reads a job's status, cases and failures."""
    return mcp_call("jobs", {"action": "status", "job_id": job_id})


#: The status call as a session pointer writes it: the job is the reply's.
_STATUS_CALL_ANY_JOB = 'jobs(action="status", job_id=<the job\'s id>)'

#: The reference entry of a rule, which gives its remedy again.
_RULE_REFERENCE_CALL = mcp_call(
    "inspect", {"queries": [{"kind": "reference", "query": Unfilled("the rule's id")}]}
)

#: The guide's core, as the reminder names it.
_GUIDE_CALL = mcp_call("inspect", {"queries": [{"kind": "guide"}]})

#: The token a cancel call names where it writes no reply's own.
_RECEIPT_TOKEN = Unfilled("the receipt's control_token")

#: The code a rule's remedy is said by: this prefix, then the rule's id.
REMEDY_PREFIX: Final = "remedy:"


def _rule_remedies() -> dict[str, str]:
    """Every rule's remedy, by rule id: the lint rules', then the sheet rules'."""
    found: dict[str, str] = {}
    for rule in lint_rules.RULES:
        if rule.remedy is not None:
            found[rule.rule_id] = rule.remedy
    for rule_id, rule in sheet_findings.RULES.items():
        if rule.remedy is not None:
            found[rule_id] = rule.remedy
    return found


_RULE_REMEDIES: Final = _rule_remedies()

#: Every call a remedy writes; ``tests/test_pointers_followed.py`` holds each
#: remedy's text to the calls listed here, and follows each.
_REMEDY_CALLS: Final = (SYMBOLS_CALL,)


def _remedy_pointer(rule_id: str, remedy: str) -> Pointer:
    """A rule's remedy as a hint says it: the rule's id, then its text. It
    holds no fact of a reply, so it is one note for the session."""
    sentence = f"{rule_id}: {remedy}"
    calls = tuple(call for call in _REMEDY_CALLS if call in remedy)
    return Pointer(
        f"{REMEDY_PREFIX}{rule_id}",
        "session",
        lambda **_: sentence,
        calls=lambda **_: calls,
    )


def _run_on(simulator: str, build: str | None, mode: str | None, *, short: bool) -> str:
    """The run a preflight reads a deck as: its simulator, the build when
    known, and ngspice's mode."""
    named = f"{simulator} {build}" if build else simulator
    if not mode:
        return named
    return f"{named} ({mode})" if short else f"{named} (mode {mode})"


#: The simulator a preflight names when the caller gives none: a session
#: fact, never one of the reply.
_THE_RUN_SIMULATOR: Final = "the session's simulator"


def _preflight_coverage(
    simulator: str = _THE_RUN_SIMULATOR,
    build: str | None = None,
    mode: str | None = None,
    **_facts: Any,
) -> str:
    return (
        f"preflight read each deck as a run on {_run_on(simulator, build, mode, short=False)} "
        'with no `execution` reads it: lint "block", no suppress, allow_live_includes '
        "false. An error finding stops such a run (a lint rule skips the circuit as "
        'lint_blocked, which lint "warn" runs; a staging refusal fails it whatever lint '
        "is); a warning is reported and the run goes on. Not read: the request's "
        "variations, case decks and options, other simulators' rules, and what only the "
        "simulator finds when it runs."
    )


def _preflight_coverage_short(
    simulator: str = _THE_RUN_SIMULATOR,
    build: str | None = None,
    mode: str | None = None,
    **_facts: Any,
) -> str:
    return f"preflight: as a run on {_run_on(simulator, build, mode, short=True)} with defaults."


def _dialect_call(path: str | Unfilled) -> str:
    """The read of a result file by path with the simulator that wrote it named."""
    return inspect_call("results", path=path, dialect=Unfilled("the simulator that wrote it"))


#: The path of a result file, where a reply has none to name.
_THE_PATH: Final = Unfilled("the path")


def _dialect_not_named(path: str | Unfilled = _THE_PATH, **_facts: Any) -> str:
    return (
        "The file's header does not name the simulator that wrote it: name it with "
        f"`dialect`, as in {_dialect_call(path)}; an analyze_results source and "
        "plot_waveform take `dialect` the same way."
    )


def _results_log_missing(plot_chosen: bool = False, **_facts: Any) -> str:
    """The way on where no log is at the name a results file's log is read
    under. A copy, not a move: the path the caller named may be the log."""
    alone = ", without plot_index" if plot_chosen else ""
    return (
        "A path that does not end in .log or .fail is read as a results file, with "
        "the log of its run: put a copy of the run's log at that name, or give the log "
        f"by a path that ends in .log or .fail{alone}."
    )


def _run_end_call(path: str | Unfilled, job_id: str | None = None) -> str:
    """The read of a result file by path, or of a job's by its id, that says
    whether its run ended, from its log where its results cannot be read, and
    what the log says."""
    source = {"path": path} if job_id is None else {"job_id": job_id}
    return mcp_call(
        "analyze_results",
        {"sources": [source], "recipes": [{"key": "summary", "metric": "summary"}]},
    )


def _count_not_written(path: str | Unfilled = _THE_PATH, **_facts: Any) -> str:
    return (
        "analyze_results with this path says whether its files show the run ended: "
        f"{_run_end_call(path)}."
    )


def _failed_run_points_call(
    path: str | Unfilled, dialect: str | None = None, plot_index: int = 0
) -> str:
    """The read by its path of the points a failed run left, which also says
    how the run ended. ``dialect`` is given because ngspice before 44 does not
    name itself in the file."""
    named = {"dialect": dialect} if dialect is not None else {}
    later = {"plot_index": plot_index} if plot_index else {}
    return inspect_call("results", path=path, **named, **later)


def _recoverable_refused(simulator: str | None) -> bool:
    """Whether this server refuses a recoverable run of the job's simulator
    (its recorded class name) on this platform."""
    from ltspice_mcp.lib.experiment_inputs import startup_refusal

    return simulator is not None and startup_refusal(simulator) is not None


def _not_recoverable(simulator: str | None = None, **_facts: Any) -> str:
    """A resume of a job not submitted as recoverable: the submission that
    makes one, where this server runs a recoverable job of its simulator."""
    if _recoverable_refused(simulator):
        return (
            "The job was not submitted as recoverable, so it has nothing to resume, and "
            "this server cannot run a recoverable experiment with its simulator on this "
            "platform."
        )
    return (
        "The job was not submitted as recoverable, so it has nothing to resume. "
        "To run its cases in a job that can be resumed, send its request again "
        f"with a new request_id and `recoverable` set: {_RECOVERABLE_CALL}."
    )


#: What each flag of a resume retries, by flag.
_RETRIED_BY: Final = {"retry_failed": "failed", "retry_cancelled": "cancelled"}


def _resume_call(job_id: str | Unfilled, flags: Iterable[str], control_token: bool) -> str:
    """The resume of ``job_id`` again with ``flags`` set, under a new request id."""
    arguments: dict[str, Any] = {
        "action": "resume",
        "job_id": job_id,
        "resume_request_id": Unfilled("a new resume_request_id"),
    }
    if control_token:
        arguments["control_token"] = Unfilled("the job's control_token")
    return mcp_call("jobs", {**arguments, **dict.fromkeys(flags, True)})


def _resume_retry(
    job_id: str, flags: tuple[str, ...] = ("retry_failed",), control_token: bool = False, **_: Any
) -> str:
    cases = " and ".join(_RETRIED_BY[flag] for flag in flags)
    return (
        f"No case was run again: a resume runs {cases} cases only when asked "
        f"({' and '.join(flags)}); {_resume_call(job_id, flags, control_token)} runs them."
    )


#: The submission again, recoverable: a new request id, since the flag is
#: part of what a request id names.
_RECOVERABLE_CALL: Final = call_again_with(
    "run_experiments",
    {"request_id": Unfilled("a new request_id"), "execution": {"recoverable": True}},
)


#: The job a pointer said with no fact of a reply names.
_THE_JOB: Final = Unfilled("the job's id")

#: The submission again under a new request id, which runs every circuit of
#: the caller's request again.
_RESUBMIT_CALL: Final = call_again_with(
    "run_experiments", {"request_id": Unfilled("a new request_id")}
)


def _server_restarted(
    job_id: str | Unfilled = _THE_JOB,
    recoverable: bool = False,
    simulator: str | None = None,
    **_: Any,
) -> str:
    """The way on from cases the stopped process left unfinished, which
    depends on the job: a resume runs them only for a recoverable job, and
    only where this server runs a recoverable job of its simulator."""
    stopped = "The process running the job stopped before every case finished (server_restarted)"
    if not recoverable:
        return (
            f"{stopped}; the job was not submitted as recoverable, so a resume refuses it. "
            f"Run those cases by submitting the circuits again with a new request_id: "
            f"{_RESUBMIT_CALL}."
        )
    if _recoverable_refused(simulator):
        return (
            f"{stopped}; this server cannot run a recoverable experiment with the job's "
            "simulator on this platform, so it cannot resume the job here."
        )
    return f"{stopped}; a resume runs those cases again: {_resume_call(job_id, (), True)}."


def _server_restarted_calls(
    job_id: str | Unfilled = _THE_JOB,
    recoverable: bool = False,
    simulator: str | None = None,
    **_: Any,
) -> tuple[str, ...]:
    if not recoverable:
        return (_RESUBMIT_CALL,)
    if _recoverable_refused(simulator):
        return ()
    return (_resume_call(job_id, (), True),)


#: The ratio a chart pointer names where a reply has none.
_A_RATIO: Final = "V(out)/V(in)"


def _python_form(numerator: str | None, denominator: str, negated: bool) -> str:
    """A form ``A/B`` or ``1/A`` as Python reads it from a loaded result
    ``r`` (``RawResult.trace``, which reads one trace or a node pair)."""
    top = "1" if numerator is None else f"r.trace({numerator!r})"
    return f"{'-' if negated else ''}{top} / r.trace({denominator!r})"


#: The keys of a charted source (``tools/analysis.source_asked``) that both
#: ``analyze_results``' source and ``api.load_raw`` take as they are.
_SOURCE_EXTRAS: Final = ("plot_index", "other_raw", "dialect")


def _analyze_source(source: Mapping[str, Any]) -> dict[str, Any]:
    """A charted source as an ``analyze_results`` source names it."""
    if "path" in source:
        named: dict[str, Any] = {"path": source["path"]}
    elif "case_id" in source:
        named = {"job_id": source["job_id"], "runs": {"case_ids": [source["case_id"]]}}
    else:
        named = {"job_id": source["job_id"], "runs": [source.get("run_index", 0)]}
    return named | {key: source[key] for key in _SOURCE_EXTRAS if key in source}


def _load_raw_call(source: Mapping[str, Any]) -> str:
    """A charted source as ``api.load_raw`` reads it."""
    said = [repr(source["path"])] if "path" in source else []
    said += [
        f"{key}={source[key]!r}"
        for key in ("job_id", "case_id", "run_index", *_SOURCE_EXTRAS)
        if key in source
    ]
    return f"api.load_raw({', '.join(said)})"


def _source_named(source: Mapping[str, Any]) -> str:
    """A charted source in words: its file, or its case or run of its job."""
    if "path" in source:
        return repr(source["path"])
    if "case_id" in source:
        return f"case {source['case_id']!r} of job {source['job_id']!r}"
    return f"run {source.get('run_index', 0)} of job {source['job_id']!r}"


def _tone_call(signal: str, source: Mapping[str, Any]) -> str:
    """The tone recipe at one frequency of the source a chart drew, which
    reads a ratio of a transient result's traces."""
    return mcp_call(
        "analyze_results",
        {
            "sources": [_analyze_source(source)],
            "recipes": [
                {
                    "key": "ratio",
                    "metric": "tone",
                    "signal": signal,
                    "frequency_hz": Unfilled("a frequency in Hz"),
                }
            ],
        },
    )


#: The source a chart pointer names where a reply has none.
_A_SOURCE: Final = {"path": "tran.raw"}


def _chart_ratio_off_ac(
    signal: str = _A_RATIO,
    numerator: str | None = "V(out)",
    denominator: str = "V(in)",
    negated: bool = False,
    analysis: str = "transient",
    source: Mapping[str, Any] | None = _A_SOURCE,
    **_: Any,
) -> str:
    """A chart refuses a ratio on a result that is not AC or FRA: the tone
    recipe reads it at one frequency of a transient result, and Python
    divides the samples of any result. Each call names the source charted;
    with none known, none is written."""
    form = _python_form(numerator, denominator, negated)
    said = (
        f"{signal!r} is a ratio, which a chart draws on an AC or FRA result; this is a "
        f"{analysis} result"
    )
    if source is None:
        return f"{said}. In Python, divide the samples of the loaded result r: {form}"
    said += f" ({_source_named(source)})."
    if analysis == "transient":
        said += f" The tone recipe reads the ratio at one frequency: {_tone_call(signal, source)}."
    return f"{said} In Python, divide the samples: r = {_load_raw_call(source)}; {form}"


def _chart_ratio_calls(
    signal: str = _A_RATIO,
    analysis: str = "transient",
    source: Mapping[str, Any] | None = _A_SOURCE,
    **_: Any,
) -> tuple[str, ...]:
    if source is None or analysis != "transient":
        return ()
    return (_tone_call(signal, source),)


def _drawn_as(signals: list[str], panels: list[list[str]] | None) -> dict[str, Any]:
    """What a chart draws, named as the call named it: ``panels`` where it
    used them, else ``signals``."""
    return {"signals": signals} if panels is None else {"panels": panels}


def _densities_call(
    operands: tuple[str, ...],
    panels: list[list[str]] | None = None,
    signals: list[str] | None = None,
) -> str:
    """The chart of the densities; a request that gave ``panels`` and
    ``signals`` both gets both (``signals`` then the ones it keeps)."""
    drawn = _drawn_as(list(operands), panels)
    if panels is not None and signals is not None:
        drawn = {"signals": signals, **drawn}
    return call_again_with("plot_waveform", drawn)


def _window_call() -> str:
    """The chart again over a window that leaves a ratio's null out."""
    return call_again_with("plot_waveform", {"t_start": Unfilled("a frequency above the null")})


def _form_in_ltspice_call() -> str:
    return call_again_with("plot_waveform", {"in_ltspice": False})


def _mark_on_operand_call(
    signals: list[str], marks: list[dict[str, Any]], panels: list[list[str]] | None = None
) -> str:
    return call_again_with("plot_waveform", {**_drawn_as(signals, panels), "marks": marks})


#: The mark a pointer names where a reply has none.
_A_MARK: Final = {"key": "tr", "metric": "transient_response", "signal": "V(out)", "mode": "step"}


#: The arguments of a read of a block left out where a reply has none.
_A_BLOCKS_READ: Final = {
    "sources": [{"path": "tran.raw"}],
    "recipes": [{"key": "s", "metric": "summary"}],
    "include": {"fields": ["value.fourier"]},
}


def _blocks_left_out(
    arguments: Mapping[str, Any] = _A_BLOCKS_READ, first: bool = False, **_facts: Any
) -> str:
    """The way on from rows that name blocks they left out. ``first`` where
    the call reads one recipe of one source, the whole being too long."""
    named = " of the first such row (read the others the same way)" if first else ""
    call = mcp_call("analyze_results", arguments)
    # A true is spelled True in Python: only then is the call written twice.
    in_python = python_call("analyze_results", arguments)
    if in_python.endswith(f".{call}"):
        return f"The blocks_left_out{named}: {call}, or api.analyze_results in Python."
    return f"The blocks_left_out{named}: {call} (Python: {in_python})."


#: The route to the measurements recipe once this session was sent it in full.
_SHORT_MEASUREMENTS_ROUTE: Final = (
    "The measurements recipe over this job reads every .meas value (said before)."
)

POINTERS: Final[Mapping[str, Pointer]] = {
    pointer.code: pointer
    for pointer in (
        # A run row names a .meas that gave no value, and the log of at least
        # one run printed a measurement, so the recipe reads it
        # (log_types.measurements_printed).
        Pointer(
            "measurements_route",
            "job",
            _measurements_route,
            short=_SHORT_MEASUREMENTS_ROUTE,
            calls=lambda job_id, **_: (_measurements_call(job_id),),
        ),
        # The deck has .meas cards, no row names one that gave no value, and
        # the recipe reads the log.
        Pointer(
            "measurements_cards_route",
            "job",
            _measurements_cards_route,
            short=_SHORT_MEASUREMENTS_ROUTE,
            calls=lambda job_id, **_: (_measurements_call(job_id),),
        ),
        # No run's log printed a measurement, so the recipe has nothing to
        # read: the simulator's own message is the way on.
        Pointer(
            "measurements_not_printed",
            "job",
            lambda **_: (
                "Run rows name a .meas the log printed nothing for "
                "(measurements_not_printed); each row's diagnostics give the "
                "simulator's message."
            ),
        ),
        # The last sentence of meas_failed_in_every_run, where the recipe
        # reads the runs' logs.
        Pointer(
            "measurements_recipe_reads",
            "reply",
            lambda **_: "The measurements recipe reads each run's values.",
        ),
        # Its last sentence where no run's log printed a measurement.
        Pointer(
            "measurements_diagnostics",
            "reply",
            lambda **_: "Each run's diagnostics give the simulator's message.",
        ),
        # A terminal receipt with failures: what it holds to inspect, lint
        # findings only where it has some.
        Pointer(
            "failures_route",
            "reply",
            lambda lint, **_: (
                "Inspect failures and lint findings before retrying omitted cases."
                if lint
                else "Inspect failures before retrying omitted cases."
            ),
        ),
        # The last sentence of first_step_read.
        Pointer(
            "first_step_read_route",
            "reply",
            lambda **_: "Name one with step, or set all_steps, to read the others.",
        ),
        # A results file read by its path is a job's case's, whose run did not
        # produce it: the job's own read says how the case ended.
        Pointer(
            "job_case_status",
            "reply",
            lambda job_id, **_: f"The job's own read says how it ended: {_status_call(job_id)}.",
            calls=lambda job_id, **_: (_status_call(job_id),),
        ),
        # What a reply that shortened a standing note says once per session.
        Pointer(
            "notes_said_before",
            "session",
            lambda **_: (
                "Standing notes sent in full earlier in this session are sent by "
                "code (said_before), shortened or left out; "
                f"for a job, {_STATUS_CALL_ANY_JOB} sends every note in full, and "
                f"{_RULE_REFERENCE_CALL} gives a rule's remedy again."
            ),
            calls=lambda **_: (_STATUS_CALL_ANY_JOB, _RULE_REFERENCE_CALL),
        ),
        # The first reply of a session that states a fact of every run row
        # once: a reader of one row reads it beside the rows.
        Pointer(
            "rows_state_every_row",
            "session",
            lambda **_: (
                "A field stated under runs.every_row holds that value on every row of "
                "the job and is left out of the rows."
            ),
        ),
        # The first reply of a server no guide read has reached.
        Pointer(
            "guide_reminder",
            "session",
            lambda **_: (
                "This server has not been asked for the guide since it started. If you "
                f"have not read it, read its core first: {_GUIDE_CALL}, or api.guide() "
                "in Python. Its index names the section for this task."
            ),
            calls=lambda **_: (_GUIDE_CALL,),
        ),
        # A result file whose header names no simulator, read by path or by
        # job: every route that reads it takes ``dialect``.
        Pointer(
            "dialect_not_named",
            "reply",
            _dialect_not_named,
            calls=lambda path=_THE_PATH, **_: (_dialect_call(path),),
        ),
        # A results file read by its path for what its run's log holds, with no
        # log at the name looked for, which the refusal names before this
        # (``services._absent_log_detail``).
        Pointer("results_log_missing", "reply", _results_log_missing),
        # A log that is another run's than the raw beside it. The worker that
        # decodes the log writes the same sentence into its sections, so the
        # pairing holds the wording.
        Pointer(
            "log_read_anyway",
            "reply",
            lambda plot_chosen=False, **_: LogPairing.read_anyway(plot_chosen=plot_chosen),
        ),
        # A results file whose plot declares no point and holds bytes after
        # its header (``raw_header.RawCountNotWrittenError``), read by path or
        # by job: its log, read by its path, says whether its run ended.
        Pointer(
            "raw_count_not_written",
            "reply",
            _count_not_written,
            calls=lambda path=_THE_PATH, **_: (_run_end_call(path),),
        ),
        # What a run that failed left (``run_end.RunLeft``), said by its failure.
        Pointer(
            "failed_run_points",
            "reply",
            lambda path=_THE_PATH, dialect=None, plot_index=0, **_: (
                "Read them, with how the run ended: "
                f"{_failed_run_points_call(path, dialect, plot_index)}."
            ),
            calls=lambda path=_THE_PATH, dialect=None, plot_index=0, **_: (
                _failed_run_points_call(path, dialect, plot_index),
            ),
        ),
        Pointer(
            "failed_run_log",
            "reply",
            lambda path=_THE_PATH, **_: f"Read what the log says: {_run_end_call(path)}.",
            calls=lambda path=_THE_PATH, **_: (_run_end_call(path),),
        ),
        # The values of a DC sweep its results hold no point at
        # (``result_observations.sweep_values_missing``).
        Pointer(
            "sweep_values_log",
            "reply",
            lambda path=_THE_PATH, job_id=None, **_: (
                f"What the log says of them: {_run_end_call(path, job_id)}."
            ),
            calls=lambda path=_THE_PATH, job_id=None, **_: (_run_end_call(path, job_id),),
        ),
        # A resume that ran nothing because cases were left out by default
        # (``experiment_resume.retries_left_out``).
        Pointer(
            "resume_retry",
            "reply",
            _resume_retry,
            calls=lambda job_id, flags=("retry_failed",), control_token=False, **_: (
                _resume_call(job_id, flags, control_token),
            ),
        ),
        # A resume that ran nothing, and no flag would run anything.
        Pointer(
            "resume_nothing_to_run",
            "reply",
            lambda **_: (
                "No case was run again, and none would be with retry_failed or "
                "retry_cancelled: every case named produced results or cannot be run again."
            ),
        ),
        # The refusal of a resume of a job that was not submitted as recoverable.
        Pointer(
            "not_recoverable",
            "reply",
            _not_recoverable,
            calls=lambda simulator=None, **_: (
                () if _recoverable_refused(simulator) else (_RECOVERABLE_CALL,)
            ),
        ),
        # A job whose stopped process left cases unfinished: submit again, or
        # resume where the job is recoverable and this server runs it.
        Pointer(
            "server_restarted",
            "reply",
            _server_restarted,
            calls=_server_restarted_calls,
        ),
        # What verify_circuit's preflight check read a deck as: a run with no
        # execution on the session's simulator, and what that leaves out. Its
        # facts are the session's, so it is said once per session while they
        # hold; the short form keeps the simulator and mode the answer rests on.
        Pointer(
            "preflight_coverage",
            "session",
            _preflight_coverage,
            short=_preflight_coverage_short,
        ),
        # A chart of a ratio of a result that is not AC or FRA
        # (tools/analysis.chart_signal).
        Pointer(
            "chart_ratio_off_ac",
            "reply",
            _chart_ratio_off_ac,
            calls=_chart_ratio_calls,
        ),
        # A chart of a form of noise densities (tools/analysis.chart_signal).
        Pointer(
            "chart_noise_form",
            "reply",
            lambda signal="-V(onoise)", operands=("V(onoise)",), panels=None, signals=None, **_: (
                f"{signal!r} is a form of noise results, whose traces are spectral "
                "densities; a chart draws a form on an AC or FRA result. Draw the "
                f"densities as they are: {_densities_call(tuple(operands), panels, signals)}."
            ),
            calls=lambda operands=("V(onoise)",), panels=None, signals=None, **_: (
                _densities_call(tuple(operands), panels, signals),
            ),
        ),
        # A chart of a ratio whose denominator is ~0 where it is drawn
        # (services.singular_ratio, from tools/analysis.extract_cases).
        Pointer(
            "chart_singular_ratio",
            "reply",
            lambda **_: (
                "Draw it over a window that leaves the null out, with t_start or t_end: "
                f"{_window_call()}, or pick a denominator that does not cross zero."
            ),
            calls=lambda **_: (_window_call(),),
        ),
        # in_ltspice with a form drawn (tools/analysis.handle_plot_waveform).
        Pointer(
            "chart_form_in_ltspice",
            "reply",
            lambda signals=("-gain_1",), **_: (
                f"LTspice's window is not recorded reading "
                f"{', '.join(map(repr, signals))} from a plot settings file, so in_ltspice "
                f"is refused with a form; the chart draws it: {_form_in_ltspice_call()}."
            ),
            calls=lambda **_: (_form_in_ltspice_call(),),
        ),
        # A mark whose recipe reads one trace or a node pair, on a form the
        # chart draws (tools/analysis._mark_readings).
        Pointer(
            "mark_on_operand",
            "reply",
            lambda key="tr", signal="-V(out)", metric="transient_response", operand="V(out)", signals=("-V(out)", "V(out)"), marks=(_A_MARK,), panels=None, **_: (
                f"marks: {key!r} reads {signal!r}; {metric} reads one trace or a node "
                f"pair. Mark {operand!r} and draw it: "
                f"{_mark_on_operand_call(list(signals), list(marks), panels)}."
            ),
            calls=lambda signals=("-V(out)", "V(out)"), marks=(_A_MARK,), panels=None, **_: (
                _mark_on_operand_call(list(signals), list(marks), panels),
            ),
        ),
        # Rows in their short form, some of whose value's blocks are not in
        # them (tools/analyze._lean_row names them on each row).
        Pointer(
            "blocks_left_out",
            "reply",
            _blocks_left_out,
            calls=lambda arguments=_A_BLOCKS_READ, **_: (mcp_call("analyze_results", arguments),),
        ),
        # The call that reads the rest of a cut reply (lib/continuation.py).
        Pointer(
            "page_call",
            "reply",
            lambda **_: PAGE_CALL,
            calls=lambda **_: (PAGE_CALL,),
        ),
        # A job that runs on with findings of its circuit checks: the call
        # that stops it, in the reply that carries the job's token.
        Pointer(
            "cancel_call",
            "reply",
            lambda job_id, control_token, **_: (
                "The run goes on with the findings in circuit_checks; "
                f"{cancel_call(job_id, control_token)} stops it."
            ),
            calls=lambda job_id, control_token=_RECEIPT_TOKEN, **_: (
                cancel_call(job_id, control_token),
            ),
        ),
        *(_remedy_pointer(rule_id, remedy) for rule_id, remedy in _RULE_REMEDIES.items()),
    )
}


def remedies(findings: Iterable[Mapping[str, Any]]) -> list[str]:
    """The remedy of each rule the findings name that has one, said once per
    rule, in the order of each rule's first finding.

    A finding names its rule by ``rule_id`` (a lint, check or sheet finding)
    or ``kind`` (a sheet finding of ``edit_schematic``); a lint rule spelled
    as ``verify_circuit`` writes it is read as its rule
    (``lint_rules.lint_rule_of``). The one writer of the remedies a reply's
    hint says: a rule's text set in its table reaches every reply that
    reports the rule.
    """
    said: list[str] = []
    seen: set[str] = set()
    for finding in findings:
        code = finding.get("rule_id") or finding.get("kind")
        if not isinstance(code, str):
            continue
        rule = code if code in _RULE_REMEDIES else lint_rules.lint_rule_of(code)  # noqa: TID251 - the one rule whose remedy it is
        if rule is None or rule not in _RULE_REMEDIES or rule in seen:
            continue
        seen.add(rule)
        said.append(say(f"{REMEDY_PREFIX}{rule}"))
    return said


@dataclass(frozen=True)
class PointerUse:
    """One pointer said in a call: its code, the scope it is remembered under
    (the job id, or :data:`SESSION`), its full sentence and its short form."""

    code: str
    key: str
    full: str
    short: str | None


_USES: contextvars.ContextVar[list[PointerUse] | None] = contextvars.ContextVar(
    "pointer_uses", default=None
)


@contextlib.contextmanager
def collecting() -> Iterator[list[PointerUse]]:
    """Record the pointers said inside, for the presenter of this call.

    Set by the one frame around a call: the tool call's registry wrapper and
    the Python API's automatic entry. A frame that opens inside another keeps
    the list already set. The list is appended to and never rebound, so a use
    made in a worker thread (``asyncio.to_thread`` copies the context) is
    seen.
    """
    uses = _USES.get()
    if uses is not None:
        yield uses
        return
    uses = []
    token = _USES.set(uses)
    try:
        yield uses
    finally:
        _USES.reset(token)


def uses() -> tuple[PointerUse, ...]:
    """The pointers said so far in this call; none outside a call's frame."""
    return tuple(_USES.get() or ())


def say(code: str, **facts: Any) -> str:
    """The full sentence of pointer ``code``, rendered from ``facts``.

    A job or session pointer said inside a call's frame is recorded for the
    presenter (:func:`collecting`); a job pointer takes the job's id as
    ``job_id``. Outside a frame the sentence is rendered and nothing is
    recorded.
    """
    pointer = POINTERS[code]
    full = pointer.text(**facts)
    recorded = _USES.get()
    if recorded is not None and pointer.scope != "reply":
        key = SESSION if pointer.scope == "session" else str(facts["job_id"])
        short = pointer.short(**facts) if callable(pointer.short) else pointer.short
        recorded.append(PointerUse(code, key, full, short))
    return full


class Way(Enum):
    """How the reply that carries a code goes on."""

    #: A pointer of :data:`POINTERS` says it; the entry names it.
    POINTER = "pointer"
    #: The text that carries the code names the way: it writes a call the
    #: tool takes, or names an argument of the tool or a field of the reply.
    OWN_MESSAGE = "own_message"
    #: The recovery hint of the error's family gives it
    #: (``errors.hint_for_type``).
    ERROR_HINT = "error_hint"
    #: A fact with nothing to do; the entry gives the reason.
    ENDS_NO_PATH = "ends_no_path"


def _pointer(code: str) -> tuple[Way, str]:
    return (Way.POINTER, code)


def _own(way: str) -> tuple[Way, str]:
    return (Way.OWN_MESSAGE, way)


def _hint(error_class: str) -> tuple[Way, str]:
    return (Way.ERROR_HINT, error_class)


def _ends(reason: str) -> tuple[Way, str]:
    return (Way.ENDS_NO_PATH, reason)


def _remedy(rule_id: str) -> tuple[Way, str]:
    return (Way.POINTER, f"{REMEDY_PREFIX}{rule_id}")


# Reasons shared by many codes that end no path.
_PROVENANCE = "Says where an input or a result came from; the answer stands as given."
_COVERAGE = "Says what the answer covers or how it was read; no argument changes it."
_RELAY = "Relays the simulator's own message, which is the fact reported."
_DESCRIPTION = "Describes the measured response: a fact of the circuit, not a fault to fix."
_SERVER_FAULT = (
    "A fault inside the server or its storage; the message is the report, and no "
    "argument changes it."
)
_LINEAGE = (
    "Recoverable execution refused on its own stored records, not on the request; "
    "no argument changes it."
)
_NOT_RECORDED = (
    "Says the behaviour has no recording, so it is reported as not known; nothing "
    "is known to be wrong."
)
_METHOD = "A value of a reply's method field, which names how corners were read; no condition."
# The sheet rules say what is drawn and where; none is a verdict on the sheet
# (``lib/sheet_findings.py``), so where the next step depends on what the
# sheet is meant to be, no remedy is written.
_DRAWING = (
    "Says how the sheet reads where it is drawn; how to lay it out is the designer's "
    "choice, and the netlist is the same either way."
)
_UNDONE = (
    "Says what is left connected to nothing; whether to connect it, and to what, "
    "depends on what the sheet is meant to be."
)
_INTENT = (
    "Says how LTspice reads what is drawn there; whether that is what the sheet is "
    "meant to say is the designer's to decide."
)

#: The frozen error vocabulary (``tests/test_error_codes.py``).
_ERRORS: Final[Mapping[str, tuple[Way, str]]] = {
    "ambiguous_target": _own("name the target as a .param, a reference or REF@model"),
    "analysis_deadline": _own("ask for the recipe in a call of its own, or raise the bound"),
    "analysis_failed": _own("run analyze_results on the job again"),
    "artifact_publish_failed": _ends(_SERVER_FAULT),
    "artifact_too_large": _own("ask for fewer signals or a narrower window"),
    "asc_export_unavailable": _own("export the sheet to a netlist and run that"),
    "asymptotic_reading": _ends(_METHOD),
    "attached_analysis_not_rendered": _hint("AttachedAnalysisNotRendered"),
    "batch_job_error": _own("correct the batch item the message names"),
    "budget_not_met": _ends(
        "Says the reply is over its target; each cut entry carries the call that reads the rest."
    ),
    "build_differs_from_last_job": _ends(_PROVENANCE),
    "cancel_failed": _own("ask for the job's status, then cancel again"),
    "cancel_not_authorized": _own("cancel with the control token the job returned"),
    "cancel_unavailable": _own("ask for the job's status, and cancel again if it still runs"),
    "cancelled": _ends("Says the work was cancelled, as asked."),
    "card_unreadable": _own("correct the card the message names"),
    "case_cap": _own("set max_cases to at least 1"),
    "case_cap_exceeded": _own("vary fewer values, or raise max_cases"),
    "case_id_required": _own("name one of the listed cases with case_id"),
    "case_not_found": _own("name a case of the job with case_id"),
    "case_not_produced": _own(
        "name a case that produced results; the job's status says how this one ended"
    ),
    "circuit_id_derived": _own("pass id on the circuit to choose its id"),
    "circuit_not_found": _own("pass the path of an existing circuit"),
    "circuits_empty": _own("pass at least one circuit"),
    "coarse_compressed_waveform": _own("run again with waveform compression off"),
    "commit_failed": _own("send the edit again"),
    "completeness_mismatch": _ends(_SERVER_FAULT),
    "compressed_transient": _own("run again with waveform compression off"),
    "constant_window": _ends(
        "The signal is constant in the window; the value given is the answer."
    ),
    "control_write_injected": _ends(
        "Says what the server added to the deck so the run writes results."
    ),
    "copy_failed": _own("place the results beside the sheet later, as the observation says"),
    "dangling_request_index_replaced": _ends(
        "Says the server repaired an index entry of its own."
    ),
    "data_file_missing": _own("put the data file where the card names it"),
    "data_file_outside_allowed_paths": _own("add the file's folder to allowed_paths, or move it"),
    "data_file_unestablished": _own("give the data file an absolute path"),
    "data_file_unstaged": _own("write the data path on one line of the card"),
    "deadline": _own("ask for the work in a call of its own, or raise the bound"),
    "deck_sets_simulator_seed": _own("remove the deck's seed option, or drop simulator_draws"),
    "detached_owner": _ends("Says the job runs in a detached process, which the evidence names."),
    "dialect_not_named": _pointer("dialect_not_named"),
    "device_op_log_precision": _ends(_PROVENANCE),
    "device_op_points_absent": _own("save the device values the recipe reads"),
    "device_table_request_unknown": _own("run an analysis whose log prints the device table"),
    "downsampled": _own("pass a larger max_points or a narrower window"),
    "duplicate_assignment_target": _own("assign each target in one entry"),
    "duplicate_circuit_id": _own("give each circuit its own id"),
    "duplicate_native_family": _own("give each native family its own id"),
    "eight_bit_names": _ends(_PROVENANCE),
    "execution_failed": _own("correct the deck by the log excerpt the failure carries"),
    "expected_sha256_required": _own("pass expected_sha256 of the file as it is now"),
    "experiment_index_invalid": _ends(
        "The server skipped a damaged index entry; the rest is listed."
    ),
    "experiment_index_write_failed": _ends(_SERVER_FAULT),
    "external_cancellation_requested": _ends("Says another process cancelled the job."),
    "extreme_value": _own("check that the node has a DC path to ground"),
    "failures_truncated": _own("read every record with api.analyze_results"),
    "first_run_read": _own("name another run with run_index or case_id"),
    "first_step_read": _pointer("first_step_read_route"),
    "fra_margin_differs": _ends(_DESCRIPTION),
    "fra_margin_not_checked": _ends(_COVERAGE),
    "gain_margins_not_drawn": _own("narrow the frequency range drawn"),
    "group_by_unknown": _own("group by a field the sources hold"),
    "hierarchy_write_conflict": _own("write the ancestor or the descendant, not both"),
    "idempotency_conflict": _own("use a new request_id, or send the first request again"),
    "identical_samples": _ends(_DESCRIPTION),
    "image_unavailable": _own("install the renderer the message names"),
    "include_mode_not_checked": _ends(_COVERAGE),
    "include_unstaged": _own("put the included file where the card names it"),
    "instance_parameter_not_taken": _own("set a parameter the device's model takes"),
    "instance_parameter_unestablished": _own("set a parameter whose reading is recorded"),
    "internal_error": _ends(_SERVER_FAULT),
    "invalid_arguments": _own("correct the argument the message names"),
    "invalid_assignment_value": _own("give a plain number or an SI-suffixed value"),
    "invalid_at": _own("address the place as the message says"),
    "invalid_circuit_id": _own("give an id of the form the message states"),
    "invalid_cursor": _hint("InvalidCursorError"),
    "invalid_instance_param_target": _own("write the target as INSTANCE:PARAM"),
    "invalid_prefix": _own("pass the prefix without a wildcard"),
    "invalid_query": _own("correct the query field the message names"),
    "invalid_resume_request": _own("pass resume_request_id"),
    "job_deadline": _own("resubmit the unfinished cases with a larger job_deadline_s"),
    "job_not_found": _hint("JobNotFoundError"),
    "job_not_terminal": _own("wait for the job, then ask again"),
    "job_record_unreadable": _hint("JobRecordUnreadableError"),
    "jobs_failed": _own("send the call again where the error is retryable"),
    "kill_attempt_failed": _ends(
        "Says a stop of the simulator failed; the raw it left is read as written."
    ),
    "kill_unconfirmed": _own("wait for late_simulator_exit before resubmitting"),
    "kill_unconfirmed_capacity": _own("wait for the unconfirmed simulators to exit"),
    "late_simulator_exit": _ends(
        "Says when the simulator exited; the raw it left is read as written."
    ),
    "lf_integrator": _ends(_DESCRIPTION),
    "library_error": _hint("LibraryError"),
    "library_file_read": _ends(_PROVENANCE),
    "lint_blocked": _own("correct the deck by the blocking findings"),
    "live_data_file": _ends(_PROVENANCE),
    "live_include": _ends(_PROVENANCE),
    "load_time_exhausted": _own("chart fewer cases in one call"),
    "log_error": _ends(_RELAY),
    "log_of_another_run": _ends(
        "The log beside the results is another run's, so its facts are left out."
    ),
    "log_pairing_not_checked": _ends(
        "Says a check is off in the configuration; the answer stands as given."
    ),
    "log_unread": _ends(_COVERAGE),
    "logopinfo_withheld": _ends(_COVERAGE),
    "mark_recipe_warning": _own("sweep with more points per decade"),
    "max_points_not_applied": _own("narrow the recipe window to write fewer rows"),
    "meas_batch_abort": _own("correct the .meas that failed to parse"),
    "meas_failed_in_every_run": _pointer("measurements_recipe_reads"),
    "meas_parse_error": _own("correct the .meas the simulator could not parse"),
    "measurements_not_read": _ends(_COVERAGE),
    "memory_limit": _own("read fewer signals or a narrower window"),
    "merged_corners": _own("sweep with more points per decade"),
    "micro_sign_folded": _ends(_PROVENANCE),
    "mismatch_geometry_unresolved": _own("give the device a numeric W and L"),
    "mismatch_inside_subcircuit_unmodelled": _own("set mismatch on a top-level device"),
    "mismatch_target_missing": _own("aim the mismatch rule at a MOS device of the deck"),
    "missing_circuit_id": _own("apply the variation to a circuit id of the call"),
    "missing_completion": _ends(_SERVER_FAULT),
    "missing_required_raw": _ends(
        "The simulator wrote no raw for the analysis; the run's diagnostics say why."
    ),
    "model_missing": _own("give the device a model the deck defines"),
    "multiple_random_variations": _own("apply one random entry to the circuit"),
    "multiple_stochastic_families": _own("apply one native or random family to the circuit"),
    "multiplier_rewrite_changed": _own("vary a target the deck can be rewritten for"),
    "multiplier_rewrite_stops": _own("vary a target the deck can be rewritten for"),
    "native_log_output": _ends(_COVERAGE),
    "netlist_invalid": _hint("NetlistError"),
    "ngspice_lib_path_space": _own("start the server in a folder whose path has no space"),
    "ngspice_lib_section": _own('set [simulator] ngbehavior = "hsa" and restart'),
    "ngspice_mode_mismatch": _own("remove the 'set ngbehavior' from ngspice's spinit"),
    "ngspice_mode_unverified": _ends(_COVERAGE),
    "no_axis": _own("read the plot's table view"),
    "no_chart": _own("read the plot's table view"),
    "no_table": _own("read a plot with no sampled axis"),
    "non_finite": _ends(_DESCRIPTION),
    "non_minimum_phase": _ends(_DESCRIPTION),
    "not_found": _own("name one of the listed items"),
    "not_ltspice": _ends("Only an LTspice run's results are placed beside its sheet."),
    "not_recoverable": _pointer("not_recoverable"),
    "off_log_axis": _own("draw it on a linear axis with the plot recipe's log_x=false"),
    "op_failed": _own("correct the op the message names"),
    "open_failed": _own("open the file the message names yourself"),
    "open_window_differs": _own("choose the window's copy or the file's with open_window"),
    "open_windows_unavailable": _own("run the server on Windows to read LTspice's windows"),
    "open_windows_unreachable": _own("ask again once LTspice answers"),
    "order_disagreement": _ends(_DESCRIPTION),
    "other_raw_not_written": _ends(
        "The run wrote no results of that kind; its row lists what it wrote."
    ),
    "overlapping_assignment": _own("write each field in one assignment"),
    "overlapping_mismatch_rules": _own("let one mismatch rule claim each device"),
    "owner_liveness_unknown": _ends(_COVERAGE),
    "ownership_failed": _ends(_SERVER_FAULT),
    "parse_error": _own("correct the file the message names"),
    "parser_cleanup_failed": _ends(_SERVER_FAULT),
    "partial_progress": _ends("Says how far a stopped run got."),
    "partial_raw": _ends("Says the raw of a stopped run holds part of the run."),
    "run_not_ended": _ends(
        "Says the run that wrote the results did not end, so they hold part of it; "
        "no argument changes it."
    ),
    "run_end_unknown": _ends(_COVERAGE),
    "run_stopped_on_failure": _ends(_RELAY),
    "path_denied": _own("pass a path inside allowed_paths, or add its folder there"),
    "path_without_deck_provenance": _ends(_PROVENANCE),
    "pdk_native_request": _own("ask for a native profile the server supports"),
    "phase_unwrapped": _ends(_DESCRIPTION),
    "plot_not_found": _own("name a plot the results hold"),
    "post_commit_failed": _ends(
        "The edit is committed; a later step failed, as the message says."
    ),
    "preexisting_mismatch": _own("vary a device the deck gives no mismatch of its own"),
    "process_owned_job": _ends("Says the job ends when the process running it ends."),
    "random_nominal_unavailable": _own("vary a .param the target reads instead"),
    "raster_unavailable": _own("install the renderer the message names"),
    "rational_fit": _ends(_METHOD),
    # The message names the call with the file's path filled in, so the
    # refusal carries no hint that says it again.
    "raw_count_not_written": _own("follow the analyze_results call the message names"),
    "raw_holds_no_point": _ends("The results file holds no point; nothing is left to read."),
    "raw_holds_no_signal": _ends("The results file holds no signal; nothing is left to read."),
    "raw_names_disagree": _ends(_PROVENANCE),
    "raw_not_produced": _ends(
        "No read of the job takes this case's results; the detail says what its run left."
    ),
    "read_as_windows_1252": _ends(_PROVENANCE),
    "read_error": _own("check the file the message names"),
    "receipt_failed": _ends(_SERVER_FAULT),
    "recipe_failed": _own("correct the recipe the failure names"),
    "recipe_invalid": _hint("RecipeInvalidError"),
    "recovered_runs_withdrawn": _ends(
        "Says which cases an earlier release counted as produced without a record that "
        "their runs ended."
    ),
    "recovery_artifact_invalid": _ends(_LINEAGE),
    "recovery_artifact_missing": _ends(_LINEAGE),
    "recovery_attempt_invalid": _ends(_LINEAGE),
    "recovery_case_selection": _own("name cases of the job with case_ids"),
    "recovery_closure_incomplete": _ends(_LINEAGE),
    "recovery_control_unsupported": _own("submit without recoverable, or drop the .control block"),
    "recovery_directive_unsupported": _own("submit without recoverable, or drop the directive"),
    "recovery_execution_changed": _ends(_LINEAGE),
    "recovery_execution_invalid": _ends(_LINEAGE),
    "recovery_execution_unknown": _ends(_LINEAGE),
    "recovery_expression_unsupported": _own("submit without recoverable, or drop the expression"),
    "recovery_external_module": _own("submit without recoverable, or drop the module"),
    "recovery_external_reader": _own("submit without recoverable, or drop the construct"),
    "recovery_input_drift": _ends(_LINEAGE),
    "recovery_input_unavailable": _own(
        "submit the same request without recoverable to see each case's own cause, then the "
        "repaired one under a new request_id"
    ),
    "recovery_journal_invalid": _ends(_LINEAGE),
    "recovery_journal_missing": _ends(_LINEAGE),
    "recovery_journal_write_failed": _ends(_LINEAGE),
    "recovery_launch_cancelled": _ends(
        "Says the attempt was cancelled before its simulator started."
    ),
    "recovery_live_dependency": _own(
        "submit without recoverable, or stage the files the deck reads"
    ),
    "recovery_native_preparation": _ends(_LINEAGE),
    "recovery_native_unprepared": _ends(_LINEAGE),
    "recovery_ngbehavior_unsupported": _own(
        "submit without recoverable, or run ngspice in a supported mode"
    ),
    "recovery_output_drift": _ends(_LINEAGE),
    "recovery_owner_active": _own("wait for the earlier attempt to end, then resume"),
    "recovery_owner_unknown": _ends(_LINEAGE),
    "recovery_path_escape": _ends(_LINEAGE),
    "recovery_persistence_failed": _ends(_LINEAGE),
    "recovery_persistence_required": _own("turn durable job persistence on"),
    "recovery_process_active": _own("wait for the earlier simulator to exit, then resume"),
    "recovery_random_unsupported": _own("submit without recoverable, or seed the random draws"),
    "recovery_record_invalid": _ends(_LINEAGE),
    "recovery_record_missing": _ends(_LINEAGE),
    "recovery_refused": _ends(_LINEAGE),
    "recovery_retained": _ends("Says the lineage's records are kept for a later resume."),
    "recovery_seed_analysis_unsupported": _own("give the seeded deck exactly one analysis"),
    "recovery_seed_unsupported": _own("drop the seed, or the native statistics"),
    "recovery_simulator_unavailable": _own("make the recorded simulator available, then resume"),
    "recovery_stale_parent": _own("resume the newest attempt the message names"),
    "recovery_startup_drift": _ends(_LINEAGE),
    "recovery_startup_io": _ends(_LINEAGE),
    "recovery_startup_stale": _ends(_LINEAGE),
    "recovery_startup_unsupported": _own("submit without recoverable on this simulator"),
    "recovery_syntax_unsupported": _own("submit without recoverable, or correct the card"),
    "request_gate_busy": _own("send the request again once the other submission ends"),
    "result_file_not_found": _hint("ResultFileNotFoundError"),
    "result_unreadable": _hint("ResultError"),
    "results_belong_to_sheet": _ends(_PROVENANCE),
    "results_missing": _ends("The case's results are gone, so nothing is left to place."),
    "results_not_beside_sheet": _ends(_PROVENANCE),
    "results_not_placed": _own("place the results beside the sheet with place_beside_sheet"),
    "results_placed_beside_sheet": _ends(_PROVENANCE),
    "results_tail_not_read": _ends(_COVERAGE),
    "resume_not_authorized": _own("resume with the job's control token"),
    "review_against_plot": _own("review the value against the Bode plot"),
    "revision_conflict": _own("read the file again and pass its expected_sha256"),
    "run_not_finished": _own("wait for the run to finish"),
    "run_not_found": _own("name run 0 of an imported source"),
    "run_progress": _ends("Says how far a running case has got."),
    "samples_not_compared": _ends(_COVERAGE),
    "saves_not_stored": _own("save the signals at the top level of the deck"),
    "search_error": _own("correct the search the message names"),
    "selector_conflict": _own("pass one of job_id and request_id"),
    "semantic_profile_required": _own("pass semantic_profile"),
    "server_restarted": _pointer("server_restarted"),
    "several_cases_per_sheet": _own("name one case with case_id"),
    "sheet_changed": _own("run the sheet again and place that run"),
    "sheet_locked": _own("close the sheet in LTspice, then place again"),
    "sheet_missing": _ends("The sheet is gone, so nothing is placed beside it."),
    "sheet_not_open": _own("pass one of the listed processes as pid"),
    "signals_chosen": _ends(_PROVENANCE),
    "signals_not_found": _own("name signals the results hold"),
    "simulation_failed": _hint("SimulationError"),
    "simulator_build_not_recorded": _ends(_NOT_RECORDED),
    "simulator_docs_unavailable": _own("install an LTspice build that ships its reference"),
    "simulator_draws_unsupported": _own("run on ngspice, or drop simulator_draws"),
    "simulator_not_in_session": _ends(_COVERAGE),
    "simulator_not_recorded": _ends(_NOT_RECORDED),
    "solve_failure": _ends(_RELAY),
    "source_drift": _own("reload the source, then analyze again"),
    "source_modified_after_staging": _ends(_PROVENANCE),
    # Stored only (STORED_ONLY_CODES): a job recorded before 0.9.0 replays it.
    "source_not_found": _own("pass the path of an existing circuit"),
    "source_unavailable": _own("make the source file readable, or name another"),
    "source_unavailable_after_staging": _ends(_PROVENANCE),
    "sources_not_rechecked": _own(
        "ask again for those sources, or with a larger analysis_budget_s"
    ),
    "sparse_sweep": _own("sweep with more points per decade"),
    "staging_collision": _own("give the two sources distinct file names"),
    "startup_policy": _ends(_LINEAGE),
    "step_not_found": _own("name a step the results hold"),
    "step_value_unavailable": _ends(_COVERAGE),
    "steps_not_as_recorded": _ends(_COVERAGE),
    "steps_read_for_group_by": _ends(_COVERAGE),
    "stored_answer_not_kept": _own("ask again with a larger budget or a narrower request"),
    "subcircuit_nodes_not_saved": _own("save the subcircuit nodes the read needs"),
    "submission_committed": _ends(
        "The submission is recorded; the message names what failed after it."
    ),
    "submission_failed": _own("correct the submission the message names"),
    "sweep_values_missing": _ends(_COVERAGE),
    "symbol_not_found": _own("name a symbol the library holds"),
    "symbol_unresolved": _own("put the symbol file where the sheet's search reaches it"),
    "time_steps_coverage": _ends(_COVERAGE),
    "too_large": _own("read fewer signals or a narrower window"),
    "too_large_to_decode": _own("read fewer signals or a narrower window"),
    "trace_unit_unknown": _ends(_COVERAGE),
    "transport_delay": _ends(_DESCRIPTION),
    "unknown_document": _own("name one of the listed documents"),
    "unknown_heading": _own("name one of the listed headings, or none"),
    "unknown_section": _own("name one of the listed sections, or none"),
    "unmet_request": _own("correct the .meas the observation names"),
    "unpersisted_runs_recovered": _ends(
        "Says which runs the server counted from their recorded end after the process "
        "running the job stopped."
    ),
    "unsupported_file": _own("pass a circuit file of a kind the tool takes"),
    "unsupported_model": _own("set the parameter on a model that takes it"),
    "unsupported_variant": _own("name one of the listed kinds"),
    "unwrap_warning": _own("sweep with more points per decade"),
    "value_read_otherwise": _ends(_PROVENANCE),
    "view_too_large": _own("narrow the view with prefix"),
    "widget_unavailable": _own("plot fewer signals or steps"),
    "window_chosen": _ends(_PROVENANCE),
    "window_empty": _own("give a window that holds samples"),
    "window_empty_steps": _ends(_COVERAGE),
    "window_not_chosen": _own("choose a window's copy with open_window"),
    "window_not_discarded": _own("read the sheet again, then discard"),
    "window_not_saved": _own("save the sheet in LTspice, then edit again"),
    "window_refused": _own("give a window inside the results' axis"),
    "windows_native_storage_unavailable": _own("configure a Windows-side folder for LTspice runs"),
    "worker_crashed": _ends(_SERVER_FAULT),
}

#: The lint rules (``lint_rules.RULES_BY_ID``). ``verify_circuit`` spells a
#: rule with ``_`` (``lint_rules.finding_rule_id``); :func:`way_on` reads it.
_LINT_RULES: Final[Mapping[str, tuple[Way, str]]] = {
    "analysis-count-ltspice": _remedy("analysis-count-ltspice"),
    "bsource-value-prefix": _own("write the B source's value as V= or I="),
    "byte-85-ltspice": _remedy("byte-85-ltspice"),
    "duplicate-param": _own("keep one copy of the parameter"),
    "element-arity": _own("give the element its nodes"),
    "include-not-read": _own("put the file beside the deck, or give its path"),
    "include-relative": _remedy("include-relative"),
    "lib-section-ltspice": _own("name a section the library declares"),
    "lib-section-ngspice": _remedy("lib-section-ngspice"),
    "lib-sections-dropped-ngspice": _own("name a section of the library"),
    "lib-without-section-ngspice": _own("name a section of the library"),
    "meas-function-ltspice": _own("use a .meas function LTspice takes"),
    "meas-name-ltspice": _own("rename the .meas to a name LTspice takes"),
    "meas-ngspice-batch": _remedy("meas-ngspice-batch"),
    "meas-subckt-node-unsaved-ltspice": _remedy("meas-subckt-node-unsaved-ltspice"),
    "meas-trig-degrees": _remedy("meas-trig-degrees"),
    "meas-unclosed-paren-ltspice": _own("close the parenthesis of the .meas"),
    "model-missing": _own("define the model, or include its library"),
    "node-control-byte-ltspice": _own("rename the node without a control byte"),
    "node-non-ascii-ngspice": _own("rename the node in ASCII"),
    "repeated-reference": _own("give each element its own reference"),
    "save-meas-coverage": _own("save the signal the .meas reads"),
    "save-meas-spelling-unestablished": _ends(_NOT_RECORDED),
    "save-name-not-stored": _own("save a node the circuit has"),
    "save-pattern-unrecorded": _remedy("save-pattern-unrecorded"),
    "step-ngspice": _remedy("step-ngspice"),
    "step-without-values-ltspice": _own("give the .step its values"),
    "subckt-defined-twice": _own("keep one definition of the subcircuit"),
    "subckt-defined-twice-unrecorded": _ends(_NOT_RECORDED),
    "suffix-mega-milli": _remedy("suffix-mega-milli"),
    "temp-as-param": _remedy("temp-as-param"),
    "unreadable-card": _own("correct the card the message names"),
    "value-expression-remnant": _own("correct the value expression"),
    "value-keyword-ltspice": _own("write the value without the keyword"),
    "value-suffix-mojibake": _own("write the micro suffix as u"),
    "value-suffix-nonascii": _own("write the scale suffix in ASCII, or drop it"),
}

#: The sheet rules (``sheet_findings.RULES``).
_SHEET_RULES: Final[Mapping[str, tuple[Way, str]]] = {
    "a_device_open_pins": _ends(
        "Says the device's open pins are written as node 0; the sheet is read as drawn."
    ),
    "attribute_text_overlap": _ends(_DRAWING),
    "dangling_label": _ends(_UNDONE),
    "dangling_wire_end": _ends(_UNDONE),
    "diagonal_wire": _ends(_INTENT),
    "dropped_wire": _ends(_INTENT),
    "duplicate_parameter": _ends(_INTENT),
    "duplicate_wire": _remedy("duplicate_wire"),
    "floating_pin": _ends(_UNDONE),
    "joined_at_crossing": _ends(_INTENT),
    "label_island": _ends(_INTENT),
    "label_over_component": _ends(_DRAWING),
    "labels_on_one_point": _remedy("labels_on_one_point"),
    "net_with_two_names": _ends(_INTENT),
    "pin_inside_wire": _ends(_INTENT),
    "shared_reference": _remedy("shared_reference"),
    "sheet_text_overlap": _ends(_DRAWING),
    "stacked_directive": _ends(_DRAWING),
    "subcircuit_value_slot": _ends(_INTENT),
    "symbol_overlap": _ends(_DRAWING),
    "text_in_symbol_body": _ends(_DRAWING),
    "unjoined_crossing": _ends(_INTENT),
    "unresolved_symbol": _remedy("unresolved_symbol"),
    "wire_through_symbol": _ends(_DRAWING),
}

#: The codes a run's failure row carries that are not error codes: the causes
#: a failed run is classified by (``log_parser.classify_failure_code``), a run
#: stopped at its timeout, and a native statistics case that could not be
#: validated or prepared.
_RUN_FAILURES: Final[Mapping[str, tuple[Way, str]]] = {
    "convergence_failed": _own("add a .OPTIONS that eases convergence"),
    "missing_include": _own("correct the name on the card, or give the file's full path"),
    "missing_model": _own("search the model with inspect, or include its library"),
    "pdk_native_preparation": _own("correct the native statistics input the message names"),
    "pdk_native_validation": _own("correct the native statistics request the message names"),
    "run_timeout": _own("resubmit with a larger execution.run_timeout_s"),
    "singular_matrix": _own("trace the floating node or short with inspect"),
}

#: The deck checks' rules (``circuit_checks.NETLIST_RULES``, and
#: ``subcircuit_not_read``); the sheet rules of the same name are above.
_CIRCUIT_CHECKS: Final[Mapping[str, tuple[Way, str]]] = {
    "dangling_node": _own("wire the node to a second terminal"),
    "floating_net": _own("add a resistive or voltage path from the node to ground"),
    "subcircuit_not_read": _ends("Says which subcircuit bodies the check did not read, and why."),
    "undefined_reference": _own("correct the name, or label the net"),
}

#: ``verify_circuit``'s own rules; ``path_denied`` is in the frozen vocabulary.
_VERIFY_RULES: Final[Mapping[str, tuple[Way, str]]] = {
    "byte_order_mark": _own("save the sheet without a byte order mark"),
    "directive_syntax": _own("correct the directive the message names"),
    "value_suffix_micro_sign": _own("write the micro suffix as u"),
}

#: Codes no code of this version writes, which a record it reads may still
#: carry: a job stored by an earlier version replays its failure as it was
#: written. Each goes on as the code that replaced it does; ``source_not_found``
#: is ``circuit_not_found`` as jobs recorded before 0.9.0 wrote it. Only shrinks.
STORED_ONLY_CODES: Final[tuple[str, ...]] = ("source_not_found",)

#: How each code a reply can carry goes on, by family: its way, and the
#: pointer's code (``POINTER``), what to do (``OWN_MESSAGE``), the error class
#: whose family hint says it (``ERROR_HINT``) or why nothing is left to do
#: (``ENDS_NO_PATH``).
WAY_ON: Final[Mapping[str, tuple[Way, str]]] = {
    **_ERRORS,
    **_LINT_RULES,
    **_SHEET_RULES,
    **_RUN_FAILURES,
    **_CIRCUIT_CHECKS,
    **_VERIFY_RULES,
}

#: The families of :data:`WAY_ON`, by name.
FAMILIES: Final[Mapping[str, Mapping[str, tuple[Way, str]]]] = {
    "errors": _ERRORS,
    "lint rules": _LINT_RULES,
    "sheet rules": _SHEET_RULES,
    "run failures": _RUN_FAILURES,
    "circuit checks": _CIRCUIT_CHECKS,
    "verify_circuit rules": _VERIFY_RULES,
}


def way_on(code: str) -> tuple[Way, str] | None:
    """How a reply carrying ``code`` goes on; None for a code the table lacks.
    A lint rule spelled as ``verify_circuit`` writes it is its rule's entry."""
    from ltspice_mcp.lib.lint_rules import lint_rule_of  # noqa: TID251 - the entry a code spells

    found = WAY_ON.get(code)
    if found is None and (rule := lint_rule_of(code)) is not None:
        found = WAY_ON.get(rule)
    return found


def refusal_pointer(code: str, **facts: Any) -> str | None:
    """The way on of a refusal whose code goes on by a pointer of the table
    (:data:`WAY_ON`), rendered from no fact of the reply; None for any other
    code. ``errors.recovery_hint`` gives it as the refusal's hint, so every
    surface that reports the refusal says it."""
    found = WAY_ON.get(code)
    if found is None or found[0] is not Way.POINTER:
        return None
    return say(found[1], **facts)
