"""Application-level services shared by tools and resources.

This module sits between the MCP adapters (tools/resources) and the pure
parsing helpers in ``raw_parser.py`` / ``log_parser.py``. It owns job
resolution, cached result loading, and reusable extraction/orchestration
logic. All functions raise domain exceptions rather than returning error text.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

import numpy as np

from ltspice_mcp.errors import (
    AnalysisDeadlineExceeded,
    JobNotFoundError,
    LTSpiceMCPError,
    OtherRawNotWritten,
    ResultError,
    ResultFileNotFoundError,
    ResultHoldsNoPointError,
    RunNotFinishedError,
)
from ltspice_mcp.lib import recent, stored_values
from ltspice_mcp.lib.decoded_log import DecodedLog
from ltspice_mcp.lib.decoded_raw import (
    DecodedPlot,
    DecodedRaw,
    RawData,
    stepped,
    steps_held,
)
from ltspice_mcp.lib.decoded_raw import steps_unvalued as _steps_unvalued
from ltspice_mcp.lib.experiment_store import (
    case_at_path,  # noqa: TID251 - result_run_end is its one caller
    case_raw_path,
)
from ltspice_mcp.lib.experiment_types import (
    TERMINAL_CASE_STATUSES,
    CaseSteps,
    ExperimentCase,
    ExperimentJob,
    failure_summary,
    partial_raw,
)
from ltspice_mcp.lib.log_pairing import LogPairing
from ltspice_mcp.lib.log_parser import (
    LogDiagnostics,
    MeasurementsOutput,
    answered_measurements,  # noqa: TID251 - answer_measurements is the readers' door to it
    measurement_cards,
)
from ltspice_mcp.lib.log_types import MEASUREMENTS_UNREAD, LogSectionName
from ltspice_mcp.lib.parsed_artifacts import ParsedArtifacts
from ltspice_mcp.lib.parser_service import ParserCleanupError, select_raw
from ltspice_mcp.lib.parser_service import load_artifacts_sync as _parse_artifacts_sync
from ltspice_mcp.lib.parser_service import load_logs_sync as _parse_logs_sync
from ltspice_mcp.lib.parser_service import load_raw_sync as _parse_raw_sync
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.raw_parser import (
    OtherRawKind,
    first_plot_shape,
    first_plot_traces,
    get_step_count,
    other_raw_path,
    points_reached,
    run_log_path,
    run_raw_path,
    trace_unit,
)
from ltspice_mcp.lib.recovery_journal import load_journal
from ltspice_mcp.lib.recovery_records import RecoveryError
from ltspice_mcp.lib.result_kinds import plot_analysis
from ltspice_mcp.lib.result_observations import (
    READ_BY_JOB,
    SweepValuesMissing,
    coarse_compressed_waveform,
    coarse_waveform_observation,
    compressed_transient,
    compressed_xvii_observation,
    deck_dc_sweep,
    deck_ngspice_interp,
    deck_tran_max_step,
    eight_bit_names_observation,
    log_pairing_observation,
    results_tail_not_read_observation,
    run_end_observation,
    sweep_values_missing,  # noqa: TID251 - sweep_values_without_a_point is its one caller
    sweep_values_missing_observation,
)
from ltspice_mcp.lib.run_end import (
    RAW_LEFT_KEY,
    LoggedRunEnd,
    logged_run_end,  # noqa: TID251 - result_run_end is its one caller
    raw_left_evidence,
)
from ltspice_mcp.lib.signal_analysis import widened
from ltspice_mcp.lib.simulator import dialect_for_simulator_name
from ltspice_mcp.lib.simulator_build import (
    Producer,
    SimulatorExecutable,
    command_build,
    executable_identity,
    log_head_build,  # noqa: TID251 - read through source_reported_build
    reported_build,  # noqa: TID251 - read through source_reported_build
    same_executable,
    which_ltspice,
)
from ltspice_mcp.lib.store import Store, validate_job_id
from ltspice_mcp.lib.trace_names import (
    NODE_PAIR_RE,
    NameRead,
    SignalExpression,
    read_in_plot,
    unmatched_signals_note,
    why_not,
)
from ltspice_mcp.state import SessionState

if TYPE_CHECKING:
    from ltspice_mcp.lib.hierarchy import SemanticProfile
    from ltspice_mcp.lib.raw_header import RawPlotHeader

logger = logging.getLogger(__name__)

T = TypeVar("T")


def resolve_job(job_id: str, state: SessionState) -> ExperimentJob:
    """Look up a job by id.

    Discovery belongs to the registry, which asks the store when it does not
    already hold the job; this function only turns the two ways of not having
    one into the exceptions callers up the stack expect, so they don't re-wrap
    them. Then a parallel session's live job is re-read from disk — only its
    owner updates it, so a status check here would otherwise stay frozen at
    "running" forever. No-op for this session's own jobs.
    """
    try:
        job = state.job_registry.get_or_load(job_id)
    except ValueError as exc:
        raise ResultError(str(exc)) from None
    if job is None:
        raise JobNotFoundError(f"Job not found: {job_id}")
    return state.job_registry.refresh_foreign_job(job)


async def resolve_job_async(job_id: str, state: SessionState) -> ExperimentJob:
    """Loop-safe ``resolve_job``: offload the store read and the foreign re-read.

    Use from async handlers so neither disk read (either can stall the loop on
    a wedged filesystem) runs on it. Same semantics otherwise.
    """
    try:
        job = await state.job_registry.get_or_load_async(job_id)
    except ValueError as exc:
        raise ResultError(str(exc)) from None
    if job is None:
        raise JobNotFoundError(f"Job not found: {job_id}")
    return await state.job_registry.refresh_foreign_job_async(job)


# TERMINAL SPICE solve-failure phrases. When the log carries one, the solve
# genuinely failed — for every trace, though a DC sweep's other points are
# solved — so a read tool relays it regardless of which signal was asked for. Deliberately terminal-only:
# a bare "singular matrix" is NOT listed, because a transient can recover from it
# via gmin/source stepping and still write a valid raw (log_parser classifies it
# as non-terminal for exactly this reason). Flagging it would be a false
# accusation on a recovered run; a genuine non-recovery still trips one of the
# terminal phrases below (e.g. "gmin stepping failed"). ("no convergence", not
# bare "convergence", so a benign "convergence achieved" line doesn't match.)
#
# They live here rather than in either tool module because both profiles must
# classify a failed solve the same way: the full profile relays into its
# ``warnings`` channel and the consolidated one into ``observations``, and a
# rule kept in one of them is a rule the other can forget.
SOLVE_FAILURE_PHRASES = (
    "no convergence",
    "time step too small",
    "timestep too small",
    "gmin stepping failed",
    "source stepping failed",
    "iteration limit reached",
)


def solve_failure_lines(diagnostics: LogDiagnostics) -> list[str]:
    """The run-level solve-failure lines in an ``extract_log_diagnostics`` result.

    Reads both channels: LTspice prints these as errors, ngspice prints the
    same failures under a ``Warning:`` prefix.
    """
    return [
        line
        for line in (*diagnostics["warnings"], *diagnostics["errors"])
        if any(phrase in line.lower() for phrase in SOLVE_FAILURE_PHRASES)
    ]


@dataclass(frozen=True)
class RunContext:
    """Trusted, case-addressed experiment result and its provenance identity."""

    raw: Path | None
    log: Path | None
    netlist: Path
    #: The source schematic/deck the case was staged from — where per-circuit
    #: sidecars (plots, pointers) belong. ``netlist`` is the staged copy.
    circuit_path: Path
    dialect: str | None
    identity: dict[str, Any]
    console: Path | None = None
    #: The build the case's run named in its own output, as recorded.
    simulator_version: str | None = None
    #: What a read of this case's results has to say of them: a stopped case's
    #: kept raw ends where its run was stopped (``partial_raw_observation``).
    observations: tuple[dict[str, Any], ...] = ()
    #: Who wrote the case's log (``run_producer``).
    producer: Producer | None = None
    #: The case's ``logopinfo_withheld`` observation, where its run was made
    #: without the option that prints the log's device table: a read of that
    #: table gives it (:func:`device_table_unread`), not every read.
    device_table_withheld: dict[str, Any] | None = None


@dataclass(frozen=True)
class AnalysisSource:
    """Resolved source injected into analysis adapters by the consolidated path."""

    raw: Path | None
    log: Path | None
    netlist: Path | None
    dialect: str | None
    identity: dict[str, Any] | None
    trusted_job_artifact: bool
    explicit_dialect: str | None = None
    plot_index: int = 0
    console: Path | None = None
    #: The build a job's run named in its own output, as its case recorded it;
    #: None for a bare path, whose build is read from the artifacts instead.
    simulator_version: str | None = None
    #: What a read of these results says of them, from the case that made them
    #: (``RunContext.observations``); none for a bare path.
    observations: tuple[dict[str, Any], ...] = ()
    #: The signals a read keeps the traces of (``trace_names.chosen_traces``),
    #: with the axis and any step parameters; None reads every trace.
    signals: tuple[str, ...] | None = None
    #: The span ``(start, end)`` of the read plot's axis whose points a read
    #: keeps (``raw_decode.AxisWindow``), an end None for open; None keeps all.
    window: tuple[float | None, float | None] | None = None
    #: Who wrote the log, for a job's case (``run_producer``); None for a bare
    #: path, whose producer is what ``source_producer`` says.
    producer: Producer | None = None
    #: The case's ``logopinfo_withheld`` observation (``RunContext``); None for
    #: a bare path, and for a case whose run was not made without the option.
    device_table_withheld: dict[str, Any] | None = None
    # Resident facts belong to one evaluation, between fresh drift checks.
    captured: ParsedArtifacts | None = field(default=None, repr=False, compare=False)


def source_for_raw_path(
    raw: Path, state: SessionState, *, plot_index: int = 0, dialect: str | None = None
) -> AnalysisSource:
    """The source an already-validated caller-supplied ``.raw`` path resolves to.

    The path must already have passed ``safe_path``. Companion candidates are
    authorized independently on load, where a file the capture needs and does
    not find is refused (``parser_service``); only the contained capture worker
    reads writer evidence. Session simulator defaults are not provenance.
    The log and console output are the run's (``raw_parser.run_log_path``),
    beside an other raw of the run (``.op.raw``, ``.fra_1.raw``) too; a run that
    failed has its log named ``.fail``, which is taken where no ``.log`` is
    there. Blocking: it looks for a log of the file's own name, so a coroutine calls it, and
    :func:`resolve_analysis_source`, in a thread.
    """
    log = run_log_path(raw)
    return AnalysisSource(
        raw=raw,
        log=log,
        netlist=None,
        dialect=None,
        identity=None,
        trusted_job_artifact=False,
        explicit_dialect=dialect,
        plot_index=plot_index,
        console=log.with_suffix(".exe.log"),
    )


def names_a_log(path: str | PurePath) -> bool:
    """Whether a path a caller gave names a log, read alone: one that ends in
    ``.log`` or ``.fail``, in any letter case. Any other path names a results
    file, read with the log of its run. The one answer for every reader that
    takes either (:func:`source_for_path`).

    ``.fail`` is the log of a run that exited with a failure: spicelib
    1.5.1 renames it (``sim/run_task.py:156``, in ``RunTask.run``), and the
    job's case names that file as its log."""
    return PurePath(path).suffix.casefold() in {".log", ".fail"}


def source_for_path(
    state: SessionState, path: str, *, plot_index: int = 0, dialect: str | None = None
) -> AnalysisSource:
    """The source a reader of measurements or other log facts takes for a
    ``path`` its caller gave: which log holds them.

    A log (:func:`names_a_log`) is read alone; any other file is a results
    file, read with the log of its run (:func:`source_for_raw_path`), which
    the parser worker pairs with it (``log_pairing.pair_log``). The path is
    untrusted and goes through ``safe_path``. The file it names must be there,
    even when only the log beside it would be read. Blocking: it looks for the
    files, so a coroutine calls it in a thread.
    """
    named = state.resolve_path(path)
    if not os.path.isfile(named):
        raise ResultFileNotFoundError(f"No result file at {named}")
    if not names_a_log(path):  # as given: a link's target can have any name
        return source_for_raw_path(named, state, plot_index=plot_index, dialect=dialect)
    return AnalysisSource(
        raw=None,
        log=named,
        netlist=None,
        dialect=None,
        identity=None,
        trusted_job_artifact=False,
        explicit_dialect=dialect,
        plot_index=plot_index,
        console=named.with_suffix(".exe.log"),
    )


def source_for_run(
    run: RunContext, *, plot_index: int = 0, dialect: str | None = None
) -> AnalysisSource:
    """A resolved experiment case as the source its readers take.

    Trusted: the raw, log and staged deck are this server's own artifacts, so
    they are read where the record says they are rather than re-validated
    against ``allowed_paths`` — a reloaded job's raw legitimately lives outside
    it.
    """
    return AnalysisSource(
        raw=run.raw,
        log=run.log,
        netlist=run.netlist,
        dialect=run.dialect,
        identity=run.identity,
        trusted_job_artifact=True,
        explicit_dialect=dialect,
        plot_index=plot_index,
        console=run.console,
        simulator_version=run.simulator_version,
        observations=run.observations,
        producer=run.producer,
        device_table_withheld=run.device_table_withheld,
    )


#: The families whose logs the server reads ``.meas`` results from
#: (``docs/design/mcp_surface.md``): a QSPICE or Xyce run's measure output is
#: not read.
MEASURING_FAMILIES = frozenset({"ltspice", "ngspice"})


def measurements_unread(logs: DecodedLog | None, family: str | None) -> str | None:
    """Why a run's log says nothing of its measurements that can be trusted,
    or None when its measurements section was read: ``simulator_unsupported``
    for a family whose measure output the server does not read,
    ``log_unread`` for a log that was not captured or whose section could not
    be decoded, ``log_of_another_run`` for a log beside a raw that names
    another run (``DecodedLog.pairing``). A family not known (a bare log
    path) is read as the log decoder read it. The one answer the run row and the analysis both ask before
    they take an empty section to mean "printed nothing"."""
    if family is not None and family not in MEASURING_FAMILIES:
        return "simulator_unsupported"
    if logs is None or not any(item.role == "log" for item in logs.captured.files):
        return "log_unread"
    if logs.pairing.status == "other_run":
        return "log_of_another_run"
    if logs.section("measurements")["status"] == "error":
        return "log_unread"
    return None


def source_measurements_unread(
    source: AnalysisSource, logs: DecodedLog | None, producer: Producer | None = None
) -> str | None:
    """:func:`measurements_unread` for a read of ``source``: its family is
    the dialect the caller named, else the one the source was read in, else
    the family of who wrote it (``producer``, which a reader of the raw has
    from its header). A raw read by its path with no dialect named is read by
    a log-only reader as the log decoder reads it: the parser worker does not
    read the raw for a log, so its writer is not known there."""
    family = (
        source.explicit_dialect
        or source.dialect
        or (producer.family if producer is not None else None)
    )
    return measurements_unread(logs, family)


def _log_absent(source: AnalysisSource, logs: DecodedLog) -> bool:
    """Whether ``source`` has no log, or names one that is not there."""
    return source.log is None or "log" in logs.captured.absent


def _plot_chosen(source: AnalysisSource) -> bool:
    """Whether the request chose a plot of the results file, which a request
    that names a log instead is refused with."""
    return (source.identity or {}).get("requested_plot_index") is not None


def _absent_log_detail(source: AnalysisSource) -> str:
    """Which log a read of ``source`` did not find, as sentences that follow
    the refusal's first; for a path, with what its caller can send instead."""
    if source.log is None:
        case_id = (source.identity or {}).get("case_id")
        return f" Experiment case {case_id!r} has no log file." if case_id else ""
    detail = f" No log is at {source.log}."
    if source.trusted_job_artifact:
        return detail
    return f"{detail} {say('results_log_missing', plot_chosen=_plot_chosen(source))}"


def _unread_detail(source: AnalysisSource, logs: DecodedLog, unread: str) -> str:
    """What made a log's measurements unread, for the refusal that names why:
    the log that is another run's, the log that is not there, or the
    decoder's own error."""
    if unread == "log_of_another_run":
        pairing = logs.pairing
        return (
            f" ({pairing.other_run_facts()}); {pairing.other_run_way_on()}. "
            f"{say('log_read_anyway', plot_chosen=_plot_chosen(source))}"
        )
    if unread != "log_unread":
        return ""
    if _log_absent(source, logs):
        return f".{_absent_log_detail(source)}"
    error = logs.section("measurements").get("error")
    return f". {error['message']}" if isinstance(error, Mapping) else ""


def require_measurements_read(
    source: AnalysisSource, logs: DecodedLog, producer: Producer | None = None
) -> None:
    """Refuse a read of ``source``'s measurements with why they say nothing
    that can be trusted (:func:`measurements_unread`), the run row's reason;
    for a reader that shows the section whole, such as ``inspect``'s results
    page, as :func:`read_measurements` does for one that reads its values.
    The family's hint names a job, so a file read by its path goes without."""
    unread = source_measurements_unread(source, logs, producer)
    if unread is not None:
        raise ResultError(
            f"The run's measurements were not read ({unread}): "
            f"{MEASUREMENTS_UNREAD[unread]}{_unread_detail(source, logs, unread)}",
            show_hint=source.trusted_job_artifact,
        )


def read_log_section(source: AnalysisSource, logs: DecodedLog, name: LogSectionName) -> Any:
    """Section ``name`` of ``source``'s log, None where the log has none.

    Refused where there is no log to read, so an empty section always means
    that the log holds none, and, as ``DecodedLog.value`` refuses it, where
    the log is another run's or the section did not decode. The measurements
    have a refusal of their own (:func:`require_measurements_read`)."""
    if _log_absent(source, logs):
        raise ResultError(
            f"The log's {name} section was not read: the run's log was not captured."
            f"{_absent_log_detail(source)}",
            show_hint=source.trusted_job_artifact,
        )
    try:
        return logs.value(name)
    except ResultError as exc:
        raise ResultError(str(exc), show_hint=source.trusted_job_artifact) from exc


def read_measurements(source: AnalysisSource, logs: DecodedLog) -> MeasurementsOutput:
    """The decoded measurements section of ``source``'s log, refused with why
    it says nothing that can be trusted (:func:`measurements_unread`): the one
    read of a log's measurements every reader of their values makes, so each
    gives the run row's reason."""
    require_measurements_read(source, logs)
    decoded = logs.value("measurements")
    if decoded is None:
        raise ResultError("source has no log artifact for .MEAS results")
    return decoded


def source_reported_build(
    source: AnalysisSource,
    logs: DecodedLog | None,
    *,
    banner_only: bool = False,
    decoded: bool = False,
    raw: DecodedRaw | None = None,
) -> str | None:
    """The build ``source``'s files name (``simulator_build.reported_build``),
    or with ``banner_only`` the build its log's first line names
    (``simulator_build.log_head_build``), leaving out a log that is another
    run's (``DecodedLog.pairing``): such a log names another run's build. The
    one way the server asks a read's files for their build. Blocking: it
    reads the files' first bytes.

    ``decoded``: the build as the parser worker read the files, opening no
    log in this process: the log's first line as its decoder found it
    (``LogDiagnostics.printed_by``), else the ``Command:`` of ``raw``, the
    decoded raw, or of the raw's header where none was decoded: for a log
    read alone, the raw whose run's log it is (``raw_parser.run_raw_path``).
    A reader of a log alone asks this, as it opens no log itself; it leaves out the Xyce
    and ngspice banners ``reported_build`` reads in a log's head and console,
    which name no LTspice build."""
    other_run = logs is not None and logs.pairing.status == "other_run"
    log = None if other_run else source.log
    paired = source.raw
    if paired is None and source.log is not None:
        paired = run_raw_path(source.log)
    if banner_only:
        return log_head_build(log) if log is not None else None
    if decoded:
        if logs is not None and not other_run:
            section = logs.section("diagnostics")
            value = section["value"] if section["status"] == "parsed" else None
            if value is not None and "printed_by" in value:
                return value["printed_by"]
        if raw is not None:
            fields = {key.casefold(): value for key, value in raw.header.fields}
            return command_build(fields.get("command", ""))
        return reported_build(None, paired)
    return reported_build(log, paired)


def compression_drops_points(source: AnalysisSource, raw: DecodedRaw) -> bool:
    """Whether ``raw`` is a transient that LTspice XVII saved with waveform
    compression on, so its stored samples leave out points the run computed
    (recorded: ``raw/compress_1mv``, 13 points where ``raw/compress_1mv_off``
    stores 1078). The build is the source's producer
    (:func:`source_producer`), with the build its files name for a bare path.
    LTspice 26 stored every point of the same run, and a build not shown is
    not claimed. The one answer every read and recipe that takes samples
    asks. Blocking: it may read the run's log and raw headers."""
    if not compressed_transient(raw):
        return False
    producer = source.producer or source_producer(
        source, read_dialect="ltspice", reported=source_reported_build(source, raw.logs)
    )
    found = which_ltspice(producer.program, producer.build)
    return found is not None and found.generation == "xvii"


class CaseIds(Protocol):
    """A selection of a job's cases by id (``{case_ids: [...]}``)."""

    @property
    def case_ids(self) -> list[str]: ...


#: Which of its solver's time points a transient's file holds, as
#: :func:`stored_time_points` answers: every point the solver accepted, points
#: on the print step, fewer points than it accepted, or not checked.
StoredTimePoints = Literal["accepted", "print_step", "reduced", "not_checked"]


@dataclass(frozen=True)
class TimePointsStored:
    """:func:`stored_time_points`' answer: what the file holds, and, for any
    answer but ``accepted``, the sentence that says what that leaves out."""

    stored: StoredTimePoints
    why: str | None = None


#: What the recordings show of LTspice XVII under waveform compression: the
#: one that stores fewer points than the solver accepted
#: (``raw/compress_1mv``, ``raw/compress_1mv_off``).
_XVII_REDUCED = (
    "LTspice XVII saved this run with waveform compression on, which stores fewer "
    "points than its solver accepted (in the recorded raw/compress_1mv, 13 of the 1078 "
    "its log counts as accepted), so these steps are between stored points, not the "
    "solver's own. In the recorded runs the smallest of them was never below the "
    "solver's smallest step, which the same circuit run uncompressed shows, and was far "
    "above it (raw/compress_small_step: 1 ns against 48.8 ps; raw/compress_1mv: 1.003 us "
    "against 48.8 ps), so read it as an upper limit on the solver's smallest step, not "
    "as an estimate of it: some stored times are not times the solver accepted in the "
    "uncompressed run. '.options plotwinsize=0' stores every accepted point."
)


def _saved_from(raw: DecodedRaw) -> float | None:
    """The time a transient's first step starts storing at, when it is after
    zero: a ``.tran`` start time leaves out every point before it. None when
    the run stores from zero, or its axis cannot be read."""
    try:
        axis = np.asarray(raw.get_axis(0))
    except (ResultError, ValueError, IndexError):
        return None
    if axis.size == 0 or not np.isfinite(axis[0]):
        return None
    first = float(np.real(axis[0]))
    return first if first > 0 else None


def stored_time_points(source: AnalysisSource, raw: DecodedRaw) -> TimePointsStored:
    """Which of its solver's time points the transient ``raw`` from ``source``
    holds. The one answer every reader of a transient's steps asks.

    - A run whose first stored point is after zero (a ``.tran`` start time)
      holds none of the points before it: every answer says so, and one that
      would be ``accepted`` is ``not_checked``.
    - LTspice: XVII with waveform compression on stores fewer than it accepted
      (:func:`compression_drops_points`). XVII with it off stores as many as
      its log counts as accepted (``raw/compress_1mv_off``,
      ``raw/tran_uncompressed``). LTspice 26 logs no count to compare with, and
      a build not shown is not claimed: both are not checked.
    - ngspice: every accepted time point, and none it rejected (measured on
      ngspice-42 with ``.options acct``), or under ``.options interp`` points on
      the print step, read from the run's deck
      (``result_observations.deck_ngspice_interp``); not checked without a
      deck, or where the deck holds a card that answer does not read.
    - Any other simulator: not checked.

    Blocking: it may read the run's deck, log and raw headers."""
    found = _stored_points_by_simulator(source, raw)
    start = _saved_from(raw)
    if start is None:
        return found
    late = (
        f"This run's first stored point is at t = {start:.6g} s, as a .tran start time "
        "leaves it, so no point before then is in the file and no step before it is read."
    )
    if found.stored == "accepted":
        return TimePointsStored(
            "not_checked",
            f"{late} Whether it holds every point its solver accepted after it is not checked.",
        )
    return TimePointsStored(found.stored, f"{found.why} {late}")


def _stored_points_by_simulator(source: AnalysisSource, raw: DecodedRaw) -> TimePointsStored:
    """:func:`stored_time_points` for a run that stores from zero."""
    producer = source.producer or source_producer(
        source, read_dialect=raw.dialect, reported=source_reported_build(source, raw.logs)
    )
    family = producer.family or raw.dialect
    if family == "ltspice":
        if compression_drops_points(source, raw):
            return TimePointsStored("reduced", _XVII_REDUCED)
        found = which_ltspice(producer.program, producer.build)
        if found is not None and found.generation == "xvii" and not compressed_transient(raw):
            return TimePointsStored("accepted")
        if found is None:
            why = (
                "the build that wrote it is not known, so neither whether waveform "
                "compression dropped points nor the solver's count is known. LTspice XVII "
                "stores fewer points than it accepts with compression on, and "
                "'.options plotwinsize=0' turns it off"
            )
        elif found.generation == "xvii":
            why = "this LTspice XVII run's points could not be compared with its solver's"
        else:
            why = (
                f"this build ({found.evidence}) logs no count of the steps its solver "
                "accepted, so the stored points cannot be compared with one"
            )
        return TimePointsStored(
            "not_checked",
            f"Whether this file holds every step LTspice's solver accepted is not checked: {why}.",
        )
    if family == "ngspice":
        if source.netlist is None:
            interp, unread = None, "the run's deck is not known to the server"
        else:
            interp, unread = deck_ngspice_interp(source.netlist)
        if interp:
            return TimePointsStored(
                "print_step",
                "The deck sets '.options interp', so ngspice stored this run interpolated "
                "onto the print step instead of at the time points its solver accepted: "
                "these steps are the print step's and say nothing of the solver's. Drop "
                "the option to store every accepted point.",
            )
        if interp is None:
            return TimePointsStored(
                "not_checked",
                "Whether ngspice stored every time point its solver accepted or, under "
                f"'.options interp', points on the print step is not checked: {unread}.",
            )
        return TimePointsStored("accepted")
    name = family or "the simulator that wrote it"
    return TimePointsStored(
        "not_checked",
        f"Which of its solver's time points {name} stores in a transient's file is not "
        "established, so whether these are every step it accepted is not checked.",
    )


def coarse_waveform(source: AnalysisSource, raw: DecodedRaw) -> dict[str, float] | None:
    """Whether waveform compression left ``raw``'s transient coarse
    (``coarse_compressed_waveform``), judged against the maximum step of the
    deck ``source`` names. The deck is read only for a plot already coarse by
    its run's share alone, since the deck's step can only raise the bar.
    Blocking: it may read the deck."""
    found = coarse_compressed_waveform(raw)
    if found is None or source.netlist is None:
        return found
    return coarse_compressed_waveform(raw, max_step=deck_tran_max_step(source.netlist))


def pairing_observations(
    source: AnalysisSource, logs: DecodedLog, *, reads_log: bool
) -> list[dict[str, Any]]:
    """What a read of ``source`` says of whether ``logs`` is its raw's run's
    log (``result_observations.log_pairing_observation``): nothing, or one
    observation. ``reads_log`` is whether the reply takes something from
    the log."""
    found = log_pairing_observation(
        logs.pairing, source.log, reads_log=reads_log, trusted=source.trusted_job_artifact
    )
    return [] if found is None else [dict(found)]


@dataclass(frozen=True)
class RunEndRead:
    """Whether the run that wrote a read's results ended (:func:`result_run_end`).

    ``status`` is ``ended``, ``not_ended``, ``stopped_on_failure``,
    ``unknown`` (with a ``reason``) or ``not_produced``, a job's case its job
    did not count as produced, of whose run's end nothing is said.
    ``line`` is the log's line that ended an analysis. ``job_id``,
    ``case_id``, ``reason`` (the case's failure) and ``run_end`` name a job's
    case its job did not count as produced, and ``file_reason`` why its files
    show its run did not end, where they do. ``no_results_file``: that case's
    run left none. ``simulator`` is the one that ended an analysis on a
    failure. ``said`` is the job's own observation of a file it says ended
    early (a stopped case's ``partial_raw``)."""

    status: Literal["ended", "not_ended", "stopped_on_failure", "unknown", "not_produced"]
    reason: str | None = None
    line: str | None = None
    log: str | None = None
    job_id: str | None = None
    case_id: str | None = None
    run_end: str | None = None
    file_reason: str | None = None
    no_results_file: bool = False
    simulator: str | None = None
    said: dict[str, Any] | None = None

    def observation(
        self, held: Mapping[str, Any] | None, *, runs: int = 1, files_read: bool = True
    ) -> dict[str, Any] | None:
        """What a read says of it, with ``held``, what the read's results file
        holds (:func:`results_held`): the job's own observation, or
        ``result_observations.run_end_observation``'s, which stands for
        ``runs`` runs, of which any file was read (``files_read``)."""
        if self.said is not None:
            return dict(self.said)
        found = run_end_observation(
            self.status,
            held=held,
            reason=self.reason,
            line=self.line,
            log=self.log,
            job_id=self.job_id,
            case_id=self.case_id,
            run_end=self.run_end,
            file_reason=self.file_reason,
            no_results_file=self.no_results_file,
            simulator=self.simulator,
            runs=runs,
            files_read=files_read,
        )
        return None if found is None else dict(found)


def results_held(source: AnalysisSource, raw: DecodedRaw) -> dict[str, Any] | None:
    """What the results file a read decoded holds, as a run-end observation
    says it: its points, its axis and the last value of it, and for a stepped
    plot its steps. None for a read of part of the axis (``window``), which
    does not hold the file's last point."""
    if source.window is not None:
        return None
    descriptor = raw.descriptor
    axis = descriptor.axis.name if descriptor.axis is not None else None
    held = raw_steps_held(raw)
    steps = held.count if held.count != 1 or held.parameters or held.kind else None
    last = None
    if axis is not None and raw.header.point_count and held.count:
        with contextlib.suppress(ResultError, IndexError, ValueError):
            values = raw.get_axis(held.count - 1)
            if len(values):
                last = float(np.real(values[-1]))
    return {
        "points": raw.header.point_count,
        "axis": axis,
        "last_axis_value": last,
        "steps": steps or None,
    }


async def result_run_end(
    source: AnalysisSource,
    logs: DecodedLog | None,
    state: SessionState,
    *,
    raw: DecodedRaw | None = None,
    count_not_written: bool = False,
) -> RunEndRead:
    """Whether the run that wrote ``source``'s results ended, and whether the
    simulator stopped it on a failure: the one answer for every read of a
    results file, by job or by path, and of a log.

    A job's file, read by its job or by its path
    (``experiment_store.case_at_path``), takes its case's answer: a case its
    job cannot read (``case_unreadable``) did not end, with the case's
    failure; a stopped case with its raw kept ended where its ``partial_raw``
    says, which a read by job already carries and a read by path is given.
    Any other file takes what its simulator wrote (``run_end.logged_run_end``).
    Either way a log that holds a line after which its simulator wrote no later
    point of an analysis says the run was stopped on a failure. ``raw`` is
    the results the read decoded, None for a read of the log alone;
    ``count_not_written``: the read refused them because their plot declares
    no point and holds content (``ResultCountNotWrittenError``). Where the log
    holds several runs and no ``raw`` is given, the header of the results file
    says which of them wrote it (:func:`_logged_end`), so every read, one of a
    log or a summary included, gives the one answer."""
    plot = raw.header if raw is not None else None
    declared = plot.declared_count if plot is not None else None
    if count_not_written:
        declared = 0
    log = source.log.name if source.log is not None else None
    if (found := await _job_of_file(source.raw or source.log, state)) is not None:
        job, case = found
        unreadable = case_unreadable(job, case)
        if unreadable is not None:
            return await _unproduced_case_run_end(source, logs, state, job, case, unreadable, raw)
        held = partial_raw(case)
        if held is not None:
            if source.trusted_job_artifact:
                return RunEndRead("ended")
            return RunEndRead("ended", said=partial_raw_observation(case, held))
        producer = run_producer(job, case)
        written = source.raw or case_raw_path(job, case)
        return _stopped_or_ended(
            await _logged_end(source, logs, producer, declared, plot, written), log
        )
    if source.trusted_job_artifact:
        if any(item.get("code") == "partial_raw" for item in source.observations):
            return RunEndRead("ended")
        producer = source_producer(source)
        return _stopped_or_ended(
            await _logged_end(source, logs, producer, declared, plot, source.raw), log
        )
    producer = await asyncio.to_thread(_bare_producer, source, logs, raw)
    return _as_read(await _logged_end(source, logs, producer, declared, plot, source.raw), log)


async def _logged_end(
    source: AnalysisSource,
    logs: DecodedLog | None,
    producer: Producer,
    declared: int | None,
    plot: RawPlotHeader | None,
    written: Path | None,
) -> LoggedRunEnd:
    """:func:`logged_run_end` of the results a read of ``source`` takes. Where
    its answer turns on the count they declare and the read decoded none, the
    header of ``written``, the results file, gives it. Only a file's first
    plot is read so: a read of a later one is answered when it is decoded."""
    read = logged_run_end(logs, producer, declared_points=declared, plot=plot)
    if not read.by_count or written is None or source.plot_index:
        return read
    shape = await asyncio.to_thread(first_plot_shape, written)
    if shape is None or shape.points is None:
        return read
    return logged_run_end(logs, producer, declared_points=shape.points, plot=shape)


#: The failure codes of a case whose job stopped its run before the run ended
#: by itself: a stop someone asked for, a time limit, and a kill whose exit was
#: not confirmed. A case whose process went away (``OWNER_STOPPED``) is not
#: among them: its run may have ended before, and its files say whether.
_STOPPED_BY_JOB = frozenset({"cancelled", "job_deadline", "run_timeout", "kill_unconfirmed"})


async def _unproduced_case_run_end(
    source: AnalysisSource,
    logs: DecodedLog | None,
    state: SessionState,
    job: ExperimentJob,
    case: ExperimentCase,
    unreadable: CaseUnreadable,
    raw: DecodedRaw | None,
) -> RunEndRead:
    """A file at the path of a case its job did not count as produced, in
    this order: a run the record shows did not end by itself (stopped, or
    still running) did not end; a run whose log holds a line after which its
    simulator wrote no later point of an analysis was stopped on that failure;
    a run whose files show no end did not end; any other is the job's
    unproduced case, of whose end nothing is said. The log is the case's own
    (``case.log_file``): a run that exited with a failure leaves it under
    another name than the raw's. A run that recorded no build (its
    process went away before it ended) is of the build its files name."""
    evidence = case.failure_evidence or {}
    run_end = evidence.get("run_end")
    facts: dict[str, Any] = {
        "reason": case.failure_code or unreadable.code,
        "job_id": job.job_id,
        "case_id": case.case_id,
        "run_end": run_end if isinstance(run_end, str) else None,
    }
    if unreadable.code == "run_not_finished" or case.failure_code in _STOPPED_BY_JOB:
        return RunEndRead("not_ended", **facts)
    left = await asyncio.to_thread(raw_left_evidence, source.raw or case_raw_path(job, case))
    # A file the record names and that is gone since was left all the same.
    facts["no_results_file"] = (
        not left and case.raw_file is None and RAW_LEFT_KEY not in evidence
    )
    own_log = case.log_file
    if own_log is not None and (source.log is None or own_log != source.log):
        logs = await _case_logs(source, own_log, state)
    # The case's raw, which the record names.
    named = replace(
        source, log=own_log or source.log, raw=source.raw or case_raw_path(job, case)
    )
    producer = await _case_producer(job, case, named, logs, raw)
    plot = raw.header if raw is not None else None
    declared = plot.declared_count if plot is not None else None
    read = await _logged_end(named, logs, producer, declared, plot, named.raw)
    if read.status == "stopped_on_failure":
        name = own_log.name if own_log is not None else None
        return RunEndRead(
            "stopped_on_failure", line=read.line, log=name, simulator=read.simulator, **facts
        )
    if read.status == "not_ended":
        log = own_log or source.log
        name = log.name if log is not None else None
        return RunEndRead("not_ended", log=name, file_reason=read.reason, **facts)
    return RunEndRead("not_produced", **facts)


async def _case_producer(
    job: ExperimentJob,
    case: ExperimentCase,
    source: AnalysisSource,
    logs: DecodedLog | None,
    raw: DecodedRaw | None,
) -> Producer:
    """Who ran ``case``, and where its run recorded no build, the build
    ``source``'s files name."""
    producer = run_producer(job, case)
    if producer.build is not None:
        return producer
    build = await asyncio.to_thread(source_reported_build, source, logs, decoded=True, raw=raw)
    return replace(producer, build=build)


async def _case_logs(source: AnalysisSource, log: Path, state: SessionState) -> DecodedLog | None:
    """The case's own log, decoded beside the raw the read names; None when
    it does not read. A capture of another file, so not bound to the read's
    (``snapshot_id``)."""
    identity = {k: v for k, v in (source.identity or {}).items() if k != "snapshot_id"}
    own = replace(
        source, log=log, console=None, captured=None, observations=(), identity=identity or None
    )
    try:
        return await load_logs(own, state)
    except (ResultError, OSError):
        return None


def _as_read(read: LoggedRunEnd, log: str | None) -> RunEndRead:
    """A file no job wrote: what its own files say."""
    return RunEndRead(
        read.status, reason=read.reason, line=read.line, log=log, simulator=read.simulator
    )


def _stopped_or_ended(read: LoggedRunEnd, log: str | None) -> RunEndRead:
    """A job's run, which exited by itself: stopped on a failure where its log
    says so, and not known where its log holds a run that failed and does not
    tell whether this is it. Any other answer is the job's, that it ended."""
    if read.may_have_failed:
        return RunEndRead("unknown", reason=read.reason, log=log)
    if read.status == "stopped_on_failure":
        return RunEndRead(
            "stopped_on_failure", line=read.line, log=log, simulator=read.simulator
        )
    return RunEndRead("ended")


def _bare_producer(
    source: AnalysisSource, logs: DecodedLog | None, raw: DecodedRaw | None
) -> Producer:
    """Who wrote a file read by its path: the dialect its caller named or its
    raw shows, and the build its decoded files name
    (``source_reported_build(decoded=True)``). Blocking: it may read a raw's
    header."""
    read_dialect = raw.dialect if raw is not None and raw.descriptor.dialect_evidence else None
    reported = source_reported_build(source, logs, decoded=True, raw=raw)
    return source_producer(source, read_dialect=read_dialect, reported=reported)


async def _job_of_file(
    path: Path | None, state: SessionState
) -> tuple[ExperimentJob, ExperimentCase] | None:
    """The job and case whose run wrote the file at ``path``, read by its
    path; None for a file no job of this store wrote. A job's files are in a
    folder named for the job, and so are those of the attempts that resumed
    it (``JobRecovery``), which write their runs in their lineage's first
    job's folder: a file none of that job's cases names is asked of each of
    them."""
    if path is None:
        return None
    try:
        job = await resolve_job_async(validate_job_id(path.parent.name), state)
    except (ValueError, LTSpiceMCPError):
        return None
    case = await asyncio.to_thread(case_at_path, job, path)
    if case is not None:
        return job, case
    for attempt_id in await asyncio.to_thread(_resumed_attempts, job, state):
        try:
            attempt = await resolve_job_async(attempt_id, state)
        except (ValueError, LTSpiceMCPError):
            continue
        case = await asyncio.to_thread(case_at_path, attempt, path)
        if case is not None:
            return attempt, case
    return None


def _resumed_attempts(job: ExperimentJob, state: SessionState) -> list[str]:
    """The ids of the attempts that resumed ``job``'s lineage, from its
    recovery journal, newest first; none for a job no resume can follow.
    Blocking: it reads the journal."""
    if job.recovery is None:
        return []
    try:
        journal = load_journal(Store(state.working_dir), job.recovery.root_request_id)
    except RecoveryError:
        return []
    if journal is None:
        return []
    entries = sorted(journal.resumes.values(), key=lambda entry: -entry.attempt_index)
    return [
        entry.job_id
        for entry in entries
        if entry.job_id is not None and entry.job_id != job.job_id
    ]


def last_plot(source: AnalysisSource, raw: DecodedRaw) -> tuple[str, RawPlotHeader]:
    """The name of the results file ``raw`` was read from, with the header of
    the plot the file ends in: the one plot that can hold bytes after the
    points read (``result_observations.results_tail_not_read_observation``)."""
    name = source.raw.name if source.raw is not None else "the results file"
    return name, raw.plots[-1].header


async def run_end_observations(
    source: AnalysisSource,
    logs: DecodedLog | None,
    state: SessionState,
    *,
    raw: DecodedRaw | None = None,
) -> list[dict[str, Any]]:
    """What a read says of whether the run that wrote its results ended
    (:func:`result_run_end`), and which values of a DC sweep that is not said
    to have stopped have no point (:func:`sweep_values_without_a_point`):
    nothing, or an observation of each."""
    read = await result_run_end(source, logs, state, raw=raw)
    held = await asyncio.to_thread(results_held, source, raw) if raw is not None else None
    observations = [] if (found := read.observation(held)) is None else [found]
    missing = await sweep_values_without_a_point(source, logs, state, read, raw=raw)
    if missing is not None:
        read_from = source.raw or source.log
        log_read = logs is not None and logs.section("diagnostics")["status"] == "parsed"
        # A read by the job names the job, and a read by a path that path.
        by_job = await _job_of_file(read_from, state) if source.trusted_job_artifact else None
        job_id = by_job[0].job_id if by_job is not None else None
        read_log = (
            say("sweep_values_log", path=str(read_from), job_id=job_id) if log_read else None
        )
        observations.append(
            dict(sweep_values_missing_observation([({}, missing)], read_log=read_log))
        )
    return observations


def first_plot_is_dc(raw: Path) -> bool | None:
    """Whether the first plot of the results file at ``raw`` is a DC sweep, by
    its header; None when it cannot be read. Blocking."""
    shape = first_plot_shape(raw)
    return None if shape is None else plot_analysis(shape.plot_name, shape.first_type) == "dc"


def _log_is_of_dc_sweep(source: AnalysisSource, deck: Path | None) -> bool:
    """Whether the log a read of ``source`` takes, with no raw decoded, is of a
    DC sweep: by the header of the results file, which describes its first
    plot, else by the ``.dc`` card of the deck. Blocking."""
    if source.raw is not None and not source.plot_index:
        by_header = first_plot_is_dc(source.raw)
        if by_header is not None:
            return by_header
    return deck is not None and deck_dc_sweep(deck) is not None


async def sweep_values_without_a_point(
    source: AnalysisSource,
    logs: DecodedLog | None,
    state: SessionState,
    read: RunEndRead,
    *,
    raw: DecodedRaw | None = None,
) -> SweepValuesMissing | None:
    """Which values of a DC sweep its results hold no point at
    (``result_observations.sweep_values_missing``), for every read of a
    results file or of a log: None for any other analysis, for a run ``read``
    (:func:`result_run_end`) says stopped or does not know the end of, which
    has said why its points end, and for one a job stopped with its raw kept.

    A job's file, read by its job or by its path, is answered with the deck
    its case ran and the simulator the job ran it on. ``raw`` is None for a
    read of the log alone, which a deck's ``.dc`` card says is a sweep's where
    no results file does."""
    stopped_early = read.said is not None or any(
        item.get("code") == "partial_raw" for item in source.observations
    )
    if read.status not in ("ended", "not_produced") or read.no_results_file or stopped_early:
        return None
    if raw is not None and raw.descriptor.analysis != "dc":
        return None
    if (found := await _job_of_file(source.raw or source.log, state)) is not None:
        job, case = found
        deck = case.staged_deck
        producer = await _case_producer(job, case, source, logs, raw)
    elif source.trusted_job_artifact:
        deck, producer = source.netlist, source_producer(source)
    else:
        deck, producer = None, await asyncio.to_thread(_bare_producer, source, logs, raw)
    missing = await asyncio.to_thread(
        sweep_values_missing, raw, deck, logs, producer, part_read=source.window is not None
    )
    # An operating point not found is a value of a sweep only in the log of a
    # sweep: asked here, so that no other read of a log opens the raw.
    if missing is None or raw is not None:
        return missing
    return missing if await asyncio.to_thread(_log_is_of_dc_sweep, source, deck) else None


async def log_read_observations(
    source: AnalysisSource, logs: DecodedLog, state: SessionState
) -> tuple[dict[str, Any], ...]:
    """What a read of ``source``'s log alone says of it: the source's own (a
    stopped case's ``partial_raw``), whether the log is its raw's run's, and
    whether that run ended. The one list for every reader of a log, tool or
    Python call, as :func:`read_observations` is for a reader of the raw.

    Such a reader decodes no raw, so where the log is missing and the raw's
    header names no build, the run's end is not known because the simulator
    is not (``simulator_not_known``), where a reader of the raw, which knows
    the simulator from it, says ``no_log``. Every reader refuses a missing log
    before it asks this (:func:`read_log_section`,
    :func:`require_measurements_read`)."""
    return (
        *source.observations,
        *pairing_observations(source, logs, reads_log=True),
        *await run_end_observations(source, logs, state),
    )


async def read_observations(
    source: AnalysisSource, raw: DecodedRaw, state: SessionState, *, reads_log: bool = False
) -> tuple[dict[str, Any], ...]:
    """:func:`_read_observations`, then whether the run that wrote ``raw``
    ended (:func:`run_end_observations`). The decoded raw tells the simulator,
    so a missing log is said as ``no_log`` here, where
    :func:`log_read_observations`, which decodes no raw, can only say
    ``simulator_not_known``."""
    observations = list(await asyncio.to_thread(_read_observations, source, raw, reads_log))
    observations.extend(await run_end_observations(source, raw.logs, state, raw=raw))
    return tuple(observations)


def _read_observations(
    source: AnalysisSource, raw: DecodedRaw, reads_log: bool
) -> tuple[dict[str, Any], ...]:
    """What a read of ``raw`` from ``source`` says of the results it read: the
    source's own (a stopped case's ``partial_raw``), whether the log beside
    it is its run's (``result_observations.log_pairing_observation``),
    whether waveform compression left a transient coarse
    (:func:`coarse_waveform`), whether a name it shows was read as 8-bit text
    (``result_observations.eight_bit_names_observation``), whether the file
    holds bytes after the points read
    (``result_observations.results_tail_not_read_observation``), and
    which signals
    and window a selective read kept. Blocking: it may read the deck.

    A stepped plot takes its steps' values from the log, so its read takes
    something from the log; a caller whose reply reads the log for more
    passes ``reads_log``.

    Compression is judged over a run's every point, so a windowed read, which
    holds some of them, does not judge it, and says so.
    """
    observations = list(source.observations)
    if raw.logs is not None:
        observations.extend(
            pairing_observations(
                source,
                raw.logs,
                reads_log=reads_log or stepped(raw.descriptor),
            )
        )
    found = None if source.window is not None else coarse_waveform(source, raw)
    case_id = (source.identity or {}).get("case_id")
    label = str(case_id) if case_id else (source.raw.name if source.raw else "this run")
    if (names := eight_bit_names_observation([(label, raw.header)], run_cap=1)) is not None:
        observations.append(dict(names))
    tail = results_tail_not_read_observation([last_plot(source, raw)], run_cap=1)
    if tail is not None:
        observations.append(dict(tail))
    if found is not None:
        observations.append(dict(coarse_waveform_observation([(label, found)], run_cap=1)))
    elif compression_drops_points(source, raw):
        observations.append(dict(compressed_xvii_observation([label], run_cap=1)))
    if source.signals is not None:
        observations.append(
            {
                "code": "signals_chosen",
                "kind": "provenance",
                "detail": (
                    f"Read with signals={list(source.signals)}: this result holds the "
                    "traces they read, the plot's first variable (its axis, where it has "
                    "one) and any step parameters, and no other trace."
                ),
            }
        )
    if source.window is not None:
        start, end = ("None" if bound is None else f"{bound:g}" for bound in source.window)
        unjudged = (
            " Whether waveform compression left the run coarse "
            "(coarse_compressed_waveform) is judged over all of a run's points, so it "
            "was not judged here: read the run without window to see it."
            if compressed_transient(raw)
            else ""
        )
        observations.append(
            {
                "code": "window_chosen",
                "kind": "provenance",
                "detail": (
                    f"Read with window=({start}, {end}): this result holds the points of "
                    "its axis from the start to the end, in each step, and no other "
                    f"point.{unjudged}"
                ),
            }
        )
    return tuple(observations)


_analysis_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "ltspice-mcp.analysis-deadline",
    default=None,
)


@contextlib.contextmanager
def analysis_deadline(deadline: float | None):
    """Bound every result parse under this block to one monotonic deadline.

    Ambient on purpose, and the only thing about a read that is: a deadline is
    a property of the CALL, and every parse below it — the raw, the log, a
    digest — has to answer to the same one. Nothing takes a deadline argument
    that this could contradict. What a read is reading, by contrast, travels as
    an argument: an ambient source would let a call name one file and read
    another.
    """
    token = _analysis_deadline.set(deadline)
    try:
        yield
    finally:
        _analysis_deadline.reset(token)


def run_selectors_beside_path(
    *,
    run_index: int = 0,
    case_id: str | None = None,
    other_raw: str | None = None,
    case_ids: bool = False,
) -> str | None:
    """Why a read of the results file at a path refuses these selectors, or
    None when it takes them.

    The one answer for every reader that takes a path or a job_id:
    ``inspect(kind="results")``, ``plot_waveform``, ``analyze_results`` and
    the Python API's ``load_raw``, ``measurements`` and ``device_op_points``.
    A path names one file, while ``run_index``, ``case_id``, ``other_raw``
    and ``analyze_results``' ``runs={case_ids}`` (``case_ids``) choose within
    a job; beside a path the file would be read as though they had not been
    sent. ``run_index`` 0 is its default and chooses nothing.
    ``analyze_results``' list of runs is not refused: a run a path does not
    hold is reported missing, as for a job.
    """
    sent = [
        name
        for name, chosen in (
            ("run_index", run_index != 0),
            ("case_id", case_id is not None),
            ("other_raw", other_raw is not None),
            ("runs={case_ids}", case_ids),
        )
        if chosen
    ]
    if not sent:
        return None
    one = len(sent) == 1
    names = sent[0] if one else f"{', '.join(sent[:-1])} and {sent[-1]}"
    return (
        f"{names} {'chooses' if one else 'choose'} within a job and "
        f"{'needs' if one else 'need'} its job_id, but path names one results file: "
        f"leave {'it' if one else 'them'} out to read that file, or pass the job's "
        "job_id instead of path."
    )


async def resolve_experiment_run(
    job_id: str,
    state: SessionState,
    *,
    run_index: int | None = None,
    case_id: str | None = None,
    require_raw: bool = True,
    other_raw: OtherRawKind | None = None,
) -> RunContext:
    """Resolve a case of an experiment job that can be read (``case_unreadable``)."""
    job = await resolve_job_async(job_id, state)
    return await experiment_run_context(
        job,
        state,
        run_index=run_index,
        case_id=case_id,
        require_raw=require_raw,
        other_raw=other_raw,
    )


def _no_raw_result(job_id: str, case: ExperimentCase) -> str:
    """Why ``case`` has no raw result to read (``failure_summary``), and the
    log it left when there is one. A case that produced has none where its
    results are in its log alone; any other did not count as produced,
    whatever its run left, which its failure says (``run_end.RunLeft``)."""
    if case.status == "produced":
        why = f"Experiment case {case.case_id!r} of job {job_id!r} did not produce a raw result: "
    else:
        why = (
            f"Case {case.case_id!r} of job {job_id!r} did not count as produced, so no "
            "read of the job takes its results: "
        )
    text = f"{why}{failure_summary(case)}"
    if case.log_file is not None:
        text += f". Its log is {case.log_file}"
    return text


def partial_raw_observation(case: ExperimentCase, held: dict[str, Any]) -> dict[str, Any]:
    """What a read of a stopped case's kept raw says of it: every value ends
    at the last point the raw was cut to. ``held`` is ``partial_raw(case)``."""
    stop = case.failure_code or case.status
    reached = points_reached(held.get("points"), held.get("axis"), held.get("last_axis_value"))
    return {
        "code": "partial_raw",
        "kind": "coverage",
        "detail": (
            f"Case {case.case_id} was stopped ({stop}) before its run ended; its raw was "
            f"kept with its first {reached}, and every value read from it ends there."
        ),
        "evidence": {"case_id": case.case_id, "stop": stop, **held},
    }


CaseUnreadableCode = Literal["run_not_finished", "raw_not_produced"]


@dataclass(frozen=True, kw_only=True)
class CaseUnreadable:
    """Why a case of a job cannot be read now (``case_unreadable``).

    ``run_not_finished``: its run has not ended, so wait for it.
    ``raw_not_produced``: its run ended without results a read takes;
    ``detail`` is its failure summary. Only a case whose simulator's exit was
    not confirmed may have them later, and its detail says so. ``evidence`` is what a
    running case's simulator has written so far (``run_progress``' fields),
    when ``case_refusal`` read it."""

    code: CaseUnreadableCode
    detail: str
    evidence: dict[str, Any] | None = None

    def error(self, job: ExperimentJob, case: ExperimentCase) -> ResultError:
        """The error a read of one case raises with this reason."""
        if self.code == "run_not_finished":
            return RunNotFinishedError(self.detail)
        return ResultError(_no_raw_result(job.job_id, case))


def case_unreadable(
    job: ExperimentJob,
    case: ExperimentCase,
    *,
    require_raw: bool = False,
) -> CaseUnreadable | None:
    """Why ``case`` of ``job`` cannot be read now, or None when it can.

    The one answer to "can this case be read, and if not, why", for every read
    of a job's case: ``inspect(kind="results")``, ``plot_waveform``,
    ``analyze_results``, the Python API's raw and log reads, and
    ``jobs(place_beside_sheet)``. It is the case's own answer, whatever its
    job's status or its sibling cases: a case that produced, or that was
    stopped and kept what its run wrote (``partial_raw``), is read.

    A case is final once its status is terminal. The coordinator sets a
    produced status last, after the end-of-run checks
    (``ExperimentRunner._end_of_run``) have read the log, set ``raw_file`` and
    ``log_file`` and checked the raw, and after the result digest; a stopped
    case gets its terminal status after its kept raw is cut and recorded. Until
    then the case reads ``submitted`` or ``running`` here and in its record,
    so a case whose files may still change is never read. On WSL the run files
    are on the Windows side and the reads take them over ``/mnt``; the
    simulator has exited before its outcome reaches the coordinator, and no
    copy follows, so a terminal case's files are final there too.

    A case stopped with its exit unconfirmed (``kill_unconfirmed``) is terminal
    with no raw; a late exit may then keep its partial raw, and the case is
    read from then on. That holds whatever the job's status, as it did when
    this gate was the job's.

    ``require_raw``: the read takes the case's raw (a chart, a raw read), so a
    case that has none is not read, as one that produced none is not; a read
    of its log alone (False) takes it.

    A summary also takes a case its simulator stopped before its first
    solution, which needs the case's files read: :func:`case_refusal` answers it.
    """
    if case.status not in TERMINAL_CASE_STATUSES:
        return CaseUnreadable(
            code="run_not_finished", detail=_not_finished(job, case, None, read=False)
        )
    if case.status == "produced" or partial_raw(case) is not None:
        if not require_raw or case.raw_file is not None:
            return None
        detail = _no_raw_result(job.job_id, case)
    else:
        detail = _failure_detail(case)
    return CaseUnreadable(code="raw_not_produced", detail=detail)


def _failure_detail(case: ExperimentCase) -> str:
    """Why a case whose run ended without results has none: its failure
    summary, and when its simulator's exit was not confirmed, that a late exit
    may still keep its raw."""
    detail = failure_summary(case)
    if case.failure_code == "kill_unconfirmed" and not any(
        item.get("code") == "late_simulator_exit" for item in case.observations
    ):
        detail += (
            ". Its simulator's exit was not confirmed: if the run keeps a stopped "
            "case's raw (execution.keep_partial_raw), the case is read once the "
            "simulator exits"
        )
    return detail


async def case_refusal(
    job: ExperimentJob,
    case: ExperimentCase,
    *,
    require_raw: bool = False,
    summary_in: SessionState | None = None,
) -> CaseUnreadable | None:
    """``case_unreadable``, with what a running case's simulator has written so
    far (``experiment_runner.live_run_progress``), read off the loop. The
    answer is ``case_unreadable``'s; only the refusal's wording gains the
    facts.

    One read takes a case ``case_unreadable`` leaves out, and it is answered
    here because the case's files are read for it: a summary (``summary_in``,
    the session whose reads it uses) of a run its simulator stopped before its
    first solution (:func:`_ended_without_a_point`), whose log it then
    summarises. A case that failed any other way may have left points, which no
    read of the job takes."""
    refusal = case_unreadable(job, case, require_raw=require_raw)
    if (
        summary_in is not None
        and refusal is not None
        and refusal.code == "raw_not_produced"
        and await _ended_without_a_point(job, case, summary_in)
    ):
        return None
    if refusal is None or refusal.code != "run_not_finished" or case.status == "queued":
        return refusal
    from ltspice_mcp.lib.experiment_runner import live_run_progress

    progress = (await live_run_progress(job, case_ids={case.case_id})).get(case.case_id)
    return CaseUnreadable(
        code="run_not_finished",
        detail=_not_finished(job, case, progress, read=True),
        evidence=progress["evidence"] if progress is not None else None,
    )


async def _ended_without_a_point(
    job: ExperimentJob, case: ExperimentCase, state: SessionState
) -> bool:
    """Whether ``case``'s run was ended by its simulator, not by its job or a
    kill, and left a results file that a read finds to hold no point.

    The log ``case`` kept shows who ended it: LTspice's end line, or a line on
    which its simulator ended an analysis (``LoggedRunEnd.by_its_simulator``). A killed
    run's log has neither, whatever else it says; nor has that of a deck
    LTspice refused before it solved anything, which a run killed that early
    leaves too. A file that holds points, holds bytes that are not read as
    points, or does not read is not one that holds none."""
    raw = case_raw_path(job, case)
    if raw is None or case.log_file is None or case.failure_code in _STOPPED_BY_JOB:
        return False
    source = source_for_run(_case_context(job, case, state, raw=None))
    try:
        logs = await load_logs(source, state)
        producer = await _case_producer(job, case, replace(source, raw=raw), logs, None)
        # Asked of a file with no point, which the read below shows it to be.
        if not logged_run_end(logs, producer, declared_points=0).by_its_simulator:
            return False
        await load_raw(source_for_run(_case_context(job, case, state, raw=raw)), state)
        return False
    except (AnalysisDeadlineExceeded, ParserCleanupError):
        # Neither says anything of the files.
        raise
    except (ResultError, OSError) as exc:
        # Not a subclass of it: those say of the file that it holds bytes
        # after its header, or no signal.
        return type(exc) is ResultHoldsNoPointError


def _not_finished(
    job: ExperimentJob, case: ExperimentCase, progress: dict[str, Any] | None, *, read: bool
) -> str:
    """The refusal of a read of a case whose run has not finished: the case,
    what its simulator has written so far (``progress``, when ``read`` read
    it), and the wait."""
    head = f"Case {case.case_id!r} of job {job.job_id!r} "
    if case.status == "queued":
        written = "has not started yet (queued), so its results cannot be read yet."
    else:
        written = "has not finished, so its results cannot be read yet. " + (
            progress["detail"]
            if progress is not None
            else "What its simulator has written so far could not be read."
            if read
            else "Its run_progress in jobs(action='status', job_id=...) says what its simulator has "
            "written so far."
        )
    return (
        f"{head}{written} It is read once its run ends and the checks made then have "
        f"run: wait for it with jobs(action='wait', job_id='{job.job_id}', "
        "wait_for='runs'). The job's cases that have finished can be read now."
    )


async def experiment_run_context(
    job: ExperimentJob,
    state: SessionState,
    *,
    run_index: int | None = None,
    case_id: str | None = None,
    require_raw: bool = True,
    other_raw: OtherRawKind | None = None,
) -> RunContext:
    """``resolve_experiment_run`` for a caller already holding the job.

    Carries the producing simulator and case provenance into the explicit
    source passed to each reader, independently of session defaults.
    Log readers can opt out of requiring RAW; case readiness is unchanged.
    ``other_raw`` reads the case's other raw of that kind in place of its raw,
    as its run row's ``other_raws`` lists it, and raises
    :class:`OtherRawNotWritten` when the run wrote none.
    """
    _, context = await readable_case(
        job,
        state,
        run_index=run_index,
        case_id=case_id,
        require_raw=require_raw,
        other_raw=other_raw,
    )
    return context


async def readable_case(
    job: ExperimentJob,
    state: SessionState,
    *,
    run_index: int | None = None,
    case_id: str | None = None,
    require_raw: bool = True,
    other_raw: OtherRawKind | None = None,
) -> tuple[ExperimentCase, RunContext]:
    """The case of ``job`` that ``case_id``, else ``run_index``, names, and what
    a read of it takes, once it can be read (``case_refusal``). Raises
    ``RunNotFinishedError`` for a case whose run has not finished, else
    ``ResultError``."""
    case = experiment_case(job, run_index=run_index, case_id=case_id)
    refusal = await case_refusal(job, case, require_raw=require_raw)
    if refusal is not None:
        raise refusal.error(job, case)
    return case, case_run_context(job, case, state, require_raw=require_raw, other_raw=other_raw)


def experiment_case(
    job: ExperimentJob, *, run_index: int | None = None, case_id: str | None = None
) -> ExperimentCase:
    """The case of ``job`` that ``case_id``, else ``run_index`` (default 0),
    names. Whether it can be read is its own answer (``case_unreadable``).
    Raises ``ResultError``.
    """
    if case_id is None and run_index is None:
        run_index = 0
    matches = [
        case
        for case in job.cases
        if (case_id is not None and case.case_id == case_id)
        or (case_id is None and case.run_index == run_index)
    ]
    if not matches:
        selector = f"case_id={case_id!r}" if case_id is not None else f"run_index={run_index}"
        raise ResultError(f"Experiment job {job.job_id!r} has no case matching {selector}")
    return matches[0]


@dataclass(frozen=True, kw_only=True)
class UnmatchedRun:
    """A run a selection named that its job does not hold: a case id
    (``case_not_found``) or a run index (``run_not_found``)."""

    case_id: str | None
    run_index: int | None
    code: Literal["case_not_found", "run_not_found"]


def select_cases(
    job: ExperimentJob, runs: Literal["all"] | Sequence[int] | CaseIds
) -> tuple[list[ExperimentCase], list[UnmatchedRun]]:
    """The cases of ``job`` that a ``runs`` value names, in the job's order,
    and each run it names that the job does not hold.

    The one reading of the ``runs`` grammar of a job's source: ``"all"``, a
    list of run indices, or ``{case_ids: [...]}`` (any object with a
    ``case_ids`` list). ``analyze_results`` and ``plot_waveform`` both select
    a job's cases through it, so one selection reads the same cases in both.
    Whether each selected case can be read is the case's own answer
    (``case_unreadable``), asked by the caller.
    """
    if isinstance(runs, str):
        return list(job.cases), []
    if isinstance(runs, Sequence):
        wanted_indices = set(runs)
        selected = [case for case in job.cases if case.run_index in wanted_indices]
        found_indices = {case.run_index for case in selected}
        return selected, [
            UnmatchedRun(case_id=None, run_index=index, code="run_not_found")
            for index in sorted(wanted_indices - found_indices)
        ]
    wanted = set(runs.case_ids)
    selected = [case for case in job.cases if case.case_id in wanted]
    found = {case.case_id for case in selected}
    return selected, [
        UnmatchedRun(case_id=case_id, run_index=None, code="case_not_found") for case_id in sorted(wanted - found)
    ]


def case_run_context(
    job: ExperimentJob,
    case: ExperimentCase,
    state: SessionState,
    *,
    require_raw: bool = True,
    other_raw: OtherRawKind | None = None,
) -> RunContext:
    """``experiment_run_context`` for a caller already holding the case, which
    it has asked can be read (``case_refusal``). A caller reading every case of
    a job takes each this way rather than finding it again by its id."""
    refusal = case_unreadable(job, case, require_raw=require_raw)
    if refusal is not None:
        raise refusal.error(job, case)
    return _case_context(job, case, state, raw=case.raw_file, other_raw=other_raw)


def _case_context(
    job: ExperimentJob,
    case: ExperimentCase,
    state: SessionState,
    *,
    raw: Path | None,
    other_raw: OtherRawKind | None = None,
) -> RunContext:
    """``case``'s files and facts as a read takes them, with ``raw`` as its
    results file; whether the case can be read was answered by the caller."""
    job_id = job.job_id
    if other_raw is not None:
        if raw is None or other_raw not in case.other_raws:
            raise OtherRawNotWritten(
                f"Experiment case {case.case_id!r} of job {job_id!r} wrote no {other_raw} "
                f"raw; its run row's other_raws lists {sorted(case.other_raws) or 'none'}",
                show_hint=False,
            )
        raw = other_raw_path(raw, other_raw)
    held = partial_raw(case)
    identity: dict[str, Any] = {
        "case_id": case.case_id,
        "run_index": case.run_index,
        "assignments": dict(case.assignments),
        "circuit": case.circuit,
        "deck_sha256": case.deck_sha256,
    }
    if case.native_statistics is not None:
        identity["native_statistics"] = case.native_statistics.public()
    if other_raw is not None:
        identity["other_raw"] = other_raw
    dialect = dialect_for_job(job, state)
    recorded = case.log_file or case.raw_file
    if recorded is not None:
        console = recorded.with_suffix(".exe.log")
    elif job.output_folder is not None and case.run_token:
        console = job.output_folder / f"{case.run_token}.exe.log"
    else:
        console = None
    return RunContext(
        raw=raw,
        log=case.log_file,
        netlist=case.staged_deck,
        circuit_path=case.circuit_path,
        dialect=dialect,
        identity=identity,
        console=console,
        simulator_version=case.simulator_version,
        observations=(
            *((partial_raw_observation(case, held),) if held is not None else ()),
            *(item for item in case.observations if item.get("code") in READ_BY_JOB),
        ),
        producer=run_producer(job, case),
        device_table_withheld=next(
            (item for item in case.observations if item.get("code") == "logopinfo_withheld"),
            None,
        ),
    )


@dataclass(frozen=True, kw_only=True)
class CaseUnread:
    """Why a selected case of a job is not read: ``case_refusal``'s reason
    (``run_not_finished`` or ``raw_not_produced``, with what a running case's
    simulator has written so far as ``evidence``), or
    ``other_raw_not_written``. ``log`` is the case's log alone, for a summary's
    read to say how the run ended (``result_run_end``); None for any other
    read, and for a case that has not ended or kept no log."""

    code: str
    detail: str
    evidence: dict[str, Any] | None = None
    log: AnalysisSource | None = None


async def read_selected_case(
    job: ExperimentJob,
    case: ExperimentCase,
    state: SessionState,
    *,
    require_raw: bool,
    other_raw: OtherRawKind | None = None,
    reads_why_it_ended: bool = False,
) -> RunContext | CaseUnread:
    """What a read of ``case``, selected from ``job`` by ``select_cases``,
    takes, or why it is not read. The one answer ``analyze_results`` and
    ``plot_waveform`` give each case a ``runs`` selection names. Whether the
    case can be read is its own answer (``case_refusal``), whatever its job's
    status.

    ``require_raw`` is where the two differ: analyze_results reads a case
    without a raw (False), because a log recipe reads its log alone, and a
    chart draws only a raw (True), so a case without one is not drawn.
    ``reads_why_it_ended``: the read is a summary, which also takes a case
    whose run its simulator stopped before its first solution
    (:func:`case_refusal`'s ``summary_in``), and says of one it
    leaves out how its run ended (:class:`CaseUnread`'s ``log``).
    """
    refusal = await case_refusal(
        job, case, require_raw=require_raw, summary_in=state if reads_why_it_ended else None
    )
    if refusal is not None:
        log = None
        if reads_why_it_ended and refusal.code == "raw_not_produced" and case.log_file is not None:
            log = source_for_run(_case_context(job, case, state, raw=None))
        return CaseUnread(
            code=refusal.code, detail=refusal.detail, evidence=refusal.evidence, log=log
        )
    # A case only a summary takes gives the file its run left, which holds no
    # point; any other gives the raw its record has, or none.
    raw = case.raw_file
    if case_unreadable(job, case, require_raw=require_raw) is not None:
        raw = case_raw_path(job, case)
    try:
        return _case_context(job, case, state, raw=raw, other_raw=other_raw)
    except OtherRawNotWritten as exc:
        return CaseUnread(code=exc.code, detail=str(exc))


def resolve_analysis_source(
    state: SessionState,
    *,
    raw_file: str,
    plot_index: int = 0,
    dialect: str | None = None,
) -> AnalysisSource:
    """The source a reader of a raw's own points takes for a ``raw_file`` its
    caller gave.

    The caller-path route: the path is untrusted input and goes through
    ``safe_path``. A caller that already resolved a run uses ``source_for_run``
    instead — this one deliberately cannot reach a job's artifacts. A reader
    that can answer from a log alone asks :func:`source_for_path`.
    """
    return source_for_raw_path(
        state.resolve_path(raw_file), state, plot_index=plot_index, dialect=dialect
    )


def dialect_for_job(job: ExperimentJob, state: SessionState) -> str | None:
    """Raw dialect for the simulator ``job`` actually ran on.

    A per-run simulator override can differ from the session default (and a
    persisted job may be read back under a different default), so the job's own
    recorded simulator wins. Resolved from the recorded name string, so a
    persisted ngspice job read back with only LTspice installed still parses
    with the ngspice dialect — the producing simulator need not remain
    configured. An unrecorded producer has no dialect evidence; the captured
    writer or an explicit caller selection must determine it instead.
    """
    simulator = getattr(job, "simulator", None)
    if simulator:
        return dialect_for_simulator_name(simulator)
    return None


def run_producer(job: ExperimentJob, case: ExperimentCase) -> Producer:
    """Who wrote a case's log: the simulator the job recorded, the build the
    case's run named in its own output, and the program the job launched.

    The one answer for a case, so the classification stored on its run row when
    the run ended and a later read of its log (the ``summary`` recipe) choose the
    same rules (``log_conditions.rules_for``).
    """
    executable = job.simulator_executable
    return Producer(
        family=dialect_for_simulator_name(job.simulator) if job.simulator else None,
        build=case.simulator_version,
        program=executable.path if executable is not None else None,
    )


def source_producer(
    source: AnalysisSource, *, read_dialect: str | None = None, reported: str | None = None
) -> Producer:
    """Who wrote ``source``'s log: a job case's recorded producer
    (``run_producer``). For a bare path, the dialect its caller named or, when
    it named none, the one its raw's header shows (``read_dialect``, only with
    evidence), and the build its files name (``reported``, from
    ``reported_build``); a bare path records no program. With neither, a build
    that names LTspice (``which_ltspice``) is LTspice's: LTspice 26 writes an
    empty results file for a run it stopped before its first point, so its
    log's banner is all that names the writer."""
    if source.producer is not None:
        return source.producer
    family = source.dialect or source.explicit_dialect or read_dialect
    if family is None and reported is not None and which_ltspice(None, reported) is not None:
        family = "ltspice"
    return Producer(family=family, build=source.simulator_version or reported, program=None)


#: What a read of a log's device table by path says of an empty one, for an
#: .op run: LTspice 24 and later print the table for one under the option
#: (recorded: log/device_op, and log/device_op_numdgt_off without it).
DEVICE_TABLE_REQUEST_UNKNOWN = (
    "The log holds no device operating-point table (gm, vth, vdsat of each "
    "semiconductor). LTspice 24 and later print it for an .op run only under "
    "'.options logopinfo', and it is not known whether this run asked for it: a log "
    "read by its path has no job record that says so, so an empty table here is not "
    "evidence that the circuit has no semiconductor devices. Read the run by its "
    "job_id, which says whether the option was withheld, or rerun it with the "
    "option. On LTspice add '.options logopinfo' to the deck (run_experiments adds "
    "it to an .op run on a build it knows to be LTspice 24 or later); on ngspice "
    ".save them, e.g. '.save all @m1[gm] @m1[gds] @m1[id]'."
)


#: The same for a run whose analysis is not known to be an .op. With the option,
#: a .tran run prints no table on either build (recorded: log/device_op_tran);
#: no recording shows whether a .dc sweep or another analysis prints one, so no
#: rerun of this analysis is promised to give it.
DEVICE_TABLE_NOT_OP = (
    "The log holds no device operating-point table (gm, vth, vdsat of each "
    "semiconductor). LTspice 24 and later print it for an .op run under "
    "'.options logopinfo'; with the option, a .tran run prints none, and no "
    "recording shows whether {analysis} prints one. It is not known whether this "
    "run asked for it either: a log read by its path has no job record that says "
    "so. So an empty table here is not evidence that the circuit has no "
    "semiconductor devices. For the table, run the circuit's bias point as an .op "
    "with '.options logopinfo'."
)


async def device_table_unread(
    source: AnalysisSource,
    *,
    family: str | None,
    devices: bool | None = None,
    analysis: str | None = None,
    logs: DecodedLog | None = None,
) -> dict[str, Any] | None:
    """Why a read of ``source``'s log found its device operating-point table
    empty, where the reason is not "the circuit has no such device"; None
    where an empty table means that, or no table was ever to be printed.

    The one answer every route that reads the table gives with an empty one
    (the operating-point recipe, a device parameter's value, the Python API's
    ``device_op_points``). LTspice 24 and later print the table only under
    ``.options logopinfo``, and LTspice XVII always (recorded:
    log/device_op_numdgt_off). By job, the case's run says whether the server
    withheld the option (``logopinfo_withheld``, relayed as the run gave it);
    a case without it was given the option, or ran on a build that needs none.
    By path no job record says whether the run asked for the table, so that
    is said where the log's first line names an LTspice 24 or later, the
    builds that print it only when asked. A log with no such banner is not
    one: LTspice 26 opens every log with it, XVII prints the table unasked,
    and an ngspice log never holds one (its device values are traces of its
    raw). ``family`` is the dialect the caller read the run in; a simulator
    that is not LTspice gets no reason. ``devices`` is what the caller knows
    of the run's semiconductors (an LTspice raw's terminal currents): False,
    an empty table means none, and no reason is given; None, not known.
    ``analysis`` is the run's, where the caller has its raw (``"op"``,
    ``"dc"``): only an .op is recorded printing the table, so the reason for
    any other analysis, or one not known, promises no rerun of it. ``logs``
    is the decoded log, where the caller has it: one that is another run's
    names no build of this run."""
    if family not in (None, "ltspice") or devices is False:
        return None
    if source.trusted_job_artifact:
        withheld = source.device_table_withheld
        return dict(withheld) if withheld is not None else None
    build = await asyncio.to_thread(source_reported_build, source, logs, banner_only=True)
    found = which_ltspice(None, build)
    if found is None or found.generation != "current":
        return None
    detail = (
        DEVICE_TABLE_REQUEST_UNKNOWN
        if analysis == "op"
        else DEVICE_TABLE_NOT_OP.format(
            analysis="this run's analysis"
            if analysis is None
            else "a .dc sweep"
            if analysis == "dc"
            else f"a {analysis} run"
        )
    )
    return {"code": "device_table_request_unknown", "kind": "coverage", "detail": detail}


async def answer_measurements(
    source: AnalysisSource, table: MeasurementsOutput, *, producer: Producer | None = None
) -> MeasurementsOutput:
    """``source``'s log measurements ``table`` with the field holding each
    one's result named (``log_parser.answered_measurements``), from who wrote
    the log and the run's deck where it is known. Every reader of a
    measurement reads it through here. ``producer`` is the one a caller has
    already resolved (the summary's, read with the build its files name);
    otherwise it is :func:`source_producer`'s, as a log-only reader opens no
    source file in this process: a bare path then names no build here, and
    ``answered_measurements`` reads the build the log's own first line names,
    which the decoder found (``printed_by``); a log that names none is read
    with every recorded build's rules (``log_conditions.rules_for``), which
    agree on every recorded form."""
    cards = await asyncio.to_thread(measurement_cards, source.netlist)
    return answered_measurements(table, producer or source_producer(source), cards)


def reported_version(
    state: SessionState,
    executable: SimulatorExecutable | None,
) -> tuple[str, dict[str, str]] | None:
    """The build the latest run on this same executable reported, and which run.

    Read from the jobs this session holds, its own and the recent ones loaded
    at startup, so it is a run's own output rather than a probe: asking the
    executable would launch the simulator. None until a run on this build has
    finished and named itself.
    """
    if executable is None:
        return None
    # A snapshot: a worker thread reads this too, while the loop adds jobs.
    jobs = tuple(state.all_jobs.values())
    latest = max(
        (
            (case.completed_at or job.started_at, job, case)
            for job in jobs
            if same_executable(job.simulator_executable, executable)
            for case in job.cases
            if case.simulator_version
        ),
        key=lambda run: run[0],
        default=None,
    )
    if latest is None:
        return None
    _, job, case = latest
    assert case.simulator_version is not None
    return case.simulator_version, {"job_id": job.job_id, "case_id": case.case_id}


def cp1252_ltspice(state: SessionState, executable: SimulatorExecutable | None) -> str | None:
    """The evidence that ``executable`` is an LTspice before 24, which decodes
    decks as cp1252, or None.

    LTspice XVII and earlier read a deck as cp1252, so a UTF-8 micro sign
    (C2 B5) reaches them as the two characters ``Âµ`` and loses its scale;
    LTspice 24 and later read the UTF-8 they write. The answer is
    ``simulator_build.which_ltspice``'s, from the executable itself and
    the build the latest run on it reported, the one
    ``inspect(kind="capabilities")`` reports. Neither launches the simulator.
    Any other simulator, or an LTspice nothing shows to be one before 24,
    answers None. The answer names the evidence, for a finding to cite.
    """
    if executable is None:
        return None
    # The executable itself answers without the scan of every recorded run.
    found = which_ltspice(executable.path, None)
    if found is None or not found.before_24:
        found = which_ltspice(executable.path, reported_build_of(state, executable))
    return found.evidence if found is not None and found.before_24 else None


def session_ltspice_builds(state: SessionState) -> dict[str, str | None]:
    """The recorded LTspice builds this session may run, by the name
    ``stored_values`` gives them, each with the note a statement about it
    carries: its detected LTspice and each named executable of the LTspice
    family, identified as ``cp1252_ltspice`` identifies one
    (``simulator_build.which_ltspice``, from the executable and the build its
    latest run reported). One before 24 is LTspice XVII and a later one
    LTspice 26, each with no note; LTspice IV, which has no recording, is
    LTspice XVII with a note that says so (``stored_values.stated_build``).
    Where two executables give one build, the one with no note is kept. One
    whose build nothing shows is not known to read alike: it stands for every
    recorded build, with the note ``stored_values.UNIDENTIFIED``. A session
    with no LTspice may run none, so a reply states no build's reading to it.

    Blocking: identifying an executable may read its program file."""
    identified: dict[str, str | None] = {}
    unidentified = False
    # Keyed by family, and a named executable by its selector (ltspice:xvii),
    # as every other reader of the session's LTspice keys them.
    for selector, simulator in state.offered_simulators.items():
        if selector.partition(":")[0] != "ltspice":
            continue
        executable = executable_identity(simulator)
        program = executable.path if executable is not None else None
        found = which_ltspice(program, None)
        if found is None or not found.before_24:
            found = which_ltspice(program, reported_build_of(state, executable)) or found
        stated = stored_values.stated_build(found.generation) if found is not None else None
        if stated is None:
            unidentified = True
        else:
            build, note = stated
            if build not in identified or note is None:
                identified[build] = note
    builds: dict[str, str | None] = {build: identified[build] for build in sorted(identified)}
    if unidentified:
        for build in stored_values.BUILDS:
            builds.setdefault(build, stored_values.UNIDENTIFIED)
    return builds


def reported_build_of(state: SessionState, executable: SimulatorExecutable | None) -> str | None:
    """The build the latest run on ``executable`` reported (``reported_version``),
    without which run did."""
    reported = reported_version(state, executable)
    return reported[0] if reported is not None else None


def request_ltspice(state: SessionState, simulator: type | None = None) -> type | None:
    """The LTspice that serves a request running on ``simulator`` (None: a
    request that names none): ``simulator`` when it is an LTspice, else the
    session's default when it is one, else the detected LTspice; None when
    the session has no LTspice.

    The one answer for every route that needs an LTspice the request did not
    name: the sheet export of a run (``deck_prep``), of ``edit_schematic``,
    and ``verify_circuit``'s exports and cp1252 reader. While
    ``[simulator] default`` takes a family only, the default LTspice is the
    detected one, so this is ``available_simulators["ltspice"]`` for a request
    that names none; the session's symbol library, built before a session
    exists (``engine.session_symbol_library``), reads that same class.
    """
    from ltspice_mcp.lib.simulator import is_ltspice

    if is_ltspice(simulator):
        return simulator
    if is_ltspice(state.default_simulator):
        return state.default_simulator
    return state.available_simulators.get("ltspice")


def session_reader(state: SessionState) -> SemanticProfile:
    """Who reads a deck the session checks without running it
    (``verify_circuit``, ``inspect``'s net query): the family a
    ``run_experiments`` call with no override would run it on, that family's
    executable (``deck_producer``), ngspice's mode, and for LTspice where
    that build finds a bare name (``ltspice_library_of``,
    ``ltspice_search_path_of``). Blocking: call off the loop.

    A family with no reader profile (QSPICE, Xyce), or none detected, is read
    as LTspice reads a deck, as every deck was before the readers were told
    who reads it, except for which definition of a subcircuit defined twice
    is in force: that is the family's own answer (``definitions_of``), which
    for QSPICE and Xyce is not recorded."""
    from ltspice_mcp.lib.hierarchy import SUPPORTED_FAMILIES, SemanticProfile
    from ltspice_mcp.lib.simulator import (
        DEFAULT_FAMILY,
        family_for,
        ltspice_library_of,
        ltspice_search_path_of,
        run_ngbehavior,
    )

    detected = family_for(None, state.default_simulator)
    family = detected
    if family not in SUPPORTED_FAMILIES:
        family = DEFAULT_FAMILY
    # The executable a run with no override uses: the default, when it is of
    # this family, else the session's executable of the family.
    simulator = (
        state.default_simulator
        if family_for(None, state.default_simulator) == family
        else state.available_simulators.get(family)
    )
    return SemanticProfile.of(
        deck_producer(state, family, simulator),
        run_ngbehavior(simulator) if family == "ngspice" else None,
        definitions_of=(
            deck_producer(state, detected, state.default_simulator)
            if detected is not None and detected != family
            else None
        ),
        library=ltspice_library_of(simulator),
        search_path=ltspice_search_path_of(simulator, state.config.ltspice_ini),
    )


def stand_in_reader(state: SessionState, reads: Producer) -> SemanticProfile:
    """Who reads a deck that ``reads``, a family with no reader profile
    (QSPICE, Xyce), will run: LTspice, as :func:`session_reader` reads such a
    deck, with ``reads``'s own answer for which definition of a subcircuit
    defined twice is in force. The profile says it stands in. Blocking."""
    from ltspice_mcp.lib.hierarchy import SemanticProfile
    from ltspice_mcp.lib.simulator import DEFAULT_FAMILY

    return SemanticProfile.of(
        deck_producer(state, DEFAULT_FAMILY, state.available_simulators.get(DEFAULT_FAMILY)),
        None,
        definitions_of=reads,
    )


def deck_producer(state: SessionState, family: str | None, simulator: type | None) -> Producer:
    """Who will read a deck run on ``simulator`` of ``family``: the family,
    the build the latest run on the same executable reported
    (``reported_build_of``), and the program it launches. The one answer for
    a deck's reader before it runs, which ``hierarchy.SemanticProfile.of``
    takes, as ``run_producer`` is for a run that ended. With no simulator
    (an offline query) only the family is known. Blocking (the executable is
    identified): call off the loop."""
    if simulator is None:
        return Producer(family=family, build=None, program=None)
    return _producer_of(state, family, executable_identity(simulator))


def _producer_of(
    state: SessionState, family: str | None, identity: SimulatorExecutable | None
) -> Producer:
    program = identity.path if identity is not None else None
    # Only an LTspice's build changes how its names are read; an executable
    # that itself shows a build before 24 answers without the scan of every
    # recorded run, and every other one is read with its build's own wording.
    build = None
    if family == "ltspice":
        found = which_ltspice(program, None)
        if found is None or not found.before_24:
            build = reported_build_of(state, identity)
    return Producer(family=family, build=build, program=program)


# Absolute worker deadline; the supervisor confirms owned-tree cleanup before
# RAW/log loading returns. Path authorization metadata still happens off-loop.
RAW_PARSE_TIMEOUT_S = 120.0

# Paths identifying residual threaded work that timed out, with monotonic retry
# deadlines. A timeout stops waiting but cannot terminate the executor thread;
# cooldown limits repeated unfinished work in the shared thread pool. The path
# can identify resident computation, so it does not imply a corrupt file or
# report whether the timed-out thread is still running. Read/written only on the
# event loop with no await between check and store, so no lock is needed.
_wedged_raw_paths: dict[Path, float] = {}


async def bounded_parse(
    path: Path,
    thunk: Callable[[], T],
    *,
    timeout_s: float = RAW_PARSE_TIMEOUT_S,
) -> T:
    """Run residual result work off the loop with a deadline and path cooldown.

    Callers compute resident summaries, aggregate decoded measurements (with
    optional trusted staged-deck reads), or hash completed output artifacts.
    RAW/log capture and dependency decoding use the contained parser service.
    This deadline stops waiting; it cannot forcibly stop an executor thread.
    The cooldown limits retries of timed-out work in the shared thread pool.
    """
    loop = asyncio.get_running_loop()
    now_mono = loop.time()
    cooldown_s = timeout_s
    call_deadline = _analysis_deadline.get()
    if call_deadline is not None:
        timeout_s = min(timeout_s, max(0.0, call_deadline - now_mono))
    if timeout_s <= 0:
        raise AnalysisDeadlineExceeded(
            f"Analysis work for {path.name} exceeded the analysis item deadline"
        )
    wedged_until = _wedged_raw_paths.get(path)
    if wedged_until is not None:
        if now_mono < wedged_until:
            raise AnalysisDeadlineExceeded(
                f"Analysis work for {path.name} recently exceeded its deadline; "
                f"retries are paused for {wedged_until - now_mono:.0f}s more "
                "to limit unfinished work in the thread pool."
            )
        del _wedged_raw_paths[path]
    try:
        task = asyncio.create_task(asyncio.to_thread(thunk))
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout_s)
        except TimeoutError:
            # The worker cannot be killed.  Shielding keeps its completion
            # independent of the timeout and this callback consumes a late
            # exception so it cannot become an unhandled task warning.
            task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
            raise
    except TimeoutError:
        _wedged_raw_paths[path] = loop.time() + cooldown_s
        raise AnalysisDeadlineExceeded(
            f"Analysis work for {path.name} exceeded {timeout_s:.3g}s. "
            "Its executor thread cannot be forcibly stopped; retries for "
            f"this path are paused for {cooldown_s:.0f}s."
        ) from None


def _raw_deadline() -> float:
    deadline = time.monotonic() + RAW_PARSE_TIMEOUT_S
    shared = _analysis_deadline.get()
    if shared is not None:
        deadline = min(deadline, shared)
    return deadline


def _resident_artifacts(
    source: AnalysisSource, *, require_raw: bool, deadline: float
) -> ParsedArtifacts | None:
    """Reuse explicit evaluation facts without extending their read deadline."""
    captured = source.captured
    if captured is None or (require_raw and captured.raw is None):
        return None
    if (source.identity or {}).get("snapshot_id") != captured.snapshot_id:
        raise ResultError("Resident artifacts do not match the analysis source snapshot")
    if time.monotonic() >= deadline:
        raise AnalysisDeadlineExceeded("Analysis exceeded its deadline")
    return captured


async def load_artifacts(
    source: AnalysisSource, state: SessionState, *, require_raw: bool
) -> ParsedArtifacts:
    """Return validated shared capture identity and resident RAW/log facts.

    Cancellation waits for the shared parser's owned-tree cleanup. Selection
    is left to the caller; snapshot_id binds all captured artifact roles.
    """
    deadline = _raw_deadline()
    captured = _resident_artifacts(source, require_raw=require_raw, deadline=deadline)
    if captured is not None:
        return captured
    cancel = threading.Event()
    context = contextvars.copy_context()

    def run() -> ParsedArtifacts:
        return context.run(
            _parse_artifacts_sync,
            source,
            state,
            deadline=deadline,
            cancel=cancel,
            require_raw=require_raw,
        )

    future = asyncio.get_running_loop().run_in_executor(None, run)
    cancelled = False
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            cancelled = True
            cancel.set()
        except Exception:
            break
    try:
        artifacts = future.result()
    except Exception as exc:
        if cancelled and not isinstance(exc, ParserCleanupError):
            raise asyncio.CancelledError from exc
        raise
    if cancelled:
        raise asyncio.CancelledError
    return artifacts


async def load_raw(source: AnalysisSource, state: SessionState) -> DecodedRaw:
    """Load a selected resident plot and its same-capture log facts."""
    return source_raw(source, await load_artifacts(source, state, require_raw=True))


def load_raw_sync(source: AnalysisSource, state: SessionState) -> DecodedRaw:
    """Blocking source-based counterpart for callers already off the loop."""
    deadline = _raw_deadline()
    captured = _resident_artifacts(source, require_raw=True, deadline=deadline)
    if captured is not None:
        return source_raw(source, captured)
    return _as_read_from(source, _parse_raw_sync(source, state, deadline=deadline))


def source_raw(source: AnalysisSource, artifacts: ParsedArtifacts) -> DecodedRaw:
    """The plot ``source`` selects of ``artifacts``, as ``source`` reads it
    (:func:`_as_read_from`): what every reader of a source's results takes."""
    return _as_read_from(source, select_raw(artifacts, source.plot_index))


def _as_read_from(source: AnalysisSource, raw: DecodedRaw) -> DecodedRaw:
    """``raw`` as ``source`` reads it: where the read found no log under the
    name the source gives it (``raw_parser.run_log_path``), a plot whose steps
    cannot be told apart names that log in its refusal. The capture, which a
    cache shares between sources, holds no file name."""
    if source.log is None or raw.logs is None or "log" not in raw.logs.captured.absent:
        return raw
    return raw.without_log(source.log.name)


async def read_steps(
    job: ExperimentJob, case: ExperimentCase, state: SessionState
) -> CaseSteps | None:
    """How ``case``'s results are stepped (``decoded_raw.steps_held``), read
    once when its run ends (``ExperimentRunner._end_of_run``) and kept on its
    record. The raw is read through the parse service for its first plot's
    last trace alone, which keeps its axis and step parameters too (the name
    is read off the header's first bytes; a header too long to read there is
    read whole), with its log's ``.step`` lines.

    None, and nothing recorded, for a run that left no raw and for a raw that
    could not be read: a failed read says nothing of how the results are
    stepped, and the case's row says its steps were not recorded. As for the
    log read at the end of a run (``ExperimentRunner._with_logs``, which keeps
    the failure as ``logs_error``), a file still locked when the read is made,
    as on Windows for a moment after the simulator exits, is not read again.
    A cancel of the read (the job stopped, the process shutting down) ends
    its parse through the parse service's cancel."""
    if case.raw_file is None:
        return None
    traces = await asyncio.to_thread(first_plot_traces, case.raw_file)
    source = AnalysisSource(
        raw=case.raw_file,
        log=case.log_file,
        netlist=None,
        dialect=dialect_for_job(job, state),
        identity=None,
        trusted_job_artifact=True,
        console=(case.log_file or case.raw_file).with_suffix(".exe.log"),
        signals=(traces[-1][0],) if traces else None,
    )
    try:
        raw = await load_raw(source, state)
    except ResultError:
        return None
    return raw_steps_held(raw)


def raw_steps_held(raw: DecodedRaw) -> CaseSteps:
    """How ``raw``'s plot is stepped (``decoded_raw.steps_held``), with the
    runs the raw and its log name when the log is another run's."""
    return steps_held(raw.descriptor, other_run=_other_run_pairing(raw))


def steps_unvalued(raw: DecodedRaw) -> str | None:
    """Why ``raw``'s steps carry no values to name one by, or None when they
    do or the plot is unstepped: its log is another run's, so a step named by
    its value is refused with this (``recipes.StepSelector.pick``), and with
    what the reader can do, in the pairing's words (``LogPairing.step_way_on``)."""
    pairing = _other_run_pairing(raw)
    why = _steps_unvalued(raw.descriptor, other_run=pairing)
    if why is None:
        return None
    way_on = pairing.step_way_on() if pairing is not None else "read every step (all_steps)"
    return f"{why} {way_on[0].upper()}{way_on[1:]}."


def _other_run_pairing(raw: DecodedRaw) -> LogPairing | None:
    """The pairing of ``raw`` and its log when that log is another run's."""
    if raw.logs is None or raw.logs.pairing.other_run is None:
        return None
    return raw.logs.pairing


async def load_logs(source: AnalysisSource, state: SessionState) -> DecodedLog:
    """Load complete log facts, independent of RAW payload validity."""
    return (await load_artifacts(source, state, require_raw=False)).logs


def load_logs_sync(source: AnalysisSource, state: SessionState) -> DecodedLog:
    """Blocking counterpart using the same capture, cache and cleanup path."""
    deadline = _raw_deadline()
    captured = _resident_artifacts(source, require_raw=False, deadline=deadline)
    if captured is not None:
        return captured.logs
    return _parse_logs_sync(source, state, deadline=deadline)


@dataclass(frozen=True)
class Signal:
    """A requested signal resolved against one raw's trace list.

    ``name`` is what a reply reports: the trace as the simulator wrote it, or,
    for a node pair, ``V(a,b)`` with each node spelled as the raw spells it,
    or for a form (``-A``, ``A/B``, ``1/A``) the form with each operand so
    spelled. A trace or a pair is ``plus - minus``; either side is None when
    it is ground, so a plain trace is its own ``plus`` with no ``minus``. A
    form is ``numerator / denominator`` (``numerator`` None is 1), negated
    where ``negated``, each operand a trace or a pair.
    """

    name: str
    plus: str | None = None
    minus: str | None = None
    numerator: Signal | None = None
    denominator: Signal | None = None
    negated: bool = False

    @property
    def is_expression(self) -> bool:
        """Whether this signal is a form computed from its operands."""
        return self.negated or self.denominator is not None

    @property
    def operands(self) -> tuple[Signal, ...]:
        """A form's operands; none for a trace or a pair."""
        return tuple(part for part in (self.numerator, self.denominator) if part is not None)

    @property
    def unsigned(self) -> str:
        """A form without its sign, as its name spells its operands."""
        return self.form.unsigned

    @property
    def form(self) -> SignalExpression:
        """The form this signal is, its operands as its name spells them; a
        trace or a pair is the plain form ``A``."""
        if not self.is_expression:
            return SignalExpression(self.name)
        return SignalExpression(
            None if self.numerator is None else self.numerator.name,
            None if self.denominator is None else self.denominator.name,
            self.negated,
        )

    @property
    def trace(self) -> str:
        """A trace this signal is read from; both sides of a pair share its
        unit, and a form's is its first operand's."""
        if self.operands:
            return self.operands[0].trace
        return self.plus or self.minus or self.name

    @property
    def traces(self) -> tuple[str, ...]:
        """Every stored trace this signal reads, each once."""
        if self.operands:
            return tuple(dict.fromkeys(t for part in self.operands for t in part.traces))
        return tuple(dict.fromkeys(t for t in (self.plus, self.minus) if t is not None))

    def wave(self, raw: RawData, step: int) -> np.ndarray:
        """One step of this signal. Every trace it reads comes from ``raw`` at
        ``step``, so they share that step's axis sample for sample; a form is
        computed from its operands' samples, in complex where they are. A
        trace comes as it is stored; a pair is subtracted in 64 bits
        (``signal_analysis.widened``), or a ripple on one side of a pair would
        be rounded to what 32 bits hold at the size of the difference."""
        if self.is_expression:
            return self._form_wave(raw, step)
        if self.minus is None:
            assert self.plus is not None
            return np.asarray(raw.get_wave(self.plus, step=step))
        minus = np.asarray(raw.get_wave(self.minus, step=step))
        if self.plus is None:
            return -minus
        plus = np.asarray(raw.get_wave(self.plus, step=step))
        self._same_length(plus, minus, self.plus, self.minus, step)
        return widened(plus) - widened(minus)

    def _form_wave(self, raw: RawData, step: int) -> np.ndarray:
        numerator = None if self.numerator is None else self.numerator.wave(raw, step)
        if self.denominator is None:
            assert numerator is not None
            value = numerator
        else:
            denominator = self.denominator.wave(raw, step)
            if numerator is not None:
                assert self.numerator is not None
                self._same_length(
                    numerator, denominator, self.numerator.name, self.denominator.name, step
                )
            with np.errstate(divide="ignore", invalid="ignore"):
                value = (1.0 if numerator is None else numerator) / denominator
        return -value if self.negated else value

    def _same_length(
        self, first: np.ndarray, second: np.ndarray, first_name: str, second_name: str, step: int
    ) -> None:
        if first.shape != second.shape:
            # One step of one raw has one axis; a shape mismatch is a corrupt
            # file, and combining misaligned samples would hide it.
            raise ResultError(
                f"{self.name}: {first_name} has {first.size} samples at step {step} but "
                f"{second_name} has {second.size}; the raw file is likely corrupt."
            )

    def checked_wave(
        self,
        raw: RawData,
        step: int,
        axis: np.ndarray,
        *,
        window: slice = slice(None),
        at: str = "",
        way_on: str | None = None,
    ) -> np.ndarray:
        """This signal's samples of ``step`` within ``window``, whose axis
        values are ``axis``. A ratio whose denominator is ~0 (or not finite)
        at one of them is refused (:func:`singular_ratio`), ``at`` naming
        where the read is (a case and a step) before the frequencies: the
        ratio has a pole there, which a reader reports rather than read
        around. ``way_on`` replaces the refusal's last sentence where the
        route has its own (a chart's window)."""
        wave = self.wave(raw, step)[window]
        if self.denominator is not None:
            singular = ~np.isfinite(wave)
            if singular.any():
                example = float(np.real(axis)[int(np.argmax(singular))])
                raise singular_ratio(
                    self,
                    f"{at}at {int(singular.sum())} of {singular.size} frequencies "
                    f"(e.g. {example:.6g} Hz)",
                    way_on=way_on,
                )
        return wave


def singular_ratio(signal: Signal, where: str, *, way_on: str | None = None) -> ResultError:
    """The refusal of the ratio ``signal`` whose denominator is zero
    ``where`` it is read: a pole of the requested transfer function, which a
    recipe and a chart report rather than read around."""
    assert signal.denominator is not None
    return ResultError(
        f"Ratio {signal.unsigned} is singular {where}: the denominator "
        f"{signal.denominator.name} is ~0 there, so the transfer function has a pole. "
        + (
            way_on
            or "Narrow the window to exclude the null, or pick a denominator that does not "
            "cross zero."
        )
    )


def signal_unit(raw: DecodedRaw | DecodedPlot, signal: Signal) -> str | None:
    """The unit of ``signal`` in ``raw``, None where it is not known: the one
    rule. A trace has the unit its descriptor declares; a pair the unit both
    its sides declare; ``-A`` the unit of ``A``; ``A/B`` the units of its
    operands as ``u/v`` (``V/V`` where they are equal), and ``1/A`` ``1/u``;
    a form any of whose operands has no known unit has none. A unit is never
    guessed from a name (``raw_parser.trace_unit``)."""
    if signal.is_expression:
        numerator = None if signal.numerator is None else signal_unit(raw, signal.numerator)
        if signal.denominator is None:
            return numerator
        denominator = signal_unit(raw, signal.denominator)
        if denominator is None or (signal.numerator is not None and numerator is None):
            return None
        return f"{numerator or '1'}/{denominator}"
    unit = trace_unit(raw, signal.trace)
    if (
        signal.plus is not None
        and signal.minus is not None
        and trace_unit(raw, signal.minus) != unit
    ):
        return None
    return unit


def stated_unit(raw: DecodedRaw | DecodedPlot, signal: Signal) -> str | None:
    """The unit a reply states for a value of ``signal`` (:func:`signal_unit`),
    which leaves out a ratio of two operands of one unit: the units cancel,
    and a reply states none rather than ``V/V``."""
    unit = signal_unit(raw, signal)
    if unit is None or signal.denominator is None or signal.numerator is None:
        return unit
    numerator = signal_unit(raw, signal.numerator)
    return None if numerator == signal_unit(raw, signal.denominator) else unit


def _available_signals(raw: RawData) -> str:
    """The first traces of ``raw``, for an error that names what is there."""
    trace_names = raw.get_trace_names()
    available = ", ".join(trace_names[:10])
    if len(trace_names) > 10:
        available += f", ... ({len(trace_names)} total)"
    return available


def read_signal(
    raw: DecodedRaw | DecodedPlot, signal: str, *, expressions: bool = False
) -> NameRead:
    """What ``signal`` reads of ``raw``'s selected plot, or why it reads none
    (``trace_names.read_in_plot``, which the parser worker asks too);
    ``expressions`` says whether the route reads a form."""
    return read_in_plot(raw.header, signal, expressions=expressions)


def resolve_signal(
    raw: DecodedRaw | DecodedPlot, signal: str, *, expressions: bool = False
) -> Signal:
    """Resolve ``signal`` against ``raw``: one trace, a node pair ``V(a,b)``,
    or, where the route reads them (``expressions``), a form ``-A``, ``A/B``
    or ``1/A`` of those (``trace_names.read_name``, the one reader).

    A trace the raw actually carries wins, including one literally named
    ``V(a,b)``; otherwise a node pair reads as ``V(a) - V(b)``, each side
    resolved like any single trace (``read_signal``). Read the data with
    :meth:`Signal.wave`: a pair's or a form's ``name`` is not a trace of the
    raw. A name that reads nothing is refused with why
    (``trace_names.why_not``); a route that reads no form refuses one as an
    expression.
    """
    read = read_signal(raw, signal, expressions=expressions)
    if read.refused is None:
        return _signal_of(read)
    raise signal_refused(raw, signal, read)


def _signal_of(read: NameRead) -> Signal:
    expression = read.expression
    if expression is None:
        return Signal(read.name, read.plus, read.minus)
    return Signal(
        read.name,
        numerator=None if expression.numerator is None else _signal_of(expression.numerator),
        denominator=(
            None if expression.denominator is None else _signal_of(expression.denominator)
        ),
        negated=expression.negated,
    )


def signal_refused(
    raw: DecodedRaw | DecodedPlot, signal: str, read: NameRead, *, suggest: bool = True
) -> ResultError:
    """The error for a ``signal`` that reads no trace of ``raw`` (``read``).

    Its own sentences are the way on (``trace_names.why_not``): the traces
    there are, and the closest name where one is close, unless ``suggest`` is
    False (``raw`` holds only some of the file's traces). So it takes no hint
    of the result family, as the parser's refusal of a name does not
    (``parser_service``, ``signals_not_found``): that hint is about a job,
    and a name that reads nothing is no fault of a run.
    """
    listed = (
        ""
        if read.refused in ("ground_twice", "noise_pair")
        else f" Available signals: {_available_signals(raw)}."
    )
    return ResultError(
        why_not(read, signal, raw.header, listed=listed, suggest=suggest)
        + unmatched_signals_note(raw.header, {signal: read}),
        show_hint=False,
        python_route=read.refused == "expression",
    )


def is_node_pair(signal: str) -> bool:
    """Whether ``signal`` is spelled as a node-pair voltage ``V(a,b)``."""
    return NODE_PAIR_RE.fullmatch(signal) is not None


def validate_step(raw: RawData, step: int) -> None:
    """Validate that a step index exists in a raw result."""
    step_count = get_step_count(raw)
    if step < 0 or step >= step_count:
        raise ResultError(f"Step {step} out of range. Valid range: 0 to {step_count - 1}")


@dataclass(frozen=True)
class CircuitJobSummary:
    """What one circuit's records add up to, for either circuit listing.

    ``spice://recent`` and ``jobs(action="list")`` are two views of the same
    join — the recent-circuits index against this store's experiment records —
    and everything below is derived from the job list alone, so the two cannot
    come to different numbers for the same records. What they do differ on is
    which jobs they hand in and how they name the circuit, and each of those
    three differences is deliberate:

    * **Pruning.** The resource asks ``recent.load(prune_missing=True)``: it
      is the index's own view and takes the chance to drop entries whose file
      is gone. ``jobs(list)`` does not prune, because listing must not rewrite
      a user-global index as a side effect, and a deleted circuit's recorded
      jobs are still addressable — ``exists`` is the fact it reports instead.
    * **Path identity.** ``jobs(list)`` resolves and de-duplicates paths,
      because it has to match a caller's ``circuit`` argument and two index
      entries can spell one file. The resource reports the entry as the index
      holds it, because that is what the index holds.
    * **Live jobs.** ``jobs(list)`` passes ``prefer=`` a registry snapshot
      taken on the event loop, so this process's running jobs are counted from
      memory rather than from a record whose last transitions may still be in
      flight. The resource read runs on a worker thread, where the registry
      may not be touched, so it reports what is on disk.
    """

    exists: bool
    status_counts: dict[str, int]
    interrupted_job_ids: list[str]
    total_jobs: int
    total_runs: int


def summarize_circuit_jobs(
    circuit_path: Path,
    jobs: Sequence[ExperimentJob],
) -> CircuitJobSummary:
    """Count one circuit's job records. See :class:`CircuitJobSummary`."""
    counts: dict[str, int] = {}
    interrupted: list[str] = []
    for job in jobs:
        counts[job.status] = counts.get(job.status, 0) + 1
        if job.status == "interrupted":
            interrupted.append(job.job_id)
    return CircuitJobSummary(
        exists=circuit_path.exists(),
        status_counts=counts,
        interrupted_job_ids=sorted(set(interrupted)),
        total_jobs=len(jobs),
        total_runs=sum(job.completeness.expanded for job in jobs),
    )


def collect_recent_circuits(working_dir: Path) -> list[dict[str, Any]]:
    """List recently-touched circuits with their persisted-job summaries.

    A circuit's jobs come from this working directory's store, through the
    per-circuit index, so a circuit last run by another session in the same
    directory still reports its jobs here — and one last run from a different
    working directory reports none.

    The counters are :func:`summarize_circuit_jobs`, shared with
    ``jobs(action="list")``; that class documents where the two views
    deliberately differ.

    Blocking — ``recent.load`` polls a cross-process file lock (up to 10 s)
    and each summary reads the store's JSON records; all reads (the prune
    rewrite is atomic), so safe under cancellation. Coroutine callers must
    run this via ``asyncio.to_thread``; the synchronous MCP resource router
    calls it directly (already off the loop).
    """
    from ltspice_mcp.lib import experiment_store

    entries = recent.load(prune_missing=True)
    circuits: list[dict[str, Any]] = []
    for entry in entries:
        raw_path = entry.get("path")
        if not isinstance(raw_path, str):
            continue
        jobs, _, unreadable = experiment_store.load_jobs_for_circuit(Path(raw_path), working_dir)
        summary = summarize_circuit_jobs(Path(raw_path), jobs)
        circuits.append(
            {
                # Jobs that exist and are not in the counts: their record
                # could not be read now.
                **({"unreadable_jobs": unreadable} if unreadable else {}),
                "path": raw_path,
                "exists": summary.exists,
                "total_jobs": summary.total_jobs,
                "total_runs": summary.total_runs,
                "status_counts": summary.status_counts,
                "interrupted_job_ids": summary.interrupted_job_ids,
                "last_touched": entry.get("last_touched"),
            }
        )
    return circuits


# Substrings that indicate the per-run OP convergence didn't take the
# direct path. Presence doesn't prove the result is wrong, but it does
# mean the bias point may have landed on a degenerate solution that
# yields garbage AC results — worth surfacing alongside aggregate stats.
_CONVERGENCE_FLAG_SUBSTRINGS: tuple[str, ...] = (
    "direct newton iteration failed",
    "gmin stepping",
    "source stepping",
    "no convergence",
    "singular matrix",
    "time step too small",
)


# Reply cap for convergence_warnings. The full list stays cached on the
# BatchJob, but a reply re-sends it on EVERY terminal read of the job — a
# 400-run Monte Carlo where most runs trip a gmin/source-stepping marker would
# re-ship ~400 near-identical objects per poll.
_CONVERGENCE_STRUCTURED_CAP = 25


def extract_netlist_info(file_path: Path) -> dict[str, Any]:
    """Extract structured netlist data via spice_lex + ``lib.encoding``.

    Honours BOMs and UTF-16-no-BOM via ``read_spice_text``; walks
    truncated/hierarchical netlists via the spice_lex foundation and
    surfaces its warnings (e.g. unclosed ``.SUBCKT``) instead of raising.
    Component values come from ``InstanceLine`` views — uniform across
    behavioural sources, B-source ``V=expr`` forms, and active devices. The
    components are the cards the simulator reads (``spice_lex.lex_deck``):
    neither the title line nor a card after ``.END``.
    """
    from ltspice_mcp.errors import NetlistError
    from ltspice_mcp.lib.encoding import read_spice_text
    from ltspice_mcp.lib.spice_lex import lex_deck
    from ltspice_mcp.lib.spice_lex_views import (
        InstanceLine,
        body_has_stray_kv_remnant,
    )

    try:
        content = read_spice_text(file_path)
    except FileNotFoundError as e:
        raise NetlistError(f"File not found: {file_path}") from e
    result = lex_deck(content)
    comp_list: list[dict[str, Any]] = []
    for card in result.cards:
        if card.kind != "instance" or not card.name:
            continue
        if body_has_stray_kv_remnant(card.body):
            comp_list.append({"reference": card.name, "value": "<unparseable>"})
            continue
        try:
            inst = InstanceLine.from_card(card)
        except Exception as e:
            logger.debug(
                "extract_netlist_info: %s failed to parse via InstanceLine: %s",
                card.name,
                e,
            )
            comp_list.append({"reference": card.name, "value": "<unparseable>"})
            continue
        comp_list.append({"reference": card.name, "value": inst.display_value()})

    out: dict[str, Any] = {
        "file": str(file_path),
        "type": "netlist",
        "content": content,
        "components": comp_list,
    }
    if result.warnings:
        out["warnings"] = list(result.warnings)
    return out
