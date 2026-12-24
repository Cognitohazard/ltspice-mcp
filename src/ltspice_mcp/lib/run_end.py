"""Whether a run ended by itself with results: the server's own record of it.

When a run ends and the server's completion reads it as produced
(``runner_base``: the simulator exited with status 0 and left a raw with
bytes, or the log output a native run reads, and for ngspice the mode its log
names), the coordinator of a job that is not recoverable writes an end mark
for the case beside the run's files (:func:`write_run_end`), before any other
end-of-run work. A run the server stopped, one that failed and one whose
process died before the mark was written have none.

:func:`recorded_run_end` is the one answer to "did this case's run end, and
with which files?" once the process that ran it has stopped. It reads the mark
and the size of each file the mark names, and nothing else: no raw a
simulator writes tells a killed run from one that ended. ngspice and LTspice
write the raw's header and the log when a run starts; a raw LTspice 26 leaves
when it is killed declares the points it holds (the recording
``raw/tran_killed``), and the one ngspice leaves declares none
(``tests/fixtures/ngspice_runs/tran_killed.raw``).

A result file with no job is answered from what its simulator wrote
(:func:`logged_run_end`): every recorded LTspice run that ran its analyses to
their end writes the line ``Total elapsed time: … seconds.`` in its log, and a
run LTspice refused, or that was killed or stopped, has none; ngspice names an
analysis it ended on a failure in its log, which can hold other runs of the
deck that finished, and writes a plot's point count only
when the plot ends, which from version 44 on a transient does on a failure too.
``services.result_run_end`` chooses between the two answers for every read.

What a run that failed left is a third question, :func:`left_by_run`, asked once,
when the run ends: the text and the evidence of its failure say it.

A recoverable job never reads a mark: its produced cases carry the digests of
their files, which a resume checks, and a mark holds none.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ltspice_mcp.lib import atomic_write_json, now, parse_iso_datetime, read_text_file
from ltspice_mcp.lib.experiment_store import case_raw_path
from ltspice_mcp.lib.experiment_types import ExperimentCase, ExperimentJob
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.raw_parser import (
    FirstPlotShape,
    other_raw_path,
    points_reached,
    read_partial_raw_progress,
    run_log_path,
)
from ltspice_mcp.lib.result_kinds import plot_analysis
from ltspice_mcp.lib.store import KIND_RUN_END, Store, accept, envelope, json_default

if TYPE_CHECKING:
    from ltspice_mcp.lib.decoded_log import DecodedLog
    from ltspice_mcp.lib.log_types import FailedRuns
    from ltspice_mcp.lib.raw_header import RawPlotHeader
    from ltspice_mcp.lib.runner_base import RunOutcome
    from ltspice_mcp.lib.simulator_build import Producer

logger = logging.getLogger(__name__)

#: Why a case's run does not count as ended (``RunNotEnded.reason``).
NotEndedReason = Literal["not_recorded", "files_changed"]


@dataclass(frozen=True)
class RunEnded:
    """A run the server recorded as ended, whose files are as it recorded them."""

    raw: Path | None
    log: Path
    other_raws: list[str]
    simulator_version: str | None
    ended_at: datetime | None


@dataclass(frozen=True)
class RunNotEnded:
    """A run with no record that it ended, or whose files changed since.

    ``reason`` is ``not_recorded`` when there is no mark, or one that does not
    read; ``files_changed`` when a file the mark names is gone or its size
    differs. ``raw_left`` is the raw at the case's path when one is there.
    """

    reason: NotEndedReason
    raw_left: Path | None

    def evidence(self) -> dict[str, Any]:
        """The failure evidence of a case whose run is not counted as ended."""
        return {
            "run_end": self.reason,
            **raw_left_evidence(self.raw_left),
        }


#: The failure evidence that names the results file a run left at its case's path.
RAW_LEFT_KEY = "raw_left"
#: The failure evidence that says what the file ``RAW_LEFT_KEY`` names holds.
RAW_LEFT_HOLDS_KEY = "raw_left_holds"


def raw_left_evidence(raw: Path | None) -> dict[str, Any]:
    """The evidence that names ``raw``, when a file is there."""
    return {RAW_LEFT_KEY: str(raw)} if _left(raw) is not None else {}


@dataclass(frozen=True)
class RunLeft:
    """What a run that failed left at its results path (:func:`left_by_run`).

    ``holds``: ``nothing``, no file is there; ``no_point``, the file holds
    none; ``points_read``, points a read of the file by its path takes;
    ``points_not_read``, points such a read refuses, because the simulator did
    not write their count; ``not_counted``, a file whose points could not be
    counted. ``points``, ``axis`` and ``last_axis_value`` are of the plot the
    file ends in, at ``plot_index``. ``log`` is the run's log, None when it
    left none. ``ended``: the run's files do not show that it stopped
    before its end, as when a script makes the simulator exit with a failure
    after it wrote its results."""

    holds: Literal["nothing", "no_point", "points_read", "points_not_read", "not_counted"]
    raw: Path
    log: Path | None
    dialect: str | None
    points: int | None = None
    axis: str | None = None
    last_axis_value: float | None = None
    plot_index: int = 0
    ended: bool = False

    def sentence(self) -> str:
        """The first sentence of the run's failure: how far it got, and the
        call that reads what it left. The one wording of it."""
        no_log = "" if self.log is not None else ", log file missing"
        if self.holds == "nothing":
            return f"Simulation failed (no output generated{no_log})"
        if self.holds == "no_point":
            said = (
                "Simulation failed before its first solution: the results file "
                f"{self.raw} holds no point."
            )
        elif self.holds == "not_counted":
            said = (
                f"Simulation failed. It left the results file {self.raw}, whose points "
                "could not be counted."
            )
        else:
            read = points_reached(self.points, self.axis, self.last_axis_value)
            when = (
                "after its simulator had written results"
                if self.ended
                else "before its run ended"
            )
            said = f"Simulation failed {when}. The results file {self.raw} holds {read}"
            if self.holds == "points_read":
                way_on = say(
                    "failed_run_points",
                    path=str(self.raw),
                    dialect=self.dialect,
                    plot_index=self.plot_index,
                )
                return f"{said}. {way_on}{' Its log file is missing.' if no_log else ''}"
            said += (
                ", which the server does not read because the simulator did not write "
                "their count."
            )
        if self.log is None:
            return f"{said} Its log file is missing."
        if self.holds == "no_point":
            return said
        return f"{said} {say('failed_run_log', path=str(self.log))}"

    def evidence(self) -> dict[str, Any]:
        """The failure evidence: the file, and what it holds where that is known."""
        if self.holds == "nothing":
            return {}
        named: dict[str, Any] = {RAW_LEFT_KEY: str(self.raw)}
        if self.points is None:
            return named
        held = {
            "points": self.points,
            "axis": self.axis,
            "last_axis_value": self.last_axis_value,
        }
        return {
            **named,
            RAW_LEFT_HOLDS_KEY: {k: v for k, v in held.items() if v is not None},
        }


def left_by_run(
    raw: Path,
    log: Path | None,
    dialect: str | None,
    *,
    logs: DecodedLog | None = None,
    build: str | None = None,
) -> RunLeft:
    """What a run that failed left at its results path ``raw``, read when the
    run has ended: the one answer, which the text and the evidence of the
    failure say. ``log`` is the run's log, ``logs`` what it says, and
    ``dialect`` and ``build`` the simulator's. Whether the run had ended is
    :func:`logged_run_end`'s answer.

    The points are those a read of the file by its path finds
    (``read_partial_raw_progress(as_read=True)``), so the failure and that
    read agree. Nothing is decoded. Blocking, and it raises nothing: a file
    that cannot be read is one whose points could not be counted."""
    log = _left(log)
    if _left(raw) is None:
        return RunLeft("nothing", raw, log, dialect)
    try:
        if os.stat(raw).st_size == 0:
            return RunLeft("no_point", raw, log, dialect, points=0)
        found = read_partial_raw_progress(raw, dialect, as_read=True)
    except FileNotFoundError:
        return RunLeft("nothing", raw, log, dialect)
    except Exception:
        # The run's failure is reported whatever its file is.
        logger.warning("could not read the results a failed run left", exc_info=True)
        found = None
    if found is None or found.points is None:
        return RunLeft("not_counted", raw, log, dialect)
    if found.points == 0:
        return RunLeft("no_point", raw, log, dialect, points=0)
    from ltspice_mcp.lib.simulator_build import Producer

    read = logged_run_end(
        logs, Producer(dialect, build, None), declared_points=found.declared_points
    )
    return RunLeft(
        "points_read" if found.read_takes else "points_not_read",
        raw,
        log,
        dialect,
        points=found.points,
        axis=found.axis,
        last_axis_value=found.last_axis_value,
        plot_index=found.plot_index,
        ended=read.status == "ended" or read.reason == "analysis_not_told",
    )


def _file_entry(path: Path) -> dict[str, Any]:
    return {"name": path.name, "size": os.stat(path).st_size}


def write_run_end(run_dir: Path, run_token: str, outcome: RunOutcome) -> None:
    """Record that the run ``run_token`` ended with the files ``outcome`` names.

    Called only for a run the completion read as produced. Not durable: the
    case it protects is lost to a process death, and after a power loss a
    mark that is missing or empty means only that the end is not proven. A
    write that fails is the caller's to ignore: the live case still produces.
    """
    raw = Path(outcome.raw_file) if outcome.raw_file else None
    log = Path(outcome.log_file)
    data = envelope(
        KIND_RUN_END,
        raw=_file_entry(raw) if raw is not None else None,
        log=_file_entry(log),
        other_raws=[
            {"kind": kind, **_file_entry(other_raw_path(raw, kind))}
            for kind in outcome.other_raws
            if raw is not None
        ],
        simulator_version=outcome.simulator_version,
        ended_at=now(),
    )
    atomic_write_json(
        Store.run_end_mark(run_dir, run_token), data, default=json_default, durable=False
    )


def _left(raw: Path | None) -> Path | None:
    try:
        return raw if raw is not None and os.path.isfile(raw) else None
    except OSError:
        return None


def _entry(value: Any) -> tuple[str, int] | None:
    """A file entry of a mark, or None for one that does not read."""
    if not isinstance(value, dict):
        return None
    name, size = value.get("name"), value.get("size")
    if not isinstance(name, str) or not name or Path(name).name != name:
        return None
    if not isinstance(size, int) or isinstance(size, bool):
        return None
    return name, size


def _names_own_files(
    own_raw: Path,
    log: tuple[str, int],
    raw: tuple[str, int] | None,
    others: list[tuple[Any, tuple[str, int] | None]],
) -> bool:
    """Whether every file a mark names is the case's own, named as the runner
    names them at launch: its raw, that raw's log and the other raws beside
    it. A mark naming any other file (another case's) proves nothing here."""
    if log[0] != run_log_path(own_raw).name:
        return False
    if raw is not None and raw[0] != own_raw.name:
        return False
    return all(
        entry is not None and entry[0] == other_raw_path(own_raw, str(kind)).name
        for kind, entry in others
    )


def _unchanged(path: Path, size: int) -> bool:
    try:
        return os.stat(path).st_size == size
    except OSError:
        return False


def recorded_run_end(job: ExperimentJob, case: ExperimentCase) -> RunEnded | RunNotEnded:
    """Whether ``case``'s run ended by itself with results, and with which files.

    The one answer, read from the case's end mark (:func:`write_run_end`) and
    the size of each file it names. A mark counts only when every file it
    names is this case's own; any other reads ``not_recorded``. Names are
    resolved in the job's run folder, so a store that moved still reads. Blocking: a handful of small
    reads and stats.
    """
    folder = job.output_folder
    if folder is None or not case.run_token:
        return RunNotEnded("not_recorded", None)
    default_raw = case_raw_path(job, case)
    try:
        mark = Store.run_end_mark(folder, case.run_token)
        data = json.loads(read_text_file(mark))
    except (OSError, UnicodeDecodeError, ValueError):
        return RunNotEnded("not_recorded", _left(default_raw))
    if not isinstance(data, dict) or not accept(data, mark, kind=KIND_RUN_END):
        return RunNotEnded("not_recorded", _left(default_raw))
    log = _entry(data.get("log"))
    raw = _entry(data["raw"]) if data.get("raw") is not None else None
    others = data.get("other_raws")
    if (
        log is None
        or (data.get("raw") is not None and raw is None)
        or not isinstance(others, list)
    ):
        return RunNotEnded("not_recorded", _left(default_raw))
    other_entries = [(item.get("kind"), _entry(item)) for item in others if isinstance(item, dict)]
    if len(other_entries) != len(others) or any(
        not isinstance(kind, str) or entry is None for kind, entry in other_entries
    ):
        return RunNotEnded("not_recorded", _left(default_raw))
    if default_raw is None or not _names_own_files(default_raw, log, raw, other_entries):
        return RunNotEnded("not_recorded", _left(default_raw))
    raw_path = folder / raw[0] if raw is not None else None
    named = [(folder / log[0], log[1])]
    if raw is not None:
        named.append((folder / raw[0], raw[1]))
    named.extend((folder / entry[0], entry[1]) for _, entry in other_entries if entry is not None)
    if not all(_unchanged(path, size) for path, size in named):
        return RunNotEnded("files_changed", _left(raw_path or default_raw))
    version = data.get("simulator_version")
    return RunEnded(
        raw=raw_path,
        log=folder / log[0],
        other_raws=[str(kind) for kind, _ in other_entries],
        simulator_version=version if isinstance(version, str) and version else None,
        ended_at=parse_iso_datetime(data.get("ended_at")),
    )


#: Why what a simulator wrote does not say whether its run ended
#: (``LoggedRunEnd.reason`` of ``unknown``), each a fact a reply states.
RUN_END_UNKNOWN: dict[str, str] = {
    "no_log": "no log of the run was found beside the results",
    # Why it is another run's is said by ``log_of_another_run``, in the
    # words of ``LogPairing.other_run_facts``: the names can differ or agree.
    "log_of_another_run": "the log beside the results is another run's",
    "log_not_paired": "it is not known whether the log beside the results is their run's",
    "log_unread": "the run's log could not be read",
    "simulator_not_known": "the simulator that wrote the files is not known",
    "simulator_not_covered": (
        "the server has no recording of this simulator's files that shows how its "
        "run ends"
    ),
    "build_unrecorded": (
        "the log names no LTspice build the server has recordings of, and only a "
        "recorded build is known to write its end line on every run that ended"
    ),
    "analysis_not_told": (
        "the run's log holds a run of the deck that ngspice ended on a failure and "
        "another that it did not, and does not tell which of them wrote these results"
    ),
    "raw_not_read": "ngspice says it in its results file, which this read did not read",
}


#: The families whose logs say that the simulator ended an analysis on a
#: failure, by the name a reply gives them.
_SIMULATORS = {"ltspice": "LTspice", "ngspice": "ngspice"}


@dataclass(frozen=True)
class LoggedRunEnd:
    """What a run's own files say of whether it ended (:func:`logged_run_end`).

    ``ended``: it ran its analyses to their end. ``not_ended``: its log has
    no end line (``reason`` ``log_has_no_end``): LTspice refused it, or it
    was killed or stopped, or it still runs. ``stopped_on_failure``: the
    simulator ``simulator`` ended an analysis on a failure, at ``line`` of its log.
    ngspice's plot that declares no point did not end (``reason``
    ``raw_declares_no_point``). ``unknown``: the files do not say, for ``reason`` (:data:`RUN_END_UNKNOWN`).
    ``by_count``: the log holds several runs, one that failed among them, and
    the count the plot declares, which was not given, says which of them this
    is.
    """

    status: Literal["ended", "not_ended", "stopped_on_failure", "unknown"]
    reason: str | None = None
    line: str | None = None
    simulator: str | None = None
    by_count: bool = False

    @property
    def may_have_failed(self) -> bool:
        """Whether it is not known which of a log's runs this is, and one of
        them failed: never the answer of a run that ended."""
        return self.status == "unknown" and (
            self.by_count or self.reason == "analysis_not_told"
        )

    @property
    def by_its_simulator(self) -> bool:
        """Whether the files show that the simulator itself ended the run, to
        its end or on a failure, which those of a killed run do not."""
        return self.status in ("ended", "stopped_on_failure")


def _log_not_read(logs: DecodedLog | None) -> str | None:
    """Why ``logs`` says nothing of the run that wrote the results beside it
    (a key of :data:`RUN_END_UNKNOWN`), or None when it is that run's log and
    its conditions were read."""
    if logs is None or "log" in logs.captured.absent:
        return "no_log"
    if logs.pairing.status == "other_run":
        return "log_of_another_run"
    if logs.pairing.status == "not_checked":
        return "log_not_paired"
    if logs.section("diagnostics")["status"] != "parsed":
        return "log_unread"
    return None


def _of_a_failed_run(
    runs: FailedRuns, declared: int | None, plot: RawPlotHeader | FirstPlotShape | None
) -> LoggedRunEnd:
    """How the ngspice run that wrote a plot ended, by a log that holds a run
    ngspice ended on a failure and another (a ``.control`` script that runs
    the deck again): the run that logged the count the plot declares. A plot
    that declares none is the failed run's, unless a run was cut short. Where
    that does not tell the runs apart, it is not known; where every run
    failed, only which failure is not, and the first is quoted."""
    every_failed = not runs["counts"] and not runs["unfinished"]
    if declared is None:
        if every_failed:
            return LoggedRunEnd(
                "stopped_on_failure",
                line=runs["failed"][0]["line"],
                simulator="ngspice",
                by_count=True,
            )
        return LoggedRunEnd("unknown", "raw_not_read", by_count=True)
    # From version 44 on a transient that fails logs its count just before the
    # failure, so one that does not shows a log out of order.
    told = runs["in_order"] and not (
        runs["transient_uncounted"] and plot is not None and plot.names_writer
    )
    failed = [run for run in runs["failed"] if declared in run["counts"]]
    if every_failed:
        failed = failed if failed and told else runs["failed"]
    elif declared == 0:
        if not told or runs["unfinished"]:
            return LoggedRunEnd("not_ended", "raw_declares_no_point")
        # A transient before 44 that logged no count declares none either.
        failed = runs["failed"] if runs["transient_uncounted"] else failed or runs["failed"]
    elif told and not failed and declared in runs["counts"]:
        # Before 44 a transient that fails logs no count: another analysis
        # that logged as many points does not show that this is not it.
        if (
            runs["transient_uncounted"]
            and plot is not None
            and declared not in runs["transient_counts"]
            and _holds_a_transient(plot)
        ):
            return LoggedRunEnd("unknown", "analysis_not_told")
        return LoggedRunEnd("ended")
    elif not told or not failed or declared in runs["counts"]:
        return LoggedRunEnd("unknown", "analysis_not_told")
    return LoggedRunEnd("stopped_on_failure", line=failed[0]["line"], simulator="ngspice")


def _holds_a_transient(plot: RawPlotHeader | FirstPlotShape) -> bool:
    return plot_analysis(plot.plot_name, plot.first_type) == "transient"


def _counted_on_a_failure(plot: RawPlotHeader | FirstPlotShape) -> bool:
    """Whether ngspice may have written ``plot``'s count when it ended the
    analysis on a failure: a transient of a version that writes ``Command:``.
    The runs of ngspice 47 (``tests/fixtures/ngspice_runs/47``) show it of a
    transient and not of a ``.dc``; those of 42, which writes no
    ``Command:``, of neither. 44 is the first version that does either, by
    its source."""
    return _holds_a_transient(plot) and plot.names_writer


def logged_run_end(
    logs: DecodedLog | None,
    producer: Producer,
    *,
    declared_points: int | None,
    plot: RawPlotHeader | FirstPlotShape | None = None,
) -> LoggedRunEnd:
    """Whether the run that wrote ``logs`` (and the plot whose header declares
    ``declared_points`` points, when its raw was read) ended, from what its
    simulator wrote. It is the declared count, not the points a read took: a
    killed ngspice file declares 0 and its whole records are read
    (``raw_header.readable_points``). ``plot`` is that plot's header.

    ngspice: a log that holds the line with which it ends an analysis on a
    failure (``log_conditions.analysis_end_lines``) says the run was stopped on
    it, but in a log that holds another run of the deck too, where the run
    that wrote the plot answers (:func:`_of_a_failed_run`); else a plot that declares no point did not end (it writes the count
    when the plot ends). A plot that declares points ended, but for one whose
    count ngspice may have written on a failure (:func:`_counted_on_a_failure`):
    without the run's log, whether its run ended is not known. A file of no known writer that declares no point is answered so too:
    only one that holds content after its header is asked about
    (``ResultCountNotWrittenError``), and every recorded plot that ended
    declares its points. A simulator with no recordings (Xyce, QSPICE) is not:
    what its count says is not known. LTspice: a log that holds a
    line after which the simulator wrote no later point of an analysis
    (``log_conditions.analysis_end_lines``, recorded for 26 and XVII) says the
    run was stopped on a failure; else the end line says it ended, for any
    build; else, for a recorded build, it did not end. Only
    ``services.result_run_end`` answers a read with this: a job's file is
    answered by its job (:func:`recorded_run_end`). The one other question put
    to it is whether a failed run's simulator ended it
    (``services._ended_without_a_point``)."""
    from ltspice_mcp.lib.log_conditions import analysis_end_lines, rules_for

    if producer.family is None:
        if declared_points == 0:
            return LoggedRunEnd("not_ended", "raw_declares_no_point")
        return LoggedRunEnd("unknown", "simulator_not_known")
    if producer.family not in ("ltspice", "ngspice"):
        return LoggedRunEnd("unknown", "simulator_not_covered")
    not_read = _log_not_read(logs)
    diagnostics: dict[str, Any] = {}
    coverage: str | None = None
    if not_read is None:
        assert logs is not None
        diagnostics = logs.section("diagnostics")["value"]
        rules, coverage = rules_for(producer)
        if coverage is None and (lines := analysis_end_lines(diagnostics["conditions"], rules)):
            if producer.family == "ngspice" and "failed_runs" in diagnostics:
                return _of_a_failed_run(diagnostics["failed_runs"], declared_points, plot)
            return LoggedRunEnd(
                "stopped_on_failure", line=lines[0], simulator=_SIMULATORS[producer.family]
            )
    if producer.family == "ngspice":
        if declared_points == 0:
            return LoggedRunEnd("not_ended", "raw_declares_no_point")
        if declared_points is None:
            return LoggedRunEnd("unknown", "raw_not_read")
        if not_read is not None and plot is not None and _counted_on_a_failure(plot):
            return LoggedRunEnd("unknown", not_read)
        return LoggedRunEnd("ended")
    if not_read is not None:
        return LoggedRunEnd("unknown", not_read)
    if diagnostics["run_end_line"]:
        return LoggedRunEnd("ended")
    if coverage is None:
        return LoggedRunEnd("not_ended", "log_has_no_end")
    return LoggedRunEnd("unknown", "build_unrecorded")
