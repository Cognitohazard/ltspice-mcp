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
run LTspice refused, or that was killed or stopped, has none; ngspice writes a
plot's point count only when the plot ends.
``services.result_run_end`` chooses between the two answers for every read.

A recoverable job never reads a mark: its produced cases carry the digests of
their files, which a resume checks, and a mark holds none.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ltspice_mcp.lib import atomic_write_json, now, parse_iso_datetime, read_text_file
from ltspice_mcp.lib.experiment_store import case_raw_path
from ltspice_mcp.lib.experiment_types import ExperimentCase, ExperimentJob
from ltspice_mcp.lib.raw_parser import other_raw_path, run_log_path
from ltspice_mcp.lib.store import KIND_RUN_END, Store, accept, envelope, json_default

if TYPE_CHECKING:
    from ltspice_mcp.lib.decoded_log import DecodedLog
    from ltspice_mcp.lib.runner_base import RunOutcome
    from ltspice_mcp.lib.simulator_build import Producer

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
            **({"raw_left": str(self.raw_left)} if self.raw_left else {}),
        }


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
    "raw_not_read": "ngspice says it in its results file, which this read did not read",
}


@dataclass(frozen=True)
class LoggedRunEnd:
    """What a run's own files say of whether it ended (:func:`logged_run_end`).

    ``ended``: it ran its analyses to their end. ``not_ended``: its log has
    no end line (``reason`` ``log_has_no_end``): LTspice refused it, or it
    was killed or stopped, or it still runs. ``stopped_on_failure``: the
    simulator ended an analysis on a failure, at ``line`` of its log.
    ngspice's plot that declares no point did not end (``reason``
    ``raw_declares_no_point``). ``unknown``: the files do not say, for ``reason`` (:data:`RUN_END_UNKNOWN`).
    """

    status: Literal["ended", "not_ended", "stopped_on_failure", "unknown"]
    reason: str | None = None
    line: str | None = None

    @property
    def by_its_simulator(self) -> bool:
        """Whether the files show that the simulator itself ended the run, to
        its end or on a failure, which those of a killed run do not."""
        return self.status in ("ended", "stopped_on_failure")


def logged_run_end(
    logs: DecodedLog | None, producer: Producer, *, declared_points: int | None
) -> LoggedRunEnd:
    """Whether the run that wrote ``logs`` (and the plot whose header declares
    ``declared_points`` points, when its raw was read) ended, from what its
    simulator wrote. It is the declared count, not the points a read took: a
    killed ngspice file declares 0 and its whole records are read
    (``raw_header.readable_points``).

    ngspice: a plot that declares a point ended, and one that declares none
    did not (it writes the count when the plot ends); its log is not read for
    it. A file of no known writer that declares no point is answered so too:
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

    if declared_points == 0 and producer.family in (None, "ngspice"):
        return LoggedRunEnd("not_ended", "raw_declares_no_point")
    if producer.family is None:
        return LoggedRunEnd("unknown", "simulator_not_known")
    if producer.family == "ngspice":
        if declared_points is None:
            return LoggedRunEnd("unknown", "raw_not_read")
        return LoggedRunEnd("ended")
    if producer.family != "ltspice":
        return LoggedRunEnd("unknown", "simulator_not_covered")
    if logs is None or "log" in logs.captured.absent:
        return LoggedRunEnd("unknown", "no_log")
    if logs.pairing.status == "other_run":
        return LoggedRunEnd("unknown", "log_of_another_run")
    if logs.pairing.status == "not_checked":
        return LoggedRunEnd("unknown", "log_not_paired")
    section = logs.section("diagnostics")
    if section["status"] != "parsed":
        return LoggedRunEnd("unknown", "log_unread")
    diagnostics = section["value"]
    rules, coverage = rules_for(producer)
    if coverage is None and (lines := analysis_end_lines(diagnostics["conditions"], rules)):
        return LoggedRunEnd("stopped_on_failure", line=lines[0])
    if diagnostics["run_end_line"]:
        return LoggedRunEnd("ended")
    if coverage is None:
        return LoggedRunEnd("not_ended", "log_has_no_end")
    return LoggedRunEnd("unknown", "build_unrecorded")
