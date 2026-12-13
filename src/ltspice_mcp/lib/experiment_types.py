"""Domain dataclasses for durable multi-circuit experiment jobs.

This module intentionally contains only data definitions. Experiment storage,
coordination, lifecycle, and MCP presentation live in separate layers.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from ltspice_mcp.lib import now

if TYPE_CHECKING:
    from ltspice_mcp.lib.native_records import NativeCaseRecord
    from ltspice_mcp.lib.recovery_records import CaseRecovery, JobRecovery
    from ltspice_mcp.lib.simulator_build import SimulatorExecutable

#: The statuses of a job some process is still working on.
LiveExperimentStatus = Literal["queued", "running", "analyzing"]
#: The statuses of a finished job. 'interrupted' is one: the process running
#: the job went away before its runs did, killed or shut down (the server's,
#: or the Python API's ``close``). 'cancelled' is a job someone asked to
#: cancel, and nothing else.
TerminalExperimentStatus = Literal[
    "completed",
    "completed_with_failures",
    "failed",
    "cancelled",
    "interrupted",
]
#: Every status a job record holds; ``lib.job_types`` derives its two status
#: sets from the two halves, so a status is live or terminal and never both.
ExperimentStatus = Literal[LiveExperimentStatus, TerminalExperimentStatus]

ExperimentCaseStatus = Literal[
    "queued",
    "submitted",
    "running",
    "produced",
    "failed",
    "cancelled",
    "skipped",
]

AnalysisStatus = Literal[
    "not_requested",
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
]

#: The failure code of a case stopped because the process running its job went
#: away: found dead by the next reader of the job's record, or shut down, the
#: server's or the Python API's, while the case ran. One code for both, as
#: distinct from an explicit cancel (``cancelled``), so a resume retries either
#: by default; ``job_lifecycle.stop_for_owner`` writes it for both.
OwnerStopped = Literal["server_restarted"]
OWNER_STOPPED: Final[OwnerStopped] = "server_restarted"

TERMINAL_CASE_STATUSES: frozenset[str] = frozenset({"produced", "failed", "cancelled", "skipped"})
#: Launched and not yet terminal: a simulator may be running for the case now.
ACTIVE_CASE_STATUSES: frozenset[str] = frozenset({"submitted", "running"})


#: Where each step's stepped values are kept: the log's ``.step`` lines, or
#: the variables the raw's plot opens with (``result_kinds.SteppedKind``).
StepValuesKept = Literal["raw", "log"]


@dataclass(frozen=True, kw_only=True)
class CaseSteps:
    """How a case's results are stepped, decided once when its run ended from
    what the run wrote: the raw's header and the log's ``.step`` lines, read by
    the raw reader (``decoded_raw.steps_held``). Every reader asks this record.

    ``count`` is the number of steps its first plot holds, 1 for results that
    are not stepped, None where it was not established, and
    ``not_established`` then says why. ``parameters`` names the stepped
    parameters, in the order the steps first name them; ``values_from`` says
    where each step's values are kept, None where nothing gives them (and
    ``not_established`` says so beside a count).
    """

    count: int | None
    parameters: tuple[str, ...] = ()
    values_from: StepValuesKept | None = None
    #: The kind of stepped result the plot is (``result_kinds``), None for one
    #: no kind describes or results that are not stepped.
    kind: str | None = None
    not_established: str | None = None

    @property
    def holds_steps(self) -> bool:
        """Its results may hold more than one step: they do, or how many they
        hold was not established."""
        return self.count != 1

    def to_record(self) -> dict[str, Any]:
        """The record's form, each field written only when set."""
        return {
            "count": self.count,
            **({"parameters": list(self.parameters)} if self.parameters else {}),
            **({"values_from": self.values_from} if self.values_from else {}),
            **({"kind": self.kind} if self.kind else {}),
            **({"not_established": self.not_established} if self.not_established else {}),
        }

    @classmethod
    def from_record(cls, data: dict[str, Any]) -> CaseSteps:
        count = data.get("count")
        return cls(
            count=count if isinstance(count, int) and not isinstance(count, bool) else None,
            parameters=tuple(str(name) for name in data.get("parameters") or ()),
            values_from=data.get("values_from"),
            kind=data.get("kind"),
            not_established=data.get("not_established"),
        )


@dataclass
class ExperimentCase:
    """One expanded, staged simulator invocation owned by an experiment."""

    case_id: str
    run_index: int
    circuit: str
    circuit_path: Path
    staged_deck: Path
    deck_sha256: str
    assignments: dict[str, Any] = field(default_factory=dict)
    status: ExperimentCaseStatus = "queued"
    raw_file: Path | None = None
    log_file: Path | None = None
    #: The kinds of other raw the run wrote beside ``raw_file``
    #: (``raw_parser.other_raws``).
    other_raws: list[str] = field(default_factory=list)
    error: str | None = None
    failure_code: str | None = None
    failure_evidence: dict[str, Any] | None = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    submitted_at: datetime | None = None
    completed_at: datetime | None = None
    run_token: str = ""
    #: How the case's results are stepped, set when its run ended
    #: (:class:`CaseSteps`); None before, for a run that left no raw, and for
    #: a case recorded before the server kept it.
    steps: CaseSteps | None = None
    #: The ``step_index`` and ``step_values`` a record written before ``steps``
    #: held, kept as read so the record is written back as it was (a recovery
    #: journal refuses a candidate that does not round-trip); None otherwise.
    legacy_step_fields: dict[str, Any] | None = field(default=None, repr=False, compare=False)
    native_statistics: NativeCaseRecord | None = None
    #: The build this case's run named in its own output (log banner, console
    #: banner or raw ``Command:``), read once the run ended. None until then,
    #: and for a run whose output named none.
    simulator_version: str | None = None
    recovery: CaseRecovery | None = None
    #: What a sample's raw computed (``raw_parser.result_digest``): two
    #: samples with one digest computed the same numbers. None until a sample
    #: produced its raw, for a raw that cannot be walked, and for a case that
    #: is no sample (``sample_index``).
    result_digest: str | None = None
    #: The values the case's ``assign`` entries gave it, without the draws a
    #: ``random`` or ``pdk_native`` entry added to ``assignments``: the corner
    #: a sample was drawn at.
    assigned: dict[str, Any] = field(default_factory=dict)
    #: What the simulator said about the run, read from its log when it ended
    #: (``log_conditions.RunDiagnostics``): ``{}`` for nothing to report. None
    #: for a run that has not ended, and for one recorded before the server
    #: classified logs.
    log_diagnostics: dict[str, Any] | None = None
    #: What the run's log says its measurements did not give, read when the
    #: run ended (``log_types.run_measurement_facts``): ``{"printed": ...}``
    #: alone for nothing to report, ``{"coverage": "log_unread"}`` for a log whose measurements
    #: could not be read; beside a ``failed`` list, ``requested`` holds the
    #: ``.meas`` names the deck asks for, where it was read. None for a run
    #: that has not ended, and for one recorded before the server kept them.
    measurement_facts: dict[str, Any] | None = None


def sample_index(case: ExperimentCase) -> int | None:
    """Which sample of a ``random`` or ``pdk_native`` entry ``case`` is, or
    None for a case that is no sample."""
    index = case.assignments.get("_random_run")
    if isinstance(index, int) and not isinstance(index, bool):
        return index
    if case.native_statistics is not None:
        return case.native_statistics.request.sample_index
    return None


#: The key under which a stopped case's failure evidence says what the raw it
#: kept for reads holds (``execution.keep_partial_raw``).
PARTIAL_RAW_KEY = "partial_raw"


def partial_raw(case: ExperimentCase) -> dict[str, Any] | None:
    """What the raw a stopped case kept for reads holds, cut to the points a
    full read reaches: ``{points, axis, last_axis_value}``. None for a case
    that kept none, a produced case included; ``raw_file`` is the raw."""
    if case.status == "produced" or case.raw_file is None:
        return None
    held = (case.failure_evidence or {}).get(PARTIAL_RAW_KEY)
    return held if isinstance(held, dict) else None


def failure_row(case: ExperimentCase) -> dict[str, Any]:
    """Project one non-produced case into the receipt's failure-channel row.

    The single builder for that row: the coordinator seeds rows for cases that
    were already terminal at construction, marks more as they fail, and the
    store rewrites abandoned ones after a restart. Three writers of the same
    shape is how ``evidence`` reaches one caller and not the next.
    """
    row: dict[str, Any] = {
        "case_id": case.case_id,
        "code": case.failure_code or case.status,
        "message": case.error or case.status,
    }
    if case.failure_evidence:
        row["evidence"] = case.failure_evidence
    return row


def failure_summary(case: ExperimentCase) -> str:
    """A case's ``failure_row`` as one line: its status, its code where that
    says more, and its message where there is one. What a read of a case with
    no raw says of it, so the read and the receipt say the same."""
    row = failure_row(case)
    summary = f"status {case.status!r}"
    if row["code"] != case.status:
        summary += f" ({row['code']})"
    if row["message"] != case.status:
        summary += f": {row['message']}"
    return summary


@dataclass
class Completeness:
    """Experiment accounting counters.

    At run terminality, ``produced + failed + cancelled + skipped`` must equal
    ``expanded``. ``declared`` records the pre-expansion case-family count and
    ``submitted`` records actual simulator submissions.
    """

    declared: int = 0
    expanded: int = 0
    submitted: int = 0
    produced: int = 0
    failed: int = 0
    cancelled: int = 0
    skipped: int = 0
    reused: int = 0

    @property
    def terminal(self) -> int:
        return self.produced + self.failed + self.cancelled + self.skipped

    @property
    def fell_short(self) -> bool:
        """Did the runs deliver anything less than the expansion promised?

        Checked against ``expanded`` from both sides rather than by summing the
        shortfall counters. Under the terminal invariant all three agree; when
        they disagree the disagreement is the finding. ``terminal != expanded``
        catches a case that reached no counter at all, and ``produced !=
        expanded`` catches the same loss masked by a double-counted failure —
        either way an unreconciled run reads as a shortfall instead of being
        rounded down to success.

        Run-scoped on purpose. An attached analysis that failed or was
        cancelled is a separate fact with its own home in ``analysis.status``;
        folding it in here would send a caller hunting for dropped runs that do
        not exist.
        """
        return self.terminal != self.expanded or self.produced != self.expanded

    def recount(self, cases: list[ExperimentCase], *, execution_job_id: str | None = None) -> None:
        """Recompute all case-derived counters from the current case records."""
        submitted = produced = failed = cancelled = skipped = reused = 0
        for case in cases:
            attempt = case.recovery.attempt if case.recovery is not None else None
            carried = attempt is not None and (
                attempt.reused
                or (execution_job_id is not None and attempt.execution_job_id != execution_job_id)
            )
            if not carried and (
                case.submitted_at is not None
                or case.status
                in {
                    "submitted",
                    "running",
                    "produced",
                }
            ):
                submitted += 1
            if case.status == "produced":
                produced += 1
                reused += int(carried)
            elif case.status == "failed":
                failed += 1
            elif case.status == "cancelled":
                cancelled += 1
            elif case.status == "skipped":
                skipped += 1
        self.submitted = submitted
        self.produced = produced
        self.failed = failed
        self.cancelled = cancelled
        self.skipped = skipped
        self.reused = reused

    def validate_terminal(self) -> None:
        """Raise when terminal accounting does not reconcile to expansion."""
        if self.terminal != self.expanded:
            raise ValueError(
                "Experiment completeness does not reconcile: "
                f"produced+failed+cancelled+skipped={self.terminal}, "
                f"expanded={self.expanded}"
            )


@dataclass
class ManifestEntry:
    """One primary deck or referenced include/library in a source snapshot."""

    path: Path
    sha256: str
    staged: bool
    live: bool
    staged_path: Path | None = None
    reason: str | None = None
    section: str | None = None


@dataclass
class SourceRecord:
    """Submission-time provenance for one source circuit."""

    circuit: str
    path: Path
    sha256: str
    staged_deck: Path
    manifest: list[ManifestEntry] = field(default_factory=list)
    linter_version: str = ""
    simulator: str = ""
    dialect: str | None = None
    lint_findings: list[dict[str, Any]] = field(default_factory=list)
    #: What the run's checks found of the circuit at submission
    #: (``circuit_checks.CircuitChecks.record``). None on a record written
    #: before runs checked their circuits.
    checks: dict[str, Any] | None = None


@dataclass
class AnalysisStage:
    """Persistent state for analysis attached to an experiment."""

    status: AnalysisStatus = "not_requested"
    request: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    observations: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ExperimentJob:
    """Durable coordinator record spanning all cases and source circuits.

    An experiment deliberately has no ``netlist`` attribute. Each case names
    the staged deck it ran, and each source record names the authoring input.

    Data only. The store reads records back as this same class, so a record
    carries nothing to wait on: a job this process runs is waited on through
    its ``job_lifecycle.LiveJob``.
    """

    job_id: str
    request_id: str
    fingerprint: str
    canonicalizer_version: int
    control_token: str
    store_path: Path
    cases: list[ExperimentCase]
    sources: list[SourceRecord]
    simulator: str
    completeness: Completeness
    status: ExperimentStatus = "queued"
    started_at: datetime = field(default_factory=now)
    completed_at: datetime | None = None
    error: str | None = None
    #: Where the runner wrote this job's artifacts. Recorded because a restart
    #: has to reconstruct a case's raw/log path from ``run_token`` to see
    #: whether a case that never persisted its terminal mark actually produced
    #: data; absent on records written before it existed, which simply skips
    #: that promotion.
    output_folder: Path | None = None
    #: The program every case of this job launches, identified at submission.
    #: A replay of this job's request_id is refused when the program the
    #: request would launch now is a different build. None when the simulator
    #: named no program, and on a record written before it was recorded.
    simulator_executable: SimulatorExecutable | None = None
    #: The selector the run resolved to, as ``execution.simulator`` names it
    #: (``ltspice``, ``ltspice:xvii``; ``simulator.simulator_selector``): the
    #: default's when the request named none. What a reply names the job's
    #: simulator by (``job_simulator``). None on a record written before it
    #: was recorded; ``simulator`` keeps the class name, which resume reads.
    simulator_selector: str | None = None
    #: Whether the job's decks were read with each subcircuit instance spelled
    #: without its X (LTspice XVII and IV, ``device_names.naming_for``), as
    #: their hierarchy profile was built at submission: what each run's raw is
    #: held to. None for a deck read by no LTspice, and on a record written
    #: before it was recorded.
    deck_names_xvii: bool | None = None
    #: Whether the record this job was read from had no ``deck_names_xvii``
    #: key (one written before the field): that record is written back
    #: without it, as read, because a recovery journal refuses a candidate
    #: that does not re-serialize to its own keys. True for a record read
    #: without the key, and for a resumed attempt made from such a record,
    #: which inherits it; False for a job submitted by this release and for
    #: a record that held the key, null included.
    deck_names_xvii_unrecorded: bool = field(default=False, repr=False, compare=False)
    failures: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    analysis: AnalysisStage = field(default_factory=AnalysisStage)
    #: What the run's checks found of each circuit that failed before its deck
    #: was staged, so it has no source record (an export that failed), by
    #: circuit id (``circuit_checks.CircuitChecks.record``).
    unstaged_checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    owner_pid: int = field(default_factory=os.getpid)
    #: The pid and start marker of the owning process, as the record read back
    #: held them: what tells that process from a later one given the same pid.
    #: None for a job this process made, whose record is written with its own
    #: (``store.owner_start_record``), and for a record written before markers.
    owner_start: tuple[int, str] | None = field(default=None, repr=False)
    recovery: JobRecovery | None = None
    #: Set when the store reconciled this record as it loaded it — the owning
    #: process had died mid-run, so the object in memory now differs from the
    #: bytes on disk and whoever loaded it owes the record a write-back. A fact
    #: about this load, not about the job, so it is never serialized: a record
    #: read again later reconciles nothing and reports False.
    restart_reconciled: bool = field(default=False, repr=False)
    #: Set on the copy a refresh hands back when it could not read the record
    #: of a job another process runs (``JobRegistry.refresh_foreign_job``):
    #: why. The status is then the last one read, and every reply of the job
    #: says so. A fact about one read, so never serialized and never kept in
    #: the registry.
    record_unread: str | None = field(default=None, repr=False, compare=False)
