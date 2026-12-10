"""The jobs control plane: status, wait, cancel, resume, list, and run pages.

One tool over distinct actions, each with its own input model, so a caller
addresses ``jobs`` and only that action's fields are accepted. The evaluation
(``evaluate_jobs``) is separated from the presentation (``render_jobs_data``)
because MCP and the Python API differ only by that presentation argument: the wire
renders one page, the Python API renders the complete result. Neither can
report a job the other did not read.

The receipt this tool returns is the one ``run_experiments`` returns; its shape
and renderers live in ``tools/receipts``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, TypeAlias, get_args

from mcp import types
from pydantic import (
    Field,
    TypeAdapter,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from ltspice_mcp.errors import (
    InvalidCursorError,
    JobNotFoundError,
    JobRecordUnreadableError,
    LTSpiceMCPError,
    PathSecurityError,
)
from ltspice_mcp.lib import experiment_store, presenter, recent, response_budget, services
from ltspice_mcp.lib.asc_document import is_asc
from ltspice_mcp.lib.continuation import PAGE_CALL, Unfilled, call_to_continue
from ltspice_mcp.lib.experiment_runner import (
    ExperimentCancellationError,
    IdempotencyConflictError,
    RequestGateBusy,
    SubmissionCommitted,
    cancel_receipt_row,
)
from ltspice_mcp.lib.experiment_types import (
    TERMINAL_CASE_STATUSES,
    Completeness,
    ExperimentCase,
    ExperimentJob,
)
from ltspice_mcp.lib.format import held_to_cap
from ltspice_mcp.lib.job_lifecycle import WaitFor
from ltspice_mcp.lib.job_simulator import job_simulator
from ltspice_mcp.lib.job_types import TERMINAL_STATUSES
from ltspice_mcp.lib.pagination import unpaged
from ltspice_mcp.lib.presenter import (
    Answer,
    ListCut,
    RecordAt,
    RecordRead,
    SourceCheck,
    StoredAnswer,
)
from ltspice_mcp.lib.recovery_records import RecoveryError
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER, rows
from ltspice_mcp.lib.sheet_results import (
    NotPlaced,
    check_case,
    place_checked,
    where_placed,
)
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import experiments
from ltspice_mcp.tools._base import (
    CUT_SCHEMA,
    ENVELOPE_ERROR_SCHEMA,
    HINT_SCHEMA,
    OUTCOME_SCHEMA,
    PAGE_OF_SCHEMA,
    REPEATABLE_CHANGE_ANNOTATIONS,
    ROWS_WITHOUT_TARGET,
    SOURCE_CHANGED_SCHEMA,
    SOURCE_NOT_CHECKED_SCHEMA,
    STORED_ANSWER_SCHEMA,
    RecordPage,
    ToolInput,
    failure_text,
    failures_schema,
    format_response,
    in_automatic_door,
    outcome_of,
    page_answer,
    page_schema,
    present_job_answer,
    present_pages,
    presented,
    read_page,
    record_page_of,
    register_page_reader,
    register_record_reader,
    registry,
    reply_payload,
    resolve_response_budget,
    safe_path,
    say_over_target,
)
from ltspice_mcp.tools.experiments import attached_analysis_callback
from ltspice_mcp.tools.receipts import (
    CASE_FAILURE_SCHEMA,
    CHECK_ROWS,
    DELIVERY,
    JOB_CHECKS,
    JOB_RUNS,
    JOB_SIMULATOR_NOTES_SCHEMA,
    JOB_SIMULATOR_SCHEMA,
    JOB_STATUS_SCHEMA,
    JOB_TYPE_SCHEMA,
    JOBS_PAGE_LIMIT,
    OBSERVATION_SCHEMA,
    RUN_EXPERIMENTS_OUTPUT_SCHEMA,
    RUN_RECORD_SCHEMA,
    RUN_ROWS_CUT,
    RUNS_NOT_SHOWN_SCHEMA,
    RUNS_PAGE_ROWS,
    RUNS_PAGE_SCHEMA,
    ReceiptSnapshot,
    checks_record,
    finalize_receipt,
    receipt_parts,
    render_jobs_receipt_snapshot,
    render_runs_envelope,
    resolve_run_fields,
    run_rows_record,
    say_which_findings,
    say_which_rows,
    snapshot_receipt,
    snapshot_receipt_live,
)


class JobsInput(ToolInput):
    """The shared half of every jobs call, and the entry point for its actions.

    ``JobsInput.model_validate({"action": ...})`` routes on ``action`` and
    returns that action's own model, so a caller may keep addressing this one
    name while each action validates against exactly its own fields. Construct
    an action model directly when the action is known statically.
    """

    action: str = Field(
        description=(
            "'status' snapshots a job; 'wait' blocks until it finishes or "
            "timeout_s elapses; 'cancel' stops it; 'list' pages recent "
            "circuits; 'runs' pages one job's runs; 'resume' retries eligible "
            "cases of a recoverable job; 'place_beside_sheet' copies a case's "
            "results beside its sheet or netlist. Each action takes only its own fields, "
            "listed in the tool's description."
        ),
    )
    budget: int | None = Field(
        default=None,
        ge=response_budget.BUDGET_MIN_TOKENS,
        description=response_budget.BUDGET_DESCRIPTION,
    )

    #: The action models, in advertised order. Set below, once they exist.
    VARIANTS: ClassVar[tuple[type[JobsInput], ...]] = ()

    def __init__(self, /, **data: Any) -> None:
        # Validation routes through the union; construction cannot, because a
        # model validator that returned another action's model from __init__
        # would hand back a silently empty instance. Naming the actions here
        # is the difference between a clear error and that empty object.
        if type(self) is JobsInput:
            raise TypeError(
                "JobsInput is the union of the jobs actions; validate with "
                "JobsInput.model_validate({'action': ...}) or construct the action "
                "model itself"
            )
        super().__init__(**data)

    @model_validator(mode="wrap")
    @classmethod
    def _route_on_action(
        cls,
        data: Any,
        handler: ValidatorFunctionWrapHandler,
    ) -> Any:
        """Validate the base name as whichever action the payload names."""
        if cls is JobsInput and isinstance(data, dict):
            return _JOBS_ADAPTER.validate_python(data)
        return handler(data)

    @classmethod
    def wire_input_schema(cls) -> dict[str, Any]:
        """Advertise the actions as one flat object (``jobs_input_schema``)."""
        if cls is not JobsInput:
            return super().wire_input_schema()
        return jobs_input_schema()


class _AddressedJobsInput(JobsInput):
    """The actions that name one job, by job_id, request_id, or both."""

    job_id: str | None = Field(
        default=None,
        min_length=1,
        description="Address the job directly. With request_id too, both must name it.",
    )
    request_id: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Address the job by the idempotency key it was submitted under; use it "
            "when the job_id was lost. Alternative to job_id."
        ),
    )

    @model_validator(mode="after")
    def _one_selector(self) -> Self:
        # Both is one job named twice, which the resolver checks; a call that
        # names none has nothing to act on.
        if self.job_id is None and self.request_id is None:
            raise ValueError(f"jobs action {self.action!r} requires job_id or request_id")
        return self


class JobsStatusInput(_AddressedJobsInput):
    """Snapshot one job's receipt as it stands now, without blocking."""

    action: Literal["status"]  # pyright: ignore[reportIncompatibleVariableOverride]


class JobsWaitInput(_AddressedJobsInput):
    """Block server-side until one job finishes, then return its receipt."""

    action: Literal["wait"]  # pyright: ignore[reportIncompatibleVariableOverride]
    timeout_s: float = Field(
        default=60.0,
        ge=0.0,
        description=(
            f"How long to block, held to {experiments.JOBS_WAIT_CAP_S:g}s. Timing out is "
            "not a failure: the response says timed_out and the job keeps running, so "
            "wait again."
        ),
    )
    wait_for: WaitFor = Field(
        default="all",
        description=(
            "'all' waits for the runs and any attached analysis; 'runs' returns "
            "as soon as the last run is terminal."
        ),
    )


class JobsCancelInput(_AddressedJobsInput):
    """Stop one job: no further case enters submission."""

    action: Literal["cancel"]  # pyright: ignore[reportIncompatibleVariableOverride]
    control_token: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "The token from the original run_experiments receipt. Needed only "
            "when this session did not submit the job; status and list never "
            "disclose it."
        ),
    )


class JobsListInput(JobsInput):
    """Page the recently-touched circuits and the jobs recorded against them."""

    action: Literal["list"]  # pyright: ignore[reportIncompatibleVariableOverride]
    circuit: str | None = Field(
        default=None,
        description=(
            "Restrict to jobs of this circuit file. Omitted, 'list' is the "
            "recently-touched-circuits view — the way to find work from an "
            "earlier session."
        ),
    )
    limit: int = Field(
        default=JOBS_PAGE_LIMIT,
        ge=1,
        description="Circuit groups per page, held to 50.",
    )
    cursor: str | None = Field(
        default=None,
        description="next_cursor from the previous page. Absent means the first page.",
    )


class JobsResumeInput(JobsInput):
    """Resume a terminal recoverable lineage through one durable request."""

    action: Literal["resume"]  # pyright: ignore[reportIncompatibleVariableOverride]
    job_id: str = Field(min_length=1, strict=True, description="Terminal lineage head to resume.")
    resume_request_id: str = Field(
        min_length=1,
        strict=True,
        description="Idempotency key within this lineage; replay returns the same child or no-op.",
    )
    control_token: str | None = Field(
        default=None,
        min_length=1,
        strict=True,
        description="Parent receipt's token; required unless this session submitted or resumed the parent.",
    )
    case_ids: list[Annotated[str, Field(strict=True, min_length=1)]] | None = Field(
        default=None,
        description="Case IDs to retry as a set; omitted selects all eligible unfinished cases.",
    )
    retry_failed: bool = Field(
        default=False,
        strict=True,
        description="Also retry ordinary simulator failures.",
    )
    retry_cancelled: bool = Field(
        default=False,
        strict=True,
        description="Also retry explicitly cancelled cases.",
    )
    wait_s: float = Field(
        default=0.0,
        strict=True,
        ge=0.0,
        description=(
            f"Dwell on the returned job, held to {experiments.SUBMISSION_DWELL_CAP_S:g}s; "
            "presentation only, default 0."
        ),
    )


class JobsRunsInput(_AddressedJobsInput):
    """Page one job's per-run records, artifact paths included."""

    action: Literal["runs"]  # pyright: ignore[reportIncompatibleVariableOverride]
    cursor: str | None = Field(
        default=None,
        description="next_cursor from the previous page. Absent means the first page.",
    )
    run_fields: list[str] | None = Field(
        default=None,
        description=(
            "Keep these dotted fields on each run. Select native_statistics for its "
            "full coverage and artifact manifest; the default reports counts and digests."
        ),
    )

    @field_validator("run_fields")
    @classmethod
    def _run_fields_name_run_keys(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else resolve_run_fields(value)


class JobsPlaceBesideSheetInput(_AddressedJobsInput):
    """Copy a finished case's results beside its sheet or netlist, where LTspice keeps them."""

    action: Literal["place_beside_sheet"]  # pyright: ignore[reportIncompatibleVariableOverride]
    case_id: str | None = Field(
        default=None,
        description="The case to place; may be omitted when the job ran one case.",
    )


#: One jobs call: the action models, told apart by ``action``. Discriminated
#: rather than a plain union so an unknown action is one error naming the
#: legal ones, and a known action with a bad field reports against that action
#: alone instead of multiple sets of complaints.
JobsAction: TypeAlias = Annotated[
    JobsStatusInput
    | JobsWaitInput
    | JobsCancelInput
    | JobsListInput
    | JobsRunsInput
    | JobsResumeInput
    | JobsPlaceBesideSheetInput,
    Field(discriminator="action"),
]

_JOBS_ADAPTER: TypeAdapter[JobsAction] = TypeAdapter(JobsAction)
JobsInput.VARIANTS = get_args(get_args(JobsAction)[0])
JOBS_ACTIONS: tuple[str, ...] = tuple(
    get_args(model.model_fields["action"].annotation)[0] for model in JobsInput.VARIANTS
)


_NULL_SCHEMA: dict[str, Any] = {"type": "null"}


def _action_fields() -> Iterator[tuple[str, str, dict[str, Any], bool]]:
    """Each action's own fields in advertised order: action, name, schema, required.

    The fields ``JobsInput`` itself declares are every action's and are left
    out. A field holding a nested model is refused, since one flat field
    could not carry its definitions.
    """
    shared = JobsInput.model_fields
    for model, action in zip(JobsInput.VARIANTS, JOBS_ACTIONS, strict=True):
        schema = model.model_json_schema()
        if "$defs" in schema:
            raise TypeError(
                f"jobs action {action!r} has a nested model, which cannot be flattened"
            )
        required = set(schema.get("required", ()))
        for name, field in schema["properties"].items():
            if name not in shared:
                yield action, name, field, name in required


def jobs_input_schema() -> dict[str, Any]:
    """The actions as one flat object: every field any action takes.

    Claude's API refuses a tool whose input schema has ``oneOf``, ``allOf`` or
    ``anyOf`` at its top level, and a client that cannot send such a tool to
    the model drops it from the session, so the actions are not published as
    branches. Which action takes which field, which a branch per action
    showed, is in the tool's description (``jobs_fields_by_action``): a
    compact listing drops every argument description, but keeps that one.

    Nothing on the server validates a call against the published schema:
    ``JobsInput`` routes on ``action`` and refuses a field that action does not
    take, naming both. The schema only has to accept every call the model
    accepts, so that a client checking a call before sending it never refuses
    one the server would take.

    Built from the action models, so a field added to an action is published
    with it. A field two actions declare differently stops the build, because
    one published field cannot carry both.
    """
    takers: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for action, name, field, _required in _action_fields():
        takers.setdefault(name, []).append((action, field))
    shared = JobsInput.model_json_schema()["properties"]
    properties: dict[str, Any] = {
        **shared,
        "action": {
            "type": "string",
            "enum": list(JOBS_ACTIONS),
            "description": shared["action"]["description"],
        },
    }
    properties.update({name: _flat_jobs_field(name, entries) for name, entries in takers.items()})
    return {
        "type": "object",
        "properties": properties,
        "required": ["action"],
        "additionalProperties": False,
    }


def jobs_fields_by_action() -> str:
    """The sentence of the tool's description that lists each action's own fields.

    A compact listing drops every argument description, so this is where a
    client that is served one learns which action takes which field.
    """
    by_action: dict[str, list[str]] = {}
    for action, name, _field, required in _action_fields():
        by_action.setdefault(action, []).append(f"{name} (required)" if required else name)
    listed = "; ".join(f"{action}: {', '.join(names)}" for action, names in by_action.items())
    return f"Fields by action: {listed}."


def _flat_jobs_field(name: str, entries: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """One published field for every action that takes ``name``.

    It allows null where any action does, since a call may leave it out for
    every action but one that requires it. Where the actions describe it
    differently, its description gives each sentence after the actions it is
    about.
    """
    fields = [field for _action, field in entries]
    if any(_value_shape(field) != _value_shape(fields[0]) for field in fields[1:]):
        actions = ", ".join(action for action, _field in entries)
        raise TypeError(f"jobs field {name!r} is declared differently by the actions {actions}")
    published = next(
        (field for field in fields if _NULL_SCHEMA in field.get("anyOf", ())), fields[0]
    )
    by_description: dict[str, list[str]] = {}
    for action, field in entries:
        by_description.setdefault(field.get("description", ""), []).append(action)
    if len(by_description) == 1:
        description = next(iter(by_description))
    else:
        description = " ".join(
            f"{', '.join(actions)}: {text}" for text, actions in by_description.items()
        )
    return {**published, "description": description}


def _value_shape(field: dict[str, Any]) -> tuple[list[dict[str, Any]], Any]:
    """What an action accepts when given a value: its types and constraints, and
    its default, leaving out null, a null default and prose."""
    members = [member for member in field.get("anyOf", [field]) if member != _NULL_SCHEMA]
    prose = ("description", "title", "default")
    return (
        [{key: value for key, value in member.items() if key not in prose} for member in members],
        field.get("default"),
    )


_JOBS_COMMON_PROPERTIES: dict[str, Any] = {
    "outcome": OUTCOME_SCHEMA,
    "observations": {"type": "array", "items": OBSERVATION_SCHEMA, CUT: NEVER},
    "warnings": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
    "failures": failures_schema(CASE_FAILURE_SCHEMA),
    "hint": HINT_SCHEMA,
    "error": ENVELOPE_ERROR_SCHEMA,
    "cut": CUT_SCHEMA,
}

_JOBS_COMMON_REQUIRED = [
    "action",
    "outcome",
    "observations",
    "warnings",
    "failures",
    "hint",
]


_JOBS_RECEIPT_PROPERTIES: dict[str, Any] = {
    "job_id": {"type": ["string", "null"]},
    "request_id": {"type": ["string", "null"]},
    "job_type": JOB_TYPE_SCHEMA,
    "status": JOB_STATUS_SCHEMA,
    "analysis_status": {"type": "string"},
    "simulator": JOB_SIMULATOR_SCHEMA,
    "simulator_notes": JOB_SIMULATOR_NOTES_SCHEMA,
    "dialect": {"type": ["string", "null"]},
    "circuit_checks": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["circuit_checks"],
    "source": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["source"],
    "completeness": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["completeness"],
    "progress": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["progress"],
    "lint": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["lint"],
    "runs": RUNS_PAGE_SCHEMA,
    "analysis": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["analysis"],
    "artifacts": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["artifacts"],
    "lineage": RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["lineage"],
    "runs_not_shown": RUNS_NOT_SHOWN_SCHEMA,
}

_JOBS_RECEIPT_REQUIRED = [
    "job_id",
    "request_id",
    "job_type",
    "status",
    "analysis_status",
    "dialect",
    "source",
    "completeness",
    "progress",
    "lint",
    "runs",
    "artifacts",
]

_KILL_RECEIPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "case_id": {"type": "string"},
        "run_index": {"type": "integer"},
        "prior_status": {"type": "string"},
        "status": {"type": "string"},
    },
    "required": ["case_id", "run_index", "prior_status", "status"],
}

# A circuit group is a discovery row, not a job listing: it names enough recent
# jobs to get back to one whose id was lost, and reports the true count so a
# caller can tell a short list from a complete one.
_RECENT_JOBS_CAP = 5

_CIRCUIT_GROUP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "exists": {"type": "boolean"},
        "last_activity": {"type": ["string", "null"]},
        "status_counts": {
            "type": "object",
            "additionalProperties": {"type": "integer"},
        },
        "interrupted_job_ids": {
            "type": "array",
            "items": {"type": "string"},
            CUT: ITEMS,
        },
        "recent_jobs": {
            "type": "array",
            CUT: rows("job_id"),
            "description": (
                "The circuit's experiment jobs, newest activity first, capped at "
                f"{_RECENT_JOBS_CAP}. These job_ids are what jobs(status)/"
                "analyze_results address."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "status": {"type": "string"},
                    "request_id": {"type": "string"},
                    "simulator": JOB_SIMULATOR_SCHEMA,
                    "simulator_notes": JOB_SIMULATOR_NOTES_SCHEMA,
                    "finished_at": {"type": ["string", "null"]},
                },
                "required": ["job_id", "status", "request_id", "finished_at"],
            },
        },
        "unreadable_jobs": {
            "type": "array",
            # Each names a job that exists and is not otherwise listed.
            CUT: NEVER,
            "description": (
                "Jobs of this circuit whose record is there and could not be read now "
                "(another process held it open, or it cannot be parsed), with why. "
                "They are not in recent_jobs or the counts; jobs(status) with the "
                "job_id asks again."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["job_id", "reason"],
            },
        },
        "recent_jobs_total": {
            "type": "integer",
            "description": (
                "How many experiment jobs the circuit has, before the recent_jobs "
                "cap. Greater than len(recent_jobs) means older jobs exist that "
                "this page does not name."
            ),
        },
    },
    "required": [
        "path",
        "exists",
        "last_activity",
        "status_counts",
        "interrupted_job_ids",
        "recent_jobs",
        "recent_jobs_total",
    ],
}


def _jobs_receipt_schema(action: Literal["status", "wait", "resume"]) -> dict[str, Any]:
    properties = {
        "action": {"const": action, DELIVERY: True},
        **_JOBS_COMMON_PROPERTIES,
        **_JOBS_RECEIPT_PROPERTIES,
    }
    required = [*_JOBS_COMMON_REQUIRED, *_JOBS_RECEIPT_REQUIRED]
    if action == "wait":
        properties["timed_out"] = {"type": "boolean", DELIVERY: True}
        required.append("timed_out")
    if action == "resume":
        # What the resume call did, not what the job is: the delivery's.
        properties.update(
            {
                "resumed": {"type": "boolean", DELIVERY: True},
                "replayed": {"type": "boolean", DELIVERY: True},
                "resume_request_id": {"type": "string", DELIVERY: True},
                "addressed_parent_job_id": {"type": "string", DELIVERY: True},
                "head_job_id": {"type": ["string", "null"], DELIVERY: True},
                "control_token": {"type": "string"},
            }
        )
        required.extend(
            ["resumed", "replayed", "resume_request_id", "addressed_parent_job_id", "head_job_id"]
        )
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def _jobs_page_schema(
    action: Literal["cancel", "list", "runs"],
    item_schema: dict[str, Any],
    cut: dict[str, Any],
    *,
    addressed: bool,
) -> dict[str, Any]:
    page = page_schema({"type": "array", "items": item_schema, CUT: cut})
    properties = {
        "action": {"const": action, DELIVERY: True},
        **_JOBS_COMMON_PROPERTIES,
        **page["properties"],
    }
    if action == "list":
        properties["stored_answer"] = STORED_ANSWER_SCHEMA
        properties["page_of"] = PAGE_OF_SCHEMA
        properties["source_changed"] = SOURCE_CHANGED_SCHEMA
        properties["source_not_checked"] = SOURCE_NOT_CHECKED_SCHEMA
    required = [*_JOBS_COMMON_REQUIRED, *page["required"]]
    if addressed:
        properties.update(
            {
                "job_id": {"type": ["string", "null"]},
                "request_id": {"type": ["string", "null"]},
                "status": JOB_STATUS_SCHEMA,
            }
        )
        required.extend(["job_id", "request_id", "status"])
    if action == "runs":
        properties["simulator"] = JOB_SIMULATOR_SCHEMA
        properties["simulator_notes"] = JOB_SIMULATOR_NOTES_SCHEMA
        properties["dialect"] = {"type": ["string", "null"]}
        # The job as it stood when this page was read from its record.
        properties["progress"] = RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["progress"]
        properties["runs_not_shown"] = RUNS_NOT_SHOWN_SCHEMA
        required.append("dialect")
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


_PLACE_BESIDE_SHEET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"const": "place_beside_sheet", DELIVERY: True},
        **_JOBS_COMMON_PROPERTIES,
        "job_id": {"type": ["string", "null"]},
        "request_id": {"type": ["string", "null"]},
        "status": JOB_STATUS_SCHEMA,
        "case_id": {"type": "string"},
        "sheet": {
            "type": "string",
            "description": "The circuit file, sheet or netlist, the results were copied beside.",
        },
        "files": {
            "type": "array",
            # What a write did: leaving one out would hide a file it replaced.
            CUT: NEVER,
            "description": (
                "Each file copied beside the circuit, and whether it replaced one there."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                    "replaced": {"type": "boolean"},
                },
                "required": ["from", "to", "replaced"],
            },
        },
        "assignments": {
            "type": "object",
            "description": "What the case's variations set, which the circuit does not show.",
        },
        "not_checked": {
            "type": "array",
            # Each is a check the reply would otherwise imply was made.
            CUT: NEVER,
            "description": "What the copy did not check, each said in full.",
            "items": {"type": "string"},
        },
        "left_in_place": {
            "type": "array",
            # What a write left: leaving one out would pass it off as this run's.
            CUT: NEVER,
            "description": (
                "Each of the circuit's result files beside it that this run did not "
                "write: another run's, left where it was."
            ),
            "items": {"type": "string"},
        },
    },
    "required": [
        *_JOBS_COMMON_REQUIRED,
        "job_id",
        "request_id",
        "status",
        "case_id",
        "sheet",
        "files",
        "assignments",
    ],
    "additionalProperties": False,
}


JOBS_OUTPUT_SCHEMA: dict[str, Any] = {
    # MCP requires outputSchema to be an object schema at the top level;
    # Claude Code rejects the whole tools/list response when it is not.
    "type": "object",
    # Every branch below declares these and requires most of them, so hoisting
    # them constrains nothing new. What it buys is the introspecting client that
    # reads `properties` and never looks at `oneOf`: it sees the shape all
    # actions share instead of the lone `warnings` key the registry injects into
    # a schema that declares no properties of its own.
    "properties": {"action": {"type": "string"}, **_JOBS_COMMON_PROPERTIES},
    "discriminator": {"propertyName": "action"},
    "oneOf": [
        _jobs_receipt_schema("status"),
        _jobs_receipt_schema("wait"),
        _jobs_page_schema(
            "cancel", _KILL_RECEIPT_SCHEMA, rows("case_id", "run_index"), addressed=True
        ),
        _jobs_page_schema("list", _CIRCUIT_GROUP_SCHEMA, rows("path"), addressed=False),
        _jobs_page_schema("runs", RUN_RECORD_SCHEMA, RUN_ROWS_CUT, addressed=True),
        _jobs_receipt_schema("resume"),
        _PLACE_BESIDE_SHEET_SCHEMA,
    ],
}


@dataclass(frozen=True)
class _CircuitGroupsRead:
    groups: list[dict[str, Any]]
    observations: list[dict[str, Any]]


class _JobsActionError(Exception):
    """Call-level jobs error with a stable machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        stage: str,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.retryable = retryable


#: What a list page held to its cap says of the groups after it.
_LIST_PAGED = (
    "Read the next groups with "
    + call_to_continue("jobs", {"action": "list", "cursor": Unfilled("next_cursor")})
    + "."
)

#: How a caller gets a fresh list when a list cursor's stored answer is gone.
_LIST_AGAIN = 'Call jobs(action="list") again without cursor for a fresh list.'

#: Where a list answer's circuit groups are, as the presenter names a list.
_LIST_ROWS = "/items"


def _say_which_groups(
    reply: dict[str, Any],
    cut: Mapping[str, ListCut],
    stored: StoredAnswer | None,
    _paged: str | None,
) -> None:
    """The words a cut list reply carries: its page fields set from the cut,
    which groups it holds, and the call that reads on."""
    entry = cut.get(_LIST_ROWS)
    if entry is None:
        return
    reply["returned"] = entry.returned
    reply["truncated"] = entry.left_out
    reply["next_cursor"] = entry.next
    said = [
        f"Circuit groups {entry.offset + 1} to {entry.offset + entry.returned} of {entry.total}."
    ]
    if entry.next is not None:
        said.append(
            f"Read the next with {PAGE_CALL}"
            + (
                f"; the complete list is in {stored.path} under 'answer'."
                if stored is not None
                else "."
            )
        )
    hint = reply.get("hint")
    reply["hint"] = " ".join([*([hint] if isinstance(hint, str) and hint else []), *said])


def _without_control_tokens(value: Any) -> Any:
    """Recursively remove cancel authority from every jobs response channel."""
    if isinstance(value, dict):
        return {
            key: _without_control_tokens(item)
            for key, item in value.items()
            if key != "control_token"
        }
    if isinstance(value, list):
        return [_without_control_tokens(item) for item in value]
    return value


async def _resolve_jobs_target(args: _AddressedJobsInput, state: SessionState) -> ExperimentJob:
    job_id = args.job_id
    if args.request_id is not None:
        index = await asyncio.to_thread(
            experiment_store.load_request_index,
            args.request_id,
            state.working_dir,
        )
        if index is None:
            raise JobNotFoundError(
                f"No experiment job is indexed for request_id {args.request_id!r}"
            )
        raw_job_id = index.get("job_id")
        if not isinstance(raw_job_id, str):
            raise JobNotFoundError(
                f"The request index for {args.request_id!r} does not name a valid job"
            )
        if job_id is not None and job_id != raw_job_id:
            # Two selectors for two jobs: acting on either would be a guess.
            raise _JobsActionError(
                "selector_conflict",
                f"job_id {job_id!r} and request_id {args.request_id!r} name different "
                f"jobs (the request_id names {raw_job_id!r}); pass one of them.",
                stage="resolution",
            )
        job_id = raw_job_id
    assert job_id is not None
    return await services.resolve_job_async(job_id, state)


def _activity_timestamp(job: ExperimentJob) -> str:
    activity = job.completed_at or job.started_at
    return activity.isoformat()


def _collect_circuit_groups(
    state: SessionState,
    circuit: Path | None,
    own_experiments: dict[str, ExperimentJob],
) -> _CircuitGroupsRead:
    """Blocking join of the recent index with this store's experiment records.

    ``own_experiments`` is a registry snapshot taken on the event loop —
    this process's live jobs are counted from it, not from possibly-lagging
    disk records.

    The counters come from ``services.summarize_circuit_jobs``, shared with
    ``spice://recent``; :class:`~ltspice_mcp.lib.services.CircuitJobSummary`
    records where this listing and that resource deliberately differ — this
    one does not prune the index, resolves paths before matching, and prefers
    the live registry.
    """
    recent_entries = recent.load(prune_missing=False)
    recent_by_path: dict[str, str | None] = {}
    for entry in recent_entries:
        raw_path = entry.get("path")
        if not isinstance(raw_path, str):
            continue
        try:
            resolved = str(Path(raw_path).resolve())
        except OSError:
            resolved = raw_path
        recent_by_path[resolved] = (
            entry.get("last_touched") if isinstance(entry.get("last_touched"), str) else None
        )

    if circuit is not None:
        candidates = [(circuit, recent_by_path.get(str(circuit)))]
    else:
        candidates = []
        seen: set[str] = set()
        for entry in recent_entries:
            raw_path = entry.get("path")
            if not isinstance(raw_path, str):
                continue
            candidate = Path(raw_path)
            try:
                key = str(candidate.resolve())
            except OSError:
                key = raw_path
            if key in seen:
                continue
            seen.add(key)
            candidates.append((candidate, recent_by_path.get(key)))

    groups: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []
    for circuit_path, last_touched in candidates:
        experiment_jobs, pointer_observations, unreadable = (
            experiment_store.load_jobs_for_circuit(
                circuit_path,
                state.working_dir,
                prefer=own_experiments,
            )
        )
        try:
            resolved_circuit = circuit_path.resolve()
        except OSError:
            resolved_circuit = circuit_path
        experiment_jobs = [
            experiment
            for experiment in experiment_jobs
            if any(
                (source.path.resolve() if source.path.exists() else source.path)
                == resolved_circuit
                for source in experiment.sources
            )
        ]
        observations.extend(pointer_observations)
        summary = services.summarize_circuit_jobs(circuit_path, experiment_jobs)
        activities = [last_touched] if last_touched is not None else []
        activities.extend(_activity_timestamp(experiment) for experiment in experiment_jobs)
        newest_first = sorted(experiment_jobs, key=_activity_timestamp, reverse=True)
        groups.append(
            {
                "path": str(circuit_path),
                "exists": summary.exists,
                "last_activity": max(activities) if activities else None,
                "status_counts": summary.status_counts,
                "interrupted_job_ids": summary.interrupted_job_ids,
                "recent_jobs": [
                    {
                        "job_id": experiment.job_id,
                        "status": experiment.status,
                        "request_id": experiment.request_id,
                        **job_simulator(experiment, state).fields(),
                        "finished_at": (
                            experiment.completed_at.isoformat()
                            if experiment.completed_at is not None
                            else None
                        ),
                    }
                    for experiment in newest_first[:_RECENT_JOBS_CAP]
                ],
                "recent_jobs_total": summary.total_jobs,
                "unreadable_jobs": unreadable,
            }
        )
    return _CircuitGroupsRead(groups=groups, observations=observations)


def _merge_registry_observations(
    state: SessionState,
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    seen = {
        (item.get("code"), item.get("detail"))
        for item in state.job_registry.observations
        if isinstance(item, dict)
    }
    for observation in observations:
        key = (observation.get("code"), observation.get("detail"))
        if key not in seen:
            state.job_registry.observations.append(observation)
            seen.add(key)
    return [dict(item) for item in state.job_registry.observations if isinstance(item, dict)]


_FOREIGN_CANCEL_ACK_WAIT_S = 10.0


async def _await_foreign_experiment_cancellation(
    job: ExperimentJob,
    state: SessionState,
) -> ExperimentJob:
    """Poll briefly for the owner to act on the durable cancellation barrier.

    The barrier itself is the contract's acknowledgement (no further case
    enters submission); this bounded wait only improves the receipt detail.
    On expiry the latest snapshot is returned — its non-terminal statuses
    are the honest answer.
    """
    current = job
    deadline = asyncio.get_running_loop().time() + _FOREIGN_CANCEL_ACK_WAIT_S
    while current.status not in TERMINAL_STATUSES:
        if asyncio.get_running_loop().time() >= deadline:
            break
        await asyncio.sleep(experiment_store.FOREIGN_RECORD_POLL_S)
        current = await state.job_registry.refresh_foreign_job_async(current)
    return current


async def _place_case_beside_sheet(
    job: ExperimentJob, case_id: str | None, state: SessionState
) -> dict[str, Any]:
    """Copy one finished case's results beside the circuit it ran, by the one
    checked placement (``sheet_results.place_checked``).

    Refused where they could not stand as the circuit's own
    (``sheet_results.check_case`` and ``check_placement`` say which), including
    while the job's runs have not all ended (``job_not_terminal``), which a
    wait on them ends.
    """
    case = _case_to_place(job, case_id)
    try:
        check_case(job, case)
    except NotPlaced as exc:
        raise _JobsActionError(
            exc.code,
            str(exc),
            stage="resolution",
            retryable=exc.code == "job_not_terminal",
        ) from None
    sheet = await asyncio.to_thread(safe_path, str(case.circuit_path), state)
    try:
        placement = await place_checked(job, case, sheet)
    except NotPlaced as exc:
        raise _JobsActionError(exc.code, str(exc), stage="resolution") from None
    return {
        "case_id": case.case_id,
        "sheet": str(sheet),
        "files": placement.files,
        "assignments": dict(case.assignments),
        "not_checked": placement.not_checked,
        "left_in_place": placement.left_in_place,
    }


def _case_to_place(job: ExperimentJob, case_id: str | None) -> ExperimentCase:
    """The case ``case_id`` names, or the job's only case when it names none."""
    if case_id is None:
        if len(job.cases) == 1:
            return job.cases[0]
        listed = ", ".join(case.case_id for case in job.cases[:5])
        more = ", ..." if len(job.cases) > 5 else ""
        raise _JobsActionError(
            "case_id_required",
            f"Job {job.job_id} ran {len(job.cases)} cases; name one with case_id "
            f"({listed}{more}).",
            stage="resolution",
        )
    case = next((case for case in job.cases if case.case_id == case_id), None)
    if case is None:
        raise _JobsActionError(
            "case_not_found",
            f"Experiment job {job.job_id!r} has no case matching case_id={case_id!r}",
            stage="resolution",
        )
    return case


def _placed_hint(placed: dict[str, Any]) -> str:
    """What the caller needs to know after results are placed beside a circuit."""
    circuit = Path(placed["sheet"])
    if is_asc(circuit):
        hint = (
            f"LTspice opens {circuit.name}'s results from beside it; a click on a "
            "net in the sheet plots it once they are opened from the sheet. LTspice reads "
            "results only when it opens them, so a plot of the earlier ones already open "
            "shows them until it is opened again; plot_waveform(in_ltspice=true) reopens it."
        )
    else:
        hint = (
            f"The results are beside {circuit.name}, under its name, "
            f"{where_placed(circuit)}; not_checked says what was not checked."
        )
    if placed["not_checked"] and is_asc(circuit):
        hint += " not_checked says what was not checked."
    if placed["assignments"]:
        hint += (
            " This case ran with values its variations set, which the circuit does not "
            "show: see assignments."
        )
    return hint


async def _cancel_jobs_target(
    job: ExperimentJob,
    args: JobsCancelInput,
    state: SessionState,
) -> list[dict[str, Any]]:
    if job.status in TERMINAL_STATUSES:
        return []

    # Whether this session runs the job is the registry's answer, never the
    # record's pid: a dead server's record can carry this process's pid.
    owned = state.job_registry.owns(job)
    if not experiment_store.control_authorized(job, args.control_token, owned=owned):
        raise _JobsActionError(
            "cancel_not_authorized",
            (
                f"Cancellation is not authorized for experiment job {job.job_id}; "
                "use the control token returned by its original submission or replay"
            ),
            stage="authorization",
        )
    runner = state.runners.get_experiment_runner_for(job)
    if runner is None:
        if owned:
            raise _JobsActionError(
                "cancel_unavailable",
                (
                    f"Experiment job {job.job_id} belongs to this session, but its "
                    "coordinator is no longer live; cancellation was not acknowledged"
                ),
                stage="cancellation",
                retryable=True,
            )
        # One transition, one acknowledgement — the rule the coordinator keeps
        # for a job it owns, through the ledger of cases a cancel has already
        # claimed. There is no coordinator here, so the durable marker is what
        # says an earlier cancel already reported these cases stopping.
        already_claimed = await asyncio.to_thread(
            experiment_store.cancellation_requested, job.job_id, state.working_dir
        )
        prior = (
            {}
            if already_claimed
            else {
                case.case_id: (case, case.status)
                for case in job.cases
                if case.status not in TERMINAL_CASE_STATUSES
            }
        )
        token = args.control_token
        if token is None:
            raise _JobsActionError(
                "cancel_not_authorized",
                f"Job {job.job_id} is owned by another live process; cancelling it "
                "requires the control_token from its submission receipt",
                stage="cancellation",
            )
        persisted = await asyncio.to_thread(
            experiment_store.request_cancellation,
            job.job_id,
            state.working_dir,
            token,
        )
        if persisted is None:
            raise JobNotFoundError(f"Job not found: {job.job_id}")
        finished = await _await_foreign_experiment_cancellation(job, state)
        final_by_case = {case.case_id: case.status for case in finished.cases}
        return [
            cancel_receipt_row(case, prior_status, final_by_case.get(case_id, "cancelled"))
            for case_id, (case, prior_status) in prior.items()
        ]
    return await runner.cancel(job, control_token=args.control_token)


def _jobs_error_payload(evaluation: JobsEvaluation) -> dict[str, Any]:
    """The failed-call envelope for whichever action was asked for."""
    error = evaluation.error
    assert error is not None
    args = evaluation.args
    addressed = args if isinstance(args, _AddressedJobsInput) else None
    common: dict[str, Any] = {
        "action": args.action,
        # The call failed to deliver its result even if a resume already committed.
        "outcome": outcome_of(error, delivered=False),
        "observations": [],
        "warnings": [],
        "failures": [],
        "hint": error.hint,
        "error": {
            "code": error.code,
            "message": error.message,
            "stage": error.stage,
            "retryable": error.retryable,
            "commit_state": error.commit_state,
        },
    }
    if isinstance(args, (JobsStatusInput, JobsWaitInput, JobsResumeInput)):
        common.update(
            {
                "job_id": args.job_id,
                "request_id": None if isinstance(args, JobsResumeInput) else args.request_id,
                "job_type": "unknown",
                "status": "unknown",
                "analysis_status": "not_requested",
                "dialect": None,
                "source": [],
                "completeness": Completeness(),
                "lint": [],
                "runs": unpaged([]),
                "artifacts": [],
            }
        )
        if isinstance(args, JobsWaitInput):
            common["timed_out"] = False
        if isinstance(args, JobsResumeInput):
            common.update(
                job_id=evaluation.job_id or args.job_id,
                request_id=evaluation.request_id,
                job_type="experiment" if evaluation.job_id is not None else "unknown",
                status=evaluation.status or "unknown",
                resumed=evaluation.resumed,
                replayed=evaluation.replayed,
                resume_request_id=args.resume_request_id,
                addressed_parent_job_id=args.job_id,
                head_job_id=evaluation.head_job_id,
            )
            if evaluation.snapshot is not None:
                snapshot = evaluation.snapshot
                common.update(
                    job_id=snapshot.job_id,
                    request_id=snapshot.request_id,
                    job_type="experiment",
                    status=snapshot.status,
                    analysis_status=snapshot.analysis_status,
                    dialect=snapshot.dialect,
                    completeness=snapshot.completeness,
                    **snapshot.simulator.fields(),
                )
                if snapshot.lineage is not None:
                    common["lineage"] = dict(snapshot.lineage)
            if evaluation.resumed and evaluation.control_token is not None:
                common["control_token"] = evaluation.control_token
        return finalize_receipt(common)
    common.update(unpaged([]))
    if addressed is not None:
        common.update(
            {
                "job_id": addressed.job_id,
                "request_id": addressed.request_id,
                "status": "unknown",
            }
        )
    if isinstance(args, JobsRunsInput):
        common["dialect"] = None
    if isinstance(args, JobsPlaceBesideSheetInput):
        for key in ("items", "total", "returned", "truncated", "next_cursor"):
            common.pop(key)
        common.update(case_id=args.case_id or "", sheet="", files=[], assignments={})
    return common


def _jobs_error_details(exc: Exception) -> tuple[str, str, bool]:
    if isinstance(exc, _JobsActionError):
        return exc.code, exc.stage, exc.retryable
    if isinstance(exc, InvalidCursorError):
        return exc.code, "pagination", False
    if isinstance(exc, JobNotFoundError):
        return exc.code, "resolution", False
    if isinstance(exc, JobRecordUnreadableError):
        return exc.code, "resolution", exc.transient
    if isinstance(exc, PathSecurityError):
        return exc.code, "resolution", False
    if isinstance(exc, ExperimentCancellationError):
        return exc.code, "cancellation", False
    if isinstance(exc, RecoveryError):
        return exc.code, "recovery", False
    if isinstance(exc, (IdempotencyConflictError, SubmissionCommitted, RequestGateBusy)):
        return exc.code, "recovery", not isinstance(exc, IdempotencyConflictError)
    if isinstance(exc, PermissionError):
        return "cancel_not_authorized", "authorization", False
    if isinstance(exc, LTSpiceMCPError):
        return "jobs_failed", "execution", False
    if isinstance(exc, (OSError, ValueError)):
        return "jobs_failed", "execution", True
    return "jobs_failed", "execution", False


@dataclass(frozen=True)
class _JobsError:
    """A jobs action that did not complete, as the envelope will report it."""

    code: str
    message: str
    stage: str
    retryable: bool
    hint: str
    """The envelope's hint: the message, with the remedy after it where one is known."""
    commit_state: Literal["not_started", "committed", "unknown"] = "not_started"


@dataclass(frozen=True)
class JobsEvaluation:
    """One jobs action, executed and detached from the registry.

    Every jobs response is rendered from one of these and nothing else. The MCP
    page and the Python API's complete dict are two presentations of the SAME
    read, which is what keeps MCP and the Python API from disagreeing: reading the job
    again to render a second time would let a transition land between the reads
    and report two different jobs in one answer.
    """

    args: JobsInput
    snapshot: ReceiptSnapshot | None = None
    timed_out: bool | None = None
    kill_receipts: tuple[dict[str, Any], ...] = ()
    job_id: str | None = None
    request_id: str | None = None
    status: str | None = None
    groups: tuple[dict[str, Any], ...] = ()
    observations: tuple[dict[str, Any], ...] = ()
    circuit: Path | None = None
    error: _JobsError | None = None
    # An argument held to its cap, said so in the response's warnings.
    warnings: tuple[str, ...] = ()
    resumed: bool = False
    replayed: bool = False
    control_token: str | None = None
    head_job_id: str | None = None
    placed: dict[str, Any] | None = None

    @property
    def is_error(self) -> bool:
        return self.error is not None


async def evaluate_jobs(args: JobsInput, state: SessionState) -> JobsEvaluation:
    """Execute one jobs action, reading the job exactly once.

    Returns facts only: no page, no hint, no budget. A failure is returned as
    an evaluation carrying its error rather than raised, so MCP and the Python API report
    it through the same envelope.
    """
    try:
        if isinstance(args, JobsResumeInput):
            from ltspice_mcp.lib.experiment_resume import resume_experiment

            wait_s, note = held_to_cap(
                "wait_s", args.wait_s, experiments.SUBMISSION_DWELL_CAP_S, "s"
            )
            receipt = await asyncio.shield(
                resume_experiment(
                    state,
                    job_id=args.job_id,
                    resume_request_id=args.resume_request_id,
                    control_token=args.control_token,
                    case_ids=args.case_ids,
                    retry_failed=args.retry_failed,
                    retry_cancelled=args.retry_cancelled,
                    analysis_callback=attached_analysis_callback(state),
                )
            )
            evaluation = JobsEvaluation(
                args=args,
                job_id=receipt.job.job_id,
                request_id=receipt.job.request_id,
                status=receipt.job.status,
                resumed=receipt.resumed,
                replayed=receipt.replayed,
                control_token=receipt.control_token if receipt.resumed else None,
                head_job_id=receipt.job.job_id if receipt.resumed else None,
                warnings=() if note is None else (note,),
            )
            try:
                job = receipt.job
                head_job_id = job.job_id if receipt.resumed else await _recovery_head(job, state)
                evaluation = replace(evaluation, head_job_id=head_job_id)
                if wait_s > 0:
                    job, _ = await state.job_registry.wait(job, wait_s)
                snapshot = await snapshot_receipt_live(job, state)
            except Exception as exc:
                return failed_jobs_evaluation(
                    args, SubmissionCommitted(args.resume_request_id, exc), state, prior=evaluation
                )
            return replace(
                evaluation,
                snapshot=snapshot,
                job_id=snapshot.job_id,
                request_id=snapshot.request_id,
                status=snapshot.status,
            )
        if isinstance(args, JobsListInput):
            circuit = (
                await asyncio.to_thread(safe_path, args.circuit, state)
                if args.circuit is not None
                else None
            )
            own_experiments = dict(state.all_jobs)
            loaded = await asyncio.to_thread(
                _collect_circuit_groups, state, circuit, own_experiments
            )
            return JobsEvaluation(
                args=args,
                groups=tuple(loaded.groups),
                observations=tuple(_merge_registry_observations(state, loaded.observations)),
                circuit=circuit,
            )

        # Every action but 'list' addresses one job, so the union has no other
        # member left here.
        assert isinstance(args, _AddressedJobsInput)
        job = await _resolve_jobs_target(args, state)
        request_id = job.request_id

        if isinstance(args, JobsPlaceBesideSheetInput):
            return JobsEvaluation(
                args=args,
                job_id=job.job_id,
                request_id=request_id,
                status=job.status,
                placed=await _place_case_beside_sheet(job, args.case_id, state),
            )

        if isinstance(args, JobsCancelInput):
            receipts = await _cancel_jobs_target(job, args, state)
            # Re-read after the cancel: the registry entry is what carries the
            # status the receipt reports.
            cancelled = state.all_jobs.get(job.job_id, job)
            return JobsEvaluation(
                args=args,
                kill_receipts=tuple(receipts),
                job_id=cancelled.job_id,
                request_id=request_id,
                status=cancelled.status,
            )

        timed_out: bool | None = None
        held: tuple[str, ...] = ()
        if isinstance(args, JobsWaitInput):
            timeout_s, note = held_to_cap(
                "timeout_s", args.timeout_s, experiments.JOBS_WAIT_CAP_S, "s"
            )
            held = () if note is None else (f"{note} Wait again to keep waiting.",)
            cannot_end = state.job_registry.wait_cannot_end(job, args.wait_for)
            job, timed_out = await state.job_registry.wait(job, timeout_s, wait_for=args.wait_for)
            if cannot_end:
                held = (
                    *held,
                    f"Nothing in this session runs job {job.job_id!r} and job records are "
                    "not kept ([state] persist_jobs = false), so no wait here can see it "
                    "change: the wait returned at once.",
                )
        if isinstance(args, JobsRunsInput):
            return _runs_evaluation(args, job, state)
        snapshot = await snapshot_receipt_live(job, state)
        return JobsEvaluation(
            args=args,
            snapshot=snapshot,
            timed_out=timed_out,
            job_id=snapshot.job_id,
            request_id=snapshot.request_id,
            status=snapshot.status,
            warnings=held,
        )
    except Exception as exc:
        return failed_jobs_evaluation(args, exc, state)


async def _recovery_head(job: ExperimentJob, state: SessionState) -> str:
    """Read the current head for a no-op whose parent may no longer be head."""
    from ltspice_mcp.lib.recovery_journal import load_journal
    from ltspice_mcp.lib.store import Store

    assert job.recovery is not None
    journal = await asyncio.to_thread(
        load_journal, Store(state.working_dir), job.recovery.root_request_id
    )
    if journal is None:
        raise RecoveryError("recovery_journal_missing", "The recovery lineage journal is missing")
    return journal.head_job_id


def failed_jobs_evaluation(
    args: JobsInput,
    exc: Exception,
    state: SessionState | None,
    *,
    prior: JobsEvaluation | None = None,
) -> JobsEvaluation:
    """Carry one failure as an evaluation, classified for the error envelope."""
    if prior is None and isinstance(exc, SubmissionCommitted) and exc.receipt is not None:
        receipt = exc.receipt
        prior = JobsEvaluation(
            args=args,
            job_id=receipt.job.job_id,
            request_id=receipt.job.request_id,
            status=receipt.job.status,
            resumed=True,
            replayed=receipt.replayed,
            control_token=receipt.control_token,
            head_job_id=receipt.job.job_id,
        )
    code, stage, retryable = _jobs_error_details(exc)
    error = _JobsError(
        code=code,
        message=str(exc),
        stage=stage,
        retryable=retryable,
        # The message, then the recovery step every surface gives this kind of
        # failure, as run_experiments' refusals say it.
        hint=failure_text(exc, state),
        commit_state=(
            "committed"
            if isinstance(exc, SubmissionCommitted)
            else "unknown"
            if isinstance(exc, RequestGateBusy)
            else "not_started"
        ),
    )
    return (
        replace(prior, error=error)
        if prior is not None
        else JobsEvaluation(args=args, error=error)
    )


def render_jobs_data(
    evaluation: JobsEvaluation,
    *,
    served: Collection[str] | None = None,
) -> dict[str, Any]:
    """One evaluation's complete answer: every group, every run row, every
    receipt. MCP presents it through the presenter (:func:`handle_jobs`); the
    Python API returns it as it is.

    ``served`` is the MCP session's tools, which an attached analysis's
    failures name as where their snippet runs; None gives the attached
    analysis as the Python API does, with every failure.
    """
    args = evaluation.args
    if evaluation.error is not None:
        data = _jobs_error_payload(evaluation)
        if not isinstance(args, JobsResumeInput):
            data = _without_control_tokens(data)
        return data

    if isinstance(args, JobsListInput):
        page = unpaged(list(evaluation.groups))
        # A listing has no per-item failure channel to fill: every group it
        # found is reported, and a short page is a cursor, not a shortfall.
        list_failures: list[Any] = []
        data = {
            "action": "list",
            "outcome": outcome_of(list_failures),
            **page,
            "observations": list(evaluation.observations),
            "warnings": list(evaluation.warnings),
            "failures": list_failures,
            "hint": (
                (
                    "Recent circuit groups are ordered by the recent-circuits index."
                    if evaluation.circuit is None
                    else f"Persisted job summary for {evaluation.circuit}."
                )
                + " Each group's recent_jobs names the job_ids to address with "
                "jobs(status) or analyze_results; recent_jobs_total says how "
                "many were left out."
            ),
        }
        return _without_control_tokens(data)

    if isinstance(args, JobsCancelInput):
        receipts = list(evaluation.kill_receipts)
        # An acknowledged cancellation is the whole result; a job that was
        # already terminal needed none, which is not a shortfall either.
        cancel_failures: list[Any] = []
        data = {
            "action": "cancel",
            "outcome": outcome_of(cancel_failures),
            "job_id": evaluation.job_id,
            "request_id": evaluation.request_id,
            "status": evaluation.status,
            **unpaged(receipts),
            "observations": [],
            "warnings": [],
            "failures": cancel_failures,
            "hint": (
                f"Job {evaluation.job_id} was already terminal; no cancellation was needed."
                if not receipts
                else (
                    f"Cancellation of job {evaluation.job_id} is acknowledged; no "
                    "further case can enter submission."
                )
            ),
        }
        return _without_control_tokens(data)

    if isinstance(args, JobsPlaceBesideSheetInput):
        assert evaluation.placed is not None
        placed = evaluation.placed
        place_failures: list[Any] = []
        data = {
            "action": "place_beside_sheet",
            "outcome": outcome_of(place_failures),
            "job_id": evaluation.job_id,
            "request_id": evaluation.request_id,
            "status": evaluation.status,
            **placed,
            "observations": [],
            "warnings": [],
            "failures": place_failures,
            "hint": _placed_hint(placed),
        }
        return data

    snapshot = evaluation.snapshot
    assert snapshot is not None  # every remaining action snapshots its job

    if isinstance(args, JobsRunsInput):
        data = render_runs_envelope(snapshot, run_fields=args.run_fields)
        return _without_control_tokens(data)

    action: Literal["status", "wait"] = "wait" if isinstance(args, JobsWaitInput) else "status"
    data = render_jobs_receipt_snapshot(
        action,
        snapshot,
        timed_out=None if isinstance(args, JobsResumeInput) else evaluation.timed_out,
        analysis_served=served,
    )
    if evaluation.warnings:
        data["warnings"] = [*evaluation.warnings, *data.get("warnings", [])]

    if isinstance(args, JobsResumeInput):
        data.update(
            action="resume",
            resumed=evaluation.resumed,
            replayed=evaluation.replayed,
            resume_request_id=args.resume_request_id,
            addressed_parent_job_id=args.job_id,
            head_job_id=evaluation.head_job_id,
        )
        if evaluation.resumed:
            if evaluation.control_token is not None:
                data["control_token"] = evaluation.control_token
        else:
            data["hint"] = (
                "No eligible cases remain; use analyze_results over this job_id "
                "to retry or change analysis. " + data["hint"]
            )
        return data
    return _without_control_tokens(data)


def complete_jobs_data(evaluation: JobsEvaluation) -> dict[str, Any]:
    """The whole result of one evaluation: every run, group and receipt."""
    try:
        return render_jobs_data(evaluation)
    except Exception as exc:
        if not isinstance(evaluation.args, JobsResumeInput) or evaluation.error is not None:
            raise
        failed = failed_jobs_evaluation(
            evaluation.args,
            SubmissionCommitted(evaluation.args.resume_request_id, exc),
            None,
            prior=evaluation,
        )
        return render_jobs_data(failed)


@registry.tool(
    name="jobs",
    title="Simulation Jobs",
    description=(
        "Check on, wait for, or stop a run you started, by job_id or the "
        "request_id it was submitted under. 'wait' blocks server-side until the "
        "job finishes — prefer it to polling 'status' in a loop; 'status' snapshots "
        "it now; 'cancel' stops it (owner process, or the receipt's control_token); "
        "'runs' pages the full per-run records, artifact paths included; 'list' "
        "with no circuit is the recently-touched-circuits view for picking up "
        "work from an earlier session."
        " 'resume' creates a child of a terminal recoverable head, preserving "
        "produced cases; use a new resume_request_id for each retry. "
        "'place_beside_sheet' copies a case's results beside the sheet or netlist it "
        "ran. " + jobs_fields_by_action()
    ),
    input_model=JobsInput,
    annotations=REPEATABLE_CHANGE_ANNOTATIONS,
    output_schema=JOBS_OUTPUT_SCHEMA,
)
async def handle_jobs(args: JobsInput, state: SessionState) -> types.CallToolResult:
    """Execute one jobs control-plane action with an action-discriminated response.

    Every reply that can be long goes through the presenter: a receipt's run
    rows and a runs page are cut as rows and read back from the job's record,
    and a list is stored and cut as groups. A cursor is opened before any job
    is read, so a bad one is refused first.
    """
    try:
        if isinstance(args, JobsListInput) and args.cursor is not None:
            reply = await _list_page(args, state)
            return format_response(reply)
        runs_from = (
            await _runs_cursor(args, state)
            if isinstance(args, JobsRunsInput) and args.cursor is not None
            else None
        )
    except InvalidCursorError as exc:
        return _failed_reply(failed_jobs_evaluation(args, exc, state))
    evaluation = await evaluate_jobs(args, state)
    if evaluation.error is not None:
        return _failed_reply(evaluation)
    try:
        reply = await _present_jobs(args, evaluation, runs_from, state)
    except Exception as exc:
        # Presentation failed over an action that already happened — a
        # cancel among them. Report it through this tool's own envelope
        # rather than letting it out as a protocol error carrying no
        # structuredContent at all.
        if isinstance(args, JobsResumeInput):
            exc = SubmissionCommitted(args.resume_request_id, exc)
        return _failed_reply(
            failed_jobs_evaluation(
                args, exc, state, prior=evaluation if isinstance(args, JobsResumeInput) else None
            )
        )
    return format_response(reply)


async def _present_jobs(
    args: JobsInput,
    evaluation: JobsEvaluation,
    runs_from: RecordPage | None,
    state: SessionState,
) -> dict[str, Any]:
    """The reply to send for one evaluation that did not fail."""
    budget = resolve_response_budget(args.budget, state)
    if isinstance(args, JobsListInput):
        # A page size is an MCP control; the Python API returns every group,
        # so only this page says it was held.
        page_limit, held = held_to_cap("limit", args.limit, JOBS_PAGE_LIMIT)
        if held is not None:
            evaluation = replace(
                evaluation,
                warnings=(f"{held} {_LIST_PAGED}", *evaluation.warnings),
            )
        return await presented(
            render_jobs_data(evaluation),
            tool="jobs",
            schema=JOBS_OUTPUT_SCHEMA,
            snapshot={"action": "list", "circuit": str(evaluation.circuit or "")},
            state=state,
            annotate=_say_which_groups,
            target=budget.tokens,
            caps={_LIST_ROWS: page_limit},
            over=say_over_target,
        )
    if isinstance(args, JobsRunsInput):
        if runs_from is not None:
            page = await _rows_of_cursor(args, evaluation, runs_from, state, budget.tokens)
        else:
            page = await _run_rows(evaluation, None, budget.tokens)
        return await present_pages([page], target=budget.tokens, over=say_over_target)
    if isinstance(args, (JobsStatusInput, JobsWaitInput, JobsResumeInput)):
        served = frozenset(state.tool_dispatch)
        return await present_job_answer(
            lambda: render_jobs_data(evaluation, served=served),
            receipt_parts(snapshot=evaluation.snapshot),
            tool="jobs",
            schema=JOBS_OUTPUT_SCHEMA,
            budget=budget,
            state=state,
            delivery=(
                "status"
                if isinstance(args, JobsStatusInput)
                else "wait"
                if isinstance(args, JobsWaitInput)
                # A replayed resume recovers a reply the caller lost: in full.
                else "replay"
                if evaluation.replayed
                else "resume"
            ),
        )
    # A cancel's receipts and a placement's files are the acknowledgement
    # itself, not a page over a larger set: sent whole.
    return render_jobs_data(evaluation)


def _failed_reply(evaluation: JobsEvaluation) -> types.CallToolResult:
    """A failed call, rendered once and sent whole: its envelope is already
    the irreducible floor."""
    result = format_response(render_jobs_data(evaluation))
    result.is_error = evaluation.is_error
    return result


async def _list_page(args: JobsListInput, state: SessionState) -> dict[str, Any]:
    """The next groups of a stored list answer: nothing is listed again."""
    assert args.cursor is not None
    target = resolve_response_budget(args.budget, state).tokens
    # The call's limit holds its page.
    page_limit = held_to_cap("limit", args.limit, JOBS_PAGE_LIMIT)[0]
    found = await read_page(args.cursor, state, target=target, cap=page_limit)
    page = page_answer(found, args.cursor, tool="jobs")
    assert isinstance(page.page, presenter.PageOf)
    if page.page.stored.answer.get("action") != "list" or page.page.pointer != _LIST_ROWS:
        raise InvalidCursorError(
            f"{args.cursor[:40]!r} is not a cursor jobs(action='list') returned: pass a "
            "cut entry's next unchanged."
        )
    return await present_pages([page], target=target, over=say_over_target)


async def _runs_cursor(args: JobsRunsInput, state: SessionState) -> RecordPage:
    """The run-rows record a ``runs`` cursor reads on from, with its page."""
    assert args.cursor is not None
    found = await read_page(
        args.cursor, state, target=resolve_response_budget(args.budget, state).tokens
    )
    return record_page_of(found, args.cursor, kind=JOB_RUNS)


async def _rows_of_cursor(
    args: JobsRunsInput,
    evaluation: JobsEvaluation,
    runs_from: RecordPage,
    state: SessionState,
    target: int | None,
) -> Answer:
    """The page the old ``cursor`` argument of ``jobs(action="runs")`` reads:
    its own checks, then the rows of the job the call already read
    (:func:`_run_rows`, as the page call reads them). The call names the job,
    which must be the cursor's, and its ``run_fields`` decide which fields
    each row keeps, over those the cursor carries."""
    assert evaluation.snapshot is not None
    job_id = evaluation.snapshot.job_id
    at = runs_from.at
    if at.record.key != job_id:
        raise InvalidCursorError(
            f"This cursor reads the run rows of job {at.record.key!r}, not {job_id!r}: pass "
            f"it with job_id={at.record.key!r}."
        )
    record = run_rows_record(job_id, args.run_fields)
    return await _run_rows(evaluation, replace(at, record=record, carried=True), target)


async def _read_run_rows(at: RecordAt, state: SessionState, target: int | None) -> Answer:
    """The page a run-rows cursor names, from the cursor alone: the job it
    names, read now, with the fields the cursor carries. The record reader of
    ``job_runs``; the page it gives is :func:`_run_rows`', as for the
    ``cursor`` argument of ``jobs(action="runs")``."""
    fields = at.record.fields
    args = JobsRunsInput(
        action="runs", job_id=at.record.key, run_fields=None if fields is None else list(fields)
    )
    evaluation = _runs_evaluation(args, await _resolve_jobs_target(args, state), state)
    return await _run_rows(evaluation, at, target)


def _runs_evaluation(args: JobsRunsInput, job: Any, state: SessionState) -> JobsEvaluation:
    """A job read for its run rows: its record as it stands. A runs page
    carries no observations, so it skips the progress reads."""
    snapshot = snapshot_receipt(job, state)
    return JobsEvaluation(
        args=args,
        snapshot=snapshot,
        job_id=snapshot.job_id,
        request_id=snapshot.request_id,
        status=snapshot.status,
    )


async def _run_rows(
    evaluation: JobsEvaluation, at: RecordAt | None, target: int | None
) -> Answer:
    """One page of a job's run rows, read from its record now, from the
    cursor's offset (none: from the first row), each row keeping the fields
    of the evaluation's ``run_fields``: the one answer to which rows a
    run-rows cursor gives."""
    assert evaluation.snapshot is not None
    assert isinstance(evaluation.args, JobsRunsInput)
    run_fields = evaluation.args.run_fields
    job_id = evaluation.snapshot.job_id
    data = render_jobs_data(evaluation)
    offset = 0 if at is None else at.offset
    if offset and offset >= data["total"]:
        raise InvalidCursorError(
            f"This cursor starts at run row {offset + 1}, and job {job_id} has "
            f"{data['total']}: pass a cut entry's next unchanged."
        )
    # The facts of every row are read off the loop: a job can hold many rows.
    annotate, apart = await asyncio.to_thread(
        say_which_rows,
        evaluation.snapshot,
        run_fields,
        offset,
        carried=at is None or at.carried,
    )
    return Answer(
        "",
        JOBS_OUTPUT_SCHEMA,
        "jobs",
        {},
        annotate,
        {RUNS_PAGE_ROWS: run_rows_record(job_id, run_fields)},
        None,
        apart,
        page=RecordRead(reply_payload(data), RUNS_PAGE_ROWS, offset, _rows_cap(target)),
    )


def _rows_cap(target: int | None) -> int | None:
    """The most rows a page from a job's record holds: none past the target
    when there is one, :data:`ROWS_WITHOUT_TARGET` over MCP when there is none."""
    return ROWS_WITHOUT_TARGET if target is None and not in_automatic_door() else None


async def _read_circuit_findings(
    at: RecordAt, state: SessionState, target: int | None
) -> Answer:
    """The page a circuit-findings cursor names: the findings of the job's
    circuits as its record holds them, from the cursor's offset. The record
    reader of ``job_checks``."""
    args = JobsRunsInput(action="runs", job_id=at.record.key)
    snapshot = _runs_evaluation(args, await _resolve_jobs_target(args, state), state).snapshot
    assert snapshot is not None
    findings = list((snapshot.circuit_checks or {}).get("findings") or ())
    if at.offset >= len(findings):
        raise InvalidCursorError(
            f"This cursor starts at circuit-check finding {at.offset + 1}, and job "
            f"{snapshot.job_id} has {len(findings)}: pass a cut entry's next unchanged."
        )
    annotate, apart = say_which_findings(findings, snapshot.job_id)
    # The job's status as a status reply states it, and its findings: none of
    # the rest of that reply, which the page call is not asked for.
    data = {
        "action": "status",
        "outcome": snapshot.outcome,
        "job_id": snapshot.job_id,
        "request_id": snapshot.request_id,
        "job_type": "experiment",
        "status": snapshot.status,
        "analysis_status": snapshot.analysis_status,
        "completeness": snapshot.completeness,
        # Counted, not listed: the page is of the findings.
        "runs": {
            "total": len(snapshot.runs_by_key),
            "returned": 0,
            "hint": (
                call_to_continue("jobs", {"action": "runs", "job_id": snapshot.job_id})
                + " reads the run rows."
            ),
        },
        "circuit_checks": {"findings": findings},
    }
    finalize_receipt(data)
    return Answer(
        "",
        JOBS_OUTPUT_SCHEMA,
        "jobs",
        {},
        annotate,
        {CHECK_ROWS: checks_record(snapshot.job_id)},
        None,
        apart,
        page=RecordRead(reply_payload(data), CHECK_ROWS, at.offset, _rows_cap(target)),
    )


register_page_reader(
    "jobs",
    schema=JOBS_OUTPUT_SCHEMA,
    gone=_LIST_AGAIN,
    # A list answer is read from the server's own job records: no file of the
    # caller's is stamped, so a page has no source to check and no call to
    # name for a changed one.
    again=lambda stored: None,
    annotate=lambda stored: (_say_which_groups, None),
    # A list page read with no ``limit`` holds what a call with no ``limit`` holds.
    caps=lambda stored, target: {_LIST_ROWS: JOBS_PAGE_LIMIT},
    sources=lambda stored: SourceCheck(),
)
register_record_reader(JOB_RUNS, tool="jobs", page=_read_run_rows)
register_record_reader(JOB_CHECKS, tool="jobs", page=_read_circuit_findings)
