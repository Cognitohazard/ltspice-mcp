"""Consolidated jobs control-plane contracts."""

from __future__ import annotations

import asyncio
import copy
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import get_args
from unittest.mock import AsyncMock

import jsonschema
import pytest
from pydantic import ValidationError

from ltspice_mcp.errors import compact_validation_error
from ltspice_mcp.lib import analysis_snapshot, experiment_store, now, recent, store
from ltspice_mcp.lib.continuation import PAGE_CALL
from ltspice_mcp.lib.experiment_runner import ExperimentRunRequest, cancel_receipt_row
from ltspice_mcp.lib.experiment_types import (
    AnalysisStage,
    Completeness,
    ExperimentCase,
    ExperimentCaseStatus,
    ExperimentJob,
    ManifestEntry,
    SourceRecord,
)
from ltspice_mcp.lib.job_lifecycle import WaitFor
from ltspice_mcp.lib.native_records import NativeCaseRecord
from ltspice_mcp.lib.presenter import record_cursor
from ltspice_mcp.lib.projection import keep_plan, project_row
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import experiments as experiments_module
from ltspice_mcp.tools import get_tools
from ltspice_mcp.tools import jobs as jobs_module
from ltspice_mcp.tools._base import as_sent
from ltspice_mcp.tools._schema import build_input_schema
from ltspice_mcp.tools.experiments import (
    JOBS_WAIT_CAP_S,
    RunExperimentsInput,
    handle_run_experiments,
)
from ltspice_mcp.tools.jobs import (
    _RECENT_JOBS_CAP,
    JOBS_ACTIONS,
    JOBS_OUTPUT_SCHEMA,
    JobsInput,
    handle_jobs,
)
from ltspice_mcp.tools.receipts import (
    JOBS_PAGE_LIMIT,
    RUN_EXPERIMENTS_OUTPUT_SCHEMA,
    progress_from_completeness,
    project_receipt_runs,
    render_receipt_snapshot,
    run_rows_record,
    snapshot_receipt,
)
from tests.conftest import (
    LIVENESS_S,
    await_until,
    fake_simulator,
    job_done,
    ngspice_binary_raw,
    read_page_entry,
    staged_decks,
)
from tests.test_native_records import _record


class MockSimulator:
    """Simulator identity for coordinator-only tests."""


# Positive so the stored record round-trips it (pid_of drops pid <= 0);
# liveness is monkeypatched per test.
_FOREIGN_PID = 999_999_999


def _circuit(work_dir: Path, name: str = "deck.cir") -> Path:
    path = work_dir / name
    path.write_text("V1 in 0 1\nR1 in 0 1k\n.op\n.end\n")
    return path


def _experiment(
    work_dir: Path,
    circuit: Path,
    *,
    job_id: str = "exp_jobs_0001",
    request_id: str = "jobs-request",
    count: int = 1,
    status: str = "queued",
    case_status: str = "queued",
) -> ExperimentJob:
    cases = [
        ExperimentCase(
            case_id=f"case_{index:04d}",
            run_index=index,
            circuit=circuit.stem,
            circuit_path=circuit,
            staged_deck=circuit,
            deck_sha256=f"sha-{index}",
            assignments={"R1": f"{index + 1}k"},
            status=case_status,  # type: ignore[arg-type]
            raw_file=(work_dir / f"{job_id}-{index}.raw" if case_status == "produced" else None),
            log_file=(work_dir / f"{job_id}-{index}.log" if case_status == "produced" else None),
        )
        for index in range(count)
    ]
    for case in cases:
        if case.raw_file is not None:
            case.raw_file.write_bytes(b"Title: mock")
        if case.log_file is not None:
            case.log_file.write_text("ok")
    source = SourceRecord(
        circuit=circuit.stem,
        path=circuit,
        sha256="source-sha",
        staged_deck=circuit,
        manifest=[
            ManifestEntry(
                path=circuit,
                sha256="source-sha",
                staged=True,
                live=False,
                staged_path=circuit,
            )
        ],
        linter_version="test",
        simulator="MockSimulator",
    )
    completeness = Completeness(declared=1, expanded=count)
    completeness.recount(cases)
    job = ExperimentJob(
        job_id=job_id,
        request_id=request_id,
        fingerprint="f" * 64,
        canonicalizer_version=experiment_store.CANONICALIZER_VERSION,
        control_token="control-secret",
        store_path=Store(work_dir).job_record(job_id),
        cases=cases,
        sources=[source],
        simulator="MockSimulator",
        completeness=completeness,
        status=status,  # type: ignore[arg-type]
    )
    if status in {"completed", "completed_with_failures", "failed", "cancelled", "interrupted"}:
        job.completed_at = now()
    return job


def _persist_experiment(job: ExperimentJob, work_dir: Path) -> None:
    experiment_store.save_job(job)
    experiment_store.register_circuits(job, work_dir)
    experiment_store.save_request_index(
        request_id=job.request_id,
        fingerprint=job.fingerprint,
        canonicalizer_version=job.canonicalizer_version,
        job_id=job.job_id,
        working_dir=work_dir,
    )


def _args(action: str, **values) -> JobsInput:
    return JobsInput.model_validate({"action": action, **values})


def _fields_by_action(description: str) -> dict[str, list[str]]:
    """The "Fields by action: a: x, y; b: z." sentence of the jobs description."""
    listed = description.split("Fields by action: ", 1)[1].removesuffix(".")
    return {
        action: fields.split(", ")
        for action, fields in (part.split(": ", 1) for part in listed.split("; "))
    }


# ---------------------------------------------------------------------------
# Accepted argument spellings
# ---------------------------------------------------------------------------

# Every spelling a client may send, with the values the accepted call carries.
# The same table ran against the previous model — one 'action' string plus nine
# optionals policed after validation by a hand-written allowed-field table —
# and against the discriminated union that replaced it, so the union is proved
# to accept and reject exactly what that table did. Values are asserted by
# projection, not whole-dump equality: an action model only carries its own
# fields, which is the point of the change.
_ACCEPTED_JOBS_ARGUMENTS: tuple[tuple[str, dict, dict], ...] = (
    (
        "status-by-job-id",
        {"action": "status", "job_id": "exp-1"},
        {"action": "status", "job_id": "exp-1", "request_id": None, "budget": None},
    ),
    (
        "status-by-request-id",
        {"action": "status", "request_id": "req-1"},
        {"action": "status", "job_id": None, "request_id": "req-1"},
    ),
    (
        "status-with-explicit-null-alternative",
        {"action": "status", "job_id": "exp-1", "request_id": None},
        {"action": "status", "job_id": "exp-1", "request_id": None},
    ),
    (
        "status-under-a-budget",
        {"action": "status", "job_id": "exp-1", "budget": 900},
        {"action": "status", "job_id": "exp-1", "budget": 900},
    ),
    (
        "status-strips-surrounding-whitespace",
        {"action": "status", "job_id": "  exp-1  "},
        {"action": "status", "job_id": "exp-1"},
    ),
    (
        "wait-defaults",
        {"action": "wait", "job_id": "exp-1"},
        {"action": "wait", "job_id": "exp-1", "wait_s": 60.0, "wait_for": "all"},
    ),
    (
        "wait-with-dwell-and-mode",
        {"action": "wait", "request_id": "req-1", "wait_s": 0, "wait_for": "runs"},
        {"action": "wait", "request_id": "req-1", "wait_s": 0.0, "wait_for": "runs"},
    ),
    (
        "wait-at-the-cap",
        {"action": "wait", "job_id": "exp-1", "wait_s": 300},
        {"action": "wait", "job_id": "exp-1", "wait_s": 300.0},
    ),
    (
        "wait-under-a-budget",
        {"action": "wait", "job_id": "exp-1", "wait_s": 0, "budget": 800},
        {"action": "wait", "job_id": "exp-1", "wait_s": 0.0, "budget": 800},
    ),
    (
        "cancel-by-owner",
        {"action": "cancel", "job_id": "exp-1"},
        {"action": "cancel", "job_id": "exp-1", "control_token": None},
    ),
    (
        "cancel-with-control-token",
        {"action": "cancel", "request_id": "req-1", "control_token": "tok"},
        {"action": "cancel", "request_id": "req-1", "control_token": "tok"},
    ),
    (
        "list-everything-recent",
        {"action": "list"},
        {"action": "list", "circuit": None, "limit": 50, "budget": None},
    ),
    (
        "list-one-circuit",
        {"action": "list", "circuit": "dut.cir"},
        {"action": "list", "circuit": "dut.cir", "limit": 50},
    ),
    (
        "list-paged",
        {"action": "list", "limit": 1},
        {"action": "list", "limit": 1},
    ),
    (
        "list-under-a-budget",
        {"action": "list", "budget": 700},
        {"action": "list", "budget": 700},
    ),
    (
        "runs-first-page",
        {"action": "runs", "job_id": "exp-1"},
        {"action": "runs", "job_id": "exp-1"},
    ),
    (
        "runs-by-request-id",
        {"action": "runs", "request_id": "req-1"},
        {"action": "runs", "request_id": "req-1"},
    ),
)

# The spellings that are refused, and why they were refused before the union.
_REJECTED_JOBS_ARGUMENTS: tuple[tuple[str, dict], ...] = (
    ("unknown-action", {"action": "frobnicate", "job_id": "exp-1"}),
    ("no-action", {"job_id": "exp-1"}),
    ("status-without-a-selector", {"action": "status"}),
    ("wait-without-a-selector", {"action": "wait", "wait_s": 0}),
    ("cancel-without-a-selector", {"action": "cancel", "control_token": "tok"}),
    ("runs-without-a-selector", {"action": "runs"}),
    ("list-with-a-job-id", {"action": "list", "job_id": "exp-1"}),
    ("list-with-a-request-id", {"action": "list", "request_id": "req-1"}),
    ("list-with-a-null-job-id", {"action": "list", "job_id": None}),
    # timing: data; dwells on arguments the tool refuses, which nothing waits on
    ("status-with-a-dwell", {"action": "status", "job_id": "exp-1", "wait_s": 5}),
    ("status-with-the-default-dwell", {"action": "status", "job_id": "exp-1", "wait_s": 60}),
    ("status-with-a-cursor", {"action": "status", "job_id": "exp-1", "cursor": "o:0"}),
    ("list-with-a-cursor", {"action": "list", "cursor": "o:1"}),
    ("runs-with-a-cursor", {"action": "runs", "job_id": "exp-1", "cursor": "o:50"}),
    ("status-with-a-control-token", {"action": "status", "job_id": "exp-1", "control_token": "t"}),
    ("wait-with-a-control-token", {"action": "wait", "job_id": "exp-1", "control_token": "t"}),
    ("cancel-with-a-dwell", {"action": "cancel", "job_id": "exp-1", "wait_s": 5}),
    ("cancel-with-a-wait-mode", {"action": "cancel", "job_id": "exp-1", "wait_for": "runs"}),
    ("runs-with-a-limit", {"action": "runs", "job_id": "exp-1", "limit": 5}),
    ("runs-with-a-dwell", {"action": "runs", "job_id": "exp-1", "wait_s": 1}),
    ("list-with-a-control-token", {"action": "list", "control_token": "tok"}),
    ("list-with-a-wait-mode", {"action": "list", "wait_for": "runs"}),
    ("unknown-field", {"action": "status", "job_id": "exp-1", "verbose": True}),
    ("empty-job-id", {"action": "status", "job_id": ""}),
    ("empty-request-id", {"action": "status", "request_id": ""}),
    ("negative-dwell", {"action": "wait", "job_id": "exp-1", "wait_s": -1}),
    ("unknown-wait-mode", {"action": "wait", "job_id": "exp-1", "wait_for": "cases"}),
    ("limit-below-one", {"action": "list", "limit": 0}),
    ("budget-below-the-floor", {"action": "status", "job_id": "exp-1", "budget": 1}),
)


class TestAcceptedArgumentSpellings:
    """The advertised argument grammar, spelling by spelling."""

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [(payload, expected) for _name, payload, expected in _ACCEPTED_JOBS_ARGUMENTS],
        ids=[name for name, _payload, _expected in _ACCEPTED_JOBS_ARGUMENTS],
    )
    def test_accepted_call_keeps_its_values(self, payload: dict, expected: dict):
        dumped = JobsInput.model_validate(payload).model_dump()
        assert {key: dumped[key] for key in expected} == expected

    @pytest.mark.parametrize(
        "payload",
        [payload for _name, payload in _REJECTED_JOBS_ARGUMENTS],
        ids=[name for name, _payload in _REJECTED_JOBS_ARGUMENTS],
    )
    def test_rejected_call_stays_rejected(self, payload: dict):
        with pytest.raises(ValidationError):
            JobsInput.model_validate(payload)

    def test_a_missing_selector_names_both_ways_to_address_a_job(self):
        """The message a client acts on: the e2e surface asserts this wording."""
        with pytest.raises(ValidationError) as excinfo:
            JobsInput.model_validate({"action": "status"})
        assert "requires job_id or request_id" in str(excinfo.value)

    def test_an_unknown_action_names_every_action(self):
        with pytest.raises(ValidationError) as excinfo:
            JobsInput.model_validate({"action": "frobnicate"})
        message = str(excinfo.value)
        for action in ("status", "wait", "cancel", "list", "runs"):
            assert action in message


class TestAdvertisedActionFields:
    """What the published definition says each action takes.

    The schema is one flat object, because Claude's API refuses a tool whose
    input schema has a combinator at its top level and a client then drops
    the tool. Which action takes which field, which a branch per action used
    to show, is listed in the tool's description: the compact listing a
    session is served by default drops every argument description, but keeps
    that one. ``JobsInput`` refuses a field the action does not take.
    """

    @pytest.mark.parametrize("model", JobsInput.VARIANTS, ids=JOBS_ACTIONS)
    def test_the_compact_listing_names_each_actions_fields(self, model: type[JobsInput]):
        defs, _ = get_tools(listing="compact")
        description = next(d for d in defs if d.name == "jobs").description or ""
        action = get_args(model.model_fields["action"].annotation)[0]
        listed = _fields_by_action(description)[action]
        assert {name.removesuffix(" (required)") for name in listed} == (
            set(model.model_fields) - set(JobsInput.model_fields)
        )

    def test_a_field_an_action_requires_is_marked(self):
        resume = _fields_by_action(jobs_module.jobs_fields_by_action())["resume"]
        assert resume[:2] == ["job_id (required)", "resume_request_id (required)"]

    def test_a_field_actions_describe_differently_says_which_is_which(self):
        description = build_input_schema(JobsInput)["properties"]["job_id"]["description"]
        assert description.startswith("status, wait, cancel, runs, place_beside_sheet: ")
        assert "resume: Terminal lineage head to resume." in description

    def test_every_field_is_published_at_the_top_level(self):
        """A client that reads `properties` and stops there sees every field."""
        schema = build_input_schema(JobsInput)
        every_field = {name for model in JobsInput.VARIANTS for name in model.model_fields}
        assert set(schema["properties"]) == every_field
        assert schema["properties"]["action"]["enum"] == list(JOBS_ACTIONS)
        assert schema["required"] == ["action"]
        assert schema["additionalProperties"] is False

    def test_a_field_two_actions_declare_differently_stops_the_build(self):
        """One published field cannot carry two types, so the build refuses
        it rather than publish one action's for both."""
        with pytest.raises(TypeError, match="'limit'"):
            jobs_module._flat_jobs_field(
                "limit",
                [("list", {"type": "integer", "default": 50}), ("runs", {"type": "string"})],
            )

    def test_a_field_two_actions_default_differently_publishes_no_default(self):
        """wait's wait_s defaults to 60 and resume's to 0: one published
        default would be wrong for one of them, so none is published and each
        action's sentence states its own."""
        field = build_input_schema(JobsInput)["properties"]["wait_s"]
        assert "default" not in field
        description = field["description"]
        assert description.startswith("wait: ") and "default 60" in description
        assert "resume: " in description and "default 0" in description

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [(payload, expected) for _name, payload, expected in _ACCEPTED_JOBS_ARGUMENTS],
        ids=[name for name, _payload, _expected in _ACCEPTED_JOBS_ARGUMENTS],
    )
    def test_the_schema_accepts_everything_the_validator_accepts(
        self,
        payload: dict,
        expected: dict,
    ):
        """The advertised schema may not be stricter than the tool: a client
        that checks a call against it before sending refuses what it rejects,
        so such a call never reaches the server at all."""
        del expected
        jsonschema.Draft202012Validator(build_input_schema(JobsInput)).validate(payload)

    def test_a_field_the_action_does_not_take_is_refused_naming_both(self):
        """The flat schema lets the call through; the tool refuses it, and the
        refusal names the action and the field."""
        with pytest.raises(ValidationError) as excinfo:
            JobsInput.model_validate({"action": "list", "job_id": "exp-1"})
        assert "list.job_id" in compact_validation_error(excinfo.value)

    def test_an_unknown_action_is_told_every_action_by_the_schema(self):
        """A client that checks the call itself names every action, rather
        than saying only that the call matches none of several shapes."""
        with pytest.raises(jsonschema.ValidationError) as excinfo:
            jsonschema.validate(
                instance={"action": "frobnicate"},
                schema=build_input_schema(JobsInput),
            )
        for action in JOBS_ACTIONS:
            assert action in excinfo.value.message


def _assert_jobs_schema(result) -> dict:
    data = result.structured_content
    assert data is not None
    jsonschema.Draft202012Validator(JOBS_OUTPUT_SCHEMA).validate(data)
    return data


def _assert_no_control_token(value) -> None:
    if isinstance(value, dict):
        assert "control_token" not in value
        for item in value.values():
            _assert_no_control_token(item)
    elif isinstance(value, list):
        for item in value:
            _assert_no_control_token(item)


def test_jobs_output_schema_is_discriminated_by_action():
    assert JOBS_OUTPUT_SCHEMA["discriminator"]["propertyName"] == "action"
    actions = {branch["properties"]["action"]["const"] for branch in JOBS_OUTPUT_SCHEMA["oneOf"]}
    assert actions == {"status", "wait", "cancel", "list", "runs", "resume", "place_beside_sheet"}


def test_receipt_schemas_require_progress():
    assert "progress" in RUN_EXPERIMENTS_OUTPUT_SCHEMA["required"]
    assert "progress" in RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]
    for action in ("status", "wait"):
        branch = next(
            item
            for item in JOBS_OUTPUT_SCHEMA["oneOf"]
            if item["properties"]["action"]["const"] == action
        )
        assert "progress" in branch["required"]
        assert "progress" in branch["properties"]


def test_the_schemas_tell_a_case_status_from_the_jobs():
    """A case that ran is produced while its job is completed, and a caller that
    selected rows on completed got none. Every run row's status lists the case
    statuses, and every receipt's status says it is the job's."""

    def branch(action: str) -> dict:
        return next(
            item
            for item in JOBS_OUTPUT_SCHEMA["oneOf"]
            if item["properties"]["action"]["const"] == action
        )

    receipts = [RUN_EXPERIMENTS_OUTPUT_SCHEMA, branch("status"), branch("wait"), branch("runs")]
    rows = [
        RUN_EXPERIMENTS_OUTPUT_SCHEMA["properties"]["runs"]["properties"]["items"]["items"],
        branch("status")["properties"]["runs"]["properties"]["items"]["items"],
        branch("runs")["properties"]["runs"]["properties"]["items"]["items"],
    ]

    for row in rows:
        assert row["properties"]["status"]["enum"] == list(get_args(ExperimentCaseStatus))
        assert "produced" in row["properties"]["status"]["description"]
    for receipt in receipts:
        description = receipt["properties"]["status"]["description"]
        assert description.startswith("The job's status")
        assert "completed" in description


def test_top_level_properties_describe_what_every_action_shares():
    """A client that reads `properties` and stops there must not be told this
    tool returns one key. Registration injects `warnings` into any schema that
    declares no properties, so a bare oneOf advertises exactly that — while the
    shape all five actions share is sitting one level down."""
    shared = JOBS_OUTPUT_SCHEMA["properties"]

    assert set(shared) > {"warnings"}
    for branch in JOBS_OUTPUT_SCHEMA["oneOf"]:
        # Hoisting may not constrain anything: every branch declares these keys
        # itself, and closes with additionalProperties false.
        for name, schema in shared.items():
            if name == "action":
                continue
            assert branch["properties"][name] == schema


@pytest.mark.asyncio
class TestActionShapesAndTokenSecrecy:
    async def test_every_action_is_schema_valid_and_never_echoes_token(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            status="completed",
            case_status="produced",
        )
        job.analysis = AnalysisStage(
            status="completed",
            request={"control_token": "nested-secret"},
            result={"control_token": "nested-result-secret"},
        )
        _persist_experiment(job, work_dir)
        state_no_sim.all_jobs[job.job_id] = job
        await asyncio.to_thread(recent.touch, circuit)

        results = [
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim),
            await handle_jobs(
                _args("wait", request_id=job.request_id, wait_s=0),
                state_no_sim,
            ),
            await handle_jobs(_args("cancel", job_id=job.job_id), state_no_sim),
            await handle_jobs(_args("list"), state_no_sim),
            await handle_jobs(_args("runs", job_id=job.job_id), state_no_sim),
        ]

        for result in results:
            data = _assert_jobs_schema(result)
            _assert_no_control_token(data)

    async def test_request_id_resolves_to_receipt(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, status="running")
        _persist_experiment(job, work_dir)

        data = _assert_jobs_schema(
            await handle_jobs(
                _args("status", request_id=job.request_id),
                state_no_sim,
            )
        )

        assert data["job_id"] == job.job_id
        assert data["request_id"] == job.request_id
        assert data["analysis_status"] == "not_requested"

    async def test_both_selectors_naming_one_job_address_it(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        # Refused at validation even when both named the same job, which is
        # what a caller holding both from a receipt naturally sends.
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, status="running")
        _persist_experiment(job, work_dir)

        data = _assert_jobs_schema(
            await handle_jobs(
                _args("status", job_id=job.job_id, request_id=job.request_id),
                state_no_sim,
            )
        )
        assert "error" not in data
        assert data["job_id"] == job.job_id

    async def test_selectors_naming_two_jobs_are_refused(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, status="running")
        _persist_experiment(job, work_dir)

        data = _assert_jobs_schema(
            await handle_jobs(
                _args("status", job_id="exp_some_other_job", request_id=job.request_id),
                state_no_sim,
            )
        )
        assert data["error"]["code"] == "selector_conflict"
        assert job.job_id in data["error"]["message"]

    async def test_terminal_receipt_with_paged_runs_emits_working_cursor(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        """A terminal experiment with more run rows than its reply target
        holds must return a receipt (not crash) whose run rows are cut, with a
        cursor the page call actually accepts."""
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            count=60,
            status="completed",
            case_status="produced",
        )
        _persist_experiment(job, work_dir)
        state_no_sim.all_jobs[job.job_id] = job

        for action in ("status", "wait"):
            kwargs = {"wait_s": 0} if action == "wait" else {}
            data = _assert_jobs_schema(
                await handle_jobs(_args(action, job_id=job.job_id, **kwargs), state_no_sim)
            )
            runs = data["runs"]
            assert 1 <= runs["returned"] < 60
            assert runs["total"] == 60
            cursor = data["cut"]["/runs/items"]["next"]
            assert cursor not in data["hint"]
            assert data["hint"].count(PAGE_CALL) == 1
            # The counts are in 'progress'; the hint does not restate them.
            assert "remaining" not in data["hint"]

        follow = await read_page_entry(state_no_sim, cursor, budget=1_000_000)
        assert follow["runs"]["returned"] == 60 - runs["returned"]
        assert follow["runs"]["items"][0]["run_index"] == runs["returned"]
        assert "next" not in follow["cut"]["/runs/items"]

    async def test_completed_with_failures_status_reports_partial_outcome(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            status="completed_with_failures",
            case_status="failed",
        )
        state_no_sim.all_jobs[job.job_id] = job

        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )

        assert data["outcome"] == "partial"

    async def test_cancelled_status_reports_partial_even_when_runs_reconcile(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        """A cancel landing after the last run still leaves the counters fully
        reconciled, so only the status can tell a cancelled experiment from a
        finished one. Reading the counters here reports a cancelled experiment
        as a success."""
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            status="cancelled",
            case_status="produced",
        )
        assert job.completeness.produced == job.completeness.expanded
        state_no_sim.all_jobs[job.job_id] = job

        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )

        assert data["outcome"] == "partial"

    async def test_uncounted_run_reports_partial_outcome(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        """A run that vanishes without landing in any shortfall counter is the
        silent-data-loss case: the shortfall is read off ``produced`` against
        ``expanded``, so an unaccounted run reads as one."""
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            status="completed_with_failures",
            case_status="produced",
        )
        # Two runs promised, one produced, and nothing recorded the other's fate.
        job.completeness.expanded = 2
        assert job.completeness.failed == 0
        assert job.completeness.cancelled == 0
        assert job.completeness.skipped == 0
        state_no_sim.all_jobs[job.job_id] = job

        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )

        assert data["outcome"] == "partial"


@pytest.mark.asyncio
class TestReceiptSnapshotCoherence:
    @pytest.mark.parametrize(
        ("fields", "digest_calls"),
        [
            (["native_statistics.validated.coverage_count"], 0),
            (["native_statistics.prepared.dependency_count"], 0),
            (["native_statistics.prepared.dependency_digest"], 1),
            (["native_statistics.prepared.dependency_digest_version"], 0),
            (
                [
                    "native_statistics.prepared.dependency_count",
                    "native_statistics.prepared.dependencies",
                ],
                0,
            ),
        ],
    )
    async def test_explicit_native_summary_fields_survive_every_run_surface(
        self, state_no_sim, work_dir, monkeypatch, fields, digest_calls
    ):
        from ltspice_mcp.lib import pdk_native
        from ltspice_mcp.tools.receipts import runs_page

        job = _experiment(
            work_dir, _circuit(work_dir), status="completed_with_failures", case_status="failed"
        )
        record = _record(work_dir, prepared=True)
        job.cases[0].native_statistics = record
        state_no_sim.all_jobs[job.job_id] = job
        compact = record.public()
        full = record.public(detailed=True)
        for branch in ("validated", "prepared"):
            full[branch].update(compact[branch])
        expected = [project_row({"native_statistics": full}, keep_plan(fields))]
        calls = []
        original = pdk_native.canonical_json

        def counted(value):
            calls.append(value)
            return original(value)

        monkeypatch.setattr(pdk_native, "canonical_json", counted)

        def check(rows):
            assert rows == expected
            assert len(calls) == digest_calls
            calls.clear()

        result = _assert_jobs_schema(
            await handle_jobs(_args("runs", job_id=job.job_id, run_fields=fields), state_no_sim)
        )
        check(result["runs"]["items"])
        receipt = render_receipt_snapshot(snapshot_receipt(job, state_no_sim), run_fields=fields)
        check(receipt["runs"]["items"])
        check(runs_page(job.cases, fields)["items"])

    @pytest.mark.parametrize(
        "fields",
        [None, ["case_id"], ["native_statistics"], ["native_statistics.validated.effective_seed"]],
    )
    async def test_native_evidence_is_rendered_once_per_row(
        self, state_no_sim, work_dir, monkeypatch, fields
    ):
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir, circuit, count=201, status="completed_with_failures", case_status="failed"
        )
        record = _record(work_dir, prepared=True)
        for case in job.cases:
            case.native_statistics = replace(record)
        state_no_sim.all_jobs[job.job_id] = job
        expected = {"native_statistics": record.public(detailed=bool(fields))}
        if fields:
            expected = project_row(
                {"case_id": job.cases[-1].case_id, **expected}, keep_plan(fields)
            )

        calls = []
        original = NativeCaseRecord.public

        def observed(self, **kwargs):
            calls.append(self)
            return original(self, **kwargs)

        monkeypatch.setattr(NativeCaseRecord, "public", observed)
        data = await read_page_entry(
            state_no_sim, record_cursor(run_rows_record(job.job_id, fields), 200)
        )

        assert data["runs"]["returned"] == 1 and data["runs"]["total"] == 201
        # The row as a reply sends it: without the fields that say nothing.
        lean = as_sent(expected, "jobs")
        assert all(data["runs"]["items"][0][key] == value for key, value in lean.items())
        # A page is cut from the job's whole table, read from its record now,
        # so each row's evidence is rendered once, and never for a projection
        # that leaves it out.
        assert len(calls) == (0 if fields == ["case_id"] else 201)

    async def test_native_snapshot_keeps_its_facts_after_live_record_changes(
        self, state_no_sim, work_dir
    ):
        job = _experiment(work_dir, _circuit(work_dir), status="running")
        record = _record(work_dir, prepared=False)
        job.cases[0].native_statistics = record
        before = snapshot_receipt(job, state_no_sim)
        expected = record.public(detailed=True)

        ready = _record(work_dir, prepared=True)
        record.sample = ready.sample
        record.prepared = ready.prepared
        record.simulator = ready.simulator
        record.unavailable_reason = "later generation"
        after = snapshot_receipt(job, state_no_sim)

        fields = ["native_statistics"]
        original = project_receipt_runs(before, fields)
        current = project_receipt_runs(after, fields)
        assert original["items"] == [{"native_statistics": expected}]
        assert current["items"] == [{"native_statistics": ready.public(detailed=True)}]
        assert project_receipt_runs(before, fields) == original

    async def test_seed_projection_refuses_inconsistent_native_identity(
        self, state_no_sim, work_dir
    ):
        job = _experiment(work_dir, _circuit(work_dir), status="failed", case_status="failed")
        record = _record(work_dir, prepared=True)
        assert record.prepared is not None
        record.prepared = replace(
            record.prepared, effective_seed=record.prepared.effective_seed + 1
        )
        job.cases[0].native_statistics = record
        state_no_sim.all_jobs[job.job_id] = job

        result = await handle_jobs(
            _args(
                "runs",
                job_id=job.job_id,
                run_fields=["native_statistics.validated.effective_seed"],
            ),
            state_no_sim,
        )
        assert result.is_error
        assert result.structured_content is not None
        assert "disagree" in str(result.structured_content)

    async def test_mutation_after_snapshot_cannot_mix_receipt_generations(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, count=2, status="running")
        job.analysis = AnalysisStage(status="pending", request={"recipes": []})

        before = snapshot_receipt(job, state_no_sim)

        produced, failed = job.cases
        produced.status = "produced"
        produced.raw_file = work_dir / "coherent.raw"
        produced.log_file = work_dir / "coherent.log"
        failed.status = "failed"
        failed.log_file = work_dir / "failed.log"
        job.completeness.recount(job.cases)
        job.failures.append(
            {
                "case_id": failed.case_id,
                "code": "execution_failed",
                "message": "simulator failed",
            }
        )
        job.observations.append(
            {
                "code": "job_finished",
                "kind": "execution",
                "detail": "The terminal generation was recorded.",
            }
        )
        job.artifacts.append(
            {
                "path": str(work_dir / "summary.json"),
                "content_type": "application/json",
                "sha256": "a" * 64,
                "bytes": 1,
            }
        )
        job.analysis = AnalysisStage(
            status="completed",
            request={"recipes": []},
            result=analysis_snapshot.envelope(
                {
                    "answer": {
                        "rows": [
                            {"case_id": produced.case_id, "status": produced.status},
                            {"case_id": failed.case_id, "status": failed.status},
                        ],
                        "next": None,
                    },
                    "snapshot": {},
                    "request": {},
                }
            ),
            observations=[
                {
                    "code": "analysis_finished",
                    "kind": "analysis",
                    "detail": "The attached result describes the terminal rows.",
                }
            ],
        )
        job.status = "completed_with_failures"

        old_receipt = render_receipt_snapshot(before)
        after = snapshot_receipt(job, state_no_sim)
        job.analysis.status = "failed"
        job.analysis.result = None
        job.analysis.error = "later analysis failure"
        job.analysis.observations.append(
            {
                "code": "later_analysis_failure",
                "kind": "analysis",
                "detail": "This belongs to the next job generation.",
            }
        )
        new_receipt = render_receipt_snapshot(after)

        old_rows = old_receipt["runs"]["items"]
        assert all(row["status"] == "queued" for row in old_rows)
        assert before.completeness.produced == before.completeness.failed == 0
        assert old_receipt["outcome"] == "in_progress"
        assert old_receipt["failures"] == []
        assert old_receipt["observations"] == []
        assert old_receipt["artifacts"] == []
        assert old_receipt["analysis"] == {
            "status": "pending",
            "result": None,
            "error": None,
            "observations": [],
        }
        assert 'jobs(action="wait"' in old_receipt["hint"]

        new_rows = new_receipt["runs"]["items"]
        assert sum(row["status"] == "produced" for row in new_rows) == 1
        assert sum(row["status"] == "failed" for row in new_rows) == 1
        assert after.completeness.produced == 1
        assert after.completeness.failed == 1
        assert new_receipt["outcome"] == "partial"
        assert new_receipt["failures"][0]["case_id"] == failed.case_id
        assert new_receipt["observations"][0]["code"] == "job_finished"
        assert new_receipt["artifacts"][0]["path"].endswith("summary.json")
        assert new_receipt["analysis"]["status"] == "completed"
        assert new_receipt["analysis"]["result"]["rows"] == [
            {"case_id": row["case_id"], "status": row["status"]} for row in new_rows
        ]
        assert any(
            item["code"] == "analysis_finished" for item in new_receipt["analysis"]["observations"]
        )
        assert all(
            item["code"] != "later_analysis_failure"
            for item in new_receipt["analysis"]["observations"]
        )
        assert new_receipt["analysis"]["error"] is None
        assert 'jobs(action="wait"' not in new_receipt["hint"]

    async def test_restart_hint_carries_both_recovery_routes(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        """A restart sets failures AND a failed analysis; both routes must show.

        The exclusive ladder let the failures branch win, so the receipt's first
        line of guidance never mentioned that the produced runs are analyzable
        by job_id — pointing the caller at a re-run of results already on disk.
        """
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, count=2, status="running")
        job.cases[0].status = "produced"
        job.analysis = AnalysisStage(status="running", request={"recipes": []})
        job.owner_pid = 999_999_999
        experiment_store.save_job(job)

        restarted = experiment_store.load_job(job.job_id, work_dir)
        assert restarted is not None
        assert restarted.failures and restarted.analysis.status == "failed"

        hint = render_receipt_snapshot(snapshot_receipt(restarted, state_no_sim))["hint"]

        assert "analyze_results" in hint
        assert restarted.job_id in hint
        assert "Inspect failures" in hint

    async def test_scheduled_mutation_cannot_run_inside_snapshot(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, status="running")

        async def finish_job() -> None:
            job.cases[0].status = "produced"
            job.completeness.recount(job.cases)
            job.status = "completed"

        mutator = asyncio.create_task(finish_job())
        snapshot = snapshot_receipt(job, state_no_sim)
        await mutator

        rendered = render_receipt_snapshot(snapshot)
        assert job.status == "completed"
        assert snapshot.status == "running"
        assert snapshot.completeness.produced == 0
        assert rendered["runs"]["items"][0]["status"] == "queued"
        assert rendered["outcome"] == "in_progress"
        assert 'jobs(action="wait"' in rendered["hint"]

    async def test_jobs_runs_and_receipt_share_one_canonical_inventory(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            count=2,
            status="completed",
            case_status="produced",
        )
        state_no_sim.all_jobs[job.job_id] = job

        receipt = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )
        runs = _assert_jobs_schema(
            await handle_jobs(_args("runs", job_id=job.job_id), state_no_sim)
        )

        receipt_rows = receipt["runs"]["items"]
        assert [
            {key: row[key] for key in receipt_row}
            for row, receipt_row in zip(runs["runs"]["items"], receipt_rows, strict=True)
        ] == receipt_rows
        assert runs["status"] == receipt["status"]
        assert runs["outcome"] == receipt["outcome"]
        assert runs["runs"]["total"] == receipt["runs"]["total"]
        assert runs["runs"]["total"] == receipt["completeness"]["expanded"]

    async def test_projection_is_pure_over_copied_rows(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            status="completed",
            case_status="produced",
        )
        snapshot = snapshot_receipt(job, state_no_sim)
        original = copy.deepcopy(snapshot.runs_by_key)

        projected = project_receipt_runs(snapshot, ["case_id", "assignments"])
        whole = project_receipt_runs(snapshot, None)

        assert set(projected["items"][0]) == {"case_id", "assignments"}
        assert whole["items"] == list(original.values())
        assert snapshot.runs_by_key == original


@pytest.mark.asyncio
class TestDurableProgress:
    async def test_midflight_poll_is_monotonic_and_keeps_the_wait_route(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, count=3, status="running")
        state_no_sim.all_jobs[job.job_id] = job

        first = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )
        job.cases[0].status = "produced"
        job.completeness.recount(job.cases)
        middle = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )
        for case in job.cases[1:]:
            case.status = "produced"
        job.completeness.recount(job.cases)
        job.status = "completed"
        final = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )

        terminals = [item["progress"]["terminal"] for item in (first, middle, final)]
        assert terminals == sorted(terminals) == [0, 1, 3]
        assert middle["progress"]["terminal"] < middle["progress"]["expanded"]
        assert final["progress"]["terminal"] == final["progress"]["expanded"]
        assert "cases_failed" not in middle["progress"]
        assert middle["hint"] == (
            f"Job {job.job_id} is still running; continue with "
            f'jobs(action="wait", job_id="{job.job_id}").'
        )

    async def test_status_reports_how_far_each_running_case_has_got(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        """Read from the raw the simulator is still writing, for running cases only."""
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, count=2, status="running")
        job.output_folder = work_dir / "runs" / job.job_id
        job.output_folder.mkdir(parents=True)
        running = job.cases[0]
        running.status = "running"
        running.run_token = f"{job.job_id}_case_0"
        running.submitted_at = now()
        (job.output_folder / f"{running.run_token}.raw").write_bytes(
            ngspice_binary_raw(
                [(t, 1.0) for t in (0.0, 1e-3, 2e-3)], ["time", "v(out)"], tail=b"\0" * 5
            )
        )
        job.completeness.recount(job.cases)
        state_no_sim.all_jobs[job.job_id] = job

        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )

        [live] = [item for item in data["observations"] if item["code"] == "run_progress"]
        assert live["evidence"]["case_id"] == running.case_id
        assert live["evidence"]["points"] == 3
        assert live["evidence"]["last_axis_value"] == pytest.approx(2e-3)
        assert live["evidence"]["running_s"] >= 0
        assert running.case_id in live["detail"]

        running.status = "produced"
        job.completeness.recount(job.cases)
        after = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )
        assert not [
            item for item in after.get("observations", []) if item["code"] == "run_progress"
        ]
        # Read on request only: the job record itself never holds it.
        assert not [item for item in running.observations if item["code"] == "run_progress"]

    async def test_foreign_status_uses_the_persisted_completeness_snapshot(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        circuit = _circuit(work_dir)
        persisted = _experiment(work_dir, circuit, count=3, status="running")
        persisted.owner_pid = _FOREIGN_PID
        persisted.cases[0].status = "produced"
        persisted.completeness.recount(persisted.cases)
        experiment_store.save_job(persisted)

        stale = _experiment(work_dir, circuit, count=3, status="running")
        stale.owner_pid = _FOREIGN_PID
        state_no_sim.all_jobs[stale.job_id] = stale
        monkeypatch.setattr(
            experiment_store,
            "owner_liveness",
            lambda *_args, **_kwargs: store.OwnerLiveness.ALIVE,
        )

        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=stale.job_id), state_no_sim)
        )

        assert data["completeness"] == asdict(persisted.completeness)
        assert data["progress"] == progress_from_completeness(persisted.completeness)
        assert data["progress"]["terminal"] == 1
        assert data["progress"]["remaining"] == 2
        assert all(isinstance(value, int) for value in data["progress"].values())


@pytest.mark.asyncio
class TestWait:
    async def test_timeout_and_runs_only_wait_flags(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        running = _experiment(work_dir, circuit, status="running")
        state_no_sim.all_jobs[running.job_id] = running

        timed_out = _assert_jobs_schema(
            await handle_jobs(
                _args("wait", job_id=running.job_id, wait_s=0),
                state_no_sim,
            )
        )
        assert timed_out["timed_out"] is True

        analyzing = _experiment(
            work_dir,
            circuit,
            job_id="exp_jobs_analysis",
            request_id="analysis-request",
            status="analyzing",
            case_status="produced",
        )
        analyzing.analysis = AnalysisStage(status="running", request={"recipes": []})
        state_no_sim.all_jobs[analyzing.job_id] = analyzing

        runs_done = _assert_jobs_schema(
            await handle_jobs(
                _args(
                    "wait",
                    job_id=analyzing.job_id,
                    wait_s=0,
                    wait_for="runs",
                ),
                state_no_sim,
            )
        )
        assert "timed_out" not in runs_done
        assert runs_done["status"] == "analyzing"
        assert runs_done["analysis_status"] == "running"

    @pytest.mark.parametrize("cap", [JOBS_WAIT_CAP_S, 2.0], ids=["declared", "changed"])
    async def test_a_wait_past_its_cap_is_held_to_it_and_says_so(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        cap: float,
    ):
        # A wait_s above the cap was refused at validation, so asking to wait
        # longer cost a round trip; the wait runs at the cap and says so. The
        # cap is read where it is declared, so a changed cap is the one held.
        monkeypatch.setattr(experiments_module, "JOBS_WAIT_CAP_S", cap)
        circuit = _circuit(work_dir)
        running = _experiment(work_dir, circuit, status="running")
        state_no_sim.all_jobs[running.job_id] = running
        real_wait = state_no_sim.job_registry.wait
        waited: list[float] = []

        async def spy(job, timeout_s, *, wait_for: WaitFor = "all"):
            waited.append(timeout_s)
            return await real_wait(job, 0, wait_for=wait_for)

        monkeypatch.setattr(state_no_sim.job_registry, "wait", spy)
        data = _assert_jobs_schema(
            await handle_jobs(_args("wait", job_id=running.job_id, wait_s=900), state_no_sim)
        )

        assert waited == [cap]
        assert data["timed_out"] is True
        (note,) = [w for w in data["warnings"] if "wait_s" in w]
        assert note == (
            f"wait_s=900s is above its cap of {cap:g}s; {cap:g}s was used. "
            "Wait again to keep waiting."
        )

    async def test_foreign_wait_refreshes_a_second_registry_from_sidecar(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        circuit = _circuit(work_dir)
        owner_job = _experiment(work_dir, circuit, status="running")
        owner_job.owner_pid = _FOREIGN_PID
        experiment_store.save_job(owner_job)
        foreign_state = SessionState.create(state_no_sim.config, available={})
        # Patch liveness BEFORE the first load: an owner presumed dead would
        # reconcile the record to interrupted (terminal), and a terminal job
        # correctly returns from wait immediately.
        monkeypatch.setattr(
            experiment_store,
            "owner_liveness",
            lambda *_args, **_kwargs: store.OwnerLiveness.ALIVE,
        )
        stale = experiment_store.load_job(owner_job.job_id, work_dir)
        assert stale is not None
        foreign_state.all_jobs[stale.job_id] = stale
        # timing: how often the record is re-read, not how long the wait lasts
        monkeypatch.setattr(experiment_store, "FOREIGN_RECORD_POLL_S", 0.01)

        # The owner finishes only once the waiter has read the record as
        # running, so the wait has to refresh it from the sidecar to return.
        polled = asyncio.Event()
        refresh = foreign_state.job_registry.refresh_foreign_job_async

        async def observed_refresh(job):
            fresh = await refresh(job)
            if fresh.status == "running":
                polled.set()
            return fresh

        monkeypatch.setattr(
            foreign_state.job_registry, "refresh_foreign_job_async", observed_refresh
        )

        async def finish_owner() -> None:
            await polled.wait()
            completed = _experiment(
                work_dir,
                circuit,
                status="completed",
                case_status="produced",
            )
            completed.owner_pid = _FOREIGN_PID
            await asyncio.to_thread(experiment_store.save_job, completed)

        writer = asyncio.create_task(finish_owner())
        data = _assert_jobs_schema(
            await handle_jobs(
                _args("wait", job_id=owner_job.job_id, wait_s=LIVENESS_S),
                foreign_state,
            )
        )
        await writer

        assert "timed_out" not in data
        assert data["status"] == "completed"


@pytest.mark.asyncio
class TestCancellationAuthority:
    async def test_owner_and_token_route_through_coordinator_cancel(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Ownership, or the receipt's token, is what reaches the coordinator.

        The coordinator is a stand-in so the test observes the call itself: an
        owned job and a foreign job named with its token both arrive there with
        the caller's token, a wrong token never does, and the rows the
        coordinator reports are the rows the reply carries.
        """
        circuit = _circuit(work_dir)
        owned = _experiment(work_dir, circuit, status="running")
        foreign = _experiment(
            work_dir,
            circuit,
            job_id="exp_jobs_token",
            request_id="token-request",
            status="running",
        )
        foreign.owner_pid = -1
        # This process runs the owned job: its registry holds the live job.
        state_no_sim.job_registry.reserve(owned)
        state_no_sim.all_jobs[foreign.job_id] = foreign

        async def cancel(candidate, *, control_token=None):
            return [cancel_receipt_row(candidate.cases[0], "running", "cancelled")]

        runner = SimpleNamespace(cancel=AsyncMock(side_effect=cancel))
        monkeypatch.setattr(
            state_no_sim.runners,
            "get_experiment_runner_for",
            lambda _job: runner,
        )

        by_owner = _assert_jobs_schema(
            await handle_jobs(_args("cancel", job_id=owned.job_id), state_no_sim)
        )
        runner.cancel.assert_awaited_once_with(owned, control_token=None)
        assert [row["case_id"] for row in by_owner["kills"]["items"]] == [owned.cases[0].case_id]

        runner.cancel.reset_mock()
        wrong = await handle_jobs(
            _args("cancel", job_id=foreign.job_id, control_token="not-its-token"),
            state_no_sim,
        )
        assert wrong.is_error
        assert _assert_jobs_schema(wrong)["error"]["code"] == "cancel_not_authorized"
        runner.cancel.assert_not_awaited()

        by_token = _assert_jobs_schema(
            await handle_jobs(
                _args("cancel", job_id=foreign.job_id, control_token=foreign.control_token),
                state_no_sim,
            )
        )
        runner.cancel.assert_awaited_once_with(foreign, control_token=foreign.control_token)
        assert [row["case_id"] for row in by_token["kills"]["items"]] == [foreign.cases[0].case_id]

    async def test_a_second_foreign_cancel_reports_no_transition(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """One transition, one acknowledgement — on the foreign route too.

        A cancel of a job this coordinator owns reports a case once, because
        the coordinator remembers which cases a cancel has already claimed. A
        job owned by another live process has no such coordinator here, so the
        durable cancellation marker is what says a cancel already claimed
        them. Without that, two foreign cancels each report the same case
        stopping, and a caller reading the second one sees a run it stopped
        twice.
        """
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, status="running")
        job.cases[0].status = "running"
        job.owner_pid = _FOREIGN_PID
        _persist_experiment(job, work_dir)
        state_no_sim.all_jobs[job.job_id] = job
        monkeypatch.setattr(
            experiment_store,
            "owner_liveness",
            lambda *_args, **_kwargs: store.OwnerLiveness.ALIVE,
        )
        # The owner is a fiction, so it never acknowledges. Cut the
        # best-effort wait rather than sitting it out.
        monkeypatch.setattr(jobs_module, "_FOREIGN_CANCEL_ACK_WAIT_S", 0.0)

        args = _args("cancel", job_id=job.job_id, control_token=job.control_token)
        first = _assert_jobs_schema(await handle_jobs(args, state_no_sim))
        assert [row["case_id"] for row in first["kills"]["items"]] == [job.cases[0].case_id]
        assert first["kills"]["items"][0]["prior_status"] == "running"

        second = _assert_jobs_schema(await handle_jobs(args, state_no_sim))
        assert "items" not in second["kills"], second["kills"]["items"]

    async def test_foreign_token_sets_durable_submission_barrier(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        save_job = experiment_store.save_job

        def save_as_foreign(job: ExperimentJob) -> Path:
            # The coordinator is real but runs in this test process. Keep its
            # simulated foreign identity on every durable checkpoint.
            return save_job(replace(job, owner_pid=_FOREIGN_PID))

        monkeypatch.setattr(experiment_store, "save_job", save_as_foreign)
        monkeypatch.setattr(
            experiment_store,
            "owner_liveness",
            lambda *_args, **_kwargs: store.OwnerLiveness.ALIVE,
        )
        circuit = _circuit(work_dir)
        template = _experiment(work_dir, circuit, count=2, status="queued")
        runner = state_no_sim.runners.get_experiment_runner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks = {}

        def submit(_netlist: Path, run_filename: str, callback, **_kwargs):
            callbacks[Path(run_filename).stem] = callback
            return object()

        monkeypatch.setattr(runner, "submit_netlist", submit)
        # The real kill path is safe here: the token names no live process, so
        # the kill is a no-op and the grace window resolves the case as
        # kill-unconfirmed — mocking _kill_case away would leave the case
        # future unresolved forever.
        receipt = await asyncio.shield(
            runner.submit(
                ExperimentRunRequest(
                    state=state_no_sim,
                    request_id="foreign-token-request",
                    fingerprint="a" * 64,
                    stage=staged_decks(template.cases, template.sources),
                    simulator="MockSimulator",
                    # timing: the grace runs out; the token names no live process to report an exit
                    kill_grace_s=0.01,
                )
            )
        )
        # The foreign session reads disk, so wait for the launch checkpoint.
        await await_until(
            lambda: bool(callbacks) and receipt.job.cases[0].status == "running",
            what="the case to start running",
        )
        await state_no_sim.job_registry.drain_pending()
        foreign_state = SessionState.create(state_no_sim.config, available={})

        cancel_args = _args(
            "cancel",
            job_id=receipt.job.job_id,
            control_token=receipt.control_token,
        )
        data = _assert_jobs_schema(
            await asyncio.wait_for(handle_jobs(cancel_args, foreign_state), 30)
        )
        assert "error" not in data, data.get("error")

        # The durable barrier is what the contract acknowledges: no further case
        # enters submission. The receipt's own status is whatever the owner had
        # reached inside a bounded best-effort poll, so pinning a terminal one
        # here would pin a latency instead — the wait scales with a real
        # process-table scan, which is why this asserts state and then waits on
        # the coordinator's own completion event rather than on a clock.
        assert data["job_id"] == receipt.job.job_id
        assert experiment_store.cancellation_requested(receipt.job.job_id, work_dir)

        assert await job_done(state_no_sim, receipt.job)
        await state_no_sim.job_registry.drain_pending()
        assert receipt.job.status == "cancelled"
        assert receipt.job.completeness.submitted == 1

        # And a foreign caller asking again, now that the owner has finished,
        # gets the terminal status on the receipt.
        settled = _assert_jobs_schema(
            await asyncio.wait_for(handle_jobs(cancel_args, foreign_state), 30)
        )
        assert "error" not in settled, settled.get("error")
        assert settled["status"] == "cancelled"
        callback = next(iter(callbacks.values()))
        callback(RunOutcome("", str(work_dir / "cancelled.fail"), 0, "killed"))
        await await_until(
            lambda: not runner.has_active_work(),
            what="the runner to finish its work",
        )

    async def test_neither_token_nor_ownership_is_rejected(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, status="running")
        job.owner_pid = -1
        state_no_sim.all_jobs[job.job_id] = job

        result = await handle_jobs(_args("cancel", job_id=job.job_id), state_no_sim)
        data = _assert_jobs_schema(result)

        assert result.is_error
        assert data["error"]["code"] == "cancel_not_authorized"
        assert job.status == "running"


@pytest.mark.asyncio
class TestListAndRunsPagination:
    async def test_list_pages_recent_groups_and_surfaces_malformed_index_entry(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
        first = _circuit(work_dir, "first.cir")
        second = _circuit(work_dir, "second.cir")
        await asyncio.to_thread(recent.touch, first)
        await asyncio.to_thread(recent.touch, second)
        index_dir = Store(work_dir).circuit_index_dir(first)
        await asyncio.to_thread(index_dir.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(
            (index_dir / "broken.json").write_text,
            "{not-json",
        )

        page_one = _assert_jobs_schema(await handle_jobs(_args("list", limit=1), state_no_sim))
        page_two = await read_page_entry(state_no_sim, page_one["cut"]["/circuits/items"]["next"])

        assert page_one["circuits"]["total"] == 2
        assert page_one["circuits"]["returned"] == page_two["circuits"]["returned"] == 1
        # The first page names it; a page after it leaves the reply's notes to it.
        observations = page_one["observations"]
        assert "observations" not in page_two
        assert any(item["code"] == "experiment_index_invalid" for item in observations)

    async def test_a_list_limit_past_the_page_cap_is_held_to_it_and_says_so(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # The recent index keeps fewer groups than a page holds, so the page
        # size served is read off the renderer it is handed to.
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
        for index in range(3):
            await asyncio.to_thread(recent.touch, _circuit(work_dir, f"c{index}.cir"))
        real_presented = jobs_module.presented
        limits: list[dict[str, int] | None] = []

        async def spy(data, **kwargs):
            limits.append(kwargs.get("caps"))
            return await real_presented(data, **kwargs)

        monkeypatch.setattr(jobs_module, "presented", spy)
        data = _assert_jobs_schema(await handle_jobs(_args("list", limit=500), state_no_sim))

        assert limits == [{"/circuits/items": JOBS_PAGE_LIMIT}]
        assert data["circuits"]["returned"] == data["circuits"]["total"] == 3
        (note,) = data["warnings"]
        assert "limit=500" in note and f"{JOBS_PAGE_LIMIT} was used" in note

    async def test_submission_appears_in_unfiltered_recent_view(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
        circuit = _circuit(work_dir, "submitted.cir")

        fake_simulator(monkeypatch)
        await handle_run_experiments(
            RunExperimentsInput.model_validate(
                {
                    "request_id": "recent-submission",
                    "circuits": [{"path": str(circuit), "id": "submitted"}],
                    "execution": {"wait_s": LIVENESS_S},
                }
            ),
            state_with_sim,
        )

        data = _assert_jobs_schema(await handle_jobs(_args("list"), state_with_sim))

        assert any(item["path"] == str(circuit.resolve()) for item in data["circuits"]["items"])
        group = next(
            item for item in data["circuits"]["items"] if item["path"] == str(circuit.resolve())
        )
        assert group["status_counts"]["completed"] == 1

    async def test_list_names_recent_job_ids_and_the_count_it_capped(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A completed job has to be addressable from discovery, not just counted.

        Without an id on the group, "find the Monte Carlo I ran earlier" has no
        answer inside the product — the store holds the identity and the read
        path declines to show it.
        """
        monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
        circuit = _circuit(work_dir, "addressable.cir")
        await asyncio.to_thread(recent.touch, circuit)
        overflow = _RECENT_JOBS_CAP + 2
        for index in range(overflow):
            job = _experiment(
                work_dir,
                circuit,
                job_id=f"exp_listed_{index:04d}",
                request_id=f"listed-request-{index}",
                status="completed",
                case_status="produced",
            )
            await asyncio.to_thread(_persist_experiment, job, work_dir)

        data = _assert_jobs_schema(await handle_jobs(_args("list"), state_no_sim))
        group = next(
            item for item in data["circuits"]["items"] if item["path"] == str(circuit.resolve())
        )

        assert group["recent_jobs_total"] == overflow
        assert len(group["recent_jobs"]) == _RECENT_JOBS_CAP
        assert {record["job_id"] for record in group["recent_jobs"]} <= {
            f"exp_listed_{index:04d}" for index in range(overflow)
        }
        newest = group["recent_jobs"][0]
        assert newest["status"] == "completed"
        assert newest["request_id"].startswith("listed-request-")
        assert newest["finished_at"] is not None
        assert "recent_jobs" in data["hint"]

    async def test_runs_cursor_resumes_after_first_page(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(
            work_dir,
            circuit,
            count=51,
            status="completed",
            case_status="produced",
        )
        state_no_sim.all_jobs[job.job_id] = job

        first = _assert_jobs_schema(
            await handle_jobs(_args("runs", job_id=job.job_id, budget=500), state_no_sim)
        )
        second = await read_page_entry(
            state_no_sim, first["cut"]["/runs/items"]["next"], budget=500
        )

        assert 1 <= first["runs"]["returned"] < 51
        assert second["cut"]["/runs/items"]["offset"] == first["runs"]["returned"]
        assert second["runs"]["items"][0]["run_index"] == first["runs"]["returned"]

    async def test_runs_cursor_applies_to_a_fresh_invocation_snapshot(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
    ):
        circuit = _circuit(work_dir)
        job = _experiment(work_dir, circuit, count=51, status="running")
        state_no_sim.all_jobs[job.job_id] = job

        first = _assert_jobs_schema(
            await handle_jobs(_args("runs", job_id=job.job_id, budget=500), state_no_sim)
        )
        after = first["runs"]["returned"]
        job.cases[after].status = "produced"
        job.completeness.recount(job.cases)
        second = await read_page_entry(
            state_no_sim, first["cut"]["/runs/items"]["next"], budget=500
        )

        assert first["runs"]["items"][-1]["status"] == "queued"
        assert second["runs"]["items"][0]["run_index"] == after
        # A page is read from the record as it stands, and says so.
        assert second["runs"]["items"][0]["status"] == "produced"
        assert second["progress"]["terminal"] == 1
        assert "read from its record now" in second["hint"]
