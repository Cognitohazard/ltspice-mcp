"""run_experiments receipt, lint, idempotency, and accounting contract."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import errno
import itertools
import json
import re
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal
from unittest.mock import AsyncMock

import jsonschema
import pytest
from pydantic import ValidationError
from spicelib.simulators.ltspice_simulator import LTspice
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import ERROR_HINTS, RecipeInvalidError, SimulationError
from ltspice_mcp.lib import experiment_runner as experiment_runner_mod
from ltspice_mcp.lib import experiment_store, store, wsl
from ltspice_mcp.lib.deck_staging import resolve_experiment_paths, sha256_file
from ltspice_mcp.lib.decoded_raw import DecodedRaw
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.filelock import file_lock
from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy
from ltspice_mcp.lib.job_registry import JobRegistry
from ltspice_mcp.lib.montecarlo import parse_model_params
from ltspice_mcp.lib.runner_base import RunOutcome, collect_run_outcome
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze as analyze_mod
from ltspice_mcp.tools import experiments as experiments_mod
from ltspice_mcp.tools import receipts as receipts_mod
from ltspice_mcp.tools._base import as_sent
from ltspice_mcp.tools._schema import build_input_schema
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from ltspice_mcp.tools.experiments import (
    AnalysisPerRun,
    RunExperimentsInput,
    handle_run_experiments,
)
from ltspice_mcp.tools.jobs import (
    JobsInput,
    handle_jobs,
)
from ltspice_mcp.tools.receipts import RUN_EXPERIMENTS_OUTPUT_SCHEMA
from tests._fake_netlister import install_fixed_exporter
from tests._mismatch_fixtures import MINI_FET
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    FakeSim,
    SyncApi,
    await_until,
    coordinator_returned,
    dispatch,
    fake_artifact_paths,
    fake_simulator,
    job_done,
    recorded_fixture_simulator,
    replaying_simulator,
    resolve_local_ref,
    wait_until,
)
from tests.test_completion_logs import captured_completion_facts


def test_step_and_all_steps_are_exclusive_on_the_attached_block():
    """The block states the rule in its own prose, so the block enforces it.

    Left to the pre-flight that re-validates the expanded payload, the guard
    sits one call site away from the model that claims it, and a future builder
    that skips the pre-flight would send both.
    """
    with pytest.raises(ValidationError, match="mutually exclusive"):
        experiments_mod.AttachedAnalysis.model_validate(
            {
                "recipes": [{"key": "v", "metric": "value", "expr": "V(out)"}],
                "step": {"axis": "temp", "value": 27},
                "all_steps": True,
            }
        )


def _execution_request(**execution: Any) -> RunExperimentsInput:
    return RunExperimentsInput.model_validate(
        {"request_id": "kept", "circuits": [{"path": "deck.cir"}], "execution": execution}
    )


def test_keep_partial_raw_cannot_be_combined_with_recoverable():
    """A resumed job runs its stopped cases again, so a raw kept for reads
    would be read from the run a resume replaces."""
    with pytest.raises(ValidationError, match="cannot be combined with recoverable"):
        _execution_request(keep_partial_raw=True, recoverable=True)


def test_keep_partial_raw_is_part_of_a_requests_identity_only_when_set():
    plain = _execution_request().strip_presentation()
    assert "keep_partial_raw" not in plain["execution"]
    assert _execution_request(keep_partial_raw=False).strip_presentation() == plain
    kept = _execution_request(keep_partial_raw=True).strip_presentation()
    assert kept["execution"]["keep_partial_raw"] is True


def test_attached_per_run_limit_shares_the_analyze_page_cap():
    """One cap, both surfaces, held rather than refused.

    The attached block is handed straight to analyze_results, so its limit is
    that tool's own model: an over-cap request is held to the cap at
    submission, and the request the job records names the page it will serve.
    """
    assert issubclass(AnalysisPerRun, analyze_mod.CappedPerRunLimit)
    assert issubclass(analyze_mod.PerRunInclude, analyze_mod.CappedPerRunLimit)
    for model in (AnalysisPerRun, analyze_mod.PerRunInclude):
        assert "maximum" not in model.model_json_schema()["properties"]["limit"]

    args = RunExperimentsInput.model_validate(
        {
            "request_id": "over-cap",
            "circuits": [{"path": "dut.cir"}],
            "analyze": {
                "recipes": [{"key": "vout", "metric": "summary"}],
                "include": {"per_run": {"limit": analyze_mod.MAX_PAGE_SIZE + 1}},
            },
        }
    )
    analyze_block = args.strip_presentation()["analyze"]
    assert analyze_block["include"]["per_run"]["limit"] == analyze_mod.MAX_PAGE_SIZE
    (note,) = experiments_mod._argument_warnings(args, None)
    assert f"analyze.include.per_run.limit={analyze_mod.MAX_PAGE_SIZE + 1}" in note


def test_wait_caps_are_held_not_advertised_as_a_maximum():
    run_schema = build_input_schema(RunExperimentsInput)
    execution_schema = resolve_local_ref(
        run_schema,
        run_schema["properties"]["execution"],
    )
    jobs_schema = build_input_schema(JobsInput)

    # A strict client checks a maximum before sending and would refuse on the
    # server's behalf; the descriptions name the cap instead.
    assert "maximum" not in execution_schema["properties"]["wait_s"]
    assert "maximum" not in jobs_schema["properties"]["timeout_s"]
    assert experiments_mod.ExperimentExecution.model_validate({"wait_s": 900}).wait_s == 900


def test_variation_schema_keeps_discriminated_union_through_defs():
    """Schemas keep $defs instead of inlining: the variation discriminated
    union must stay fully resolvable through local refs, so a client sees the
    same composition contract inlining used to spell out."""
    schema = build_input_schema(RunExperimentsInput)
    variations = resolve_local_ref(schema, schema["properties"]["variations"]["items"])

    assert variations["discriminator"]["propertyName"] == "kind"
    assert len(variations["oneOf"]) == 3
    branches = {}
    for ref in variations["oneOf"]:
        branch = resolve_local_ref(schema, ref)
        branches[branch["properties"]["kind"]["const"]] = branch
    assert set(branches) == {"assign", "random", "pdk_native"}
    assert branches["pdk_native"]["additionalProperties"] is False
    assert {"id", "runs", "seed", "profile", "mode"} <= set(branches["pdk_native"]["required"])
    assert branches["assign"]["additionalProperties"] is False
    assert branches["assign"]["properties"]["combine"]["default"] == "grid"
    random_rules = resolve_local_ref(schema, branches["random"]["properties"]["rules"]["items"])
    assert random_rules["discriminator"]["propertyName"] == "rule"
    assert all(
        resolve_local_ref(schema, ref)["additionalProperties"] is False
        for ref in random_rules["oneOf"]
    )


def test_the_random_rules_field_names_all_four_kinds_in_plain_words():
    """Four rule kinds ship; only 'mismatch' was ever used, because only it was
    taught. A caller reading 'rules' has to learn from that line what the other
    three vary, or the capability is there and unreachable."""
    schema = build_input_schema(RunExperimentsInput)
    variations = resolve_local_ref(schema, schema["properties"]["variations"]["items"])
    branches = {
        resolve_local_ref(schema, ref)["properties"]["kind"]["const"]: resolve_local_ref(
            schema, ref
        )
        for ref in variations["oneOf"]
    }
    description = branches["random"]["properties"]["rules"]["description"]
    for kind in ("component", "param", "model", "mismatch"):
        assert f"'{kind}'" in description, f"'rules' does not say what {kind} varies"
    assert "tolerance" in description  # what 'component' means in a caller's words
    assert "Pelgrom" in description  # and what 'mismatch' means in an engineer's


def _deck(path: Path, body: str | None = None) -> Path:
    path.write_text(body or "* deck\nV1 in 0 1\nR1 in 0 1k\n.op\n.end\n")
    return path


def _assert_attached_artifact(data: dict[str, Any], key: str) -> dict[str, Any]:
    """The attached analysis handed back a handle, and it names a real file."""
    block = data["analysis"]["result"]["results"][key]
    rows = block.get("values") or block.get("per_run", {}).get("items") or []
    assert rows, f"the attached {key} recipe returned no rows: {block}"
    artifact = rows[0]["value"].get("artifact")
    assert isinstance(artifact, dict), (
        f"the attached {key} recipe returned no artifact handle: {rows[0]['value']}"
    )
    assert Path(artifact["path"]).is_file(), f"{key} handle names no file: {artifact}"
    return artifact


def _schematic(path: Path, resistance: str) -> Path:
    """A schematic carrying one editable value, in .asc's own syntax."""
    path.write_text(
        f"Version 4\nSYMBOL res 0 0 R0\nSYMATTR InstName R1\nSYMATTR Value {resistance}\n"
    )
    return path


def _asc_exporter(state: SessionState) -> None:
    """Stand in for the LTspice binary that turns an .asc into a netlist.

    The real exporter is a Windows process; what the replay path depends on is
    only that a schematic reaches the simulator as a netlist written from it,
    leaving the .asc itself read by nothing downstream.
    """

    class _Exporter:
        @staticmethod
        def create_netlist(path: str, timeout: float | None = None) -> str:
            schematic = Path(path)
            value = next(
                line.split()[-1]
                for line in schematic.read_text().splitlines()
                if line.startswith("SYMATTR Value")
            )
            netlist = schematic.with_suffix(".net")
            netlist.write_text(f"V1 in 0 1\nR1 in 0 {value}\n.op\n.end\n")
            return str(netlist)

    state.available_simulators["ltspice"] = _Exporter


def _args(
    path: Path,
    request_id: str,
    *,
    wait_s: float = LIVENESS_S,
    lint: str = "block",
    **overrides,
) -> RunExperimentsInput:
    payload = {
        "request_id": request_id,
        "circuits": [{"path": str(path), "id": "dut"}],
        "execution": {"wait_s": wait_s},
        "lint": lint,
    }
    payload.update(overrides)
    return RunExperimentsInput.model_validate(payload)


def _export_snapshots(data: dict, work_dir: Path) -> list[Path]:
    """The schematic exports in the store that a receipt's manifest names."""
    exports = Store(work_dir).exports_dir
    return [
        Path(entry["path"])
        for entry in data["source"][0]["manifest"]
        if Path(entry["path"]).parent == exports
    ]


def _observation_code(data: dict, code: str) -> dict | None:
    return next((item for item in data.get("observations", []) if item["code"] == code), None)


async def _status_payload(job_id: str, state: SessionState) -> dict:
    """The jobs(status) receipt for ``job_id`` — what a later reader gets."""
    result = await handle_jobs(
        JobsInput.model_validate({"action": "status", "job_id": job_id}),
        state,
    )
    data = result.structured_content
    assert data is not None
    return data


def _assert_schema(result) -> dict:
    data = result.structured_content
    assert data is not None
    jsonschema.Draft202012Validator(RUN_EXPERIMENTS_OUTPUT_SCHEMA).validate(data)
    return data


# One assign variation plus one real recipe grouped by the assigned target, so
# a group_by that never matched would collapse to a single group and be seen.
_VARIED_ANALYSIS: dict[str, Any] = {
    "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
    "analyze": {
        "recipes": [
            {
                "key": "vout",
                "metric": "value",
                "expr": "V(out)",
                "at": "900u",
                "reduce": ["mean"],
            }
        ],
        "group_by": ["R1"],
    },
}


async def _jobs_wait(
    state: SessionState,
    job_id: str,
    wait_for: Literal["all", "runs"],
    timeout_s: float,
) -> dict[str, Any]:
    result = await handle_jobs(
        JobsInput.model_validate(
            {
                "action": "wait",
                "job_id": job_id,
                "wait_for": wait_for,
                "timeout_s": timeout_s,
            }
        ),
        state,
    )
    assert result.structured_content is not None
    return result.structured_content


async def _completed_analysis_receipt(args: RunExperimentsInput, state: SessionState):
    """Read a completed receipt through public wait and replay, without a speed assertion."""
    immediate = args.model_copy(
        update={"execution": args.execution.model_copy(update={"wait_s": 0.0})}
    )
    submitted = _assert_schema(await handle_run_experiments(immediate, state))
    finished = await _jobs_wait(state, submitted["job_id"], "all", 30.0)
    assert finished["status"] in {"completed", "completed_with_failures"}, finished
    return await handle_run_experiments(immediate, state)


@pytest.mark.asyncio
class TestReceiptThenDwell:
    async def test_quick_completion_returns_inline(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "quick.cir")

        result = await handle_run_experiments(
            _args(deck, "quick-complete"),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert data["outcome"] == "complete"
        assert data["status"] == "completed"
        # No cancel authority on a terminal receipt: there is nothing left to
        # stop, and jobs(cancel) refuses a finished job anyway.
        assert "control_token" not in data
        assert data["completeness"]["produced"] == 1
        assert data["progress"]["terminal"] == data["progress"]["expanded"] == 1
        assert data["progress"]["remaining"] == 0
        # progress is the DERIVED view; the raw counters live in completeness and
        # are not restated here (they arrived twice in one receipt before).
        assert set(data["progress"]) == {"expanded", "terminal", "remaining"}
        assert len(submissions) == 1

    async def test_a_spice_suffixed_deck_runs_from_a_cir_copy(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """``.spice`` is what xschem and the sky130 testbenches write. The
        simulator is handed a ``.cir`` copy, which every simulator reads."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "tb.spice")

        result = await handle_run_experiments(_args(deck, "spice-suffix"), state_with_sim)
        data = _assert_schema(result)

        assert data["outcome"] == "complete", data
        assert data["completeness"]["produced"] == 1
        assert len(submissions) == 1
        assert Path(submissions[0]).suffix == ".cir"

    async def test_zero_dwell_returns_receipt_then_job_finishes(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        callbacks = {}

        def submit(self, _netlist: Path, run_filename: str, callback, **_kwargs):
            callbacks[run_filename] = callback
            return object()

        monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
        deck = _deck(work_dir / "slow.cir")

        result = await handle_run_experiments(
            _args(deck, "slow-receipt", wait_s=0),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert data["outcome"] == "in_progress"
        assert data["job_id"] in state_with_sim.all_jobs
        assert data["progress"]["expanded"] == 1
        assert data["progress"]["terminal"] == 0
        assert data["progress"]["remaining"] == 1
        assert "jobs(wait)" in data["hint"]
        # The counts are in 'progress'; the hint does not restate them.
        assert "remaining" not in data["hint"]

        await await_until(lambda: bool(callbacks))
        for run_filename, callback in callbacks.items():
            raw = work_dir / f"{Path(run_filename).stem}.raw"
            log = work_dir / f"{Path(run_filename).stem}.log"
            raw.write_bytes(b"Title: mock")
            log.write_text("ok")
            callback(RunOutcome(str(raw), str(log), raw.stat().st_size, None))
        assert await job_done(state_with_sim, state_with_sim.all_jobs[data["job_id"]])

    async def test_a_held_dwell_says_the_job_runs_on_only_while_it_does(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A wait_s above the cap is served at the cap and said so. That the job
        runs on is the receipt's hint, said of the receipt returned, so a job
        that finished inside the dwell is not said to run on."""
        fake_simulator(monkeypatch)
        finished = _assert_schema(
            await handle_run_experiments(
                _args(_deck(work_dir / "quick.cir"), "held-quick", wait_s=300), state_with_sim
            )
        )
        assert finished["outcome"] == "complete", finished
        assert (
            "execution.wait_s=300s is above its cap of 120s; 120s was used."
            in (finished["warnings"])
        )
        assert not any("running" in text for text in [*finished["warnings"], finished["hint"]])

        held: list[Callable[[], None]] = []
        fake_simulator(monkeypatch, delay_s=None, held=held)
        monkeypatch.setattr(experiments_mod, "SUBMISSION_DWELL_CAP_S", 0.0)
        running = _assert_schema(
            await handle_run_experiments(
                _args(_deck(work_dir / "slow.cir"), "held-slow", wait_s=300), state_with_sim
            )
        )
        assert running["outcome"] == "in_progress", running
        assert "execution.wait_s=300s is above its cap of 0s; 0s was used." in running["warnings"]
        assert "still running; use jobs(wait)" in running["hint"], running
        await await_until(lambda: bool(held))
        for finish in held:
            finish()
        assert await job_done(state_with_sim, state_with_sim.all_jobs[running["job_id"]])

    async def test_failure_after_submit_reports_committed_with_handles(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Submission is irreversible, so a later failure cannot say nothing started.

        The simulator runs are under way by then and the job_id plus
        control_token are the only handles that reach them; reporting
        not_started with a null job_id leaves the caller no way to poll or
        cancel real simulator work.
        """
        callbacks = {}

        def submit(self, _netlist: Path, run_filename: str, callback, **_kwargs):
            callbacks[run_filename] = callback
            return object()

        async def failing_wait(self, job, timeout_s, *, wait_for="all"):
            raise OSError("dwell exploded")

        monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
        monkeypatch.setattr(JobRegistry, "wait", failing_wait)
        deck = _deck(work_dir / "post-submit.cir")

        result = await handle_run_experiments(
            _args(deck, "post-submit-failure", wait_s=LIVENESS_S),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert data["error"]["commit_state"] == "committed"
        assert data["error"]["message"] == "dwell exploded"
        assert data["job_id"] in state_with_sim.all_jobs
        assert data["control_token"]
        assert data["outcome"] == "in_progress"
        assert data["job_id"] in data["hint"]

        # Let the still-live job finish so teardown is not racing it.
        await await_until(lambda: bool(callbacks))
        for run_filename, callback in callbacks.items():
            raw = work_dir / f"{Path(run_filename).stem}.raw"
            log = work_dir / f"{Path(run_filename).stem}.log"
            raw.write_bytes(b"Title: mock")
            log.write_text("ok")
            callback(RunOutcome(str(raw), str(log), raw.stat().st_size, None))
        # The dwell is what this test broke, so wait on the coordinator itself.
        await coordinator_returned(state_with_sim, state_with_sim.all_jobs[data["job_id"]])

    async def test_receipt_builder_failure_still_returns_handles(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The last-resort path: even the payload builder failing keeps the handles."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)

        def exploding_payload(*_args, **_kwargs):
            raise ValueError("payload exploded")

        monkeypatch.setattr(experiments_mod, "render_receipt_snapshot", exploding_payload)
        deck = _deck(work_dir / "payload-fail.cir")

        result = await handle_run_experiments(
            _args(deck, "payload-failure"),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert data["error"]["commit_state"] == "committed"
        assert data["error"]["message"] == "payload exploded"
        assert data["job_id"] in state_with_sim.all_jobs
        assert data["control_token"]

    async def test_budget_renderer_failure_after_submit_keeps_minimal_handles(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        fake_simulator(monkeypatch)

        def exploding_renderer(*_args, **_kwargs):
            raise RuntimeError("budget renderer exploded")

        monkeypatch.setattr(experiments_mod, "present_job_answer", exploding_renderer)
        deck = _deck(work_dir / "budget-render-fail.cir")

        result = await handle_run_experiments(
            _args(deck, "budget-render-fail", budget=500),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert result.is_error
        assert data["error"]["commit_state"] == "committed"
        assert "budget renderer exploded" in data["error"]["message"]
        assert data["job_id"] in state_with_sim.all_jobs
        assert data["control_token"]


@pytest.mark.asyncio
class TestTerminalReceiptHint:
    """A terminal receipt's hint is what the caller acts on next, and nothing
    the structured fields already say. The Python API is introduced once, in
    the server's instructions, not on every sweep's receipt."""

    async def test_a_sweep_receipt_carries_no_api_pitch(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "sweep-pointer.cir")
        values = [f"{k}k" for k in range(1, 11)]
        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "sweep-pointer",
                    wait_s=30,
                    variations=[{"kind": "assign", "assign": {"R1": values}}],
                ),
                state_with_sim,
            )
        )
        assert data["completeness"]["expanded"] == 10
        assert data["status"] == "completed"
        assert data["hint"] == f"Experiment {data['job_id']} is completed."

    async def test_a_truncated_receipt_names_the_route_to_the_rest(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "trunc-pointer.cir")
        values = [f"{k}k" for k in range(1, 56)]
        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "trunc-pointer",
                    wait_s=60,
                    variations=[{"kind": "assign", "assign": {"R1": values}}],
                ),
                state_with_sim,
            )
        )
        assert data["completeness"]["expanded"] == 55
        runs = data["runs"]
        assert runs["truncated"] is True
        cut = data["cut"]["/runs/items"]
        assert cut["returned"] == runs["returned"] >= 1
        assert data["hint"].startswith(
            f"{55 - runs['returned']} of 55 run rows are not in this reply; read them "
            f'from the job\'s record with jobs(action="runs", job_id="{data["job_id"]}", '
            f'cursor="{cut["next"]}")'
        )


@pytest.mark.asyncio
class TestRequestGateContention:
    """Waiting out the gate says nothing about what the holder committed."""

    async def test_gate_timeout_reports_an_unknown_commit_state(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The holder is very likely committing a job under this exact id.

        ``not_started`` would license a resubmission under a fresh request_id,
        which is how one experiment ends up running twice. The caller has to
        be told the id is held and to ask again with the same one.
        """
        # timing: the bound under test; the peer holds the gate until released
        monkeypatch.setattr(experiment_runner_mod, "REQUEST_GATE_TIMEOUT_S", 0.2)
        deck = _deck(work_dir / "gate-busy.cir")
        store_for_dir = Store(work_dir)
        store_for_dir.ensure_root()
        gate = store_for_dir.request_lock("held-by-a-peer")
        gate.parent.mkdir(parents=True, exist_ok=True)

        holding = threading.Event()
        release = threading.Event()

        def hold_the_gate() -> None:
            with file_lock(gate, timeout=LIVENESS_S):
                holding.set()
                release.wait(LIVENESS_S)

        holder = threading.Thread(target=hold_the_gate, daemon=True)
        holder.start()
        try:
            assert holding.wait(LIVENESS_S), "the gate holder never acquired the lock"
            result = await handle_run_experiments(
                _args(deck, "held-by-a-peer"),
                state_with_sim,
            )
        finally:
            release.set()
            holder.join(timeout=LIVENESS_S)

        data = _assert_schema(result)
        assert result.is_error
        assert data["error"]["code"] == "request_gate_busy"
        assert data["error"]["commit_state"] == "unknown"
        assert data["error"]["retryable"] is True
        assert "held-by-a-peer" in data["error"]["message"]


@pytest.mark.asyncio
class TestPostClaimFailures:
    """Once the request index and the record are written, nothing started is a lie."""

    async def test_unwritable_store_still_returns_the_durable_submission(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The circuit index is discovery, not identity.

        A read-only store fails ``register_circuits`` and the save that would
        record the note about it. The record the claim wrote is still the
        durable one, and failing the whole submission over a lost note leaves
        a job that exists, is queued, and has nothing running it.
        """
        fake_simulator(monkeypatch)
        real_save_job = experiment_store.save_job
        fallback_failed: list[str] = []

        def unwritable_index(*_args, **_kwargs):
            raise OSError(errno.EROFS, "read-only file system")

        def flaky_save_job(job, *args, **kwargs):
            noted = any(
                item.get("code") == "experiment_index_write_failed" for item in job.observations
            )
            if noted and not fallback_failed:
                fallback_failed.append(job.job_id)
                raise OSError(errno.EROFS, "read-only file system")
            return real_save_job(job, *args, **kwargs)

        monkeypatch.setattr(experiment_store, "register_circuits", unwritable_index)
        monkeypatch.setattr(experiment_store, "save_job", flaky_save_job)
        deck = _deck(work_dir / "unwritable-index.cir")

        result = await handle_run_experiments(
            _args(deck, "unwritable-index", wait_s=LIVENESS_S),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert not result.is_error, data
        assert data["job_id"] in state_with_sim.all_jobs
        assert data["status"] == "completed", data
        assert fallback_failed == [data["job_id"]]
        assert _observation_code(data, "experiment_index_write_failed") is not None
        assert experiment_store.load_request_index("unwritable-index", work_dir) is not None

    async def test_the_index_note_is_on_the_record_when_the_submission_answers(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The circuit index fails, so the job gets a note about it, written
        through the registry's writes of the job. The submission answers only
        once that write has landed: while it is held the submission waits, and
        once it is let go the record on disk carries the note."""
        loop = asyncio.get_running_loop()
        fake_simulator(monkeypatch)
        real_save_job = experiment_store.save_job
        held = asyncio.Event()
        release = threading.Event()
        taken: list[str] = []

        def unwritable_index(*_args, **_kwargs):
            raise OSError(errno.EROFS, "read-only file system")

        def held_note(job, *args, **kwargs):
            noted = any(
                item.get("code") == "experiment_index_write_failed" for item in job.observations
            )
            if noted and not taken:
                taken.append(job.job_id)
                loop.call_soon_threadsafe(held.set)
                release.wait(LIVENESS_S)
            return real_save_job(job, *args, **kwargs)

        monkeypatch.setattr(experiment_store, "register_circuits", unwritable_index)
        monkeypatch.setattr(experiment_store, "save_job", held_note)
        deck = _deck(work_dir / "index-note.cir")
        submission = asyncio.ensure_future(
            handle_run_experiments(_args(deck, "index-note", wait_s=0), state_with_sim)
        )
        try:
            await asyncio.wait_for(held.wait(), LIVENESS_S)
            # timing: a negative window; the submission must not answer while its note is held
            done, _ = await asyncio.wait({submission}, timeout=0.2)
            assert not done
            release.set()
            data = _assert_schema(await asyncio.wait_for(submission, LIVENESS_S))
            persisted = experiment_store.load_job(data["job_id"], work_dir)
            assert persisted is not None
            assert any(
                item.get("code") == "experiment_index_write_failed"
                for item in persisted.observations
            )
        finally:
            release.set()
            await asyncio.gather(submission, return_exceptions=True)
            await state_with_sim.settled()

    async def test_a_failure_after_the_claim_is_not_reported_as_not_started(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The record exists under this request_id before this can be reached.

        A caller told not_started resubmits, typically under a fresh
        request_id, and the same experiment runs twice — while the record it
        was not told about sits at queued with nothing running it.
        """
        fake_simulator(monkeypatch)

        def broken_index(*_args, **_kwargs):
            raise ValueError("the circuit index digest is not a directory name")

        monkeypatch.setattr(experiment_store, "register_circuits", broken_index)
        deck = _deck(work_dir / "post-claim.cir")

        result = await handle_run_experiments(
            _args(deck, "post-claim-failure", wait_s=LIVENESS_S),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert result.is_error
        assert data["error"]["commit_state"] == "committed"
        assert data["error"]["code"] == "submission_committed"
        assert "post-claim-failure" in data["error"]["message"]
        assert experiment_store.load_request_index("post-claim-failure", work_dir) is not None


class TestIdempotency:
    async def test_matching_replay_returns_the_same_token(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        # A job still in flight, so the receipt carries the cancel handle whose
        # stability across a replay is what this test is about.
        fake_simulator(monkeypatch, submissions, delay_s=None)
        deck = _deck(work_dir / "replay.cir")
        args = _args(deck, "same-payload", wait_s=0)

        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        replay = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert replay["job_id"] == first["job_id"]
        assert replay["control_token"] == first["control_token"]
        assert replay["replayed"] is True
        # A zero dwell returns before the coordinator has necessarily reached the
        # simulator, so wait for the one submission rather than racing it.
        await await_until(lambda: len(submissions) == 1)
        assert len(submissions) == 1

    async def test_a_replay_of_another_processs_job_answers_when_its_record_does(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Nothing in this process is told when another process's job finishes,
        so a replay's dwell re-reads the record and answers once it says the job
        is done, not when the dwell runs out.

        The coordinator runs here, but every record it writes names a live
        foreign owner, and the replay comes from a second session on the same
        working directory: to that session the job is another process's.
        """
        foreign_pid = 999_999_999
        save_job = experiment_store.save_job
        monkeypatch.setattr(
            experiment_store,
            "save_job",
            lambda job: save_job(dataclasses.replace(job, owner_pid=foreign_pid)),
        )
        monkeypatch.setattr(
            experiment_store,
            "owner_liveness",
            lambda *_args, **_kwargs: store.OwnerLiveness.ALIVE,
        )
        held: list[Callable[[], None]] = []
        fake_simulator(monkeypatch, delay_s=None, held=held)
        deck = _deck(work_dir / "foreign-replay.cir")
        first = _assert_schema(
            await handle_run_experiments(_args(deck, "foreign-replay", wait_s=0), state_with_sim)
        )
        await await_until(lambda: len(held) == 1, what="the case to reach the simulator")
        other = SessionState.create(state_with_sim.config, available={"fake": FakeSim})
        # A dwell longer than the wait below, so only the record can end it.
        replay = asyncio.create_task(
            handle_run_experiments(_args(deck, "foreign-replay", wait_s=120), other)
        )
        await await_until(
            lambda: first["job_id"] in other.all_jobs, what="the replay to load the record"
        )
        held[0]()
        replayed = _assert_schema(await asyncio.wait_for(replay, LIVENESS_S))
        assert replayed["replayed"] is True
        assert replayed["job_id"] == first["job_id"]
        assert replayed["status"] == "completed", replayed
        await state_with_sim.settled()

    async def test_a_replay_from_a_session_that_runs_nothing_waits_on_the_record(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A session that does not run a job waits on its record, whatever pid
        the record names: whether this process runs a job is its registry's
        answer, and the record's owner here is alive and finishes it.

        The job runs in the first session; the replay comes from a second one on
        the same working directory, which runs nothing.
        """
        held: list[Callable[[], None]] = []
        fake_simulator(monkeypatch, delay_s=None, held=held)
        deck = _deck(work_dir / "orphan-replay.cir")
        first = _assert_schema(
            await handle_run_experiments(_args(deck, "orphan-replay", wait_s=0), state_with_sim)
        )
        await await_until(lambda: len(held) == 1, what="the case to reach the simulator")
        other = SessionState.create(state_with_sim.config, available={"fake": FakeSim})
        # timing: how often the record is re-read, not how long the wait lasts
        monkeypatch.setattr(experiment_store, "FOREIGN_RECORD_POLL_S", 0.01)
        # The owner finishes only once the replay has read the record as
        # unfinished, so the replay has to wait on the record to see it done.
        polled = asyncio.Event()
        refresh = other.job_registry.refresh_foreign_job_async

        async def observed_refresh(job):
            fresh = await refresh(job)
            if fresh.status in {"queued", "running"}:
                polled.set()
            return fresh

        monkeypatch.setattr(other.job_registry, "refresh_foreign_job_async", observed_refresh)

        async def finish_owner() -> None:
            await polled.wait()
            held[0]()

        owner = asyncio.create_task(finish_owner())
        try:
            replayed = _assert_schema(
                await asyncio.wait_for(
                    handle_run_experiments(_args(deck, "orphan-replay", wait_s=120), other),
                    LIVENESS_S,
                )
            )
            assert replayed["replayed"] is True
            assert replayed["job_id"] == first["job_id"]
            assert replayed["status"] == "completed", replayed
        finally:
            polled.set()
            await owner
            await state_with_sim.settled()

    async def test_a_replay_leaves_the_record_as_it_was(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Replaying is a fact about a call, and the receipt's ``replayed``
        carries it. The record is not changed: everyone who reads the job later,
        the original submitter included, did not replay anything."""
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "replay-voice.cir")
        args = _args(deck, "replay-voice")

        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        assert "replayed" not in first
        await state_with_sim.job_registry.drain_pending()
        record = Store(work_dir).job_record(first["job_id"])
        before = record.read_bytes()

        replay = _assert_schema(await handle_run_experiments(args, state_with_sim))
        await state_with_sim.job_registry.drain_pending()

        assert replay["replayed"] is True
        assert record.read_bytes() == before
        recorded = await _status_payload(first["job_id"], state_with_sim)
        for payload in (replay, recorded):
            assert _observation_code(payload, "idempotent_replay") is None

    async def test_a_replay_in_another_process_leaves_the_owners_record_alone(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        live_peer_pid: int,
    ):
        """Only the process that owns a job writes its record.

        A replay from a second process loads the record while the job runs,
        and the owner can finish before the replay writes. Writing that copy
        back put a stale "running" over the owner's "completed", and the next
        reader, finding the owner gone, recovered the job as interrupted.
        """
        replayer = SessionState.create(
            state_with_sim.config, available=dict(state_with_sim.available_simulators)
        )
        # The owner's case finishes only when the replay is in flight, so the
        # replay always reads the record while the job is running.
        finish_owner: list[Callable[[], None]] = []
        fake_simulator(monkeypatch, delay_s=None, held=finish_owner)
        deck = _deck(work_dir / "foreign-replay.cir")
        args = _args(deck, "foreign-replay", wait_s=0)
        job_id = _assert_schema(await handle_run_experiments(args, state_with_sim))["job_id"]
        # The owner marks the case running once its launch thread hands back,
        # and writes the record then; drain that write, not the job, which is
        # held open until the replay.
        owner_job = state_with_sim.all_jobs[job_id]
        await await_until(lambda: owner_job.cases[0].status == "running")
        await state_with_sim.job_registry.drain_pending()
        record = Store(work_dir).job_record(job_id)

        def on_disk_status() -> str | None:
            # On Windows a record being replaced is briefly unreadable.
            try:
                return json.loads(record.read_text(encoding="utf-8"))["status"]
            except (OSError, ValueError):
                return None

        # The record as another process sees it: running, and owned by a live
        # process other than the one about to replay it.
        running = experiment_store.load_job(job_id, work_dir)
        assert running is not None and running.status == "running"
        running.owner_pid = live_peer_pid
        experiment_store.save_job(running)

        def owner_finishes_meanwhile(job, request_id: str, executable) -> None:
            finish_owner[0]()
            wait_until(
                lambda: on_disk_status() == "completed",
                what="the owner to record its completion",
            )
            experiment_runner_mod.verify_replay(job, request_id, executable)

        monkeypatch.setattr(experiments_mod, "verify_replay", owner_finishes_meanwhile)
        replay = _assert_schema(await handle_run_experiments(args, replayer))
        await replayer.job_registry.drain_pending()

        assert replayer.all_jobs[job_id].owner_pid == live_peer_pid, (
            "the replay loaded its own job"
        )
        assert replay["replayed"] is True
        assert on_disk_status() == "completed"

    async def test_different_payload_replay_conflicts(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "conflict.cir")
        first = _assert_schema(
            await handle_run_experiments(_args(deck, "conflicting-payload"), state_with_sim)
        )

        result = await handle_run_experiments(
            _args(deck, "conflicting-payload", lint="off", budget=500),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert result.is_error
        # Not retryable, so the reply leaves the false flag out.
        assert set(data["error"]) == {
            "code",
            "message",
            "stage",
            "commit_state",
        }
        assert data["error"] == {
            "code": "idempotency_conflict",
            # It names the job the id made and how to read it, so a caller who
            # changed the payload by accident has its results one call away.
            "message": (
                "request_id 'conflicting-payload' was already used for a different "
                f"request payload, and made experiment {first['job_id']}: read that job "
                "by its job_id (jobs, analyze_results), or submit this request under a "
                "new request_id"
            ),
            "stage": "submission",
            "commit_state": "not_started",
        }
        assert "control_token" not in data
        assert len(submissions) == 1


@pytest.mark.asyncio
class TestLeanReceipt:
    """The default receipt is the answer channel: every run row has the same
    keys whatever its status, and the caller's own attached-analysis request
    is echoed only under provenance."""

    async def test_produced_rows_keep_artifact_paths(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A caller reads a run's log from its row. With the key left off a
        produced row, a snippet reading it got an empty string and counted
        nothing in it."""
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "lean_rows.cir")

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "lean-rows"), state_with_sim)
        )

        (row,) = data["runs"]["items"]
        assert row["status"] == "produced"
        assert Path(row["raw"]).is_file() and Path(row["log"]).is_file()  # noqa: ASYNC240
        # The fake simulator's output names no build, and the run assigned
        # nothing, so the row says neither.
        assert "simulator_version" not in row
        assert "assignments" not in row

    async def test_a_row_names_the_raws_a_run_wrote_beside_its_raw(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A frequency response analysis's results are a raw of their own beside
        the run's; the row names it by kind, where it named only the run's raw."""
        fake_simulator(monkeypatch, beside=(".fra_1.raw",))
        deck = _deck(work_dir / "fra_rows.cir")

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "fra-rows"), state_with_sim)
        )

        (row,) = data["runs"]["items"]
        assert row["other_raws"] == {"fra_1": str(Path(row["raw"]).with_suffix(".fra_1.raw"))}

    async def test_run_fields_fetch_artifact_paths(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "lean_fetch.cir")

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "lean-fetch", run_fields=["case_id", "raw", "log"]),
                state_with_sim,
            )
        )

        (row,) = data["runs"]["items"]
        assert row["raw"] and row["log"]

    #: A path into a run row that no row on the page reaches.
    _ABSENT_RUN_FIELDS: ClassVar[list[str]] = ["case_id", "assignments.not_assigned"]

    @staticmethod
    def _absent_run_field_warnings(data: dict) -> list[str]:
        return [
            warning
            for warning in data.get("warnings", [])
            if warning.startswith("run_fields path 'assignments.not_assigned' is absent")
        ]

    async def test_a_run_field_no_row_reaches_is_said_by_the_receipt_and_its_runs_page(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "absent_field.cir")

        receipt = _assert_schema(
            await handle_run_experiments(
                _args(deck, "absent-field", run_fields=self._ABSENT_RUN_FIELDS), state_with_sim
            )
        )
        runs = (
            await handle_jobs(
                JobsInput.model_validate(
                    {
                        "action": "runs",
                        "job_id": receipt["job_id"],
                        "run_fields": self._ABSENT_RUN_FIELDS,
                    }
                ),
                state_with_sim,
            )
        ).structured_content
        assert runs is not None

        assert len(self._absent_run_field_warnings(receipt)) == 1, receipt
        assert len(self._absent_run_field_warnings(runs)) == 1, runs

    async def test_a_run_field_no_row_reaches_is_said_when_no_run_has_somewhere_to_write(
        self,
        config: ServerConfig,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """LTspice under WSL with no Windows-native directory fails every case
        before staging; that receipt pages its run rows like any other."""

        class WslLTspice(LTspice):
            spice_exe: ClassVar[list[str]] = ["/mnt/c/Program Files/ADI/LTspice/LTspice.exe"]

        state = SessionState.create(config, available={"ltspice": WslLTspice})
        monkeypatch.setattr(wsl, "is_wsl", lambda: True)
        monkeypatch.setattr(wsl, "get_windows_output_dir", lambda: None)
        deck = _deck(work_dir / "nowhere.cir")

        receipt = _assert_schema(
            await handle_run_experiments(
                _args(deck, "nowhere-to-write", run_fields=self._ABSENT_RUN_FIELDS), state
            )
        )

        assert [failure["code"] for failure in receipt["failures"]] == [
            "windows_native_storage_unavailable"
        ], receipt
        assert receipt["runs"]["items"] == [{"case_id": receipt["failures"][0]["case_id"]}]
        assert len(self._absent_run_field_warnings(receipt)) == 1, receipt

    @pytest.mark.parametrize(
        ("request_id", "run_fields"),
        [
            ("snapshot-projected", ["case_id", "assignments"]),
            ("snapshot-lean", None),
        ],
    )
    async def test_handler_projection_matches_the_same_neutral_snapshot(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        request_id: str,
        run_fields: list[str] | None,
    ):
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / f"{request_id}.cir")
        captured: list[receipts_mod.ReceiptSnapshot] = []
        snapshot_receipt = receipts_mod.snapshot_receipt

        def capture_snapshot(*args: Any, **kwargs: Any) -> receipts_mod.ReceiptSnapshot:
            snapshot = snapshot_receipt(*args, **kwargs)
            captured.append(snapshot)
            return snapshot

        # The dwell takes its snapshot through snapshot_receipt_live.
        monkeypatch.setattr(receipts_mod, "snapshot_receipt", capture_snapshot)
        request = (
            _args(deck, request_id, run_fields=run_fields)
            if run_fields is not None
            else _args(deck, request_id)
        )

        data = _assert_schema(
            await handle_run_experiments(
                request,
                state_with_sim,
            )
        )

        (snapshot,) = captured
        expected = receipts_mod.project_receipt_runs(snapshot, run_fields)
        # The same page, as a reply sends it: without the fields that say nothing.
        assert data["runs"] == as_sent(expected, "run_experiments")

    async def test_a_row_that_wrote_nothing_names_no_artifact(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A case that ended without output has no raw or log to name, and the
        reply leaves out a field that says nothing; its status says why."""
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "lean_blocked.cir", body="V1 in 0 1\nR1 out 1k\n.op\n.end\n")

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "lean-blocked"), state_with_sim)
        )

        (row,) = data["runs"]["items"]
        assert row["status"] != "produced"
        assert "raw" not in row and "log" not in row

    async def test_analysis_request_echo_is_provenance(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "lean_echo.cir")

        lean = _assert_schema(
            await _completed_analysis_receipt(
                _args(deck, "lean-echo", **_VARIED_ANALYSIS),
                state_with_sim,
            )
        )
        assert lean["analysis"]["status"] == "completed"
        assert "request" not in lean["analysis"]

        loud = _assert_schema(
            await _completed_analysis_receipt(
                _args(deck, "lean-echo", provenance=True, **_VARIED_ANALYSIS),
                state_with_sim,
            )
        )
        assert loud["analysis"]["request"] is not None

    async def test_attached_plot_hands_back_the_file_it_wrote(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A plot recipe attached to a run answered with a series count and no
        reachable handle, so the chart it had just written was unreachable and
        the caller had to build one by hand."""
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached_plot.cir")

        data = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-plot",
                    analyze={"recipes": [{"key": "p", "metric": "plot", "signals": ["V(out)"]}]},
                ),
                state_with_sim,
            )
        )

        assert data["analysis"]["status"] == "completed"
        _assert_attached_artifact(data, "p")


def _refused_submissions(state: SessionState, arguments: dict[str, Any]) -> dict[str, Any]:
    """The receipt each way into run_experiments answers a refused submission
    with: its handler, the server's dispatch, and the Python API."""
    # Read, so no reply carries the first-reply guide reminder after its hint.
    state.guide_read = True
    replies = {
        "handler": asyncio.run(
            handle_run_experiments(
                RunExperimentsInput.model_validate({**arguments, "request_id": "refused-1"}),
                state,
            )
        ),
        "mcp": asyncio.run(dispatch(state, "run_experiments", {**arguments, "request_id": "r-2"})),
    }
    receipts: dict[str, Any] = {}
    for door, result in replies.items():
        assert result.is_error and result.structured_content is not None, door
        receipts[door] = result.structured_content
    with pytest.raises(ApiCallError) as refused:
        SyncApi(state).run_experiments(**arguments, request_id="refused-3", wait=False)
    receipts["api"] = refused.value.payload
    return receipts


class TestSubmissionRefusalHints:
    """A submission refused before a job exists carries its failure kind's
    recovery step from the one table every surface reads (``errors.ERROR_HINTS``),
    after its message, as a jobs refusal does; a kind with none, or one that
    says its own recovery, carries the message alone."""

    def test_an_invalid_attached_recipe_carries_the_recipe_step(
        self, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        arguments = {
            "circuits": [{"path": str(_deck(work_dir / "bad_recipe.cir"))}],
            "analyze": {"recipes": [{"key": "x", "metric": "no_such_metric"}]},
        }
        for door, receipt in _refused_submissions(state_with_sim, arguments).items():
            error = receipt["error"]
            assert error["code"] == RecipeInvalidError.code, door
            assert receipt["hint"] == f"{error['message']}\n\n{ERROR_HINTS[RecipeInvalidError]}"
        assert submissions == []

    def test_no_simulator_carries_the_simulator_step(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        arguments = {"circuits": [{"path": str(_deck(work_dir / "no_sim.cir"))}]}
        for door, receipt in _refused_submissions(state_no_sim, arguments).items():
            error = receipt["error"]
            assert error["code"] == "submission_failed", door
            assert receipt["hint"] == f"{error['message']}\n\n{ERROR_HINTS[SimulationError]}"

    def test_a_refusal_that_names_its_own_recovery_carries_the_message_alone(
        self, state_with_sim: SessionState, work_dir: Path
    ):
        arguments = {
            "circuits": [{"path": str(_deck(work_dir / "unknown_sim.cir"))}],
            # A family this session did not detect: the refusal lists what it has.
            "execution": {"simulator": "xyce"},
        }
        for door, receipt in _refused_submissions(state_with_sim, arguments).items():
            assert receipt["hint"] == receipt["error"]["message"], door


@pytest.mark.asyncio
class TestAttachedBlockPreflight:
    """A malformed attached analyze block is refused BEFORE anything runs.

    Validated only at the analysis stage, a typo'd recipe burns the whole
    simulation cycle — and the corrected block changes the fingerprint, so
    the retry re-runs every case."""

    async def test_malformed_attached_block_refused_before_any_simulation(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "attached_bad.cir")
        bad = {"recipes": [{"key": "x", "metric": "no_such_metric"}]}

        result = await handle_run_experiments(
            _args(deck, "attached-bad", analyze=bad), state_with_sim
        )

        assert result.is_error
        assert "attached analyze block" in json.dumps(result.structured_content)
        assert submissions == []

        # The refusal left no durable record: the same id retries the same
        # way instead of replaying a failure or conflicting.
        again = await handle_run_experiments(
            _args(deck, "attached-bad", analyze=bad), state_with_sim
        )
        assert again.is_error
        assert submissions == []

    async def test_model_level_analyze_fault_also_refused_at_the_door(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "attached_dup.cir")
        recipe = {"key": "vout", "metric": "value", "expr": "V(out)", "at": "900u"}

        result = await handle_run_experiments(
            _args(
                deck,
                "attached-dup-key",
                analyze={"recipes": [recipe, {**recipe, "at": "800u"}]},
            ),
            state_with_sim,
        )

        assert result.is_error
        assert "attached analyze block" in json.dumps(result.structured_content)
        assert submissions == []

    async def test_a_repeated_group_by_entry_is_read_once_and_said(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Refused at the door before; a repeat asks for nothing extra.
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "attached_dup_group.cir")

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "attached-dup-group",
                    analyze={
                        "recipes": [
                            {"key": "vout", "metric": "value", "expr": "V(out)", "at": "900u"}
                        ],
                        "group_by": ["R1", "R1"],
                    },
                ),
                state_with_sim,
            )
        )

        assert "error" not in data, data.get("error")
        assert len(submissions) == 1
        assert "analyze.group_by repeated 'R1'; each is read once." in data["warnings"]


#: name -> (run_experiments arguments, the fingerprint 0.7.0 recorded for them).
_STORED: dict[str, tuple[dict[str, Any], str]] = {
    "random component rule": (
        {
            "request_id": "mc-1",
            "circuits": [{"path": "dut.cir"}],
            "variations": [
                {
                    "kind": "random",
                    "runs": 3,
                    "seed": 7,
                    "rules": [{"rule": "component", "target": "R1", "tolerance": 0.1}],
                }
            ],
        },
        "117cfc08db971afe7feb4a936561e8da1f04699dd19987e0bb155f7f3de4734c",
    ),
    "random, every rule kind": (
        {
            "request_id": "pin-random",
            "circuits": [{"path": "dut.cir", "id": "dut"}],
            "variations": [
                {
                    "kind": "random",
                    "id": "die",
                    "runs": 4,
                    "applies_to": ["dut"],
                    "rules": [
                        {
                            "rule": "component",
                            "target": "R*",
                            "tolerance": 0.05,
                            "distribution": "uniform",
                        },
                        {"rule": "param", "target": "vb", "tolerance": 0.01, "scale": "absolute"},
                        {"rule": "model", "target": "NMOS1", "param": "VTO", "tolerance": 0.02},
                        {"rule": "mismatch", "prefix": "M", "AVT": 3e-3, "AK": 0.01},
                    ],
                }
            ],
        },
        "2864941587b9eb6c2adc5468f0ec10ca3b23ce106660ea638f39b913d03a3f25",
    ),
    "assign then random": (
        {
            "request_id": "pin-assign-random",
            "circuits": [{"path": "dut.cir"}],
            "variations": [
                {
                    "kind": "assign",
                    "assign": {"R1": ["1k", "2k"], "C1": ["1n", "2n"]},
                    "combine": "zip",
                },
                {
                    "kind": "random",
                    "runs": 2,
                    "seed": 3,
                    "rules": [{"rule": "component", "target": "R1", "tolerance": 0.1}],
                },
            ],
            "execution": {"simulator": "ngspice"},
        },
        "ef716f2267fb6526e8545fbd9572b2573b17a0b20ac1b4f8d02e4d8ab4a4bd94",
    ),
    "pdk_native": (
        {
            "request_id": "pin-native",
            "circuits": [{"path": "dut.cir"}],
            "variations": [
                {
                    "kind": "pdk_native",
                    "id": "mc",
                    "runs": 2,
                    "seed": 1,
                    "profile": "sky130-e6f9c887-ngspice-v1",
                    "mode": "mismatch",
                }
            ],
        },
        "2700e4dca929beef1cece176f40f808585504b107ec6267e1bb34965494598b8",
    ),
}


class TestOptionalRequestId:
    """request_id may be omitted: a fresh id is generated per call, so a
    one-off run pays no idempotency ceremony, while an explicit id keeps the
    durable replay/conflict semantics on the same code path."""

    def test_omitted_request_id_autogenerates(self, work_dir: Path):
        args = RunExperimentsInput.model_validate(
            {"circuits": [{"path": str(work_dir / "a.cir"), "id": "dut"}]}
        )
        assert args.request_id.startswith("req_")

    def test_autogenerated_ids_never_collide_or_replay(self, work_dir: Path):
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        payload = {"circuits": [{"path": str(work_dir / "a.cir"), "id": "dut"}]}
        first = RunExperimentsInput.model_validate(payload)
        second = RunExperimentsInput.model_validate(payload)
        assert first.request_id != second.request_id
        assert canonical_fingerprint(first) != canonical_fingerprint(second)

    def test_explicit_request_id_is_preserved(self, work_dir: Path):
        assert _args(work_dir / "a.cir", "chosen-id").request_id == "chosen-id"

    def test_an_attached_analysis_hashes_the_recipes_the_caller_sent(self):
        """The durable idempotency key over a request carrying recipes.

        Typing `analyze.recipes` as the recipe union put a model annotation
        where plain dicts had been, and the fingerprint is a hash of the
        serialized request: had that serialization started filling in recipe
        defaults or reordering keys, every stored request index would point at
        a fingerprint no retry could reproduce, and every replay would come
        back a conflict. The pin includes the empty nested-instance selector
        and attached RAW plot/dialect fields; recipe dictionaries remain exactly authored.
        """
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        args = RunExperimentsInput.model_validate(
            {
                "request_id": "fingerprint-pin",
                "circuits": [{"path": "dut.cir"}],
                "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
                "analyze": {
                    "recipes": [
                        {
                            "key": "pm",
                            "metric": "stability",
                            "signal": "V(out)",
                            "reduce": ["min"],
                        },
                        {"key": "vout", "metric": "summary"},
                    ],
                    "group_by": ["R1"],
                    "include": {"per_run": {"limit": 7}, "fields": ["case_id"]},
                },
            }
        )

        assert args.strip_presentation()["analyze"]["recipes"] == [
            {"key": "pm", "metric": "stability", "signal": "V(out)", "reduce": ["min"]},
            {"key": "vout", "metric": "summary"},
        ]
        assert (
            canonical_fingerprint(args)
            == "8d5e2d07daeddf5f92339e9f999d441390c3bb830cbc16a88ed39d9478618861"
        )

    @pytest.mark.parametrize(
        ("payload", "recorded"),
        [pytest.param(payload, digest, id=name) for name, (payload, digest) in _STORED.items()],
    )
    def test_a_stored_request_keeps_the_fingerprint_it_was_recorded_under(
        self, payload: dict[str, Any], recorded: str
    ):
        """A retry of a stored request must hash as it did, or its request_id
        comes back a conflict. A defaulted field added to any model the request
        dumps changes those bytes unless strip_presentation leaves it out at
        its default: `sample_start` on a random entry did. Each pin is the hash
        the 0.7.0 release computed for these arguments."""
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        assert canonical_fingerprint(RunExperimentsInput.model_validate(payload)) == recorded

    def test_a_random_sample_start_is_left_out_at_0_and_a_native_one_is_kept(self):
        """The two entries treat a sample_start of 0 differently, each to keep
        the bytes it was recorded with: random entries were recorded before the
        field existed, pdk_native entries always had it. Any other start is a
        different experiment for either."""
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        random_entry, _ = _STORED["random component rule"]
        native_entry, _ = _STORED["pdk_native"]
        for payload, kept in ((random_entry, False), (native_entry, True)):
            args = RunExperimentsInput.model_validate(payload)
            (entry,) = args.strip_presentation()["variations"]
            assert ("sample_start" in entry) is kept
            moved = copy.deepcopy(payload)
            moved["variations"][0]["sample_start"] = 3
            later = RunExperimentsInput.model_validate(moved)
            assert canonical_fingerprint(later) != canonical_fingerprint(args)

    def test_simulator_draws_is_left_out_when_false_and_hashed_when_true(self):
        """A stored random request hashes as it did whether or not it spells
        simulator_draws at its default; asking ngspice to draw is a different
        experiment."""
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        payload, recorded = _STORED["random component rule"]
        for draws, same in ((False, True), (True, False)):
            spelled = copy.deepcopy(payload)
            spelled["variations"][0]["simulator_draws"] = draws
            fingerprint = canonical_fingerprint(RunExperimentsInput.model_validate(spelled))
            assert (fingerprint == recorded) is same

    def test_serializing_an_attached_block_raises_no_pydantic_warning(self):
        """Every submission dumps this block twice — for the fingerprint and
        for the persisted request. The declared union would make pydantic warn
        on each of those dumps about the plain dicts skipped validation left
        behind, so the block serializes them itself."""
        args = RunExperimentsInput.model_validate(
            {
                "request_id": "serializer-quiet",
                "circuits": [{"path": "dut.cir"}],
                "analyze": {"recipes": [{"key": "vout", "metric": "summary"}]},
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            args.strip_presentation()
            args.model_dump(mode="json")

    @pytest.mark.asyncio
    async def test_omitted_id_runs_echoes_and_stays_durable(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "auto_id.cir")
        args = RunExperimentsInput.model_validate(
            {
                "circuits": [{"path": str(deck), "id": "dut"}],
                "execution": {"wait_s": LIVENESS_S},
            }
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))
        assert data["request_id"] == args.request_id
        assert data["status"] == "completed"

        replay = _assert_schema(
            await handle_run_experiments(_args(deck, args.request_id), state_with_sim)
        )
        assert replay["job_id"] == data["job_id"]
        assert len(submissions) == 1


@pytest.mark.asyncio
class TestReplayRejectsChangedSources:
    """A reused request_id over an edited circuit must not return the old numbers.

    The canonical fingerprint covers the request arguments only, so nothing in
    it moves when a deck is edited: an identical payload over a changed circuit
    used to replay the earlier receipt as a confirmed success. That is the one
    failure that returns wrong data rather than a wrong field, so it fails
    closed on the digests the coordinator already recorded.
    """

    async def test_edited_deck_conflicts_instead_of_replaying(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "edited.cir")
        args = _args(deck, "edited-deck")
        await handle_run_experiments(args, state_with_sim)
        _deck(deck, "V1 in 0 1\nR1 in 0 2k\n.op\n.end\n")

        result = await handle_run_experiments(args, state_with_sim)
        data = _assert_schema(result)

        assert result.is_error
        assert data["error"]["code"] == "idempotency_conflict"
        assert str(deck) in data["error"]["message"]
        assert "control_token" not in data
        assert len(submissions) == 1

    async def test_edited_include_conflicts_with_the_root_deck_untouched(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(work_dir)
        args = _args(deck, "edited-include", lint="off")
        await handle_run_experiments(args, state_with_sim)
        root_bytes = deck.read_bytes()
        core = work_dir / "core.inc"
        core.write_text(".subckt core in out\nR1 in mid 2k\nC1 mid out 1n\n.ends\n")

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert deck.read_bytes() == root_bytes
        assert data["error"]["code"] == "idempotency_conflict"
        assert str(core) in data["error"]["message"]
        assert len(submitted) == 1

    async def test_unchanged_deck_and_include_still_replay(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(work_dir)
        args = _args(deck, "unchanged-include", lint="off")

        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        replay = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert replay["job_id"] == first["job_id"]
        assert replay["replayed"] is True
        assert len(submitted) == 1

    async def test_deleted_source_conflicts_rather_than_replaying(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "removed.cir")
        args = _args(deck, "removed-deck")
        await handle_run_experiments(args, state_with_sim)
        deck.unlink()

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert data["error"]["code"] == "idempotency_conflict"
        assert "no longer readable" in data["error"]["message"]
        assert str(deck) in data["error"]["message"]
        assert len(submissions) == 1

    async def test_edited_schematic_conflicts_though_its_export_is_untouched(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The .asc is the file the author edits, and nothing else moves with it.

        A schematic runs through an exported netlist, and a replay skips the
        export — so the snapshot the manifest recorded is still on disk, still
        byte-identical, and still describes the circuit as it was. Checking only
        that export is checking the one file an edit cannot reach.
        """
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        schematic = _schematic(work_dir / "amp.asc", "1k")
        _asc_exporter(state_with_sim)
        args = _args(schematic, "edited-schematic", provenance=True)
        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        (exported,) = _export_snapshots(first, work_dir)
        exported_bytes = exported.read_bytes()
        _schematic(schematic, "2k")

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert exported.read_bytes() == exported_bytes
        assert first["source"][0]["sha256"] != sha256_file(exported)
        assert data["error"]["code"] == "idempotency_conflict"
        assert str(schematic) in data["error"]["message"]
        assert len(submissions) == 1

    async def test_schematic_source_digest_describes_the_schematic(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A record that pairs the .asc's path with the .net's digest describes
        neither file, and no later reader can tell which one it meant."""
        fake_simulator(monkeypatch)
        schematic = _schematic(work_dir / "paired.asc", "3k")
        _asc_exporter(state_with_sim)

        data = _assert_schema(
            await handle_run_experiments(
                _args(schematic, "paired-digest", provenance=True), state_with_sim
            )
        )

        source = data["source"][0]
        assert source["path"] == str(schematic)
        assert source["sha256"] == sha256_file(schematic)

    async def test_unchanged_schematic_still_replays(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Adding the schematic to the manifest must not make every .asc replay a
        conflict — the export is regenerated per submission and never matches."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        schematic = _schematic(work_dir / "stable.asc", "4k7")
        _asc_exporter(state_with_sim)
        args = _args(schematic, "stable-schematic")

        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        replay = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert replay["job_id"] == first["job_id"]
        assert replay["replayed"] is True
        assert len(submissions) == 1

    async def test_live_include_conflicts_rather_than_replaying(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A file that was never digested cannot be shown to be unchanged.

        allow_live_includes already says the job cannot prove what those files
        held; a replay would make that claim a second time, later. It fails the
        way every other unprovable case here does — a re-run, not stale numbers.
        """
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        outside = work_dir.parent / f"{work_dir.name}-shared.inc"
        outside.write_text(".param supply=5\n")
        deck = _deck(
            work_dir / "live.cir",
            f'* live\n.include "{outside}"\nV1 in 0 {{supply}}\nR1 in 0 1k\n.op\n.end\n',
        )
        args = _args(deck, "live-include", lint="off", allow_live_includes=True)
        first = _assert_schema(await handle_run_experiments(args, state_with_sim))

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert first["outcome"] == "complete"
        assert data["error"]["code"] == "idempotency_conflict"
        assert str(outside) in data["error"]["message"]
        assert len(submissions) == 1

    async def test_record_without_source_digests_conflicts(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A record predating recorded digests must not replay as a match.

        Such a record carries no manifest to compare against at all, so there is
        no drift to find — the guard has to refuse it on the absence itself, or
        the fix is inert for exactly the jobs already sitting on disk. The deck
        is named so that no assertion here can pass on the filename instead of
        the message.
        """
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "older.cir")
        args = _args(deck, "older-record")
        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        await state_with_sim.job_registry.drain_pending()

        record = Store(work_dir).job_record(first["job_id"])
        stored = json.loads(record.read_text())
        for source in stored["sources"]:
            source["sha256"] = ""
            source["manifest"] = []
        record.write_text(json.dumps(stored))
        # Read by a session that never held the job, as a record an older
        # release left is: this session's own job answers for itself.
        other = SessionState.create(state_with_sim.config, available={"fake": FakeSim})

        data = _assert_schema(await handle_run_experiments(args, other))

        message = data["error"]["message"]
        assert data["error"]["code"] == "idempotency_conflict"
        assert "carries no source digest" in message
        # Not the drift path: nothing on disk changed, and a record with no
        # manifest cannot report that it did.
        assert "changed since" not in message
        assert len(submissions) == 1


# An export whose relative include names a file beside the schematic.
_INCLUDING_EXPORT = "* amp\n.include models.inc\nV1 in 0 1\nR1 in 0 {rval}\n.op\n.end\n"


def _schematic_with_include(state: SessionState, project_dir: Path) -> tuple[Path, Path]:
    """A schematic whose export includes ``models.inc`` from its own folder."""
    models = project_dir / "models.inc"
    models.write_text(".param rval=1k\n")
    install_fixed_exporter(state, _INCLUDING_EXPORT)
    return _schematic(project_dir / "amp.asc", "1k"), models


@pytest.mark.asyncio
class TestSchematicExportsLiveInTheStore:
    """The netlist a schematic runs as is kept in the store, not in the author's folder.

    LTspice writes ``<name>.net`` beside the sheet it exports, so a run exports
    a copy of the sheet staged in the store, and the snapshot it runs lives
    beside the job records that name it. Nothing is written beside the sheet.
    """

    async def test_a_schematic_run_writes_nothing_beside_it(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        project_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A hand-written netlist of the sheet's name beside it keeps its bytes."""
        fake_simulator(monkeypatch)
        schematic = _schematic(project_dir / "amp.asc", "1k")
        hand_written = project_dir / "amp.net"
        by_hand = b"* written by hand\nV1 in 0 1\nR1 in 0 5k\n.op\n.end\n"
        hand_written.write_bytes(by_hand)
        _asc_exporter(state_with_sim)

        data = _assert_schema(
            await handle_run_experiments(
                _args(schematic, "export-in-store", provenance=True), state_with_sim
            )
        )

        assert data["outcome"] == "complete"
        assert sorted(p.name for p in project_dir.iterdir()) == ["amp.asc", "amp.net"]  # noqa: ASYNC240
        assert hand_written.read_bytes() == by_hand
        snapshots = _export_snapshots(data, work_dir)
        assert [p.name.split(".run-")[0] for p in snapshots] == ["amp"]
        assert snapshots[0].is_file()

    async def test_a_relative_include_resolves_from_the_schematics_folder(
        self,
        state_with_sim: SessionState,
        project_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The schematic's ``.include models.inc`` names a file in its own folder.

        The export no longer sits in that folder, so staging has to resolve the
        reference against the schematic, and digest the file it finds there.
        """
        fake_simulator(monkeypatch)
        schematic, models = _schematic_with_include(state_with_sim, project_dir)

        data = _assert_schema(
            await handle_run_experiments(
                _args(schematic, "relative-include", provenance=True), state_with_sim
            )
        )

        assert data["outcome"] == "complete", data
        assert sorted(p.name for p in project_dir.iterdir()) == [  # noqa: ASYNC240
            "amp.asc",
            "models.inc",
        ]
        (entry,) = [e for e in data["source"][0]["manifest"] if e["path"] == str(models)]
        assert entry["staged"] is True
        assert entry["sha256"] == sha256_file(models)
        staged_deck = Path(data["source"][0]["staged_deck"]).read_text()  # noqa: ASYNC240
        assert f".include {entry['staged_path']}" in staged_deck

    async def test_an_edited_include_of_a_schematic_blocks_its_replay(
        self,
        state_with_sim: SessionState,
        project_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        schematic, models = _schematic_with_include(state_with_sim, project_dir)
        args = _args(schematic, "edited-include")
        first = _assert_schema(await handle_run_experiments(args, state_with_sim))
        models.write_text(".param rval=2k\n")

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert first["outcome"] == "complete"
        assert data["error"]["code"] == "idempotency_conflict"
        assert str(models) in data["error"]["message"]
        assert len(submissions) == 1

    async def test_a_store_outside_the_sandbox_still_runs_a_schematic(
        self,
        config: ServerConfig,
        work_dir: Path,
        project_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The sandbox admits the schematic; its export is the server's own file."""
        fake_simulator(monkeypatch)
        schematic = _schematic(project_dir / "amp.asc", "1k")
        state = SessionState.create(
            dataclasses.replace(
                config, allowed_paths=[project_dir], config_path=work_dir / "absent.toml"
            ),
            available={"fake": FakeSim},
        )
        _asc_exporter(state)

        data = _assert_schema(
            await handle_run_experiments(_args(schematic, "store-outside-sandbox"), state)
        )

        assert data["outcome"] == "complete", data
        assert not Store(work_dir).root.is_relative_to(project_dir)


@pytest.mark.asyncio
class TestAdmission:
    async def test_a_file_that_is_no_circuit_is_refused_before_a_job_exists(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The request is the caller's to fix, so it is refused whole, naming
        what a circuit is, rather than made into a job whose every case fails."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        notes = _deck(work_dir / "amp.txt", "V1 in 0 1\nR1 in 0 1k\n.op\n.end\n")

        data = _assert_schema(
            await handle_run_experiments(_args(notes, "not-a-circuit"), state_with_sim)
        )

        assert data["outcome"] == "failed", data
        error = data["error"]
        assert (error["code"], error["stage"], error["commit_state"]) == (
            "unsupported_file",
            "resolution",
            "not_started",
        )
        assert "amp.txt" in error["message"] and ".asc" in error["message"]
        assert submissions == []


@pytest.mark.asyncio
class TestLintModes:
    async def test_block_prevents_simulator_submission(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "blocked.cir",
            "V1 in 0 1\nR1 out 1k\n.op\n.end\n",
        )

        result = await handle_run_experiments(
            _args(
                deck,
                "lint-block",
                variations=[
                    {
                        "kind": "assign",
                        "assign": {"R1": ["1k", "2k"]},
                    }
                ],
            ),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert submissions == []
        assert data["completeness"]["skipped"] == 2
        assert data["failures"][0]["code"] == "lint_blocked"
        assert [item["assignments"]["R1"] for item in data["runs"]["items"]] == [
            "1k",
            "2k",
        ]

    @pytest.mark.parametrize("codec", ["cp1252", "utf-8"])
    async def test_micro_sign_reaches_the_simulator_as_u(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        codec: str,
    ):
        """The case deck the simulator reads spells a micro-sign suffix 'u'.

        Case decks are written as UTF-8, so before this a cp1252 0xB5 and a
        UTF-8 C2 B5 alike reached the simulator as C2 B5 — which LTspice XVII
        decodes as 'Âµ' and runs as no scale, 23µ as 23. The staged include
        the case deck points at is read by the simulator too.
        """
        fake_simulator(monkeypatch)
        stand_in = ExperimentRunner.submit_netlist
        submitted: list[bytes] = []

        def capture(self, netlist: Path, run_filename: str, callback, **kwargs):
            submitted.append(Path(netlist).read_bytes())
            return stand_in(self, netlist, run_filename, callback, **kwargs)

        monkeypatch.setattr(ExperimentRunner, "submit_netlist", capture)
        (work_dir / "core.inc").write_bytes("C1 out 0 23µ\n".encode(codec))
        deck = work_dir / "micro.cir"
        deck.write_bytes(
            '* rc\n.include "core.inc"\nV1 in 0 1\nR1 in out 1k\n.param tau=4.7µ\n'
            ".op\n.end\n".encode(codec)
        )

        data = _assert_schema(await handle_run_experiments(_args(deck, "micro"), state_with_sim))

        (case_deck,) = submitted
        assert b".param tau=4.7u\n" in case_deck
        include = next(
            line.split(None, 1)[1].strip().strip('"')
            for line in case_deck.decode("utf-8").splitlines()
            if line.startswith(".include")
        )
        assert await asyncio.to_thread(Path(include).read_bytes) == b"C1 out 0 23u\n"
        # The simulator reads 'u' as the source's µ meant, so nothing is reported.
        assert not [
            item for item in data.get("observations", []) if item["code"] == "micro_sign_folded"
        ]
        assert not [
            finding
            for block in data.get("lint", [])
            for finding in block["findings"]
            if finding["rule_id"].startswith("value-suffix")
        ]

    async def test_the_fold_is_reported_when_the_simulator_decodes_decks_as_cp1252(
        self,
        config: ServerConfig,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """On LTspice XVII the source's UTF-8 µ and the staged 'u' read
        differently, so the receipt says the staged copy is not the source."""

        class FakeXVII(FakeSim):
            # A program that does not exist: an installed XVII would also be
            # named by its file version in the evidence read below.
            spice_exe: ClassVar[list[str]] = ["C:\\fake\\LTC\\LTspiceXVII\\XVIIx64.exe"]

        state = SessionState.create(config, available={"ltspice": FakeXVII})
        fake_simulator(monkeypatch)
        deck = work_dir / "micro.cir"
        deck.write_bytes("* rc\nV1 in 0 1\nR1 in out 1k\nC1 out 0 23µ\n.op\n.end\n".encode())

        data = _assert_schema(await handle_run_experiments(_args(deck, "micro-xvii"), state))

        (folded,) = [item for item in data["observations"] if item["code"] == "micro_sign_folded"]
        assert folded["evidence"]["tokens"] == ["23µ"]
        assert folded["evidence"]["reader"] == FakeXVII.spice_exe[0]

    async def test_mis_decoded_micro_blocks_submission(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """'Âµ' is a UTF-8 micro sign read as cp1252: the simulator reads the
        bare number, a factor of 1e6 off, and says nothing."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        # UTF-8 on purpose: written in the platform default, cp1252 on Windows,
        # 'Âµ' becomes C2 B5 and reads back as a genuine UTF-8 micro sign.
        deck = work_dir / "mojibake.cir"
        deck.write_bytes("* rc\nV1 in 0 1\nC1 in 0 23Âµ\n.op\n.end\n".encode())

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "mojibake"), state_with_sim)
        )

        assert submissions == []
        assert data["failures"][0]["code"] == "lint_blocked"
        (finding,) = [
            finding
            for block in data["lint"]
            for finding in block["findings"]
            if finding["rule_id"] == "value-suffix-mojibake"
        ]
        assert finding["evidence"]["likely_intended"] == "23u"

    async def test_byte_85_in_an_8bit_deck_is_named_and_the_deck_still_runs(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The recorded deck whose comment holds byte 0x85: LTspice 26 ran a
        third resistor after it. The staged deck's codec reaches the linter,
        which names the card; a warning, so the deck is still submitted."""
        from tests.ltspice_recorder import INPUTS

        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = work_dir / "byte_85.cir"
        deck.write_bytes((INPUTS / "deck" / "byte_85_in_comment.cir").read_bytes())

        data = _assert_schema(await handle_run_experiments(_args(deck, "byte-85"), state_with_sim))

        assert len(submissions) == 1
        (finding,) = [
            finding
            for block in data["lint"]
            for finding in block["findings"]
            if finding["rule_id"] == "byte-85-ltspice"
        ]
        assert finding["severity"] == "warning"
        assert finding["evidence"]["read_as_cards"] == ["R3 b 0 1k"]

    async def test_valid_ltspice_device_forms_reach_the_simulator(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A bandgap core under its own title: an area-factored BJT pair, a
        subckt called with ``params:``, comma-continued initial conditions and
        a behavioural resistor. Every card is one LTspice runs, so the default
        lint mode submits the deck instead of refusing it."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "bandgap.cir",
            "Bandgap core\n"
            ".model QN NPN\n"
            ".subckt load a b params: R=1k\nR1 a b {R}\n.ends load\n"
            "V1 vdd 0 1.8\n"
            "Q1 vdd vdd e1 QN\n"
            "Q2 vdd vdd e2 QN 8 IC=0.7,1\n"
            "X1 e1 0 load params: R=10k\n"
            "X2 e2 0 load params: R=12k\n"
            "B1 vdd 0 R=V(vdd)*1k\n"
            ".op\n.end\n",
        )

        data = _assert_schema(await handle_run_experiments(_args(deck, "bandgap"), state_with_sim))

        assert len(submissions) == 1
        assert "lint" not in data

    async def test_warn_proceeds_and_preserves_findings(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "warn.cir",
            "V1 in 0 1\nR1 in 0 1M\n.op\n.end\n",
        )

        result = await handle_run_experiments(
            _args(deck, "lint-warn", lint="warn"),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert len(submissions) == 1
        assert any(
            finding["rule_id"] == "suffix-mega-milli" for finding in data["lint"][0]["findings"]
        )

    async def test_a_step_deck_on_ngspice_is_told_the_sweep_will_not_happen(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """ngspice ignores .step in batch mode and reports no error, so the run
        comes back complete having swept nothing. The default lint mode has to
        say so — this is the deck's only warning that the answer is one point,
        not a curve."""
        from spicelib.simulators.ngspice_simulator import NGspiceSimulator

        state_with_sim.available_simulators["ngspice"] = NGspiceSimulator
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "stepped.cir",
            "V1 in 0 1\nR1 in 0 {r}\n.param r=1k\n.step param r 1k 10k 1k\n.op\n.end\n",
        )

        result = await handle_run_experiments(
            _args(
                deck,
                "ngspice-step",
                execution={"wait_s": LIVENESS_S, "simulator": "ngspice"},
            ),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert len(submissions) == 1
        finding = next(
            item for item in data["lint"][0]["findings"] if item["rule_id"] == "step-ngspice"
        )
        assert "variations" in finding["evidence"]["reason"]

    async def test_block_resolves_models_through_staged_includes(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Windows-native staging spells the root deck's include references in
        Windows form, which nothing on the Linux side can re-read from disk.
        The staged include closure itself must satisfy the model lookup: the
        include here defines the only subckt the deck instantiates, and a
        model-missing false positive would refuse a perfectly runnable deck.
        """
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        (work_dir / "amp.inc").write_text(".subckt AMP a b\nRA a b 1k\n.ends AMP\n")
        deck = _deck(
            work_dir / "with_include.cir",
            '* with include\n.include "amp.inc"\nX1 in 0 AMP\nV1 in 0 1\n.op\n.end\n',
        )
        route = resolve_experiment_paths

        def windows_native(working_dir, job_id, circuit_id, simulator):
            return dataclasses.replace(
                route(working_dir, job_id, circuit_id, simulator),
                windows_native=True,
            )

        monkeypatch.setattr(experiments_mod, "resolve_experiment_paths", windows_native)
        monkeypatch.setattr(
            wsl, "to_windows_path", lambda path: "Z:" + str(path).replace("/", "\\")
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "staged-include-models"),
                state_with_sim,
            )
        )

        assert len(submissions) == 1
        assert data["outcome"] == "complete"
        assert "failures" not in data

    async def test_a_directive_with_a_bracket_left_open_runs_and_is_reported(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Staging and the linter split each directive into parts, and one they
        could not split stopped the run with the lexer's error, as a retryable
        submission failure. The deck runs, and each such card is reported."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "open.cir",
            "* t\nV1 in 0 1\nR1 in 0 1k\n.save V(in\n.param r={1k\n.tran 0 1m )\n.end\n",
        )

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "open-directive"), state_with_sim)
        )

        assert len(submissions) == 1, json.dumps(data)[:3000]
        assert [
            finding["at"]["line"]
            for finding in data["lint"][0]["findings"]
            if finding["rule_id"] == "unreadable-card"
        ] == [4, 5, 6]

    # With no space after its name the card was not taken for an include, and
    # was neither refused nor staged.
    @pytest.mark.parametrize("card", ['.include "models.lib', '.include"models.lib'])
    async def test_an_include_whose_path_cannot_be_read_is_refused_at_its_line(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        card: str,
    ):
        """Staging cannot tell which file an include with its quote left open
        names, so it cannot stage or check it: the circuit fails with the line
        and the fix, not with the lexer's error as a retryable failure."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "open_include.cir",
            f"* t\nV1 in 0 1\nR1 in 0 1k\n{card}\n.op\n.end\n",
        )

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "open-include"), state_with_sim)
        )

        assert submissions == []
        row = data["failures"][0]
        assert row["code"] == "include_unstaged", row
        assert "line 4" in row["message"], row
        assert 'Add a closing "' in row["message"], row

    async def test_off_skips_linter(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "off.cir",
            "V1 in 0 1\nR1 in 0 1M\n.op\n.end\n",
        )

        result = await handle_run_experiments(
            _args(deck, "lint-off", lint="off"),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert len(submissions) == 1
        # No findings (linting was off) -> no lint entry at all; an empty
        # per-circuit row is ceremony the lean receipt no longer carries.
        assert "lint" not in data


@pytest.mark.asyncio
class TestPerCircuitFailuresAndAccounting:
    async def test_multi_circuit_failure_is_isolated_and_ordered(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        valid = _deck(work_dir / "valid.cir")
        missing = work_dir / "missing.cir"
        args = RunExperimentsInput.model_validate(
            {
                "request_id": "mixed-circuits",
                "circuits": [
                    {"path": str(valid), "id": "valid"},
                    {"path": str(missing), "id": "missing"},
                ],
                "execution": {"wait_s": LIVENESS_S},
            }
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert len(submissions) == 1
        assert data["outcome"] == "partial"
        assert data["completeness"]["expanded"] == 2
        assert [item["circuit"] for item in data["runs"]["items"]] == [
            "valid",
            "missing",
        ]
        assert [item["run_index"] for item in data["runs"]["items"]] == [0, 1]
        assert data["failures"][0]["case_id"] == "missing-case-0000"

    async def test_a_mismatch_refusal_inside_a_subcircuit_keeps_its_code(
        self,
        config: ServerConfig,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """An ngspice run whose mismatch rule reaches a level 1 device inside a
        subcircuit is refused before anything is submitted, since ngspice takes
        the draw as delvto and mulu0 on BSIM3 and BSIM4 only, and the case
        carries the refusal's own code rather than submission_failed."""
        state = SessionState.create(
            config, available={"ngspice": type("NGspiceSimulator", (FakeSim,), {})}
        )
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(
            work_dir / "wrapped.cir",
            "* wrapped fet\n.subckt cell d g s\nM0 d g s s n W=10u L=1u\n"
            ".model n NMOS(level=1 VTO=0.7 KP=100u)\n.ends cell\n"
            "X1 out g 0 cell\nV1 out 0 1\nVg g 0 1.5\n.op\n.end\n",
        )
        mismatch = {
            "kind": "random",
            "runs": 1,
            "seed": 1,
            "rules": [{"rule": "mismatch", "prefix": "X", "AVT": 5e-3}],
        }

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "wrapped-mismatch", lint="off", variations=[mismatch]), state
            )
        )

        assert submissions == []
        (failure,) = data["failures"]
        assert failure["code"] == "unsupported_model"

    async def test_an_ltspice_mismatch_inside_a_subcircuit_copies_the_devices_model(
        self,
        config: ServerConfig,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """On LTspice a device inside a subcircuit takes its draw as its own copy
        of its model, with vth0 shifted and u0 scaled, inside a private copy of
        the subcircuit. The other instance keeps the subcircuit as written."""
        state = SessionState.create(config, available={"ltspice": type("LTspice", (FakeSim,), {})})
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _deck(
            work_dir / "wrapped.cir",
            "* wrapped fets\n" + MINI_FET + "XM1 o1 g 0 0 minifet W=1u L=0.15u\n"
            "XM2 o2 g 0 0 minifet W=1u L=0.15u\nV1 o1 0 1\nV2 o2 0 1\nVg g 0 0.9\n.op\n.end\n",
        )
        mismatch = {
            "kind": "random",
            "runs": 1,
            "seed": 1,
            "rules": [
                {
                    "rule": "mismatch",
                    "instance": ["XM1", "m0"],
                    "AVT": 5e-3,
                    "AK": 0.02,
                    "vth_param": "VTH0",
                    "k_param": "U0",
                }
            ],
        }

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "ltspice-nested", lint="off", variations=[mismatch]), state
            )
        )

        assert not data.get("failures")
        (netlist,) = submitted
        hierarchy = load_hierarchy(str(netlist), None, SemanticProfile("ltspice", None))
        rows = {row.instance: row for row in hierarchy.instances}
        (drawn,) = rows[("XM1", "m0")].model_family
        (kept,) = rows[("XM2", "m0")].model_family
        assert rows[("XM2",)].model_name == "minifet"
        assert kept.name == "minifet_model"
        assert parse_model_params(kept.raw) == {"LEVEL": 54, "VTH0": 0.7, "U0": 0.06}
        copy = rows[("XM1",)].model_name or ""
        assert (drawn.source.definition or "").casefold() == copy.casefold() != "minifet"
        params = parse_model_params(drawn.raw)
        assert 1e-6 < abs(params["VTH0"] - 0.7) < 0.1
        assert 1e-6 < abs(params["U0"] / 0.06 - 1) < 0.5

    async def test_ids_from_file_stems_are_made_valid_and_unique(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # A stem was refused as invalid_circuit_id ("amp.v2") or as
        # duplicate_circuit_id (two "amp" files), although the caller never
        # wrote an id. The server picked the name, so it now makes one that
        # works and says which.
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        (work_dir / "a").mkdir()
        (work_dir / "b").mkdir()
        first = _deck(work_dir / "a" / "amp.cir")
        second = _deck(work_dir / "b" / "amp.cir")
        dotted = _deck(work_dir / "amp.v2.cir")
        args = RunExperimentsInput.model_validate(
            {
                "request_id": "stem-ids",
                "circuits": [{"path": str(p)} for p in (first, second, dotted)],
                "execution": {"wait_s": LIVENESS_S},
            }
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert "error" not in data, data.get("error")
        assert len(submissions) == 3
        assert [item["circuit"] for item in data["runs"]["items"]] == ["amp", "amp-2", "amp_v2"]
        derived = {
            item["evidence"]["circuit_id"]: item["detail"]
            for item in data["observations"]
            if item["code"] == "circuit_id_derived"
        }
        assert set(derived) == {"amp-2", "amp_v2"}
        assert "'amp' is another circuit's id" in derived["amp-2"]
        assert "'amp.v2' is not a valid id" in derived["amp_v2"]

    async def test_an_id_the_caller_wrote_is_still_validated(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "amp.cir")
        for circuits, code in (
            ([{"path": str(deck), "id": "amp.v2"}], "invalid_circuit_id"),
            (
                [{"path": str(deck), "id": "amp"}, {"path": str(deck), "id": "AMP"}],
                "duplicate_circuit_id",
            ),
        ):
            args = RunExperimentsInput.model_validate(
                {"request_id": f"caller-id-{code}", "circuits": circuits}
            )
            data = _assert_schema(await handle_run_experiments(args, state_with_sim))
            assert data["error"]["code"] == code
        assert submissions == []

    async def test_case_deck_keeps_staged_relative_includes_reachable(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []

        def submit(self, netlist: Path, run_filename: str, callback, **_kwargs):
            submitted.append(netlist)
            raw, log = fake_artifact_paths(self.output_folder, run_filename)
            raw.write_bytes(b"Title: mock")
            log.write_text("ok")
            outcome = RunOutcome(str(raw), str(log), raw.stat().st_size, None)
            self.loop.call_soon_threadsafe(callback, outcome)
            return object()

        monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
        (work_dir / "support.inc").write_text(".param supply=1\n")
        deck = _deck(
            work_dir / "relative.cir",
            '* relative\n.include "support.inc"\nV1 in 0 {supply}\nR1 in 0 1k\n.op\n.end\n',
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "relative-include"),
                state_with_sim,
            )
        )

        assert data["outcome"] == "complete"
        assert (submitted[0].parent / "support.inc").is_file()

    async def test_asc_without_exporter_is_accounted(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        schematic = _deck(work_dir / "missing-exporter.asc", "Version 4\n")

        result = await handle_run_experiments(
            _args(schematic, "asc-unavailable"),
            state_with_sim,
        )
        data = _assert_schema(result)

        assert submissions == []
        assert data["failures"][0]["code"] == "asc_export_unavailable"
        assert data["completeness"]["failed"] == 1

    async def test_terminal_counters_reconcile(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Every requested run lands in exactly one counter, failures included.

        Four values over two circuits: the simulator aborts two of the first
        circuit's runs, and none of the second's reach it because its file is
        missing. The counters account for all eight, and the outcome reports
        the shortfall.
        """
        values = ["1k", "2k", "3k", "4k"]
        aborted = {1, 3}
        submitted: list[int] = []

        def log_for(index: int) -> str | None:
            submitted.append(index)
            return "Fatal Error: the run aborted\n" if index in aborted else None

        _per_case_simulator(monkeypatch, log_for)
        deck = _deck(work_dir / "grid.cir")
        args = RunExperimentsInput.model_validate(
            {
                "request_id": "counter-grid",
                "circuits": [
                    {"path": str(deck), "id": "grid"},
                    {"path": str(work_dir / "missing.cir"), "id": "missing"},
                ],
                "variations": [{"kind": "assign", "assign": {"R1": values}}],
                "execution": {"wait_s": LIVENESS_S},
            }
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))
        counts = data["completeness"]

        assert sorted(submitted) == list(range(len(values)))
        assert counts["expanded"] == 2 * len(values)
        assert counts["produced"] == len(values) - len(aborted)
        assert counts["failed"] == len(aborted) + len(values)
        assert (counts["cancelled"], counts["skipped"]) == (0, 0)
        assert (
            counts["produced"] + counts["failed"] + counts["cancelled"] + counts["skipped"]
            == counts["expanded"]
        )
        assert data["outcome"] == "partial"
        statuses = [item["status"] for item in data["runs"]["items"]]
        assert statuses.count("produced") == counts["produced"]
        assert statuses.count("failed") == counts["failed"]

    async def test_recent_circuit_is_noted_explicitly(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "recent.cir")
        note = AsyncMock()
        monkeypatch.setattr(state_with_sim, "note_recent_circuit", note)

        result = await handle_run_experiments(
            _args(deck, "recent-note"),
            state_with_sim,
        )
        _assert_schema(result)

        note.assert_awaited_once_with(deck.resolve())


def _failing_simulator(
    monkeypatch: pytest.MonkeyPatch, log_text: str, *, pass_deck: bool = False
) -> None:
    """Every case aborts the way the simulator aborts: non-zero exit, .fail log.

    ``pass_deck`` hands the outcome collector the deck and simulator the real
    ``submit_netlist`` does, for the classifications that read them.
    """

    def submit(self, netlist: Path, run_filename: str, callback, **_kwargs):
        log = fake_artifact_paths(self.output_folder, run_filename)[1].with_suffix(".fail")
        log.write_text(log_text)
        extra = {"netlist": netlist, "simulator": self.simulator_class} if pass_deck else {}
        self.loop.call_soon_threadsafe(
            callback,
            collect_run_outcome(
                ".", str(log), logs=captured_completion_facts(log.parent, log), **extra
            ),
        )
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)


def _per_case_simulator(
    monkeypatch: pytest.MonkeyPatch, log_for: Callable[[int], str | None]
) -> None:
    """Every case aborts with its OWN log, the way a real Monte Carlo aborts,
    except where ``log_for`` returns None: that case produces.

    Each case runs a different deck, so each writes a different abort time and a
    different node-voltage dump. A stub that hands every case one fixed string
    can only exercise the byte-identical path.

    The log is chosen by the case's own run index, read off the run token, not
    by a submission counter: cases are submitted in parallel, so a counter hands
    case N whichever log the race decides and no assertion about a particular
    case's numbers can hold.
    """
    counter = itertools.count()

    def submit(self, _netlist: Path, run_filename: str, callback, **_kwargs):
        stem = Path(run_filename).stem
        match = re.search(r"_case_(\d+)", stem)
        raw, log = fake_artifact_paths(self.output_folder, run_filename)
        text = log_for(int(match.group(1)) if match else next(counter))
        if text is None:
            raw.write_bytes(b"Title: mock")
            log.write_text("ok")
            outcome = RunOutcome(str(raw), str(log), raw.stat().st_size, None)
        else:
            fail = log.with_suffix(".fail")
            fail.write_text(text)
            outcome = collect_run_outcome(
                ".", str(fail), logs=captured_completion_facts(fail.parent, fail)
            )
        self.loop.call_soon_threadsafe(callback, outcome)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)


def _convergence_abort_log(index: int) -> str:
    """One LTspice convergence abort, carrying this case's own numeric state."""
    return (
        "Time step too small; "
        f"time = {1.7e-5 + index * 3.1e-7:.6e}, timestep = {1.2e-19 / (index + 1):.4e}\n"
        "Last Node Voltages:\n"
        f"V(out) = {0.51 + index * 0.017:.6f}\n"
        f"V(n001) = {1.83 - index * 0.023:.6f}\n"
    )


def _failure_messages(data: dict, expected: set[str]) -> str:
    """Each failure row whose code a test did not expect, with its message, so
    an assertion about the failure channel names the cause it did not expect."""
    rows = [
        f"{row['code']}: {row.get('message', '')}"
        for row in data.get("failures", [])
        if row["code"] not in expected
    ]
    codes = [row["code"] for row in data.get("failures", [])]
    return f"failure codes {codes}; unexpected: {rows}"


@pytest.mark.asyncio
class TestFailureChannel:
    """What a caller learns from a batch that failed the same way N times."""

    async def test_identical_failures_collapse_into_one_counted_row(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The channel the budget ladder may never trim must bound itself.

        Twelve cases failing for one reason is one fact and twelve copies of a
        20-line log excerpt; the row names its cases and its true count so
        nothing is rounded away by the collapse.
        """
        _failing_simulator(
            monkeypatch,
            "Direct Newton iteration failed to find operating point.\n"
            "Time step too small; time = 1.2e-06, timestep = 1e-18\n",
        )
        deck = _deck(work_dir / "stiff.cir")
        args = _args(
            deck,
            "collapsing-failures",
            variations=[{"kind": "assign", "assign": {"R1": [f"{n}k" for n in range(1, 13)]}}],
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert data["completeness"]["expanded"] == 12
        assert data["completeness"]["failed"] == 12
        assert len(data["failures"]) == 1, _failure_messages(data, {"convergence_failed"})
        row = data["failures"][0]
        assert row["count"] == 12
        assert len(row["case_ids"]) == 10
        assert row["case_id"] == row["case_ids"][0]
        assert json.dumps(data["failures"]).count("Time step too small") == 1

    async def test_one_cause_collapses_even_though_every_case_logged_its_own_numbers(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The scenario the bound exists for: a Monte Carlo that will not converge.

        Every case has different component values, so every case aborts at a
        different instant with a different node-voltage dump — the excerpts are
        never byte-identical, and a verbatim key groups nothing. One cause has
        to arrive as one row whatever the numbers in it say.
        """
        _per_case_simulator(monkeypatch, _convergence_abort_log)
        deck = _deck(work_dir / "diverging.cir")
        args = _args(
            deck,
            "varying-convergence-failures",
            variations=[{"kind": "assign", "assign": {"R1": [f"{n}k" for n in range(1, 13)]}}],
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        assert data["completeness"]["failed"] == 12
        assert len(data["failures"]) == 1
        row = data["failures"][0]
        assert row["count"] == 12
        assert len(row["case_ids"]) == 10
        # One excerpt on the wire, and it is a real one rather than a rewritten
        # summary — the numbers a caller sees belong to the case named first.
        assert json.dumps(data["failures"]).count("Last Node Voltages") == 1
        assert _convergence_abort_log(0).splitlines()[0] in row["message"]

    async def test_two_causes_stay_two_rows_under_the_same_normalization(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Folding the numbers must not fold the diagnosis with them."""

        def log_for(index: int) -> str:
            if index % 2:
                return _convergence_abort_log(index)
            return (
                f"Error on line {index + 2} : q1 c b e mystery "
                'Unable to find definition of model "mystery"\n'
            )

        _per_case_simulator(monkeypatch, log_for)
        deck = _deck(work_dir / "mixed-causes.cir")
        args = _args(
            deck,
            "mixed-cause-failures",
            variations=[{"kind": "assign", "assign": {"R1": [f"{n}k" for n in range(1, 9)]}}],
        )

        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        by_code = {row["code"]: row for row in data["failures"]}
        expected = {"missing_model", "convergence_failed"}
        assert set(by_code) == expected, _failure_messages(data, expected)
        assert by_code["missing_model"]["count"] == 4
        assert by_code["convergence_failed"]["count"] == 4

    async def test_a_classified_failure_carries_its_code_and_recovery_route(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _failing_simulator(
            monkeypatch,
            "Time step too small; time = 1.2e-06, timestep = 1e-18\n",
        )
        deck = _deck(work_dir / "stiff-one.cir")

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "classified-failure"), state_with_sim)
        )

        row = data["failures"][0]
        assert row["code"] == "convergence_failed"
        assert "reltol" in row["hint"]

    async def test_ngspice_include_failure_names_the_ngbehavior_fix(
        self,
        work_dir: Path,
        config,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """ngspice reports a dropped .lib section as a missing include file.

        Its compatibility modes read ``.lib <file> <section>`` as two plain
        includes, so a PDK corner select fails with a message that says nothing
        about the mode that caused it. The pre-flight lint catches this when it
        can see the directive; this is the same fact after the run, for a deck
        whose lint the caller turned off or whose sectioned .lib arrived through
        an include.
        """
        # The spicelib default; set explicitly because it is process-wide state
        # another test may have overridden.
        monkeypatch.setattr(NGspiceSimulator, "_compatibility_mode", "kiltpsa")
        state = SessionState.create(config, available={"ngspice": NGspiceSimulator})
        _failing_simulator(
            monkeypatch,
            "Error: Could not find include file tt\n",
            pass_deck=True,
        )
        (work_dir / "models.lib").write_text(".lib tt\n.model nmos nmos level=1\n.endl\n")
        deck = _deck(
            work_dir / "corner.cir",
            "* pdk corner\n.lib models.lib tt\nV1 in 0 1\nR1 in 0 1k\n.op\n.end\n",
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "ngspice-lib-section", lint="off"),
                state,
            )
        )

        row = data["failures"][0]
        assert row["code"] == "ngspice_lib_section"
        assert row["evidence"]["ngbehavior"] == "kiltpsa"
        assert "ngbehavior" in row["hint"]
        assert "hsa" in row["hint"]

    async def test_missing_model_failure_names_the_unresolved_reference(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _failing_simulator(
            monkeypatch,
            'Error on line 2 : q1 c b e mystery Unable to find definition of model "mystery"\n',
        )
        deck = _deck(work_dir / "unresolved.cir")

        data = _assert_schema(
            await handle_run_experiments(_args(deck, "missing-model-failure"), state_with_sim)
        )

        row = data["failures"][0]
        assert row["code"] == "missing_model"
        assert row["evidence"] == {"missing_refs": ["mystery"]}
        # The recovery is a model search over the simulator's own libraries,
        # which the failure names rather than running on the agent's behalf.
        assert "model query" in row["hint"]
        assert "simulator's own libraries" in row["hint"]


@pytest.mark.asyncio
class TestAttachedAnalysis:
    """The analyze block runs on the real recipes, not a stub."""

    async def test_recipes_and_group_by_run_end_to_end(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached.cir")

        data = _assert_schema(
            await _completed_analysis_receipt(
                _args(deck, "attached-analysis", **_VARIED_ANALYSIS),
                state_with_sim,
            )
        )

        analysis = data["analysis"]
        assert analysis["status"] == "completed", analysis["error"]
        result = analysis["result"]
        assert result is not None, analysis
        assert "items" not in result["coverage"]["missing_cases"]
        # Real recipe output, addressed by the recipe key the caller chose.
        groups = result["results"]["vout"]["groups"]
        assert sorted(group["by"]["R1"] for group in groups) == ["1k", "2k"]
        assert all(group["count"] == 1 for group in groups)
        assert all(
            entry["stat"] == "mean" and entry["value"] is not None
            for group in groups
            for entry in group["reduced"]
        )
        assert result["coverage"]["runs_analyzed"] == 2

    async def test_include_block_reaches_the_analysis_engine(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The include block is the caller's only lever over what comes back.

        A recipe with 'reduce' returns reductions alone unless per_run is asked
        for, so the rows are proof the block was forwarded rather than accepted
        and dropped — a silent drop leaves the response looking exactly like a
        caller who never asked.
        """
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-include.cir")
        analysis = {
            **_VARIED_ANALYSIS["analyze"],
            "include": {"per_run": {"limit": 5}, "signals_available": True},
        }

        data = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-include",
                    variations=_VARIED_ANALYSIS["variations"],
                    analyze=analysis,
                ),
                state_with_sim,
            )
        )

        result = data["analysis"]["result"]
        assert result is not None, data["analysis"]
        entry = result["results"]["vout"]
        assert entry["per_run"]["returned"] == 2
        assert {row["run_index"] for row in entry["per_run"]["items"]} == {0, 1}
        assert result["signals_available"]

    async def test_all_steps_reaches_the_attached_analysis(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The point of the hoist is that attached and standalone read the same
        steps, so the attached half has to honour 'all_steps' on its own.

        Dropped, every attached analysis quietly falls back to the first step
        while the standalone tool keeps reading every one.
        """
        recorded_fixture_simulator(monkeypatch, "ltspice_step_tran")
        deck = _deck(work_dir / "attached-steps.cir")
        recipes = [{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}]

        every = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-all-steps",
                    analyze={
                        "recipes": recipes,
                        "all_steps": True,
                        "include": {"per_run": {"limit": 20}},
                    },
                ),
                state_with_sim,
            )
        )
        rows = every["analysis"]["result"]["results"]["v"]["per_run"]["items"]
        assert [row["step_index"] for row in rows] == [0, 1, 2]

        # Absent, the same job reads the first step only — which is what makes
        # the row list above evidence the argument was forwarded.
        first = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-first-step",
                    analyze={"recipes": recipes, "include": {"per_run": {"limit": 20}}},
                ),
                state_with_sim,
            )
        )
        first_rows = first["analysis"]["result"]["results"]["v"]["per_run"]["items"]
        assert [row["step_index"] for row in first_rows] == [0]

    async def test_attached_step_selection_matches_the_standalone_tool(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Same job, same selection, same numbers — whichever door asked."""
        recorded_fixture_simulator(monkeypatch, "ltspice_step_tran")
        deck = _deck(work_dir / "attached-one-step.cir")
        recipes = [{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}]
        selection = {"axis": "r", "value": 22}

        attached = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-step-parity",
                    analyze={
                        "recipes": recipes,
                        "step": selection,
                        "include": {"per_run": {"limit": 20}},
                    },
                ),
                state_with_sim,
            )
        )
        standalone = await handle_analyze_results(
            AnalyzeResultsInput.model_validate(
                {
                    "sources": [{"job_id": attached["job_id"], "runs": "all", "label": "dut"}],
                    "recipes": recipes,
                    "step": selection,
                    "include": {"per_run": {"limit": 20}},
                }
            ),
            state_with_sim,
        )
        assert standalone.structured_content is not None

        def _rows(result: dict[str, Any]) -> list[tuple[Any, Any]]:
            items = result["results"]["v"]["per_run"]["items"]
            return [(row["step_index"], row["value"]) for row in items]

        assert _rows(attached["analysis"]["result"]) == _rows(standalone.structured_content)
        assert [index for index, _ in _rows(attached["analysis"]["result"])] == [1]

    async def test_replay_projects_nested_content_from_the_neutral_snapshot(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-neutral.cir")
        base = {
            "recipes": [{"key": "summary", "metric": "summary"}],
        }

        lean = _assert_schema(
            await _completed_analysis_receipt(
                _args(deck, "attached-neutral", analyze=base),
                state_with_sim,
            )
        )
        wide = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-neutral",
                    analyze={**base, "include": {"fields": ["value"]}},
                ),
                state_with_sim,
            )
        )

        assert wide["request_id"] == lean["request_id"]
        assert wide["replayed"] is True

        lean_value = lean["analysis"]["result"]["results"]["summary"]["values"][0]["value"]
        wide_value = wide["analysis"]["result"]["results"]["summary"]["values"][0]["value"]
        assert not any(isinstance(value, (dict, list)) for value in lean_value.values())
        assert any(isinstance(value, (dict, list)) for value in wide_value.values())
        missing = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-neutral",
                    analyze={
                        **base,
                        "include": {"fields": ["value.not_recorded"]},
                    },
                ),
                state_with_sim,
            )
        )
        warning = missing["analysis"]["result"]["results"]["summary"]["warnings"][-1]
        assert "value.not_recorded" in warning
        assert "absent from every row" in warning
        assert "keys present" in warning
        job = state_with_sim.all_jobs[lean["job_id"]]
        assert job.analysis.result is not None
        assert job.analysis.result["kind"] == store.KIND_ANALYSIS_SNAPSHOT
        assert job.analysis.request is not None
        assert job.analysis.request["include"] is None

    async def test_a_field_named_with_an_underscore_is_found_by_both_doors(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Every random case carries '_random_seed' and '_random_run' in its
        assignments. The attached analysis checks a projection against a key
        outline saved with the result, which left out every key starting with
        '_' at any depth, so it warned that these paths were absent from every
        row while each row it returned carried them. analyze_results checks
        the rows themselves and never warned; both must give the same answer."""
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-underscore.cir")
        recipes = [{"key": "summary", "metric": "summary"}]
        fields = ["assignments._random_seed", "assignments._random_run"]
        variations = [
            {
                "kind": "random",
                "runs": 2,
                "seed": 11,
                "rules": [{"rule": "component", "target": "R1", "tolerance": 0.1}],
            }
        ]

        attached = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-underscore",
                    variations=variations,
                    analyze={"recipes": recipes, "include": {"fields": fields}},
                ),
                state_with_sim,
            )
        )
        standalone = await handle_analyze_results(
            AnalyzeResultsInput.model_validate(
                {
                    "sources": [{"job_id": attached["job_id"], "runs": "all"}],
                    "recipes": recipes,
                    "include": {"fields": fields},
                }
            ),
            state_with_sim,
        )
        assert standalone.structured_content is not None

        for result in (attached["analysis"]["result"], standalone.structured_content):
            block = result["results"]["summary"]
            assert [row["assignments"] for row in block["values"]] == [
                {"_random_seed": 11, "_random_run": 0},
                {"_random_seed": 11, "_random_run": 1},
            ]
            assert not any("absent" in warning for warning in block.get("warnings", []))

    async def test_projection_survives_the_attached_continuation_and_replay_view_change(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-pages.cir")
        analyze_request = {
            "recipes": [{"key": "summary", "metric": "summary"}],
            "include": {"per_run": {"limit": 1}, "fields": ["value"]},
        }
        first = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-pages",
                    variations=[{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
                    analyze=analyze_request,
                ),
                state_with_sim,
            )
        )
        result = first["analysis"]["result"]
        page = result["results"]["summary"]["per_run"]
        assert page["returned"] == 1 and page["next_cursor"] is not None
        assert set(page["items"][0]) == {"value"}
        assert any(isinstance(value, (dict, list)) for value in page["items"][0]["value"].values())

        continuation = AnalyzeResultsInput.model_validate(
            {
                "continue": {
                    "result_set_id": result["result_set_id"],
                    "cursor": page["next_cursor"],
                }
            }
        )
        continued = await analyze_mod.handle_analyze_results(continuation, state_with_sim)
        assert continued.structured_content is not None
        continued_page = continued.structured_content["results"]["summary"]["per_run"]
        assert set(continued_page["items"][0]) == {"value"}
        assert continued_page["items"][0] == page["items"][0]
        assert any(
            isinstance(value, (dict, list))
            for value in continued_page["items"][0]["value"].values()
        )

        changed = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-pages",
                    variations=[{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
                    analyze={
                        **analyze_request,
                        "include": {"per_run": {"limit": 1}, "fields": ["case_id"]},
                    },
                ),
                state_with_sim,
            )
        )
        changed_cursor = changed["analysis"]["result"]["results"]["summary"]["per_run"][
            "next_cursor"
        ]
        changed_page = await analyze_mod.handle_analyze_results(
            AnalyzeResultsInput.model_validate(
                {
                    "continue": {
                        "result_set_id": changed["analysis"]["result"]["result_set_id"],
                        "cursor": changed_cursor,
                    }
                }
            ),
            state_with_sim,
        )
        assert changed_page.structured_content is not None
        (row,) = changed_page.structured_content["results"]["summary"]["per_run"]["items"]
        assert set(row) == {"case_id"} or set(row) - {"value"} == {"case_id"}

    async def test_budget_answer_reconstructs_values_independent_of_requested_page(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        original_trace_names = DecodedRaw.get_trace_names

        def wide_trace_names(raw: DecodedRaw) -> list[str]:
            return [
                *original_trace_names(raw),
                *(f"budget_trace_{index:03d}" for index in range(500)),
            ]

        monkeypatch.setattr(DecodedRaw, "get_trace_names", wide_trace_names)
        deck = _deck(work_dir / "attached-answer.cir")
        variations = [{"kind": "assign", "assign": {"R1": ["1k", "2k", "3k"]}}]
        recipe = [{"key": "vout", "metric": "value", "expr": "V(out)", "at": "900u"}]
        expected_result = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "attached-answer-expected",
                    variations=variations,
                    analyze={"recipes": recipe},
                ),
                state_with_sim,
            )
        )["analysis"]["result"]
        expected = expected_result["results"]["vout"]["values"]

        request = _args(
            deck,
            "attached-answer-budget",
            variations=variations,
            analyze={
                "recipes": recipe,
                "include": {
                    "per_run": {"limit": 1},
                    "signals_available": True,
                },
            },
        )
        full = _assert_schema(await _completed_analysis_receipt(request, state_with_sim))
        replay = _assert_schema(await _completed_analysis_receipt(request, state_with_sim))
        assert replay["replayed"] is True
        await state_with_sim.job_registry.drain_pending()
        job = state_with_sim.all_jobs[full["job_id"]]
        assert job.analysis.result is not None
        assert "answer_top" not in job.analysis.result
        snapshot_identity = job.analysis.result
        pristine_snapshot = copy.deepcopy(job.analysis.result)
        pristine_job = copy.deepcopy(experiment_store.serialize_job(job))
        # A budget cuts the analysis' lists; it drops nothing the request
        # asked for and leaves the job's record as it was.
        answer = _assert_schema(
            await _completed_analysis_receipt(
                request.model_copy(update={"budget": 1500}),
                state_with_sim,
            )
        )
        assert job.analysis.result is snapshot_identity
        assert job.analysis.result == pristine_snapshot
        assert experiment_store.serialize_job(job) == pristine_job
        assert not [item for item in answer["observations"] if item["code"] == "budget_truncated"]
        answer_result = answer["analysis"]["result"]
        assert answer_result["outcome"] == expected_result["outcome"]
        assert answer_result["coverage"] == expected_result["coverage"]
        assert answer_result["signals_available"]
        rows = list(answer_result["results"]["vout"]["per_run"]["items"])
        entry = answer_result["cut"].get("/results/vout/per_run/items")
        while entry is not None and "next" in entry:
            page = await analyze_mod.handle_analyze_results(
                AnalyzeResultsInput.model_validate(
                    {
                        "continue": {
                            "result_set_id": answer_result["result_set_id"],
                            "cursor": entry["next"],
                        }
                    }
                ),
                state_with_sim,
            )
            assert page.structured_content is not None
            rows.extend(page.structured_content["results"]["vout"]["per_run"]["items"])
            entry = page.structured_content["cut"]["/results/vout/per_run/items"]
        assert rows == expected

    async def test_successful_analysis_does_not_report_partial(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-complete.cir")

        data = _assert_schema(
            await _completed_analysis_receipt(
                _args(deck, "attached-complete", **_VARIED_ANALYSIS),
                state_with_sim,
            )
        )

        assert data["completeness"]["produced"] == data["completeness"]["expanded"] == 2
        assert data["outcome"] == "complete"
        assert data["status"] == "completed"

    async def test_failed_analysis_keeps_a_run_complete_outcome(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-bad.cir")
        # A malformed block is refused before submission now, so a STAGE-time
        # failure needs the analysis itself to fail — patched through
        # tools.analyze, the seam the callback deliberately resolves late.
        analyze = {
            "recipes": [{"key": "vout", "metric": "value", "expr": "V(out)", "at": "900u"}],
        }

        async def exploding_engine(args, state):
            raise ValueError("analysis failure injected by test")

        monkeypatch.setattr(analyze_mod, "capture_attached_analysis", exploding_engine)
        data = _assert_schema(
            await _completed_analysis_receipt(
                _args(deck, "attached-bad-request", analyze=analyze),
                state_with_sim,
            )
        )

        # The runs are what `outcome` describes; the analysis failure has its
        # own field, its own observation, and a hint that points at both.
        assert data["outcome"] == "complete"
        assert data["completeness"]["produced"] == 1
        assert data["completeness"]["failed"] == 0
        assert data["analysis"]["status"] == "failed"
        assert "analysis failure injected by test" in data["analysis"]["error"]
        assert [item["code"] for item in data["analysis"]["observations"]] == ["analysis_failed"]
        assert "attached analysis failed" in data["hint"]
        # The coordinator still records the stage failure on the job status.
        assert data["status"] == "completed_with_failures"

    async def test_wait_for_runs_returns_before_analysis_finishes(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "attached-wait.cir")
        released = asyncio.Event()
        real_capture = analyze_mod.capture_attached_analysis

        async def gated(args, state):
            await released.wait()
            return await real_capture(args, state)

        monkeypatch.setattr(analyze_mod, "capture_attached_analysis", gated)

        receipt = _assert_schema(
            await handle_run_experiments(
                _args(deck, "attached-wait", wait_s=0.0, **_VARIED_ANALYSIS),
                state_with_sim,
            )
        )
        job_id = receipt["job_id"]

        runs_done = await _jobs_wait(state_with_sim, job_id, "runs", LIVENESS_S)
        assert "timed_out" not in runs_done
        assert runs_done["status"] == "analyzing"

        # timing: asserts this wait times out while the analysis is held
        still_analyzing = await _jobs_wait(state_with_sim, job_id, "all", 0.05)
        assert still_analyzing["timed_out"] is True

        released.set()
        # A bound on liveness, not speed: each read the analysis makes is a
        # parser process, whose startup alone varies by interpreter and host.
        finished = await _jobs_wait(state_with_sim, job_id, "all", 30.0)
        assert "timed_out" not in finished
        assert finished["status"] == "completed"
        assert finished["analysis_status"] == "completed"


_CORE_INC = ".subckt core in out\nR1 in mid 1k\nC1 mid out 1n\n.ends\n"
_FACTORED_ROOT = '* factored\n.include "core.inc"\nV1 in 0 1\nX1 in out core\n.op\n.end\n'


def _recording_simulator(monkeypatch: pytest.MonkeyPatch, submitted: list[Path]) -> None:
    """Instant simulator that records the case deck it was handed."""

    def submit(self, netlist: Path, run_filename: str, callback, **_kwargs):
        submitted.append(Path(netlist))
        raw, log = fake_artifact_paths(self.output_folder, run_filename)
        raw.write_bytes(b"Title: mock")
        log.write_text("ok")
        outcome = RunOutcome(str(raw), str(log), raw.stat().st_size, None)
        self.loop.call_soon_threadsafe(callback, outcome)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)


def _include_targets(netlist: Path) -> list[Path]:
    """Resolve a deck's include references without the production resolver."""
    targets: list[Path] = []
    for line in netlist.read_text().splitlines():
        parts = line.split()
        if parts and parts[0].casefold() in {".include", ".inc"}:
            raw = Path(parts[1].strip('"'))
            targets.append(raw if raw.is_absolute() else netlist.parent / raw)
    return targets


def _factored_deck(work_dir: Path, *, core: str = _CORE_INC, root: str = _FACTORED_ROOT) -> Path:
    (work_dir / "core.inc").write_text(core)
    return _deck(work_dir / "factored.cir", root)


@pytest.mark.asyncio
class TestMonteCarloSampleIdentity:
    _RULE: ClassVar[dict[str, Any]] = {"rule": "component", "target": "R1", "tolerance": 0.1}

    @staticmethod
    def _draws(data: dict) -> list[float]:
        return [item["assignments"]["random:component:R1"] for item in data["runs"]["items"]]

    async def test_a_seedless_monte_carlo_records_the_seed_that_reproduces_it(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """With no seed the server chooses one and records it on every case as
        '_random_seed'; a later request with that seed draws the same values.
        Before, an omitted seed meant fresh entropy and a run nobody could
        repeat."""
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "mc.cir")

        first = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "mc-seedless",
                    variations=[{"kind": "random", "runs": 3, "rules": [self._RULE]}],
                ),
                state_with_sim,
            )
        )
        (seed,) = {item["assignments"]["_random_seed"] for item in first["runs"]["items"]}
        again = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "mc-reseeded",
                    variations=[
                        {"kind": "random", "runs": 3, "seed": seed, "rules": [self._RULE]}
                    ],
                ),
                state_with_sim,
            )
        )

        assert self._draws(again) == self._draws(first)
        assert len(set(self._draws(first))) == 3

    async def test_a_retried_seedless_request_returns_its_job_not_a_conflict(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The seed the server chooses is not part of the caller's request, so a
        retry of the same seedless request under the same request_id replays
        the job it made, with the same seed, instead of refusing a mismatch."""
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "mc.cir")
        variations = [{"kind": "random", "runs": 2, "rules": [self._RULE]}]

        first = _assert_schema(
            await handle_run_experiments(
                _args(deck, "mc-retry", variations=variations), state_with_sim
            )
        )
        retry = _assert_schema(
            await handle_run_experiments(
                _args(deck, "mc-retry", variations=variations), state_with_sim
            )
        )

        assert retry["job_id"] == first["job_id"]
        assert self._draws(retry) == self._draws(first)

    async def test_samples_that_computed_the_same_numbers_are_reported(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The stand-in simulator writes one recorded raw for every case, as a
        deck whose draws reach nothing it saves would: each sample's raw
        computed the same numbers, so the receipt says so, naming the samples,
        rather than presenting three runs as a distribution."""
        recorded_fixture_simulator(monkeypatch)
        deck = _deck(work_dir / "same.cir")

        data = _assert_schema(
            await _completed_analysis_receipt(
                _args(
                    deck,
                    "mc-same",
                    variations=[{"kind": "random", "runs": 3, "seed": 2, "rules": [self._RULE]}],
                ),
                state_with_sim,
            )
        )

        (observation,) = [o for o in data["observations"] if o["code"] == "identical_samples"]
        assert observation["detail"].startswith("All samples of dut computed the same results")
        (group,) = observation["evidence"]["groups"]
        assert group == {"circuit": "dut", "samples": 3}
        assert not any(o["code"] == "samples_not_compared" for o in data["observations"])

    async def test_a_sample_whose_raw_exceeds_the_size_limit_is_reported_not_compared(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The digest reads a sample's raw within ``[simulation] max_raw_mb``:
        a raw larger than that is not read, the sample still counts as
        produced, and the receipt says it was not compared. The raw is a
        recording padded past 1 MiB with the blank lines a reader skips after
        the last plot, so without the limit it digests as the recording does."""
        recording = FIXTURES_DIR / "ltspice_tran_rc.raw"
        oversized = work_dir / "oversized.raw"
        oversized.write_bytes(recording.read_bytes() + "\n".encode("utf-16-le") * 600_000)
        assert oversized.stat().st_size > 1024 * 1024
        replaying_simulator(monkeypatch, oversized, FIXTURES_DIR / "ltspice_tran_rc.log")
        state_with_sim.config.max_raw_mb = 1
        deck = _deck(work_dir / "big.cir")

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "mc-oversized",
                    variations=[{"kind": "random", "runs": 2, "seed": 3, "rules": [self._RULE]}],
                ),
                state_with_sim,
            )
        )

        assert data["status"] == "completed", data
        job = state_with_sim.all_jobs[data["job_id"]]
        assert [case.status for case in job.cases] == ["produced", "produced"]
        assert [case.result_digest for case in job.cases] == [None, None]
        (observation,) = [o for o in data["observations"] if o["code"] == "samples_not_compared"]
        assert observation["evidence"] == {"count": 2}

    async def test_a_sample_that_never_ran_still_records_how_to_replay_it(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A case skipped after its variations expanded but before it was drawn
        (here by a blocking lint finding) keeps its sample index and the seed
        the server chose, so a caller can send that sample again once the deck
        is fixed."""
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "blocked.cir", "V1 in 0 1\nR1 out 1k\n.op\n.end\n")

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "mc-blocked",
                    variations=[
                        {
                            "kind": "random",
                            "id": "die",
                            "runs": 2,
                            "sample_start": 4,
                            "rules": [self._RULE],
                        }
                    ],
                ),
                state_with_sim,
            )
        )

        assert submissions == []
        assert data["failures"][0]["code"] == "lint_blocked"
        rows = [item["assignments"] for item in data["runs"]["items"]]
        assert [row["_random_run"] for row in rows] == [4, 5]
        assert [row["_random_id"] for row in rows] == ["die", "die"]
        (seed,) = {row["_random_seed"] for row in rows}
        assert isinstance(seed, int)


@pytest.mark.asyncio
class TestVariationsReachIntoIncludes:
    """A component only reachable through .include is still a sweep target.

    Factoring a circuit into a reusable core used to cost the ability to vary
    anything in it, which pushed authors into promoting every value they might
    later sweep to a top-level .param before they knew which ones those were.
    """

    async def test_included_component_is_targetable(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(work_dir)

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-assign",
                    lint="off",
                    variations=[{"kind": "assign", "assign": {"R1": ["2k"]}}],
                ),
                state_with_sim,
            )
        )

        assert data["outcome"] == "complete"
        assert data["completeness"]["produced"] == 1
        staged_core = _include_targets(submitted[0])[0]
        assert "R1 in mid 2k" in staged_core.read_text()

    async def test_each_case_edits_its_own_copy_of_the_include(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(work_dir)

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-isolation",
                    lint="off",
                    variations=[{"kind": "assign", "assign": {"R1": ["2k", "3k"]}}],
                ),
                state_with_sim,
            )
        )

        assert data["completeness"]["produced"] == 2
        cores = [_include_targets(path)[0] for path in sorted(submitted, key=lambda p: p.name)]
        assert cores[0] != cores[1]
        assert "R1 in mid 2k" in cores[0].read_text()
        assert "R1 in mid 3k" in cores[1].read_text()

    async def test_authored_include_is_never_written(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(work_dir)

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-readonly",
                    lint="off",
                    variations=[{"kind": "assign", "assign": {"R1": ["2k", "3k"]}}],
                ),
                state_with_sim,
            )
        )

        # Both cases really did edit the include, so an untouched original is
        # evidence of staging and not of a run that never got that far.
        assert data["completeness"]["produced"] == 2
        assert all("core.inc" in str(_include_targets(path)[0]) for path in submitted)
        assert (work_dir / "core.inc").read_text() == _CORE_INC
        assert not (work_dir / "case-0000__core.inc").is_file()
        assert not (work_dir / "case-0001__core.inc").is_file()

    async def test_root_deck_declaration_wins_over_an_include(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(
            work_dir,
            root=(
                '* factored\n.include "core.inc"\nV1 in 0 1\nR1 in out 1k\nX1 out 0 core\n'
                ".op\n.end\n"
            ),
        )

        _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-root-wins",
                    lint="off",
                    variations=[{"kind": "assign", "assign": {"R1": ["2k"]}}],
                ),
                state_with_sim,
            )
        )

        assert "R1 in out 2k" in submitted[0].read_text()
        staged_core = _include_targets(submitted[0])[0]
        assert "R1 in mid 1k" in staged_core.read_text()

    async def test_two_includes_declaring_the_target_name_both_files(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        (work_dir / "left.inc").write_text(".subckt left in out\nR1 in out 1k\n.ends\n")
        (work_dir / "right.inc").write_text(".subckt right in out\nR1 in out 2k\n.ends\n")
        deck = _deck(
            work_dir / "two-cores.cir",
            '* two cores\n.include "left.inc"\n.include "right.inc"\nV1 in 0 1\n'
            "X1 in mid left\nX2 mid 0 right\n.op\n.end\n",
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-ambiguous",
                    lint="off",
                    variations=[{"kind": "assign", "assign": {"R1": ["2k"]}}],
                ),
                state_with_sim,
            )
        )

        assert submissions == []
        failure = data["failures"][0]
        assert failure["code"] == "ambiguous_target"
        assert "left.inc" in failure["message"]
        assert "right.inc" in failure["message"]

    async def test_random_rule_reaches_an_included_component(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        deck = _factored_deck(work_dir)

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-random",
                    lint="off",
                    variations=[
                        {
                            "kind": "random",
                            "runs": 2,
                            "seed": 11,
                            "rules": [{"rule": "component", "target": "R1", "tolerance": 0.1}],
                        }
                    ],
                ),
                state_with_sim,
            )
        )

        assert data["completeness"]["produced"] == 2
        values = [
            _include_targets(path)[0].read_text().split("R1 in mid ")[1].split()[0]
            for path in sorted(submitted, key=lambda p: p.name)
        ]
        assert len(set(values)) == 2
        assert all(float(value) != 1000.0 for value in values)

    async def test_random_entries_on_different_circuits_share_one_job(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # Refused per call before, so two designs could not be Monte-Carlo'd
        # in one job; one random entry per circuit is the rule that holds.
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        first, second = _deck(work_dir / "a.cir"), _deck(work_dir / "b.cir")

        def entry(circuit: str, runs: int) -> dict[str, Any]:
            return {
                "kind": "random",
                "runs": runs,
                "seed": 5,
                "applies_to": [circuit],
                "rules": [{"rule": "component", "target": "R1", "tolerance": 0.1}],
            }

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    first,
                    "random-per-circuit",
                    lint="off",
                    circuits=[{"path": str(first), "id": "a"}, {"path": str(second), "id": "b"}],
                    variations=[entry("a", 2), entry("b", 3)],
                ),
                state_with_sim,
            )
        )

        assert "error" not in data, data.get("error")
        assert data["completeness"]["produced"] == 5
        assert len(submitted) == 5

        refused = _assert_schema(
            await handle_run_experiments(
                _args(
                    first,
                    "random-same-circuit",
                    lint="off",
                    circuits=[{"path": str(first), "id": "a"}, {"path": str(second), "id": "b"}],
                    variations=[entry("a", 2), {**entry("b", 2), "applies_to": ["a", "b"]}],
                ),
                state_with_sim,
            )
        )
        assert refused["error"]["code"] == "multiple_random_variations"
        assert "'a'" in refused["error"]["message"]
        assert len(submitted) == 5

    @pytest.mark.parametrize(
        ("available", "execution", "fix"),
        [
            pytest.param({"fake": FakeSim}, {}, "set execution.simulator", id="not-ngspice"),
            pytest.param(
                {"ngspice": type("NGspiceSimulator", (FakeSim,), {})},
                {"simulator": "ngspice", "recoverable": True, "simulator_seed": 17},
                "drop one of them",
                id="one-seed-for-every-case",
            ),
        ],
    )
    async def test_simulator_draws_refuse_before_any_job_where_they_cannot_draw(
        self,
        config: ServerConfig,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        available: dict[str, type],
        execution: dict[str, Any],
        fix: str,
    ):
        """simulator_draws seeds ngspice's own random functions, so a run on
        another simulator, or one that seeds every case alike, is refused
        before a job is recorded, naming the fix."""
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        state = SessionState.create(config, available=available)
        deck = _deck(work_dir / "a.cir")

        refused = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "simulator-draws-refused",
                    lint="off",
                    execution={"wait_s": LIVENESS_S, **execution},
                    variations=[{"kind": "random", "runs": 2, "seed": 3, "simulator_draws": True}],
                ),
                state,
            )
        )

        assert refused["error"]["code"] == "simulator_draws_unsupported"
        assert fix in refused["error"]["message"]
        assert not state.all_jobs
        assert not submitted

    async def test_two_level_include_chain_resolves_and_is_rewired(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        submitted: list[Path] = []
        _recording_simulator(monkeypatch, submitted)
        (work_dir / "core.inc").write_text(_CORE_INC)
        (work_dir / "mid.inc").write_text('.include "core.inc"\n')
        deck = _deck(
            work_dir / "nested.cir",
            '* nested\n.include "mid.inc"\nV1 in 0 1\nX1 in out core\n.op\n.end\n',
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(
                    deck,
                    "include-nested",
                    lint="off",
                    variations=[{"kind": "assign", "assign": {"R1": ["7k"]}}],
                ),
                state_with_sim,
            )
        )

        assert data["outcome"] == "complete"
        staged_mid = _include_targets(submitted[0])[0]
        assert staged_mid.name == "case-0000__mid.inc"
        staged_core = _include_targets(staged_mid)[0]
        assert staged_core.name == "case-0000__core.inc"
        assert "R1 in mid 7k" in staged_core.read_text()


class TestReceiptWeight:
    """A receipt carries what the caller acts on; provenance is opt-in.

    Provenance was 29% of the bytes in one measured experiment receipt —
    absolute paths repeated four ways and a digest per staged file, none of
    which a caller opens, because the analysis tools address runs by job_id.
    """

    async def test_provenance_is_absent_by_default_and_returned_on_request(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "weight.cir")

        lean = _assert_schema(await handle_run_experiments(_args(deck, "lean-1"), state_with_sim))
        source = lean["source"][0]
        assert "sha256" not in source
        assert "staged_deck" not in source
        assert "manifest" not in source
        assert "linter_version" not in source
        # The count survives, so "how many files were staged" is still answerable
        # without naming every one of them.
        assert source["staged_files"] >= 1
        # What the caller acts on is untouched.
        assert source["circuit"] == "dut"
        # The job names its simulator once, at its own level.
        assert lean["simulator"] == "fake"  # the key the session holds it under
        assert "simulator" not in source

        full = _assert_schema(
            await handle_run_experiments(_args(deck, "full-1", provenance=True), state_with_sim)
        )
        full_source = full["source"][0]
        assert full_source["sha256"]
        assert full_source["staged_deck"]
        assert full_source["manifest"]
        assert full_source["linter_version"]

    async def test_dropping_provenance_actually_shrinks_the_payload(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "shrink.cir")

        lean = _assert_schema(
            await handle_run_experiments(_args(deck, "shrink-lean"), state_with_sim)
        )
        full = _assert_schema(
            await handle_run_experiments(
                _args(deck, "shrink-full", provenance=True), state_with_sim
            )
        )
        assert len(json.dumps(lean)) < len(json.dumps(full))

    async def test_run_fields_projects_rows_and_preserves_nesting(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        fake_simulator(monkeypatch)
        deck = _deck(work_dir / "proj.cir")

        args = _args(
            deck,
            "proj-1",
            variations=[{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
            run_fields=["case_id", "assignments"],
        )
        data = _assert_schema(await handle_run_experiments(args, state_with_sim))

        rows = data["runs"]["items"]
        assert rows, "expected the sweep to produce runs"
        for row in rows:
            assert set(row) == {"case_id", "assignments"}
            # Nesting is preserved, not flattened.
            assert isinstance(row["assignments"], dict)

    async def test_asking_for_provenance_replays_rather_than_conflicting(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Verbosity chooses how a receipt reads, not what runs.

        If it reached the idempotency fingerprint, re-reading an existing
        receipt with the audit trail turned on would be rejected as a changed
        request — refusing the caller exactly when they want to see more.
        """
        submissions: list[str] = []
        fake_simulator(monkeypatch, submissions)
        deck = _deck(work_dir / "verbosity.cir")

        lean = _assert_schema(
            await handle_run_experiments(_args(deck, "verbosity-1"), state_with_sim)
        )
        again = _assert_schema(
            await handle_run_experiments(
                _args(deck, "verbosity-1", provenance=True, run_fields=["case_id"]),
                state_with_sim,
            )
        )

        assert again.get("error") is None, "a verbosity change is not a conflict"
        assert again["job_id"] == lean["job_id"], "expected a replay of the same job"
        assert len(submissions) == 1, "the replay must not re-run anything"
        assert again["source"][0]["sha256"], "the replay honours the new verbosity"

    async def test_a_live_include_is_reported_even_without_provenance(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """An unprovable input is a disclosure, not provenance trivia.

        Stripping the manifest wholesale would turn "this job cannot prove what
        it ran against" into silence, which is the one thing the lean receipt
        must not do.
        """
        fake_simulator(monkeypatch)
        outside = work_dir.parent / "outside_core.inc"
        outside.write_text("R9 in 0 1k\n")
        # A stageable include alongside the live one: without both, "keep only
        # the notable entries" is indistinguishable from "keep every entry".
        inside = work_dir / "inside_core.inc"
        inside.write_text("R8 in 0 2k\n")
        deck = _deck(
            work_dir / "live.cir",
            f"* live\n.include {inside}\n.include {outside}\nV1 in 0 1\n.op\n.end\n",
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "live-1", allow_live_includes=True), state_with_sim
            )
        )
        entries = [e for src in data["source"] for e in src.get("manifest", [])]
        assert entries, "the live include must still be disclosed"
        assert all(e["live"] or e["reason"] for e in entries), (
            "a lean receipt keeps only manifest entries that say something"
        )
        assert not any(str(inside) == e["path"] for e in entries), (
            "the ordinary staged include is bulk, not a disclosure"
        )

    async def test_the_server_default_budget_keeps_a_requested_provenance_echo(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Asking for provenance is what makes a receipt big enough to trip the
        budget — a default that answers by deleting it revokes an opt-in nobody
        chose to trade away."""
        fake_simulator(monkeypatch)
        state_with_sim.config.default_budget = 100
        deck = _deck(work_dir / "provenance-budget.cir")

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "provenance-under-default", provenance=True), state_with_sim
            )
        )

        # The default's trim found nothing with content to take, so nothing
        # says the receipt was reduced.
        assert _observation_code(data, "budget_truncated") is None
        assert data["source"][0]["sha256"] == sha256_file(deck)

    async def test_the_server_default_budget_keeps_a_staging_disclosure(
        self,
        state_with_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The non-provenance half of the same key: a live include is a fact.

        Nobody opted out of it, so a server-side presentation default deleting it
        turns the disclosure into exactly the silence the lean receipt refuses.
        """
        fake_simulator(monkeypatch)
        state_with_sim.config.default_budget = 100
        outside = work_dir.parent / "outside_budget.inc"
        outside.write_text("R9 in 0 1k\n")
        deck = _deck(
            work_dir / "live-budget.cir",
            f"* live budget\n.include {outside}\nV1 in 0 1\n.op\n.end\n",
        )

        data = _assert_schema(
            await handle_run_experiments(
                _args(deck, "live-under-default", allow_live_includes=True), state_with_sim
            )
        )

        assert _observation_code(data, "budget_truncated") is None
        entries = [e for src in data["source"] for e in src.get("manifest", [])]
        assert [e for e in entries if e["live"]], "the live include must still be disclosed"

    def test_the_fingerprint_covers_exactly_the_execution_arguments(self):
        """A new presentation field must not silently invalidate stored receipts.

        A canonicalizer bump belongs only to a changed representation of a
        previously valid request. Pinning the covered key set makes a real
        execution-field change fail here instead of silently changing replay.
        """
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        model = RunExperimentsInput.model_validate(
            {"request_id": "r", "circuits": [{"path": "/tmp/a.cir", "id": "d"}]}
        )
        covered = model.model_dump(
            mode="json",
            exclude_unset=False,
            exclude=RunExperimentsInput.PRESENTATION_FIELDS,
        )
        assert set(covered) == {
            "request_id",
            "circuits",
            "variations",
            "execution",
            "analyze",
            "lint",
            "suppress",
            "allow_live_includes",
        }
        loud = RunExperimentsInput.model_validate(
            {
                "request_id": "r",
                "circuits": [{"path": "/tmp/a.cir", "id": "d"}],
                "provenance": True,
                "run_fields": ["case_id"],
            }
        )
        assert canonical_fingerprint(model) == canonical_fingerprint(loud)

    def test_day_one_presentation_fields_leave_old_canonical_bytes_unchanged(self):
        # A tripwire, not the subject: whoever bumps the version has to come
        # back here and confirm the presentation exclusions still change no
        # bytes. Version 6 added attached RAW selection, which chooses result
        # data and participates in the fingerprint; presentation does not.
        assert experiment_store.CANONICALIZER_VERSION == 6
        model = RunExperimentsInput.model_validate(
            {
                "request_id": "stable-bytes",
                "circuits": [{"path": "/tmp/a.cir", "id": "d"}],
                "analyze": {
                    "recipes": [{"key": "summary", "metric": "summary"}],
                    "include": {"per_run": {"limit": 3}},
                },
            }
        )
        current = model.model_dump(
            mode="json",
            exclude_unset=False,
            exclude=RunExperimentsInput.PRESENTATION_FIELDS,
        )
        legacy = model.model_dump(mode="json", exclude_unset=False)
        legacy.pop("budget")
        legacy["analyze"]["include"].pop("fields")
        legacy["execution"].pop("wait_s")
        legacy.pop("provenance")
        legacy.pop("run_fields")

        def encode(value: Any) -> bytes:
            return json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode()

        assert encode(current) == encode(legacy)

    def test_budget_and_attached_fields_do_not_change_the_fingerprint(self):
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        base = {
            "request_id": "presentation-only",
            "circuits": [{"path": "/tmp/a.cir", "id": "d"}],
            "analyze": {
                "recipes": [{"key": "summary", "metric": "summary"}],
                "include": {"per_run": {"limit": 3}},
            },
        }
        lean = RunExperimentsInput.model_validate({**base, "budget": 500})
        roomy = RunExperimentsInput.model_validate({**base, "budget": 5000})
        wide = RunExperimentsInput.model_validate(
            {
                **base,
                "budget": 5000,
                "analyze": {
                    **base["analyze"],
                    "include": {
                        "per_run": {"limit": 3},
                        "fields": ["value"],
                    },
                },
            }
        )
        assert canonical_fingerprint(lean) == canonical_fingerprint(roomy)
        assert canonical_fingerprint(lean) == canonical_fingerprint(wide)

        without_include = RunExperimentsInput.model_validate(
            {
                "request_id": "presentation-only-container",
                "circuits": [{"path": "/tmp/a.cir", "id": "d"}],
                "analyze": {"recipes": [{"key": "summary", "metric": "summary"}]},
            }
        )
        fields_only = RunExperimentsInput.model_validate(
            {
                "request_id": "presentation-only-container",
                "circuits": [{"path": "/tmp/a.cir", "id": "d"}],
                "analyze": {
                    "recipes": [{"key": "summary", "metric": "summary"}],
                    "include": {"fields": ["value"]},
                },
            }
        )
        assert canonical_fingerprint(without_include) == canonical_fingerprint(fields_only)

    def test_the_fingerprint_ignores_the_dwell_but_not_the_rest_of_execution(self):
        """execution.wait_s bounds only the response (the job is durable either
        way), so the same experiment asked at a different dwell must REPLAY —
        the CLI on-ramp submits with wait_s=0 and its receipt must stay
        replayable by an explicit run-experiments call at the default dwell.
        The rest of execution changes what runs and must keep conflicting."""
        from ltspice_mcp.lib.experiment_runner import canonical_fingerprint

        base = {"request_id": "r", "circuits": [{"path": "/tmp/a.cir", "id": "d"}]}
        quick = RunExperimentsInput.model_validate({**base, "execution": {"wait_s": 0}})
        patient = RunExperimentsInput.model_validate({**base, "execution": {"wait_s": 60}})
        other_engine = RunExperimentsInput.model_validate(
            {**base, "execution": {"wait_s": 0, "simulator": "ngspice"}}
        )
        assert canonical_fingerprint(quick) == canonical_fingerprint(patient)
        assert canonical_fingerprint(quick) != canonical_fingerprint(other_engine)

    def test_the_lean_manifest_filter_fails_closed(self):
        """An entry that is neither staged, live, nor explained is an anomaly.

        The store rebuilds `staged` with a False default, so this state is
        reachable from a record written by an older or partial writer. A filter
        listing known-bad states would hide it; one that keeps everything except
        an ordinary staged reference cannot.
        """
        from ltspice_mcp.lib.experiment_types import ManifestEntry, SourceRecord

        ordinary = ManifestEntry(path=Path("a.inc"), sha256="x", staged=True, live=False)
        anomalous = ManifestEntry(path=Path("b.inc"), sha256="", staged=False, live=False)
        record = SourceRecord(
            circuit="dut",
            path=Path("dut.cir"),
            sha256="x",
            staged_deck=Path("staged/dut.cir"),
            manifest=[ordinary, anomalous],
        )

        lean = receipts_mod._source_payload(record, provenance=False)

        kept = [entry["path"] for entry in lean.get("manifest", [])]
        assert str(anomalous.path) in kept, "an unexplained un-staged entry must survive"
        assert str(ordinary.path) not in kept, "an ordinary staged entry is bulk"
        assert lean["staged_files"] == 2, "the count still covers every entry"


@pytest.mark.asyncio
async def test_a_meas_in_degrees_is_refused_naming_suppress_and_runs_with_it(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """On LTspice a trig function inside a .meas reads degrees, by a per-user
    setting (recorded: ``log-meas-angle-unit``). The refusal says how to run a
    deck written for degrees anyway, and on which machines it is right; the
    suppress it names lets the deck run."""
    from ltspice_mcp.lib.lint_rules import MEAS_ANGLE_REASON

    state = SessionState.create(config, available={"ltspice": type("LTspice", (FakeSim,), {})})
    submissions: list[str] = []
    fake_simulator(monkeypatch, submissions)
    deck = _deck(
        work_dir / "trig.cir",
        "* trig\nV1 out 0 SIN(0 1 1k)\n.meas tran p PARAM atan2(1,1)\n.tran 2m\n.end\n",
    )

    data = _assert_schema(await handle_run_experiments(_args(deck, "trig-block"), state))
    assert submissions == []
    assert data["failures"][0]["code"] == "lint_blocked"
    (finding,) = [
        f
        for block in data["lint"]
        for f in block["findings"]
        if f["rule_id"] == "meas-trig-degrees"
    ]
    reason = finding["evidence"]["reason"]
    assert reason == MEAS_ANGLE_REASON
    assert 'suppress: ["meas-trig-degrees"]' in reason
    assert "left at its default" in reason

    data = _assert_schema(
        await handle_run_experiments(
            _args(deck, "trig-suppressed", suppress=["meas-trig-degrees"]), state
        )
    )
    assert len(submissions) == 1, data
