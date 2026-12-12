"""Consolidated durable experiment submission tool."""

from __future__ import annotations

import asyncio
import copy
import secrets
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Annotated, Any, ClassVar, Literal

from mcp import types
from pydantic import (
    BeforeValidator,
    Field,
    SkipValidation,
    ValidationError,
    field_serializer,
    field_validator,
    model_validator,
)

from ltspice_mcp.errors import (
    JobRecordUnreadableError,
    NetlistError,
    PathSecurityError,
    RecipeInvalidError,
    ResultError,
    SimulationError,
    UnreadableCardError,
    UnsupportedFileError,
    raise_site_code,
)
from ltspice_mcp.lib import (
    NETLIST_SUFFIX_TEXT,
    experiment_store,
    now,
    response_budget,
)
from ltspice_mcp.lib.asc_document import is_asc
from ltspice_mcp.lib.circuit_checks import (
    BLOCKING_RULES,
    CircuitChecks,
    connectivity_of,
    run_checks,
)
from ltspice_mcp.lib.continuation import Unfilled, cancel_call, mcp_call
from ltspice_mcp.lib.deck_prep import resolve_runnable_netlist
from ltspice_mcp.lib.deck_staging import (
    DeckStagingError,
    resolve_experiment_paths,
    stage_deck,
    verify_staged_manifest,
)
from ltspice_mcp.lib.device_names import naming_for
from ltspice_mcp.lib.experiment_inputs import capture_case_inputs
from ltspice_mcp.lib.experiment_runner import (
    CANONICALIZER_VERSION,
    AnalysisCallback,
    ExperimentReceipt,
    ExperimentRunRequest,
    IdempotencyConflictError,
    RequestGateBusy,
    StagedDecks,
    SubmissionCommitted,
    canonical_fingerprint,
    refuse_another_request,
    refuse_inconsistent_record,
    resolve_recorded_job,
    verify_replay,
)
from ltspice_mcp.lib.experiment_types import (
    Completeness,
    ExperimentCase,
    ExperimentJob,
    SourceRecord,
)
from ltspice_mcp.lib.format import held_to_cap
from ltspice_mcp.lib.hierarchy import SUPPORTED_FAMILIES, SemanticProfile, unestablished_reason
from ltspice_mcp.lib.instance_targeting import RECORDING_LINEAGE
from ltspice_mcp.lib.job_simulator import build_change
from ltspice_mcp.lib.job_types import TERMINAL_STATUSES
from ltspice_mcp.lib.lint_rules import RULES_BY_ID, lint_deck, linter_version
from ltspice_mcp.lib.native_inputs import NativeCaseValidator
from ltspice_mcp.lib.native_records import NativeCaseRecord
from ltspice_mcp.lib.observability import emit_circuit_check_failed
from ltspice_mcp.lib.pdk_native import (
    NGBEHAVIOR,
    NativeCaseError,
    NativeRequest,
    NativeRequestError,
    profile_pins,
    validate_family_ownership,
    validate_request,
)
from ltspice_mcp.lib.recent import is_circuit_file
from ltspice_mcp.lib.recipes import (
    DISCRIMINANTS,
    Recipe,
    StepSelectionFields,
    dormant_pointer,
)
from ltspice_mcp.lib.recovery_records import CaseAttempt, CaseRecovery, RecoveryError
from ltspice_mcp.lib.said_once import Delivery
from ltspice_mcp.lib.services import (
    cp1252_ltspice,
    deck_producer,
    session_ltspice_builds,
    stand_in_reader,
)
from ltspice_mcp.lib.sheet_results import NotPlaced, check_request
from ltspice_mcp.lib.simulator import (
    SIMULATOR_SELECTOR_PATTERN,
    ltspice_library_of,
    ltspice_search_path_of,
    run_ngbehavior,
    simulator_dialect,
    simulator_library_roots,
    simulator_selector,
)
from ltspice_mcp.lib.simulator_build import Producer, SimulatorExecutable, executable_identity
from ltspice_mcp.lib.store import Store
from ltspice_mcp.lib.subckt_mismatch import MismatchPlanError
from ltspice_mcp.lib.sweep_utils import generate_id
from ltspice_mcp.lib.variations import (
    CircuitDeck,
    DeckFile,
    ExpandedCase,
    PdkNativeVariation,
    RandomVariation,
    Variation,
    VariationError,
    check_case_cap,
    check_random_families,
    check_simulator_draws,
    derive_circuit_ids,
    expand_variations,
    format_case_id,
    materialize_variants,
    normalize_circuit_decks,
    projected_case_count,
    random_identity,
    validate_variation_circuit_ids,
)
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze
from ltspice_mcp.tools._base import (
    NEW_WORK_ANNOTATIONS,
    NotedModel,
    OptionalRawSelectionFields,
    OtherRawFields,
    ResponseBudget,
    StrictModel,
    ToolInput,
    failure_text,
    format_response,
    outcome_of,
    present_job_answer,
    registry,
    resolve_response_budget,
    resolve_run_simulator,
    safe_path,
)
from ltspice_mcp.tools._schema import prune_unreferenced_defs
from ltspice_mcp.tools.analyze import (
    coerce_per_run_default,
    include_flag_coercer,
)
from ltspice_mcp.tools.receipts import (
    RUN_EXPERIMENTS_OUTPUT_SCHEMA,
    finalize_receipt,
    receipt_parts,
    render_receipt_snapshot,
    resolve_run_fields,
    runs_page,
    snapshot_receipt,
    snapshot_receipt_live,
)
from ltspice_mcp.tools.reference_index import validation_error_detail

SUBMISSION_DWELL_CAP_S = 120.0
# The jobs tool's own wait cap. It lives here rather than in tools/jobs so the
# run_experiments field description below can name it without importing that
# module — which would register the jobs tool ahead of this one and reorder the
# advertised tool list.
JOBS_WAIT_CAP_S = 300.0

# The source label an attached analysis analyzes its own experiment under.
_ATTACHED_ANALYSIS_LABEL = "experiment"


@dataclass
class _CircuitPreparation:
    circuit_id: str
    cases: list[ExperimentCase]
    source: SourceRecord | None
    lint_findings: list[dict[str, Any]]
    #: What the run's checks found of a circuit that failed before its deck
    #: was staged, which has no source record to hold it.
    unstaged_checks: dict[str, Any] | None = None


class ExperimentCircuit(StrictModel):
    path: str = Field(
        min_length=1,
        description=(
            f"Deck to run: {NETLIST_SUFFIX_TEXT}, or an .asc, which LTspice exports. "
            "It is staged content-addressed at submission, so later edits to the "
            "file cannot change what this job ran."
        ),
    )
    id: str | None = Field(
        default=None,
        description=(
            "Names this circuit in 'applies_to' and in its rows. "
            "Default: the file stem, made valid and unique."
        ),
    )


class ExperimentExecution(StrictModel):
    """How long this call waits, how hard the job runs, and on which simulator."""

    recoverable: bool = Field(
        default=False,
        strict=True,
        description=(
            "Freeze validated inputs for jobs(action='resume', job_id=..., resume_request_id=...); unsupported inputs "
            "refuse before submission. Defaults to false; see spice://guide."
        ),
    )

    simulator_seed: int | None = Field(
        default=None,
        strict=True,
        ge=1,
        le=2147483646,
        description=(
            "Reseed ngspice before loading every case, including retries. Requires "
            "recoverable ngspice with one .op, .ac, .dc or .tran; cannot mix with native statistics."
        ),
    )

    keep_partial_raw: bool = Field(
        default=False,
        strict=True,
        description=(
            "Keep a stopped case's raw (run_timeout_s, job_deadline_s, cancel), cut "
            "to what a full read reaches, for reads of that case. Not with recoverable."
        ),
    )

    results_beside_sheet: bool = Field(
        default=False,
        strict=True,
        description=(
            "When the runs finish, copy each sheet's or netlist's results beside it, under "
            "its name. One case per results file; LTspice only; not with recoverable."
        ),
    )

    @model_validator(mode="after")
    def _seed_requires_recovery(self) -> ExperimentExecution:
        if self.simulator_seed is not None and (
            not self.recoverable or self.simulator == "ltspice"
        ):
            raise ValueError("execution.simulator_seed requires recoverable ngspice")
        if self.keep_partial_raw and self.recoverable:
            raise ValueError(
                "execution.keep_partial_raw cannot be combined with recoverable: a "
                "resumed job runs its stopped cases again"
            )
        if self.results_beside_sheet and self.recoverable:
            raise ValueError(
                "execution.results_beside_sheet cannot be combined with recoverable: a "
                "resumed job's runs would finish without it. Copy a case's results "
                "afterwards with jobs(action='place_beside_sheet', job_id=...)"
            )
        return self

    wait_s: float = Field(
        default=60.0,
        ge=0.0,
        description=(
            f"Dwell before returning, held to {SUBMISSION_DWELL_CAP_S:g}s; the job keeps "
            "running. Continue with jobs(action='wait', job_id=...); 0 returns immediately."
        ),
    )

    run_timeout_s: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Kill any single case whose simulator exceeds this and mark it failed; "
            "the other cases continue. Unset: none, or [simulation] run_timeout."
        ),
    )
    job_deadline_s: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Wall-clock budget for the whole job, measured from submission. On "
            "expiry unfinished cases are cancelled and already-produced results are "
            "kept."
        ),
    )
    max_parallel: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Cases in flight at once. Defaults to the server's concurrency cap; "
            "lower it only to leave room for other work."
        ),
    )
    simulator: str | None = Field(
        default=None,
        pattern=SIMULATOR_SELECTOR_PATTERN,
        description=(
            "Simulator for every case; its family decides the dialect the results are "
            "parsed with. 'family:name' (e.g. 'ltspice:xvii') runs a named executable. "
            "inspect capabilities lists those and which simulators a run can select. "
            "Without it a run uses the server's default (default_simulator in inspect "
            "capabilities), whose build [simulator] path sets."
        ),
    )


class AnalysisPerRun(analyze.CappedPerRunLimit):
    # The limit and its cap are analyze_results' own, never a copy of its
    # number: the attached block is handed straight to that tool, so a bound
    # this schema held to and the tool's could not drift apart.
    pass


class AnalysisInclude(NotedModel):
    per_run: Annotated[
        AnalysisPerRun | None,
        BeforeValidator(
            coerce_per_run_default,
            json_schema_input_type=AnalysisPerRun | bool | None,
        ),
    ] = Field(
        default=None,
        description=(
            "Return the individual attributed rows, paginated; true takes the "
            "default page. Omitted, a recipe with 'reduce' returns only its "
            "reductions."
        ),
    )
    outliers: bool = Field(
        default=False,
        description="Add the spec-failing records to each recipe's spec block.",
    )
    signals_available: bool = Field(
        default=False,
        description=(
            "List the trace names each run's .raw carries. Costs one raw load per "
            "run; use it to find signal names, then turn it off."
        ),
    )
    fields: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        description=(
            "Dotted row paths to keep on per_run/values rows, using "
            "analyze_results include.fields grammar. Presentation only."
        ),
    )

    @model_validator(mode="after")
    def _fields_read_once(self) -> AnalysisInclude:
        # Read as analyze_results reads them, so the rows it renders are the
        # rows analyze_results would: a bare name under 'value', an unknown
        # root refused here rather than an empty row after the runs.
        if self.fields is not None:
            resolved = analyze.resolve_row_fields(self.fields)
            if resolved != self.fields:
                object.__setattr__(self, "fields", resolved)  # not re-validated
            self.keep_first("fields")
        return self


coerce_attached_include_flags = include_flag_coercer(AnalysisInclude)


class AttachedAnalysis(
    OptionalRawSelectionFields, OtherRawFields, StepSelectionFields, NotedModel
):
    # The same typed union analyze_results advertises, not a free-form object:
    # this block IS an analyze_results request, and a schema that said
    # "any object" left a caller to discover the recipe grammar by having a
    # whole simulation run and then fail at the analysis stage. SkipValidation
    # keeps the strict union in the published schema while leaving the items as
    # the caller sent them, which is what _validate_attached_analysis then
    # checks recipe by recipe, before anything is staged.
    recipes: list[SkipValidation[Recipe]] = Field(
        description=(
            "analyze_results recipes, in that tool's exact shape, run over this "
            "job's own runs once they finish."
        ),
    )
    group_by: list[str] = Field(
        default_factory=list,
        description=(
            "Split reductions by: 'circuit', an assigned parameter, or a .step "
            "axis, whose every step is read unless step is set."
        ),
    )
    include: Annotated[
        AnalysisInclude | None,
        BeforeValidator(
            coerce_attached_include_flags,
            json_schema_input_type=AnalysisInclude | list[str] | None,
        ),
    ] = Field(
        default=None,
        description=(
            "Optional per-run, outlier, signal-listing, and row-view controls; "
            "a bare list of flag names switches them on."
        ),
    )

    @model_validator(mode="after")
    def _group_by_read_once(self) -> AttachedAnalysis:
        # Normalized here, not only when the analysis runs: group_by is part
        # of the request fingerprint, so a repeat must not make a resend of
        # the same request look like a different one.
        self.keep_first("group_by")
        return self

    @field_serializer("recipes")
    def _serialize_recipes(self, recipes: list[Any]) -> list[Any]:
        """Serialize each recipe exactly as it arrived.

        Skipped validation leaves a wire recipe as the dict the caller sent,
        while the annotation promises a model. Without this the default
        serializer warns on every dump — including the one that computes the
        durable fingerprint, which must keep hashing the caller's own bytes.
        """
        return [
            recipe if isinstance(recipe, dict) else recipe.model_dump(mode="json")
            for recipe in recipes
        ]


#: What the wire says one attached recipe is: the metric names, the key every
#: recipe carries, and where the per-metric field trees live.
#:
#: The grammar is ``analyze_results``', and that tool publishes all twenty-odd
#: branches in full on the same wire. A second copy here measured 13 KB, paid
#: by every client in every session whether or not it ever attaches an
#: analysis, to say something already said one tool away. What a caller cannot
#: derive is which metrics exist, so that is what the stub keeps — the same
#: bargain the dormant recipe branches strike, including their pointer
#: (the same text) and their deliberate permissiveness: no ``additionalProperties``,
#: so a client pre-validating a full recipe against this shape still sends it.
#: The model behind it is the real union, and every attached recipe is
#: validated at submission, before a deck is staged.
_ATTACHED_RECIPE_WIRE_STUB: dict[str, Any] = {
    "type": "object",
    "description": (
        "An analyze_results.recipes entry, checked on submit."
        + dormant_pointer(Unfilled("metric"))
    ),
    "properties": {
        "key": {"type": "string", "minLength": 1},
        "metric": {"type": "string", "enum": list(DISCRIMINANTS)},
    },
    "required": ["key", "metric"],
}


class RunExperimentsInput(ToolInput):
    # Fields that choose how the receipt is rendered rather than what runs.
    # canonical_fingerprint excludes them, so re-asking for the same experiment
    # at a different verbosity replays instead of conflicting. execution.wait_s
    # is excluded the same way: it bounds only this response's dwell (the job
    # is durable either way), so a different dwell is the same experiment and
    # a wait_s=0 submission hands back a receipt a later call can replay. A version
    # bump is required only when a previously valid request's canonical bytes
    # change; a presentation field excluded from its first valid day changes no
    # old bytes and does not bump the canonicalizer.
    PRESENTATION_FIELDS: ClassVar[dict[str, Any]] = {
        "provenance": True,
        "run_fields": True,
        "budget": True,
        "execution": {"wait_s"},
        "analyze": {"include": {"fields"}},
    }

    def strip_presentation(self) -> dict[str, Any]:
        """Return the execution-shaped request with render controls removed.

        These are the bytes a request's fingerprint hashes, so a field added
        after requests were recorded is left out at its default here.
        """
        payload = self.model_dump(
            mode="json",
            exclude_unset=False,
            exclude=self.PRESENTATION_FIELDS,
        )
        # Preserve canonical bytes for ordinary requests recorded before the
        # opt-in existed. Only requesting recovery changes execution identity.
        if not self.execution.recoverable:
            payload["execution"].pop("recoverable", None)
        if self.execution.simulator_seed is None:
            payload["execution"].pop("simulator_seed", None)
        if not self.execution.keep_partial_raw:
            payload["execution"].pop("keep_partial_raw", None)
        if not self.execution.results_beside_sheet:
            payload["execution"].pop("results_beside_sheet", None)
        if self.analyze is not None and self.analyze.other_raw is None:
            payload["analyze"].pop("other_raw", None)
        # include.per_run took a cursor, always null at submission, when
        # requests with per_run were recorded: their bytes carry it.
        if self.analyze is not None:
            per_run = (payload["analyze"].get("include") or {}).get("per_run")
            if isinstance(per_run, dict):
                per_run["cursor"] = None
        # A random entry's sample_start came after random requests were
        # recorded; at its default it starts the samples where they always did.
        # A pdk_native entry keeps its sample_start: it had the field from its
        # first release, so its recorded bytes carry it.
        # simulator_draws came later still, and false is how they always ran.
        for variation, rendered in zip(self.variations, payload["variations"], strict=True):
            if isinstance(variation, RandomVariation) and variation.sample_start == 0:
                rendered.pop("sample_start", None)
            if isinstance(variation, RandomVariation) and not variation.simulator_draws:
                rendered.pop("simulator_draws", None)

        def collapse_optional_models(
            model: StrictModel,
            rendered: dict[str, Any],
            exclusions: dict[str, Any],
        ) -> None:
            for name, nested in exclusions.items():
                child = getattr(model, name, None)
                if not isinstance(child, StrictModel) or name not in rendered:
                    continue
                excluded_names = set(nested) if isinstance(nested, (set, dict)) else set()
                field = type(model).model_fields.get(name)
                if (
                    field is not None
                    and field.default is None
                    and child.model_fields_set
                    and child.model_fields_set <= excluded_names
                ):
                    rendered[name] = None
                elif isinstance(nested, dict) and isinstance(rendered[name], dict):
                    collapse_optional_models(child, rendered[name], nested)

        collapse_optional_models(self, payload, self.PRESENTATION_FIELDS)
        return payload

    def canonical_fingerprint_payload(self) -> dict[str, Any]:
        """Exclude receipt fields without changing old include=None bytes."""
        return self.strip_presentation()

    @classmethod
    def wire_input_schema(cls) -> dict[str, Any]:
        """Advertise an attached recipe as its stub, not a second recipe union.

        The stub replaces the union only in what is published; the model still
        validates against the union, so this changes nothing a call is allowed
        to send. Definitions the union kept alive are then unreachable, and an
        unreferenced definition is weight no client can use.
        """
        schema = copy.deepcopy(super().wire_input_schema())
        recipes = schema["$defs"][AttachedAnalysis.__name__]["properties"]["recipes"]
        recipes["items"] = copy.deepcopy(_ATTACHED_RECIPE_WIRE_STUB)
        return prune_unreferenced_defs(schema)

    request_id: str = Field(
        default_factory=lambda: generate_id("req"),
        min_length=1,
        description=(
            "Idempotency key, optional. Reusing one replays that receipt when the "
            "arguments and decks are unchanged, and is a conflict when either "
            "changed. Omitted, a fresh id is generated and echoed back."
        ),
    )
    circuits: list[ExperimentCircuit] = Field(
        min_length=1,
        description=(
            "Decks to run. Several in one call share one variation grid and one "
            "job, which compares designs under identical conditions; scope a "
            "variation to one of them with 'applies_to'."
        ),
    )
    variations: list[Variation] = Field(
        default_factory=list,
        description=(
            "The sweep. 'assign' entries build the case grid (cartesian across "
            "entries, lock-step within one via combine:'zip'); a one-value list "
            "holds a target fixed. At most one "
            "'random' entry adds Monte Carlo runs. Cases run in parallel — ask "
            "for the whole grid in one call. Empty runs each circuit as "
            "authored. Case ids and order: guide section 'variations'."
        ),
    )
    execution: ExperimentExecution = Field(
        default_factory=ExperimentExecution,
        description=(
            "How the job runs and how long this call dwells. wait_s bounds only "
            "this response — the job is durable either way. Defaults suit a quick "
            "check."
        ),
    )
    analyze: AttachedAnalysis | None = Field(
        default=None,
        description=(
            "Measure the runs as a stage of this job, so the terminal response "
            "carries the numbers. A failed analysis does not fail the runs, which "
            "stay analyzable with analyze_results."
        ),
    )
    lint: Literal["block", "warn", "off"] = Field(
        default="block",
        description=(
            "What to do with lint findings on the staged deck: 'block' refuses to "
            "submit a circuit with a blocking finding (its cases report "
            "'skipped'), 'warn' runs anyway, 'off' skips linting. Prefer "
            "'suppress' over lowering this."
        ),
    )
    suppress: list[str] = Field(
        default_factory=list,
        description=(
            "Lint or circuit-check rule_ids to drop, taken from the rule_id of a "
            "finding already reported. Narrower than lint:'warn': every other "
            "blocking lint finding still blocks; a circuit check never blocks."
        ),
    )
    allow_live_includes: bool = Field(
        default=False,
        description=(
            "Let a .include/.lib that cannot be staged (past the recursion "
            "depth, or outside the sandbox when one is set) be read live at run time "
            "instead of failing that circuit. The job cannot then prove what "
            "those files held, so its request_id re-runs rather than replaying."
        ),
    )
    provenance: bool = Field(
        default=False,
        description=(
            "Emit the full audit trail on each source: content digests, the "
            "staged deck path, every staged file, and the linter version. "
            "Actionable entries are reported either way."
        ),
    )
    run_fields: list[str] | None = Field(
        default=None,
        description=(
            "Keep only these keys on each row of 'runs.items', dotted for "
            "nesting (e.g. 'assignments.RDEG'); escape a dot inside a key name "
            "as '\\.'."
        ),
    )
    budget: int | None = Field(
        default=None,
        ge=response_budget.BUDGET_MIN_TOKENS,
        description=response_budget.BUDGET_DESCRIPTION,
    )

    @field_validator("run_fields")
    @classmethod
    def _run_fields_name_run_keys(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else resolve_run_fields(value)


@registry.tool(
    name="run_experiments",
    title="Run Simulations",
    description=(
        "Run SPICE and get the numbers back in one call: point it at your deck(s), "
        "attach an 'analyze' block, and the measured values return with the "
        "results — from a one-off spot check to a full sweep or Monte Carlo grid. "
        "Express the whole sweep as one 'variations' grid rather than a call per "
        "point: cases run in parallel up to the server's cap, so a grid costs one "
        "call and one receipt, not one of each per case. When unsure about a "
        "behavior, assumption, or sizing, run a small experiment and read the "
        "numbers rather than reasoning it out. Quick runs return results inline; "
        "longer ones return a receipt to follow with 'jobs'. Every job is recorded "
        "on disk; pass your own request_id to make a retry replay the same job "
        "instead of running a new one. Each run also reports a sheet's open pins and "
        "loose wire ends and the deck's dangling nodes and floating nets, with their "
        "places (circuit_checks); they never stop it. Drawing rules and the syntax "
        "check are verify_circuit's."
    ),
    input_model=RunExperimentsInput,
    annotations=NEW_WORK_ANNOTATIONS,
    output_schema=RUN_EXPERIMENTS_OUTPUT_SCHEMA,
)
async def handle_run_experiments(
    args: RunExperimentsInput,
    state: SessionState,
) -> types.CallToolResult:
    """Stage, lint, expand, durably submit, and dwell on an experiment."""
    analysis_fields = (
        args.analyze.include.fields
        if args.analyze is not None and args.analyze.include is not None
        else None
    )
    fingerprint = canonical_fingerprint(args)
    budget = resolve_response_budget(args.budget, state)
    wait_s, wait_note = held_to_cap(
        "execution.wait_s", args.execution.wait_s, SUBMISSION_DWELL_CAP_S, "s"
    )
    cap_warnings = _argument_warnings(args, wait_note)
    try:
        replay = await _load_matching_replay(args, state, fingerprint)
        if replay is not None:
            try:
                return await _dwell_and_respond(
                    replay,
                    wait_s,
                    state,
                    provenance=args.provenance,
                    run_fields=args.run_fields,
                    analysis_fields=analysis_fields,
                    budget=budget,
                    warnings=cap_warnings,
                )
            except Exception as exc:
                return await _post_submit_error_response(
                    replay, exc, None, budget=budget, state=state
                )

        # Chosen only now, after the fingerprint and the replay check have read
        # the caller's own request: a retry of the same seedless request replays
        # the job this one makes, with its seed, instead of a new draw.
        args = _seed_random_variations(args)
        simulator = resolve_run_simulator(args.execution.simulator, state)
        if args.execution.simulator_seed is not None and (
            simulator_dialect(simulator) != "ngspice"
            or any(isinstance(item, PdkNativeVariation) for item in args.variations)
        ):
            raise RecoveryError(
                "recovery_seed_unsupported",
                "Explicit seed requires recoverable ngspice without native statistics",
            )
        check_simulator_draws(
            args.variations, simulator_dialect(simulator), args.execution.simulator_seed
        )
        circuit_inputs, id_notes = await asyncio.to_thread(
            _circuit_decks_for_validation, args.circuits, state
        )
        normalize_circuit_decks(circuit_inputs)
        validate_variation_circuit_ids(circuit_inputs, args.variations)
        native_ids = [
            item.id.casefold() for item in args.variations if isinstance(item, PdkNativeVariation)
        ]
        if len(set(native_ids)) != len(native_ids):
            raise NativeRequestError("native family ids must be unique")
        for circuit in circuit_inputs:
            native = _native_family(circuit.circuit_id, args.variations)
            if native is not None:
                validate_request(
                    _native_request(native, circuit.circuit_id, native.sample_start),
                    backend=simulator_dialect(simulator) or "",
                )
        check_random_families([circuit.circuit_id for circuit in circuit_inputs], args.variations)
        projected = sum(
            projected_case_count(circuit.circuit_id, args.variations) for circuit in circuit_inputs
        )
        check_case_cap(projected, state.config.max_experiment_cases)
        if args.execution.results_beside_sheet:
            await asyncio.to_thread(
                check_request,
                [
                    (circuit.path, projected_case_count(circuit.circuit_id, args.variations))
                    for circuit in circuit_inputs
                ],
                simulator.__name__,
            )
        if args.analyze is not None:
            _validate_attached_analysis(args.analyze)

        # The first circuit's id (the deck's file stem unless the caller named
        # it) rides in the job id so the handle says what it ran.
        job_id = generate_id("exp", circuit_inputs[0].circuit_id)
        try:
            route = await asyncio.to_thread(
                resolve_experiment_paths,
                state.working_dir,
                job_id,
                circuit_inputs[0].circuit_id,
                simulator,
            )
        except DeckStagingError as exc:
            return await _routing_failure_response(
                args, circuit_inputs, exc, projected, budget=budget, state=state
            )
        await asyncio.to_thread(route.output_folder.mkdir, parents=True, exist_ok=True)

        # Staging runs inside the coordinator's request gate, not here: a second
        # call carrying this request_id waits on that gate and replays the job it
        # finds, so only one submission ever copies a deck set. The findings this
        # pass produces are read back through the closure below, and stay empty
        # when the gate answered with a replay — the recorded job's own findings
        # are what a replay receipt reports.
        lint_by_circuit: dict[str, list[dict[str, Any]]] = {}

        async def stage_decks() -> StagedDecks:
            cases: list[ExperimentCase] = []
            sources: list[SourceRecord] = []
            unstaged_checks: dict[str, dict[str, Any]] = {}
            preparations = await asyncio.gather(
                *(
                    _prepare_circuit(
                        circuit_input, given.path, args, state, simulator, job_id, reader
                    )
                    for circuit_input, given in zip(circuit_inputs, args.circuits, strict=True)
                ),
                # Admission can refuse a frozen-input capture. Wait for every
                # staging worker before the coordinator cleans an unclaimed tree.
                return_exceptions=True,
            )
            for preparation in preparations:
                if isinstance(preparation, BaseException):
                    raise preparation
                lint_by_circuit[preparation.circuit_id] = preparation.lint_findings
                if preparation.source is not None:
                    sources.append(preparation.source)
                if preparation.unstaged_checks is not None:
                    unstaged_checks[preparation.circuit_id] = preparation.unstaged_checks
                id_note = id_notes.get(preparation.circuit_id)
                for case in preparation.cases:
                    case.run_index = len(cases)
                    if id_note is not None:
                        case.observations.append(copy.deepcopy(id_note))
                    cases.append(case)

            if len(cases) != projected:
                raise VariationError(
                    "completeness_mismatch",
                    f"Prepared {len(cases)} cases but variation expansion declared {projected}",
                )
            return StagedDecks(cases=cases, sources=sources, unstaged_checks=unstaged_checks)

        analysis_request = args.strip_presentation()["analyze"]
        # Identified once, before the request gate and after every cheap check
        # (the first identification in a process digests the executable): the
        # gate's replay check compares it with what a recorded job ran on, and
        # a new job records it.
        executable, reader, build_notes = await asyncio.to_thread(
            _job_reader_and_build_note,
            state,
            simulator,
            args.execution.simulator,
            [circuit.path for circuit in circuit_inputs],
        )
        runner = state.runners.get_experiment_runner(
            loop=asyncio.get_running_loop(),
            simulator_class=simulator,
            output_folder=route.output_folder,
            # The runner's cap is the SERVER's, shared by every experiment it
            # runs; a request's own max_parallel divides that share below.
            max_parallel=state.config.max_parallel_sims,
        )
        request = ExperimentRunRequest(
            state=state,
            request_id=args.request_id,
            fingerprint=fingerprint,
            stage=stage_decks,
            simulator=simulator.__name__,
            simulator_executable=executable,
            deck_names_xvii=_recorded_spelling(reader),
            job_id=job_id,
            declared=len(args.circuits),
            max_parallel=args.execution.max_parallel,
            run_timeout_s=args.execution.run_timeout_s,
            job_deadline_s=args.execution.job_deadline_s,
            recoverable=args.execution.recoverable,
            simulator_seed=args.execution.simulator_seed,
            keep_partial_raw=args.execution.keep_partial_raw,
            results_beside_sheet=args.execution.results_beside_sheet,
            analysis_request=analysis_request,
            analysis_callback=(
                attached_analysis_callback(state) if analysis_request is not None else None
            ),
            observations=build_notes,
        )
        receipt = await asyncio.shield(runner.submit(request))
        # Holding the receipt means the cases are live and durable: submission
        # is irreversible from here, so no escape below may reach the
        # not_started handlers underneath. The nested guard is what makes that
        # structural rather than a rule about which exception types to list.
        try:
            return await _dwell_and_respond(
                receipt,
                wait_s,
                state,
                lint_by_circuit=lint_by_circuit or None,
                provenance=args.provenance,
                run_fields=args.run_fields,
                analysis_fields=analysis_fields,
                budget=budget,
                warnings=cap_warnings,
            )
        except Exception as exc:
            return await _post_submit_error_response(
                receipt,
                exc,
                lint_by_circuit or None,
                budget=budget,
                state=state,
            )
    except SubmissionCommitted as exc:
        if exc.receipt is not None:
            return await _post_submit_error_response(
                exc.receipt, exc, None, budget=budget, state=state
            )
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="submission",
            retryable=True,
            # The submission is durable; only the rest of the call fell over.
            commit_state="committed",
            budget=budget,
            state=state,
        )
    except RequestGateBusy as exc:
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="submission",
            retryable=True,
            # The holder is the submission that claims this id, and it was
            # still working when the wait ran out. Saying not_started here
            # would license a resubmission under a fresh id, which is how one
            # experiment ends up running twice.
            commit_state="unknown",
            budget=budget,
            state=state,
        )
    except IdempotencyConflictError as exc:
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="submission",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except NativeRequestError as exc:
        return await _error_response(
            args.request_id,
            code="pdk_native_request",
            failure=exc,
            stage="variation",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except VariationError as exc:
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="variation",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except PathSecurityError as exc:
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="resolution",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except UnsupportedFileError as exc:
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="resolution",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except RecoveryError as exc:
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="recovery",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except NotPlaced as exc:
        # The request asks for what its own circuits or simulator rule out.
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="validate",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except RecipeInvalidError as exc:
        # As analyze_results reports the same recipe: the request is wrong, so
        # sending it again unchanged fails the same way.
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="validate",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except UnreadableCardError as exc:
        # A card of the deck cannot be read: sending it again unchanged fails
        # the same way, and the message names the card and the fix.
        return await _error_response(
            args.request_id,
            code=exc.code,
            failure=exc,
            stage="validate",
            retryable=False,
            commit_state="not_started",
            budget=budget,
            state=state,
        )
    except (SimulationError, ResultError, DeckStagingError, OSError, ValueError) as exc:
        return await _error_response(
            args.request_id,
            failure=exc,
            budget=budget,
            state=state,
            **_submission_failure(exc),
        )


def _submission_failure(exc: Exception) -> dict[str, Any]:
    """How a failure before the job runs is reported: as a submission that
    did not start, unless the request_id names a job whose record is there and
    could not be read. That job is recorded, so it is neither run again nor
    reported absent (``resolve_recorded_job``)."""
    if isinstance(exc, JobRecordUnreadableError):
        return {
            "code": exc.code,
            "stage": "resolution",
            "retryable": exc.transient,
            "commit_state": "committed",
        }
    return {
        "code": raise_site_code(exc) or "submission_failed",
        "stage": "submission",
        "retryable": True,
        "commit_state": "not_started",
    }


async def _render_static_run_receipt(
    data: dict[str, Any],
    budget: ResponseBudget,
    state: SessionState,
    *,
    is_error: bool = False,
    run_fields: list[str] | None = None,
    delivery: Delivery = "run",
    rows: list[dict[str, Any]] | None = None,
) -> types.CallToolResult:
    """A receipt built without a snapshot (a failure's), through the
    presenter: one with a job keeps its run rows behind the job's record, and
    one with none stores its cut rows."""
    reply = await present_job_answer(
        lambda: copy.deepcopy(data),
        receipt_parts(
            run_fields,
            rows=rows if rows is not None else data.get("runs", {}).get("items", []),
        ),
        tool="run_experiments",
        schema=RUN_EXPERIMENTS_OUTPUT_SCHEMA,
        budget=budget,
        state=state,
        delivery=delivery,
    )
    result = format_response(reply)
    result.is_error = is_error
    return result


def _job_reader(
    state: SessionState, simulator: type
) -> tuple[SimulatorExecutable | None, Producer]:
    """The program a job run on ``simulator`` launches, and who reads every
    deck of it: its hierarchy profiles are built from the second, and the job
    records the spelling it gives (:func:`_recorded_spelling`). Blocking:
    call off the loop."""
    return (
        executable_identity(simulator),
        deck_producer(state, simulator_dialect(simulator), simulator),
    )


def _job_reader_and_build_note(
    state: SessionState, simulator: type, requested: str | None, circuits: list[Path]
) -> tuple[SimulatorExecutable | None, Producer, tuple[dict[str, Any], ...]]:
    """``_job_reader``, and the ``build_differs_from_last_job`` observation
    for ``circuits`` (``job_simulator.build_change``), in one thread hop.

    ``requested`` is the request's ``execution.simulator``. A request that
    names a build by selector (``ltspice:xvii``) chose it and gets no
    observation; one that names none, or only a family, is told when a
    circuit's last job ran another build. Blocking: call off the loop."""
    executable, reader = _job_reader(state, simulator)
    if requested is not None and ":" in requested:
        return executable, reader, ()
    offered = state.offered_simulators
    note = build_change(
        circuits, simulator_selector(simulator, offered), executable, offered, state.working_dir
    )
    return executable, reader, (note,) if note is not None else ()


def _recorded_spelling(reader: Producer) -> bool | None:
    """The spelling a job records for its decks' reader, which each run's raw
    is held to (``ExperimentJob.deck_names_xvii``); None for no LTspice."""
    return naming_for(reader).xvii if reader.family == "ltspice" else None


#: The call a missing circuit file's failure names: the argument to correct.
_CIRCUIT_PATH_CALL = mcp_call(
    "run_experiments", {"circuits": [{"path": Unfilled("an existing circuit file")}]}
)


def circuit_not_found_message(looked: PurePath, given: str, base: PurePath | None) -> str:
    """The failure of a circuit file that is not there: the path looked at,
    and for a path given relative (``base`` is the folder it was taken from,
    ``SessionState.relative_base``) that folder, then the argument to correct.
    The job's status and wait replies carry the same text, so it writes the
    call rather than an argument those replies do not take."""
    taken = f", the relative path '{given}' taken from {base}" if base is not None else ""
    return (
        f"Circuit file not found: {looked}{taken}. "
        f"Correct `circuits[].path`: {_CIRCUIT_PATH_CALL}."
    )


async def _prepare_circuit(
    circuit_input: CircuitDeck,
    given: str,
    args: RunExperimentsInput,
    state: SessionState,
    simulator: type,
    job_id: str,
    reader: Producer,
) -> _CircuitPreparation:
    """Stage, lint, and materialize one circuit with isolated failures.

    The circuit's path is the one admission resolved; ``given`` is the path
    as the caller wrote it."""
    circuit_id = circuit_input.circuit_id
    source_path = circuit_input.path
    native = _native_family(circuit_id, args.variations)
    # The mode the run passes ngspice, and the lint and the hierarchy read it in.
    mode = run_ngbehavior(simulator, NGBEHAVIOR if native is not None else None)
    expected_count = projected_case_count(circuit_id, args.variations)
    runnable: Path | None = None
    sheet: bytes | None = None
    checks: CircuitChecks | None = None
    expanded: list[ExpandedCase] | None = None
    source: SourceRecord | None = None
    findings: list[dict[str, Any]] = []
    cases: list[ExperimentCase] = []
    try:
        if not await asyncio.to_thread(source_path.is_file):
            # A path not absolute is taken from the session's relative base,
            # as admission resolved it (``pathutil.resolve_safe_path``).
            base = None if Path(given).is_absolute() else state.relative_base()
            raise FileNotFoundError(circuit_not_found_message(source_path, given, base))
        await state.note_recent_circuit(source_path)
        resolved = await resolve_runnable_netlist(source_path, state, simulator=simulator)
        sheet = resolved.sheet
        runnable = resolved.path
        paths = await asyncio.to_thread(
            resolve_experiment_paths,
            state.working_dir,
            job_id,
            circuit_id,
            simulator,
        )
        dialect = simulator_dialect(simulator)
        compact_digests: frozenset[str] = frozenset()
        if native is not None and sys.platform == "win32" and dialect == "ngspice":
            # ngspice's Windows file reader cannot open the long paths produced
            # by the full PDK layout. Compact only the audited pinned models.
            compact_digests = frozenset((await asyncio.to_thread(profile_pins)).values())
        # A micro sign spelled 'u' changes what a value means only to an
        # LTspice that decodes decks as cp1252, so only then is it reported.
        # Off the loop: the answer may read the program file (its version
        # resource) and scans the recorded runs.
        cp1252_reader = await asyncio.to_thread(
            cp1252_ltspice, state, await asyncio.to_thread(executable_identity, simulator)
        )
        # Where the LTspice this job runs on finds a bare name: its build's
        # library and its LibrarySearchPath (deck_staging.locate_reference).
        # Off the loop: both may read the program file.
        library = await asyncio.to_thread(ltspice_library_of, simulator)
        search_path = await asyncio.to_thread(
            ltspice_search_path_of, simulator, state.config.ltspice_ini
        )
        staged = await asyncio.to_thread(
            stage_deck,
            runnable,
            paths.staging_root,
            state.allowed_paths(),
            # A schematic is simulated through an exported netlist, so without
            # this the manifest describes only that export — and re-exporting is
            # exactly what a replay skips, leaving an edited .asc invisible to
            # every check made over this record.
            origin=source_path,
            dialect=dialect,
            allow_live_includes=args.allow_live_includes,
            windows_paths=paths.windows_native,
            compact_digests=compact_digests,
            # LTspice's own .asc netlister appends a .lib pointing into the
            # install's model library on every schematic with a MOSFET on it,
            # so without this no transistor sheet stages under a sandbox that
            # leaves the install out. Resolved per run from the simulator this
            # job uses.
            simulator_roots=await asyncio.to_thread(simulator_library_roots, simulator),
            cp1252_reader=cp1252_reader,
            stated_builds=await asyncio.to_thread(session_ltspice_builds, state),
            library=library,
            search_path=search_path,
        )
        findings = (
            []
            if args.lint == "off"
            else await asyncio.to_thread(
                lint_deck,
                staged.text,
                staged.staged_deck,
                dialect,
                simulator,
                suppress=args.suppress,
                # The staged closure's own snapshots: on a Windows-native
                # staging route the deck's rewritten references cannot be
                # re-read from the Linux side, and a model defined in an
                # include must not lint as missing.
                includes=[
                    (included.staged_path, included.text, included.codec)
                    for included in staged.includes
                ],
                ngbehavior=mode,
                codec=staged.codec,
                cp1252_reader=cp1252_reader,
                reader=reader,
                library=library,
                search_path=search_path,
                authored=staged.authored_files,
            )
        )
        source = SourceRecord(
            circuit=circuit_id,
            path=source_path,
            # The digest of the path this record names. For a schematic that is
            # the .asc, not the netlist exported from it — the staged export's
            # own digest stays reachable through its manifest entry.
            sha256=staged.origin_sha256,
            staged_deck=staged.staged_deck,
            manifest=staged.manifest,
            linter_version=linter_version,
            simulator=simulator.__name__,
            dialect=dialect,
            lint_findings=findings,
        )
        observations = [
            *staged.observations,
            *await asyncio.to_thread(verify_staged_manifest, staged.manifest),
        ]
        deck = CircuitDeck(
            circuit_id=circuit_id,
            path=staged.staged_deck,
            text=staged.text,
            codec=staged.codec,
            includes=tuple(
                DeckFile(
                    path=included.staged_path,
                    text=included.text,
                    sha256=included.sha256,
                    codec=included.codec,
                )
                for included in staged.includes
            ),
            semantic_profile=(
                SemanticProfile.of(reader, mode) if dialect in SUPPORTED_FAMILIES else None
            ),
            family=reader.family,
            record_source_lineage=native is not None or args.execution.recoverable,
        )
        # The mechanical checks of what runs, whatever 'lint' is: the sheet
        # the export read, and the staged deck as the run's reader reads it
        # (a QSPICE or Xyce deck as LTspice reads one, which they say).
        checks = await asyncio.to_thread(
            _checked,
            circuit_id,
            source_path,
            _run_checks,
            state,
            source_path,
            sheet,
            staged,
            deck.semantic_profile,
            args.suppress,
            None,  # deck_missing: a deck was staged
            reader,  # stands_in_for, when the run's reader has no profile
        )
        source.checks = checks.record()
        # A recoverable run records its cards' sources by the hierarchy
        # reader's rules; refuse before any case exists, as other recovery
        # refusals do, rather than fail each case.
        if deck.record_source_lineage and deck.semantic_profile is not None:
            refusal = unestablished_reason(deck.semantic_profile, RECORDING_LINEAGE)
            if refusal is not None:
                raise RecoveryError("recovery_ngbehavior_unsupported", refusal)
        expanded = await asyncio.to_thread(
            expand_variations,
            [deck],
            args.variations,
            max_cases=state.config.max_experiment_cases,
            validate_applies_to=False,
        )
        blocking = [
            finding
            for finding in findings
            if RULES_BY_ID[finding["rule_id"]].disposition == "blocking"
        ]
        stopped = [
            finding for finding in checks.findings if finding["rule_id"] in BLOCKING_RULES
        ]
        if args.lint == "block" and (blocking or stopped):
            _append_terminal_cases(
                cases,
                circuit_id=circuit_id,
                circuit_path=source_path,
                staged_deck=staged.staged_deck,
                count=len(expanded),
                status="skipped",
                code="lint_blocked",
                message=(
                    f"{len(blocking) + len(stopped)} blocking lint finding(s) prevented "
                    "simulator submission"
                ),
                observations=observations,
                expanded_cases=expanded,
            )
        else:
            materialized = await asyncio.to_thread(
                materialize_variants,
                deck,
                expanded,
                staged.staged_deck.parent,
            )
            native_validator = NativeCaseValidator(staged, paths.staging_root)
            checks = await asyncio.to_thread(
                _checked,
                circuit_id,
                source_path,
                _check_cases,
                checks,
                staged,
                materialized,
                native is not None,
            )
            source.checks = checks.record()
            lineage_root = (
                await asyncio.to_thread(Store(state.working_dir).run_dir, job_id, simulator)
                if args.execution.recoverable
                else None
            )
            for offset, (variant, descriptor) in enumerate(
                zip(materialized, expanded, strict=True)
            ):
                case = ExperimentCase(
                    case_id=variant.case_id,
                    run_index=offset,
                    circuit=circuit_id,
                    circuit_path=source_path,
                    staged_deck=variant.path,
                    deck_sha256=variant.sha256,
                    assignments=variant.assignments,
                    observations=list(observations),
                    assigned=dict(descriptor.assignments),
                )
                if native is not None:
                    request = _native_request(native, circuit_id, descriptor.native_index)
                    case.native_statistics = NativeCaseRecord(request)
                    try:
                        case.native_statistics = await asyncio.to_thread(
                            native_validator.validate,
                            request,
                            variant,
                            descriptor,
                        )
                    except NativeCaseError as exc:
                        case.status = "failed"
                        case.failure_code = "pdk_native_validation"
                        case.failure_evidence = {"reason": exc.code}
                        case.error = str(exc)
                        case.completed_at = now()
                        case.native_statistics.unavailable_reason = str(exc)
                if args.execution.recoverable and case.status == "queued":
                    assert lineage_root is not None
                    inputs = await asyncio.to_thread(
                        capture_case_inputs,
                        case,
                        source,
                        lineage_root=lineage_root,
                        materialized=variant,
                        seeded=args.execution.simulator_seed is not None,
                    )
                    case.recovery = CaseRecovery(
                        inputs,
                        CaseAttempt(job_id, 0, f"{job_id}-{offset:04d}"),
                    )
                cases.append(case)
    except RecoveryError:
        # Opt-in is an admission contract: a capture refusal must reach the
        # caller before the coordinator can claim any of this inventory.
        raise
    except NativeRequestError:
        raise
    except (
        NetlistError,
        VariationError,
        DeckStagingError,
        SimulationError,
        OSError,
        ValueError,
    ) as exc:
        code, message = _circuit_error(exc, source_path)
        if checks is None:
            # Failed before the checks ran: a sheet whose export failed is
            # still checked on the bytes the export read.
            exported = runnable is not None or sheet is None
            checks = await asyncio.to_thread(
                _checked,
                circuit_id,
                source_path,
                _run_checks,
                state,
                source_path,
                sheet,
                None,
                None,
                args.suppress,
                (
                    ("staging_failed", "No deck was staged, so the deck checks did not run.")
                    if exported
                    else ("export_failed", "The export failed, so the deck checks did not run.")
                ),
            )
        if source is not None:
            source.checks = checks.record()
        _append_terminal_cases(
            cases,
            circuit_id=circuit_id,
            circuit_path=source_path,
            staged_deck=runnable or source_path,
            count=expected_count,
            status="failed",
            code=code,
            message=message,
            expanded_cases=expanded,
        )
    if native is not None:
        for index, case in enumerate(cases):
            if case.native_statistics is None:
                case.native_statistics = NativeCaseRecord(
                    _native_request(native, circuit_id, native.sample_start + index % native.runs),
                    unavailable_reason=case.error or case.status,
                )
    return _CircuitPreparation(
        circuit_id=circuit_id,
        cases=cases,
        source=source,
        lint_findings=findings,
        unstaged_checks=checks.record() if source is None and checks is not None else None,
    )


def _include_snapshots(staged: Any) -> list[tuple[Path, str, str]]:
    """The staged closure's own snapshots, as the lint and the checks read them."""
    return [(included.staged_path, included.text, included.codec) for included in staged.includes]


def _case_includes(staged: Any, variant: Any) -> tuple[list[tuple[Path, str, str]], bool]:
    """The includes a case reads, each copy it wrote in the place of the file
    it copies and under the copy's own path, as the case's deck names it;
    and whether a copy differs from the staged file in what is connected
    (``connectivity_of``). Blocking."""
    copies = {origin: copy for copy, origin in variant.copied_from}
    names = _copy_names(variant)
    read = [
        (included, copy, copy.read_bytes().decode(included.codec) if copy is not None else None)
        for included in staged.includes
        for copy in [copies.get(included.staged_path.resolve())]
    ]
    differs = any(
        text is not None and connectivity_of(text, names) != connectivity_of(included.text)
        for included, _copy, text in read
    )
    return [
        (included.staged_path, included.text, included.codec)
        if copy is None or text is None
        else (copy, text, included.codec)
        for included, copy, text in read
    ], differs


def _copy_names(variant: Any) -> dict[str, str]:
    """The file name of each include the case copied, to the name of the
    staged file it copies (``connectivity_of``)."""
    return {copy.name: origin.name for copy, origin in variant.copied_from}


def _checked(
    circuit_id: str,
    source_path: Path,
    check: Callable[..., CircuitChecks],
    *args: Any,
) -> CircuitChecks:
    """The one place a run calls its checks of a circuit: ``check(*args)``,
    or, should it raise, a ``check_failed`` row in their place, with the
    error logged. A check that fails never stops the run. Blocking."""
    try:
        return check(*args)
    except Exception as exc:
        emit_circuit_check_failed(circuit_id, source_path, exc)
        failed = CircuitChecks()
        failed.not_checked.append(
            {
                "check": "circuit_checks",
                "reason": "check_failed",
                "detail": "The checks of this circuit stopped on an error, so none is "
                f"reported: {type(exc).__name__}: {exc}",
            }
        )
        return failed


def _check_cases(
    checks: CircuitChecks, staged: Any, materialized: Sequence[Any], every_case: bool
) -> CircuitChecks:
    """``checks`` with each case of ``materialized`` checked on its own that
    reads what is connected otherwise than its circuit's deck does (every
    case, when ``every_case``: a ``pdk_native`` case's deck is the profile's).
    Blocking."""
    base = connectivity_of(staged.text)
    for variant in materialized:
        case_includes, differs = _case_includes(staged, variant)
        if (
            every_case
            or differs
            or connectivity_of(variant.text, _copy_names(variant)) != base
        ):
            checks.add_case(variant.case_id, variant.text, case_includes)
    checks.settle([variant.case_id for variant in materialized])
    return checks


def _run_checks(
    state: SessionState,
    source_path: Path,
    sheet: bytes | None,
    staged: Any,
    reader: SemanticProfile | None,
    suppress: list[str],
    deck_missing: tuple[str, str] | None = None,
    stands_in_for: Producer | None = None,
) -> CircuitChecks:
    """``circuit_checks.run_checks`` on one circuit of a run, read by
    ``reader``, or, when there is none, as LTspice stands in for
    ``stands_in_for`` (``stand_in_reader``). Blocking."""
    if reader is None and stands_in_for is not None:
        reader = stand_in_reader(state, stands_in_for)
    return run_checks(
        source=source_path,
        sheet=sheet,
        deck=staged.text if staged is not None else None,
        includes=_include_snapshots(staged) if staged is not None else [],
        reader=reader,
        resolver=state.symbols.for_sheet(source_path) if sheet is not None else None,
        suppress=suppress,
        deck_missing=deck_missing,
    )


def _seed_random_variations(args: RunExperimentsInput) -> RunExperimentsInput:
    """Give each random entry that has no seed one chosen now, so that every
    Monte Carlo the server runs can be replayed from what its cases record."""
    if not any(
        isinstance(item, RandomVariation) and item.seed is None for item in args.variations
    ):
        return args
    variations = [
        item.model_copy(update={"seed": secrets.randbelow(2**31)})
        if isinstance(item, RandomVariation) and item.seed is None
        else item
        for item in args.variations
    ]
    return args.model_copy(update={"variations": variations})


def _native_family(circuit_id: str, variations: list[Variation]) -> PdkNativeVariation | None:
    applicable = [
        item
        for item in variations
        if item.applies_to is None
        or circuit_id.casefold() in {name.casefold() for name in item.applies_to}
    ]
    native = [item for item in applicable if isinstance(item, PdkNativeVariation)]
    validate_family_ownership(
        [item.id for item in native],
        caller_random=any(isinstance(item, RandomVariation) for item in applicable),
    )
    return native[0] if native else None


def _native_request(
    family: PdkNativeVariation, circuit_id: str, index: int | None
) -> NativeRequest:
    return NativeRequest(circuit_id, family.id, family.profile, family.mode, family.seed, index)


def _attached_analysis_payload(job_id: str, request: dict[str, Any]) -> dict[str, Any]:
    """The analyze_results request an attached block expands to.

    One builder serves submission pre-flight and post-run execution. Pre-flight
    also validates presentation-only fields; the persisted execution request
    has already removed them before the post-run call reaches this builder.
    """
    payload: dict[str, Any] = {
        "sources": [
            {
                "job_id": job_id,
                "runs": "all",
                "label": _ATTACHED_ANALYSIS_LABEL,
                "plot_index": request.get("plot_index"),
                "dialect": request.get("dialect"),
                "other_raw": request.get("other_raw"),
            }
        ],
        "recipes": request.get("recipes") or [],
        "group_by": request.get("group_by") or [],
        # The one serializer for a step selection, so the two keys are spelled
        # here exactly as analyze_results stores them.
        **analyze.StepSelection.from_inputs(request).as_inputs(),
    }
    include = request.get("include")
    if include is not None:
        # The recorded request keeps include.per_run's cursor key, always
        # null (strip_presentation); analyze_results no longer takes it.
        include = copy.deepcopy(include)
        per_run = include.get("per_run")
        if isinstance(per_run, dict):
            per_run.pop("cursor", None)
        payload["include"] = include
    return payload


def _validate_attached_analysis(analyze_block: AttachedAnalysis) -> None:
    """Refuse a malformed attached analyze block BEFORE anything is staged.

    Validated only at the analysis stage, a typo'd recipe burns the whole
    simulation cycle — and the corrected block then changes the canonical
    fingerprint, so the retry re-runs every case. The placeholder job id used
    for this shape check never resolves, because validation does not touch the
    registry.
    """
    request = analyze_block.model_dump(mode="json", exclude_unset=False)
    refused = "The attached analyze block is not a valid analyze_results request: "
    try:
        expanded = analyze.AnalyzeResultsInput.model_validate(
            _attached_analysis_payload("preflight", request)
        )
    except ValidationError as exc:
        raise RecipeInvalidError(
            refused + validation_error_detail("analyze_results", exc)
        ) from exc
    # The input model deliberately skips per-recipe validation
    # (SkipValidation[Recipe] — items are validated lazily at execution so one
    # bad recipe fails one item). At SUBMISSION that laziness is the bug: every
    # recipe must be one the analysis after the runs can run, against the
    # sources it will read, before a simulator is asked to run.
    labels = [source.label for source in expanded.sources or []]
    for index, raw_recipe in enumerate(request.get("recipes") or []):
        try:
            analyze.recipe_of_request(raw_recipe, labels)
        except (ValueError, TypeError) as exc:
            raise RecipeInvalidError(
                f"{refused}recipes[{index}]: {validation_error_detail('analyze_results', exc)}"
            ) from exc


def attached_analysis_callback(state: SessionState) -> AnalysisCallback:
    """Bind the session onto the coordinator's job-only analysis hook.

    The coordinator hands the callback nothing but the job, so the session it
    must analyze against is closed over here.
    """

    async def run_attached_analysis(job: ExperimentJob) -> dict[str, Any]:
        payload = _attached_analysis_payload(job.job_id, job.analysis.request or {})
        try:
            args = analyze.AnalyzeResultsInput.model_validate(payload)
        except ValidationError as exc:
            raise SimulationError(
                "The attached analyze block is not a valid analyze_results request: "
                f"{validation_error_detail('analyze_results', exc)}"
            ) from exc
        # Resolved on the module, not bound at import: the analysis stage is
        # patched through ``tools.analyze`` in tests, and the attribute lookup
        # is what keeps that seam where the analysis actually lives.
        return await analyze.capture_attached_analysis(args, state)

    return run_attached_analysis


def _circuit_decks_for_validation(
    circuits: list[ExperimentCircuit], state: SessionState
) -> tuple[list[CircuitDeck], dict[str, dict[str, Any]]]:
    """The circuits as decks to validate, and an observation per derived id.

    Each deck's path is the circuit's, resolved here, once, before a job
    exists: a path the sandbox refuses, or a file that is no circuit, is the
    request's to fix, refused with what would be taken, not a failure met
    again in each of its cases.

    A circuit with no ``id`` takes its file stem, made valid and unique rather
    than refused (see ``derive_circuit_ids``); the observation, keyed by the id
    it ran under, says so on every case of that circuit. Blocking.
    """
    derived = derive_circuit_ids(
        [circuit.path for circuit in circuits], [circuit.id for circuit in circuits]
    )
    decks: list[CircuitDeck] = []
    notes: dict[str, dict[str, Any]] = {}
    for circuit, (circuit_id, note) in zip(circuits, derived, strict=True):
        path = safe_path(circuit.path, state)
        if not is_circuit_file(path):
            raise UnsupportedFileError(
                f"Circuit {circuit_id!r} is {path.name}, which is no circuit file: "
                f"run_experiments takes {NETLIST_SUFFIX_TEXT} or an .asc.",
                show_hint=False,
            )
        decks.append(CircuitDeck(circuit_id=circuit_id, path=path, text=""))
        if note is not None:
            notes[circuit_id] = {
                "code": "circuit_id_derived",
                "kind": "provenance",
                "detail": note,
                "evidence": {"path": circuit.path, "circuit_id": circuit_id},
            }
    return decks, notes


async def _load_matching_replay(
    args: RunExperimentsInput,
    state: SessionState,
    fingerprint: str,
) -> ExperimentReceipt | None:
    """Resolve a recorded submission before entering new staging.

    Only for a request_id the caller passed. An id this server minted a moment
    ago cannot name a recorded submission, so looking one up is a thread hop
    and a failed open on the majority of calls. Nothing is missed: the request
    gate does the authoritative lookup either way.
    """
    if "request_id" not in args.model_fields_set:
        return None
    from ltspice_mcp.lib.experiment_resume import lookup_root_recovery

    simulator = resolve_run_simulator(args.execution.simulator, state)
    recovery = await lookup_root_recovery(
        state,
        request_id=args.request_id,
        fingerprint=fingerprint,
        simulator=simulator,
        recoverable=args.execution.recoverable,
        analysis_callback=attached_analysis_callback(state) if args.analyze is not None else None,
    )
    if recovery is not None:
        return recovery
    index = await asyncio.to_thread(
        experiment_store.load_request_index,
        args.request_id,
        state.working_dir,
    )
    if index is None:
        return None
    refuse_another_request(index, args.request_id, fingerprint, CANONICALIZER_VERSION)
    # Found as every replay finds its job (``resolve_recorded_job``). An id the
    # index names but no record answers is the request gate's to handle.
    job = await resolve_recorded_job(state, str(index.get("job_id", "")))
    if job is None:
        return None
    refuse_inconsistent_record(job, args.request_id, fingerprint, CANONICALIZER_VERSION)
    # What this request would run on now, resolved as a fresh submission
    # resolves it: a default simulator that changed since is a different build.
    await asyncio.to_thread(
        lambda: verify_replay(job, args.request_id, executable_identity(simulator))
    )
    # The receipt's ``replayed`` is the fact about this call; the record changes
    # only as resolution reconciles it.
    return ExperimentReceipt(job=job, replayed=True, control_token=job.control_token)


def _argument_warnings(args: RunExperimentsInput, wait_note: str | None) -> list[str]:
    """What this call asked for that is served differently: a value held to its
    cap, and a repeat in the attached analysis read once. Whether the job runs
    on past a held dwell is the receipt's to say (``_dwell_and_respond``)."""
    notes: list[str] = []
    if wait_note is not None:
        notes.append(wait_note)
    if args.analyze is not None:
        notes.extend(f"analyze.{note}" for note in args.analyze.argument_notes())
        per_run = args.analyze.include.per_run if args.analyze.include else None
        held = per_run.limit_note() if per_run is not None else None
        if held is not None:
            notes.append(f"analyze.include.per_run.{held}")
    return notes


async def _dwell_and_respond(
    receipt: ExperimentReceipt,
    wait_s: float,
    state: SessionState,
    *,
    lint_by_circuit: dict[str, list[dict[str, Any]]] | None = None,
    provenance: bool = False,
    run_fields: list[str] | None = None,
    analysis_fields: list[str] | None = None,
    budget: ResponseBudget,
    warnings: list[str] | None = None,
) -> types.CallToolResult:
    """Wait up to ``wait_s`` for the job, then return its receipt. A job still
    running when the dwell ends is said to be by the receipt's ``hint``."""
    job = receipt.job
    if job.status not in TERMINAL_STATUSES and wait_s > 0:
        job, _ = await state.job_registry.wait(job, wait_s)
    snapshot = await snapshot_receipt_live(
        job,
        state,
        control_token=receipt.control_token,
        lint_by_circuit=lint_by_circuit,
    )

    def build() -> dict[str, Any]:
        data = render_receipt_snapshot(
            snapshot,
            control_token=receipt.control_token,
            provenance=provenance,
            run_fields=run_fields,
            analysis_fields=analysis_fields,
            analysis_served=frozenset(state.tool_dispatch),
        )
        data["replayed"] = receipt.replayed
        if warnings:
            data["warnings"] = [*warnings, *data.get("warnings", [])]
        return finalize_receipt(data)

    return format_response(
        await present_job_answer(
            build,
            receipt_parts(run_fields, snapshot, analysis_fields=analysis_fields),
            tool="run_experiments",
            schema=RUN_EXPERIMENTS_OUTPUT_SCHEMA,
            budget=budget,
            state=state,
            # A replay is how a caller recovers a reply it lost: sent in full.
            delivery="replay" if receipt.replayed else "run",
        )
    )


def _append_terminal_cases(
    cases: list[ExperimentCase],
    *,
    circuit_id: str,
    circuit_path: Path | None,
    staged_deck: Path | None,
    count: int,
    status: Literal["failed", "skipped"],
    code: str,
    message: str,
    observations: list[dict[str, Any]] | None = None,
    expanded_cases: list[ExpandedCase] | None = None,
) -> None:
    descriptors: list[ExpandedCase | None] = (
        list(expanded_cases) if expanded_cases is not None else [None] * count
    )
    if len(descriptors) != count:
        raise VariationError(
            "completeness_mismatch",
            f"Prepared {len(descriptors)} terminal case descriptors, expected {count}",
        )
    for local_index, expanded in enumerate(descriptors):
        assignments = dict(expanded.assignments) if expanded is not None else {}
        if (
            expanded is not None
            and expanded.random is not None
            and expanded.random_index is not None
        ):
            assignments.update(
                random_identity(expanded.random, expanded.random_index, expanded.circuit_id)
            )
        cases.append(
            ExperimentCase(
                case_id=(
                    expanded.case_id
                    if expanded is not None
                    else format_case_id(circuit_id, local_index)
                ),
                run_index=len(cases),
                circuit=circuit_id,
                circuit_path=circuit_path or Path(circuit_id),
                staged_deck=staged_deck or Path(circuit_id),
                deck_sha256="",
                assignments=assignments,
                assigned=dict(expanded.assignments) if expanded is not None else {},
                status=status,
                error=message,
                failure_code=code,
                observations=list(observations or []),
            )
        )


def _circuit_error(exc: Exception, source_path: Path) -> tuple[str, str]:
    if isinstance(exc, (VariationError, DeckStagingError, MismatchPlanError, UnreadableCardError)):
        return exc.code, str(exc)
    if is_asc(source_path) and isinstance(exc, SimulationError):
        return "asc_export_unavailable", str(exc)
    if isinstance(exc, FileNotFoundError):
        return "source_not_found", str(exc)
    return "submission_failed", str(exc)


async def _routing_failure_response(
    args: RunExperimentsInput,
    circuits: list[CircuitDeck],
    exc: DeckStagingError,
    projected: int,
    *,
    budget: ResponseBudget,
    state: SessionState,
) -> types.CallToolResult:
    cases: list[ExperimentCase] = []
    for circuit in circuits:
        count = projected_case_count(circuit.circuit_id, args.variations)
        _append_terminal_cases(
            cases,
            circuit_id=circuit.circuit_id,
            circuit_path=circuit.path,
            staged_deck=circuit.path,
            count=count,
            status="failed",
            code=exc.code,
            message=str(exc),
        )
    failures = [
        {
            "case_id": case.case_id,
            "code": exc.code,
            "message": str(exc),
        }
        for case in cases
    ]
    completeness = Completeness(
        declared=len(circuits),
        expanded=projected,
        failed=projected,
    )
    data = _empty_payload(args.request_id)
    data.update(
        {
            "status": "failed",
            # Every declared case failed to stage, but the lint pass and the
            # completeness reconciliation did report.
            "outcome": outcome_of(failures),
            "completeness": completeness,
            # Lint lists only the circuits with findings, and this pass found none.
            "lint": [],
            "failures": failures,
            "hint": (
                "Configure an available Windows-native temp directory before "
                "retrying WSL LTspice experiments."
            ),
        }
    )
    data["runs"] = runs_page(cases, args.run_fields, warnings=data["warnings"])
    finalize_receipt(data)
    # No job holds these cases, so a cut of their rows is stored and named by
    # its file, as every receipt is presented.
    return await _render_static_run_receipt(
        data,
        budget,
        state,
        run_fields=args.run_fields,
        # The facts on each case, which run_fields may project out of the rows.
        rows=runs_page(cases)["items"],
    )


def submission_error_payload(
    request_id: str,
    *,
    code: str,
    message: str,
    stage: str,
    retryable: bool,
    commit_state: Literal["not_started", "committed", "unknown"],
    hint: str,
) -> dict[str, Any]:
    """The receipt-shaped payload for a call that produced no job.

    Public because a submission can now fail outside this handler: the Python
    API's detached mode spawns a process to submit, and a failure there has to
    reach the caller in the same shape as a failure here. ``hint`` is the
    message followed by the failure's recovery step (``failure_text``), as a
    jobs refusal says it; there is no default, so no caller can leave the step
    out by not asking for it.
    """
    data = _empty_payload(request_id)
    data.update(
        {
            "hint": hint,
            "error": {
                "code": code,
                "message": message,
                "stage": stage,
                "retryable": retryable,
                "commit_state": commit_state,
            },
        }
    )
    return finalize_receipt(data)


async def _error_response(
    request_id: str,
    *,
    code: str,
    failure: Exception,
    stage: str,
    retryable: bool,
    commit_state: Literal["not_started", "committed", "unknown"],
    budget: ResponseBudget,
    state: SessionState,
) -> types.CallToolResult:
    """A refusal before any job exists, hinted with ``failure``'s recovery
    step from the one table every surface reads (``failure_text``)."""
    data = submission_error_payload(
        request_id,
        code=code,
        message=str(failure),
        stage=stage,
        retryable=retryable,
        commit_state=commit_state,
        hint=failure_text(failure, state),
    )
    return await _render_static_run_receipt(data, budget, state, is_error=True)


async def _post_submit_error_response(
    receipt: ExperimentReceipt,
    exc: Exception,
    lint_by_circuit: dict[str, list[dict[str, Any]]] | None,
    *,
    budget: ResponseBudget,
    state: SessionState,
) -> types.CallToolResult:
    """Envelope for a failure after the experiment committed.

    Commitment is irreversible even when launch is still pending. The job_id
    and control_token must survive a response failure so the caller can follow
    or cancel the committed work instead of submitting it again under a new id.
    """
    job = receipt.job

    def error_message(*errors: Exception | None) -> str:
        messages: list[str] = []
        for error in errors:
            if error is not None and str(error) not in messages:
                messages.append(str(error))
        return "; ".join(messages)

    build_error: Exception | None = None
    try:
        snapshot = snapshot_receipt(
            job,
            state,
            control_token=receipt.control_token,
            lint_by_circuit=lint_by_circuit,
        )
        handles = {
            "job_id": snapshot.job_id,
            "status": snapshot.status,
            "outcome": outcome_of([], in_progress=True),
            "control_token": receipt.control_token,
            "completeness": copy.deepcopy(snapshot.completeness),
        }
        data = render_receipt_snapshot(snapshot, control_token=receipt.control_token)
    except Exception as payload_exc:
        build_error = payload_exc
        # The snapshot itself can be what failed. These minimum handles are the
        # last-resort recovery surface and avoid copying any other mutable
        # receipt field independently.
        handles = {
            "job_id": job.job_id,
            "status": job.status,
            "outcome": outcome_of([], in_progress=True),
            "control_token": receipt.control_token,
            "completeness": copy.deepcopy(job.completeness),
        }
        # Even the receipt builder failed. Fall back to the minimum that keeps
        # the running job reachable rather than losing the handles with it.
        data = _empty_payload(job.request_id)
        data.update(handles)
    data["replayed"] = receipt.replayed
    route = (
        "The experiment is committed. "
        f"{mcp_call('jobs', {'action': 'status', 'job_id': job.job_id})} follows it, and "
        + cancel_call(
            job.job_id,
            receipt.control_token
            if receipt.control_token is not None
            else Unfilled("its control_token"),
        )
        + " stops it."
    )
    data["hint"] = route
    data["error"] = {
        "code": (
            exc.code
            if isinstance(exc, SubmissionCommitted)
            else raise_site_code(exc) or "receipt_failed"
        ),
        "message": error_message(exc, build_error),
        "stage": "submission" if isinstance(exc, SubmissionCommitted) else "receipt",
        "retryable": True,
        "commit_state": "committed",
    }
    finalize_receipt(data)
    try:
        return await _render_static_run_receipt(
            data,
            budget,
            state,
            is_error=True,
            delivery="replay" if receipt.replayed else "run",
        )
    except Exception as render_exc:
        # Non-recursive rescue boundary: no renderer or full payload builder is
        # called again after it fails. The minimum durable handles survive.
        minimal = _empty_payload(job.request_id)
        minimal.update(
            {
                **handles,
                "hint": route,
                "error": {
                    **data["error"],
                    "message": error_message(exc, build_error, render_exc),
                },
            }
        )
        finalize_receipt(minimal)
        result = format_response(minimal)
        result.is_error = True
        return result


def _empty_payload(request_id: str) -> dict[str, Any]:
    """The skeleton for a call that produced no job.

    Its outcome says so — something went wrong and nothing came back with it.
    A caller that goes on to fill in a job overwrites it.
    """
    return {
        "job_id": None,
        "request_id": request_id,
        "status": "failed",
        "outcome": outcome_of(True, delivered=False),
        "source": [],
        "completeness": Completeness(),
        "lint": [],
        "runs": runs_page([]),
        "failures": [],
        "observations": [],
        "warnings": [],
        "artifacts": [],
        "hint": "",
        # Nothing came back, so nothing was answered from an existing job.
        "replayed": False,
    }
