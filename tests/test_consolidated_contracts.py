"""Cross-cutting contract battery over the six consolidated tools.

Forcing functions for the shared conventions in mcp_v1_design.md sections 2/3
that no single per-tool test guards: the page-object shape, the findings shape,
channel separation, the error-object envelope where declared, outcome presence,
callable pagination, isError vs per-item failure isolation, stable error codes,
and service routing for raw/log parsers in public adapters. A seventh tool
or a regression in any of the six trips one of these.

Uniform envelope (asserted, not merely documented): all six tools carry a
call-level ``outcome`` drawn from the single ratified vocabulary
``complete|partial|failed|in_progress`` — no per-tool dialect survives. Every
outcome enum a tool declares must be a subset of that vocabulary, and every
top-level error object must carry the full ``{code, message, stage, retryable,
commit_state}`` envelope on the failure paths that declare one. inspect is a
per-item read batch: its call-level outcome is ``complete`` when every query
succeeds and ``partial`` when any isolates a failure.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ltspice_mcp.errors import InvalidCursorError, RecipeInvalidError
from ltspice_mcp.lib.pin_legend import PageCursorError, paginate_view
from ltspice_mcp.lib.presenter import open_record
from ltspice_mcp.lib.recipes import DISCRIMINANTS
from ltspice_mcp.tools import _base, get_tools
from ltspice_mcp.tools.experiments import (
    AttachedAnalysis,
    RunExperimentsInput,
    _validate_attached_analysis,
)
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.schematic_edit import EditViewCursors, _validate_view_cursors
from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit

# ENVELOPE_TOOLS = the six envelope ops; REGISTERED_TOOLS adds the plot widget
# and run_code, which join the surface completeness and size pins (every client
# pays their schema) but not the envelope contract matrix. Shared in conftest
# so every file naming the surface reads one constant.
from tests._text import flat, has_heading, names
from tests.conftest import (
    ENVELOPE_TOOLS,
    REGISTERED_TOOLS,
    advertised_input_schemas,
    property_names,
    schema_descriptions,
)

# The single ratified outcome vocabulary (design section 2). No per-tool dialect
# is allowed: every outcome enum any of the six declares must be a subset.
CONTRACT_OUTCOMES = frozenset({"complete", "partial", "failed", "in_progress"})


def _registered() -> dict[str, Any]:
    defs, _ = get_tools()
    return {tool_def.name: tool_def for tool_def in defs}


def _source_definitions() -> dict[str, Any]:
    """The dispatch-side definitions — full prose and outputSchema intact."""
    _, dispatch = get_tools()
    return {name: rt.definition for name, rt in dispatch.items()}


def _output_schemas() -> dict[str, dict[str, Any]]:
    # The wire defs drop outputSchema; the declared shapes live on the
    # dispatch-side definitions (keyed here by wire names so deprecated
    # aliases can't double-count). Non-None is asserted so every consumer
    # gets a plain dict; the named per-tool pin is TestOutputSchemaCoverage.
    _, dispatch = get_tools()
    schemas: dict[str, dict[str, Any]] = {}
    for name in _registered():
        schema = dispatch[name].definition.output_schema
        assert schema is not None, f"{name}: consolidated tool must declare an outputSchema"
        schemas[name] = schema
    return schemas


# The routes a description points a caller at, matched without depending on
# quote style or spacing.
def _api_reference_call(tool: str) -> re.Pattern[str]:
    return re.compile(rf"api\.reference\(\s*['\"]{re.escape(tool)}['\"]\s*\)")


def _reference_lookup(query: str | None = None) -> re.Pattern[str]:
    pattern = r"inspect\(queries=\[\{['\"]kind['\"]: ['\"]reference['\"]"
    if query is not None:
        pattern += rf", ['\"]query['\"]: ['\"]{re.escape(query)}['\"]"
    return re.compile(pattern)


def _names_guide_section(text: str, section: str) -> bool:
    """The text points at a guide section by name, and the guide has it."""
    from ltspice_mcp.lib import guide

    assert section in guide.names()
    return re.search(rf"guide section\s+['\"]{re.escape(section)}['\"]", text) is not None


class TestAttachedRecipeGrammar:
    """``run_experiments.analyze.recipes`` IS an ``analyze_results`` request.

    Advertised as a bare object, the grammar was discoverable only from the
    other tool, and a typo in it surfaced at the analysis stage — after the
    whole simulation had run. Advertised as a second copy of the recipe union,
    it cost 13 KB on every session to restate what that tool already publishes
    on the same wire. What ships is what a caller cannot derive: the metric
    names, the key every recipe carries, and a pointer to the field trees. The
    model behind it is the union either way.
    """

    @staticmethod
    def _attached_recipe_items(schema: dict[str, Any]) -> dict[str, Any]:
        """The advertised shape of one attached recipe."""
        # 'analyze' is optional, so the block sits in a nullable branch.
        ref = next(
            item["$ref"] for item in schema["properties"]["analyze"]["anyOf"] if "$ref" in item
        )
        attached = schema["$defs"][ref.split("/")[-1]]
        return attached["properties"]["recipes"]["items"]

    def test_the_advertised_metrics_are_exactly_the_recipe_union(self):
        """Derived from the union on both sides, so a new recipe metric that
        never reaches this enum fails here instead of being unmentionable in
        an attached block."""
        items = self._attached_recipe_items(_registered()["run_experiments"].input_schema)
        assert set(items["properties"]["metric"]["enum"]) == set(DISCRIMINANTS)

        analyze = _registered()["analyze_results"].input_schema
        standalone = analyze["properties"]["recipes"]["items"]
        # The branches themselves, not a discriminator mapping: the advertised
        # schema drops that table because each branch's own 'metric' const
        # already carries the value it maps.
        branches = [
            analyze["$defs"][branch["$ref"].split("/")[-1]] for branch in standalone["oneOf"]
        ]
        assert {branch["properties"]["metric"]["const"] for branch in branches} == set(
            DISCRIMINANTS
        )

    def test_the_stub_points_at_the_channels_that_carry_the_fields(self):
        items = self._attached_recipe_items(_registered()["run_experiments"].input_schema)
        description = items.get("description") or ""
        assert "recipes" in _registered()["analyze_results"].input_schema["properties"]
        assert "analyze_results.recipes" in description
        assert _api_reference_call("analyze_results").search(description)
        assert _names_guide_section(description, "tools")
        # Permissive on purpose, like the dormant recipe stubs: a client
        # pre-validating a full recipe against this shape must still send it.
        assert "additionalProperties" not in items
        assert set(items["required"]) == {"key", "metric"}

    def test_a_full_recipe_is_still_what_the_tool_takes(self):
        """The stub narrows the advertisement, never the accepted call.

        All three gates a full recipe passes through: the published schema
        (which the server SDK checks before dispatch), the input model, and the
        submission gate.
        """
        payload = {
            "request_id": "attached-full-recipe",
            "circuits": [{"path": "dut.cir"}],
            "analyze": {
                "recipes": [
                    {
                        "key": "pm",
                        "metric": "stability",
                        "signal": "V(out)",
                        "reduce": ["min"],
                        "field": "phase_margin_deg",
                        "spec": {"min": 45.0},
                    }
                ]
            },
        }
        jsonschema.validate(
            instance=payload,
            schema=_registered()["run_experiments"].input_schema,
        )
        args = RunExperimentsInput.model_validate(payload)
        assert args.analyze is not None
        _validate_attached_analysis(args.analyze)

    @pytest.mark.parametrize(
        "recipe",
        [
            {"key": "x", "metric": "no_such_metric"},
            {"key": "x", "metric": "stability", "signal": "V(out)", "not_a_field": 1},
            {"metric": "summary"},
        ],
        ids=["unknown-metric", "unknown-field", "no-key"],
    )
    def test_a_malformed_recipe_is_refused_before_anything_is_staged(self, recipe: dict):
        """The submission gate, which runs before a deck is staged or a case
        submitted (the no-simulation half is pinned in test_run_experiments.py).
        """
        block = AttachedAnalysis.model_validate({"recipes": [recipe]})
        with pytest.raises(RecipeInvalidError, match="attached analyze block"):
            _validate_attached_analysis(block)


def _schema_variants(schema: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The schema itself plus each top-level oneOf branch (jobs is a oneOf)."""
    yield schema
    for branch in schema.get("oneOf", []):
        if isinstance(branch, dict):
            yield branch


def _property_objects(node: Any) -> Iterator[dict[str, Any]]:
    """Every dict node that declares a JSON-Schema ``properties`` map, recursively."""
    if isinstance(node, dict):
        if isinstance(node.get("properties"), dict):
            yield node
        for value in node.values():
            yield from _property_objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from _property_objects(item)


def _as_type_set(node: dict[str, Any]) -> set[str]:
    declared = node.get("type")
    if isinstance(declared, str):
        return {declared}
    if isinstance(declared, list):
        return set(declared)
    return set()


def test_budget_owner_matrix_pins_the_complete_consolidated_surface():
    schemas = advertised_input_schemas()
    assert set(schemas) == set(REGISTERED_TOOLS)
    owners = {name for name, schema in schemas.items() if "budget" in schema.get("properties", {})}
    assert owners == {"run_experiments", "jobs", "analyze_results", "inspect"}


class TestPageObjectShape:
    """Every page declares {items, total, returned} (design section 2)."""

    @pytest.mark.parametrize("name", ENVELOPE_TOOLS)
    def test_pages_declare_the_full_page_shape(self, name: str):
        schema = _output_schemas()[name]
        assert schema is not None
        page_count = 0
        for obj in _property_objects(schema):
            props = obj["properties"]
            # A page is an object with both an ``items`` and a ``returned``
            # property (``returned`` disambiguates from unrelated ``items``).
            if "items" in props and "returned" in props:
                page_count += 1
                for field in ("items", "total", "returned"):
                    assert field in props, f"{name}: page object missing {field!r}"
        # The tools that surface a canonical page object must declare it well.
        # inspect is excluded: it is a per-item results batch whose pagination
        # lives as a per-item ``page`` {total,returned,truncated} + next_cursor,
        # not a nested {items,...} page object (its callability is covered by
        # TestCallablePagination).
        if name in {"jobs", "analyze_results", "edit_schematic"}:
            assert page_count >= 1, f"{name}: expected at least one page object"


class TestFindingsShape:
    """Every finding carries at + subject so an agent can locate what to fix."""

    @pytest.mark.parametrize("name", ENVELOPE_TOOLS)
    def test_findings_require_at_and_subject(self, name: str):
        schema = _output_schemas()[name]
        # A receipt's lint entry states once, as its ``file``, the file every
        # finding names; a finding there with no line or point has no ``at``.
        stated_once = [
            obj["properties"]["findings"]["items"]
            for obj in _property_objects(schema)
            if "file" in obj["properties"]
            and "rule_id" in obj["properties"].get("findings", {}).get("items", {}).get(
                "properties", {}
            )
        ]
        for obj in _property_objects(schema):
            if "rule_id" not in obj["properties"]:
                continue
            required = set(obj.get("required", []))
            needed = {"subject"} if any(obj is held for held in stated_once) else {"at", "subject"}
            assert needed <= required, (
                f"{name}: a findings object omits at/subject from required "
                f"(has {sorted(required)})"
            )


class TestChannelSeparation:
    """observations / warnings / failures are distinct arrays, never merged.

    The channel list comes from ``_base.ENVELOPE_CHANNELS`` rather than being
    restated here, so the type that declares the envelope is what this checks.
    """

    @pytest.mark.parametrize("name", ENVELOPE_TOOLS)
    def test_each_channel_is_a_separate_array(self, name: str):
        schema = _output_schemas()[name]
        for obj in _property_objects(schema):
            props = obj["properties"]
            for channel in _base.ENVELOPE_CHANNELS:
                if channel not in props:
                    continue
                assert "array" in _as_type_set(props[channel]), (
                    f"{name}: channel {channel!r} is not an array — a merged or "
                    "retyped channel violates the three-channel contract"
                )


def _module_source(mod: str) -> tuple[Path, str]:
    import importlib

    module = importlib.import_module(f"ltspice_mcp.tools.{mod}")
    assert module.__file__ is not None
    path = Path(module.__file__)
    return path, path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# The outcome scan: which modules, and what counts as naming an outcome
# ---------------------------------------------------------------------------

# ``_base`` owns the rule, so it is the one module allowed to spell the
# vocabulary out; everything else has to call it.
_OUTCOME_RULE_MODULE = "_base"


def _tools_module_closure(seeds: Iterator[str] | list[str]) -> tuple[str, ...]:
    """Every ``ltspice_mcp.tools`` module reachable from the seed modules.

    Derived rather than listed: ``jobs`` and ``run_experiments`` build their
    envelopes in ``receipts``, so scanning only the modules that carry
    ``@registry.tool`` would miss where their outcome is actually decided.
    """
    seen: set[str] = set()
    queue = list(seeds)
    while queue:
        name = queue.pop()
        if name in seen or name == _OUTCOME_RULE_MODULE:
            continue
        seen.add(name)
        _, source = _module_source(name)
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.module == "ltspice_mcp.tools":
                queue += [alias.name for alias in node.names]
            elif node.module and node.module.startswith("ltspice_mcp.tools."):
                queue.append(node.module.split(".")[-1])
    return tuple(sorted(seen))


def _handler_modules() -> list[str]:
    """The module each registered consolidated tool's handler lives in."""
    _, dispatch = get_tools()
    return [dispatch[name].handler.__module__.split(".")[-1] for name in ENVELOPE_TOOLS]


_OUTCOME_MODULES = _tools_module_closure(_handler_modules())


def _outcome_value_nodes(tree: ast.AST) -> Iterator[ast.expr]:
    """Every expression that becomes a payload's ``outcome``.

    A dict entry, a keyword argument, an assignment to ``outcome`` or to
    ``…["outcome"]``, and what an ``…_outcome`` helper returns. A bare
    ``"failed"`` elsewhere is a job status that happens to share a spelling, and
    an ``enum`` list is the declared vocabulary — neither is a decision.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value == "outcome":
                    yield value
        elif isinstance(node, ast.keyword) and node.arg == "outcome":
            yield node.value
        elif isinstance(node, ast.Assign) and node.value is not None:
            for target in node.targets:
                if (isinstance(target, ast.Name) and target.id == "outcome") or (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.slice, ast.Constant)
                    and target.slice.value == "outcome"
                ):
                    yield node.value
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.endswith(
            "_outcome"
        ):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Return) and inner.value is not None:
                    yield inner.value


def _binds_an_outcome(tree: ast.AST) -> bool:
    return any(True for _ in _outcome_value_nodes(tree))


def _spelled_out(value: ast.expr) -> Iterator[ast.Constant]:
    """The outcome names an expression states directly, ladder branches included.

    Only the shapes a hand-rolled verdict takes: the bare literal and the
    conditional/boolean trees it hides in. A call is NOT descended into —
    ``outcome_schema("complete", "partial")`` declares the vocabulary and
    ``outcome_of(...)`` applies the rule; neither is a tool deciding for itself.
    """
    if isinstance(value, ast.Constant) and value.value in CONTRACT_OUTCOMES:
        yield value
    elif isinstance(value, ast.IfExp):
        yield from _spelled_out(value.body)
        yield from _spelled_out(value.orelse)
    elif isinstance(value, ast.BoolOp):
        for operand in value.values:
            yield from _spelled_out(operand)


def _outcome_literals(source: str) -> list[tuple[int, str]]:
    """Outcome names spelled out where the shared rule should have decided them."""
    return [
        (node.lineno, str(node.value))
        for value in _outcome_value_nodes(ast.parse(source))
        for node in _spelled_out(value)
    ]


class TestSharedOutcomeRule:
    """One rule decides every call-level outcome, and every tool routes through it.

    The vocabulary test below pins what a tool may SAY; this pins how it
    decides. Six hand-written ladders agreeing today is not the same as one
    rule they all call, and the ladders are where a dialect creeps in.
    """

    def test_base_owns_the_vocabulary_the_contract_pins(self):
        assert set(_base.CONTRACT_OUTCOMES) == CONTRACT_OUTCOMES

    def test_the_envelope_type_declares_the_five_shared_keys(self):
        assert set(_base.ENVELOPE_KEYS) == {
            "outcome",
            "failures",
            "observations",
            "warnings",
            "hint",
        }
        assert set(_base.ENVELOPE_CHANNELS) < set(_base.ENVELOPE_KEYS)

    def test_outcome_schema_refuses_a_value_outside_the_vocabulary(self):
        with pytest.raises(ValueError, match="ratified vocabulary"):
            _base.outcome_schema("complete", "mostly_fine")

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, "complete"),
            ({"partial": True}, "partial"),
            ({"failures": [1]}, "partial"),
            ({"failures": [1], "delivered": False}, "failed"),
            ({"failures": [1], "in_progress": True}, "in_progress"),
            ({"partial": True, "in_progress": True}, "in_progress"),
        ],
    )
    def test_the_rule_ranks_in_progress_over_failure_over_shortfall(
        self, kwargs: dict[str, Any], expected: str
    ):
        failures = kwargs.pop("failures", [])
        assert _base.outcome_of(failures, **kwargs) == expected

    @pytest.mark.parametrize("module", _OUTCOME_MODULES)
    def test_no_handler_module_writes_an_outcome_literal(self, module: str):
        """Source-level, because the point is that no tool re-derives the
        vocabulary: a re-added ``"outcome": "complete"`` fails here even while
        it happens to agree with the rule it replaced.

        The module list is DERIVED from the registered tools (see
        ``_OUTCOME_MODULES``), so a tool that never routed through the rule
        cannot be missing from a hand-written list the way edit_schematic was:
        it is scanned because it is registered.
        """
        _, source = _module_source(module)
        offenders = sorted(f"line {line}: {value!r}" for line, value in _outcome_literals(source))
        assert not offenders, (
            f"{module} names an outcome with a literal ({'; '.join(offenders)}) — "
            "_base.outcome_of is what decides it"
        )

    def test_every_module_that_names_an_outcome_calls_the_shared_rule(self):
        trees = {module: ast.parse(_module_source(module)[1]) for module in _OUTCOME_MODULES}
        builders = {module: tree for module, tree in trees.items() if _binds_an_outcome(tree)}
        assert builders, "no handler module builds an outcome — the scan has rotted"
        bypassing = sorted(
            module
            for module, tree in builders.items()
            if "outcome_of"
            not in {_call_name(node) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        )
        assert not bypassing, f"{bypassing} build an outcome without calling outcome_of"


class TestOutcomeEnvelope:
    """All six tools carry a call-level outcome from the one ratified vocabulary."""

    @pytest.mark.parametrize("name", ENVELOPE_TOOLS)
    def test_declares_a_non_empty_outcome_enum(self, name: str):
        schema = _output_schemas()[name]
        enums = [
            obj["properties"]["outcome"].get("enum")
            for obj in _property_objects(schema)
            if "outcome" in obj["properties"]
        ]
        assert enums, f"{name}: no outcome property declared"
        assert all(e for e in enums), f"{name}: an outcome property has an empty enum"

    @pytest.mark.parametrize("name", ENVELOPE_TOOLS)
    def test_outcome_enum_is_a_subset_of_the_ratified_vocabulary(self, name: str):
        schema = _output_schemas()[name]
        declared_something = False
        for obj in _property_objects(schema):
            enum = obj["properties"].get("outcome", {}).get("enum")
            if not enum:
                continue
            declared_something = True
            stray = set(enum) - CONTRACT_OUTCOMES
            assert not stray, (
                f"{name}: outcome enum declares {sorted(stray)} outside the ratified "
                f"vocabulary {sorted(CONTRACT_OUTCOMES)}"
            )
        assert declared_something, f"{name}: no outcome enum declared"


class TestErrorEnvelope:
    """Error objects carry stable, machine-actionable fields."""

    def _top_error_objects(self, name: str) -> list[dict[str, Any]]:
        found = []
        for variant in _schema_variants(_output_schemas()[name]):
            props = variant.get("properties", {})
            err = props.get("error")
            if isinstance(err, dict) and isinstance(err.get("properties"), dict):
                found.append(err)
        return found

    _FULL_ENVELOPE = frozenset({"code", "message", "stage", "commit_state"})

    @pytest.mark.parametrize("name", ENVELOPE_TOOLS)
    def test_every_top_level_error_object_is_the_full_envelope(self, name: str):
        # Uniform failure-shape contract: wherever a tool declares a top-level
        # error object it carries the full {code, message, stage, commit_state}
        # envelope, so a caller can decide whether re-submission is safe
        # (design section 2), and declares retryable, which a reply carries
        # only when it is true, as it leaves out every false flag. Tools that
        # route failures through findings or per-item channels declare no
        # top-level error object and pass vacuously.
        for err in self._top_error_objects(name):
            required = set(err.get("required", []))
            assert required >= self._FULL_ENVELOPE, (
                f"{name}: error envelope missing fields (has {sorted(required)})"
            )
            assert "retryable" in err["properties"], f"{name}: error declares no retryable"
            assert "retryable" not in required, f"{name}: a false retryable is left out"

    @pytest.mark.parametrize("name", ["run_experiments", "jobs", "edit_schematic"])
    def test_write_and_execute_planes_declare_a_full_error_envelope(self, name: str):
        # The durable EXECUTE plane and the transactional AUTHOR write both MUST
        # surface a top-level error object, not just may (design section 2).
        errors = self._top_error_objects(name)
        assert errors, f"{name}: no top-level error object declared"
        for err in errors:
            required = set(err.get("required", []))
            assert required >= self._FULL_ENVELOPE, (
                f"{name}: error envelope missing fields (has {sorted(required)})"
            )


class TestCallablePagination:
    """A tool that returns a next_cursor accepts a matching cursor input, and
    the ones that cut a reply say how to read on with the page call."""

    def test_edit_schematic_accepts_the_view_cursors_it_returns(self):
        out_props = property_names(_output_schemas()["edit_schematic"])
        assert "next_cursor" in out_props, "edit_schematic: expected a paginated output"
        in_props = property_names(advertised_input_schemas()["edit_schematic"])
        assert "view_cursors" in in_props

    @pytest.mark.parametrize("name", ["jobs", "analyze_results", "inspect", "verify_circuit"])
    def test_a_tool_that_cuts_its_reply_reads_on_with_the_page_call(self, name: str):
        assert "cut" in property_names(_output_schemas()[name])
        in_props = property_names(advertised_input_schemas()[name])
        assert not {"cursor", "continue", "continuation", "findings_cursor"} & (
            in_props - ({"cursor"} if name == "inspect" else set())
        )


class TestOutputSchemaCoverage:
    """Every registered tool declares an outputSchema, so the session-wide
    conformance hook (conftest) validates every structuredContent it emits."""

    def test_every_registered_tool_declares_an_output_schema(self):
        _, dispatch = get_tools()
        missing = sorted(
            name
            for name, registered in dispatch.items()
            if not registered.definition.output_schema
        )
        assert not missing, f"tools with no declared outputSchema: {missing}"


# Serialized size, in characters, of each tool's advertised definition — the
# name, description and inputSchema a client loads before it can call anything.
# Every session pays it whether or not the tool is used, so each has an upper
# bound: a field, an option or a sentence that grows past it fails here, and
# the bound is then raised deliberately, in the same change that earns it. A
# shrink needs no re-pin.
#
# The rule these bounds enforce: source equals wire. Every description a model
# declares ships verbatim — nothing is filtered on the way out — so a
# description is kept short at the source, and the depth it cannot hold moves
# to docs/design/mcp_surface.md or spice://guide with a pointer left behind.
# The only thing the advertised copy drops is outputSchema.
#
# The bounds below were re-pinned when the prose filter was removed. About half
# of what a client now loads is structure the discriminated unions cannot say
# in fewer characters; the rest is the 210 descriptions inside those schemas
# plus the tool descriptions. Each bound also covers the tool's display
# title, which every revision since 2025-06-18 carries: 24 to 26 characters
# apiece, added to every number below when titles were introduced.
_SURFACE_BUDGET_CHARS: dict[str, int] = {
    # Three arguments and a flat reply; the description carries the namespace,
    # the caps and the authority statement, which is most of it.
    "run_code": 2600,
    # Variations, attached analysis, and the receipt row shape. The attached
    # recipes advertise their metric names and a pointer, not a second copy of
    # the recipe branches: a client cannot resolve a $ref into another tool's
    # document, so carrying the grammar twice measured 13 KB more on every
    # session, to restate what analyze_results publishes on the same wire.
    # The .step selection hoisted off the recipes lands here too, so an
    # attached analysis and a standalone one read the same steps: two more
    # arguments and one shared StepSelector definition.
    # Raised deliberately by about 120 characters to give 'combine' its own
    # description and to say what a random variation's 'rules' list holds:
    # 'combine' had none at all, so 'zip' was an enum member no channel
    # defined, and 'rules' claimed a one-entry-per-kind rule that does not
    # exist.
    # Raised by about 430 characters to say what a random rule's tolerance,
    # scale and distribution mean: the 3-sigma convention was stated nowhere
    # an agent reads, and one grepped the installed package to find it.
    # Nested instance assignments and the native PDK family add their field
    # grammar and replay guidance: measured 15,352 characters.
    # Raised by about 35 characters when the guide split into sections: its
    # pointers name the section they mean ("guide section 'tools'") instead of
    # the whole document. Measured 15,433.
    # Raised by about 110 characters so execution.simulator can name one of
    # several builds of a family ('ltspice:xvii'): the two-member enum became
    # a pattern, and the description says where the names are listed.
    # Measured 15,544.
    # Raised by about 50 characters so the pattern names all four families
    # (QSPICE and Xyce could otherwise run only as the server default) and the
    # description says capabilities lists which simulators a run can select,
    # since a detected simulator can still be one this host cannot run.
    # Measured 15,596.
    # Recovery opt-in, simulator seed and attached RAW selection also
    # contribute to the merged schema bound.
    # Raised by about 200 characters for execution.keep_partial_raw, which
    # keeps a stopped case's raw for reads; nothing else said a stopped run's
    # results could be read at all. Measured 16,656.
    # Raised by about 225 characters for the attached analyze block's
    # other_raw, so a job can measure its FRA results as its cases finish, as
    # analyze_results can afterwards. Measured 16,882.
    # Raised by about 15 characters for minLength on circuits[].path: an
    # empty path names no file. Measured 16,910.
    # Raised by about 210 characters for random's sample_start and a seed
    # description: a seedless Monte Carlo gets a recorded seed, and one sample
    # can be repeated alone. Measured 17,131.
    # Raised by about 230 characters for execution.results_beside_sheet, which
    # leaves a sheet's results where LTspice opens them as the run finishes,
    # in the call that runs it. Measured 17,357.
    # Raised by about 160 characters for random's simulator_draws, which seeds
    # ngspice per sample so the deck's own random functions, a PDK's
    # statistical models among them, vary from sample to sample, and lets an
    # entry's rules be empty. Measured 17,527.
    # Raised by about 50 characters for a pointer from variations to the guide
    # section that states a case's id and the order of cases, which a caller
    # may write ids against before the job runs. Measured 17,587.
    # Raised by about 65 characters for the job_id and resume_request_id its
    # field descriptions now give the jobs calls they suggest, which the tool
    # refused without them. Measured 17,652.
    # The recipe pointer is now built by the one helper that writes inspect
    # calls, with JSON quoting. Measured 17,656.
    # Raised by about 240 characters for the sentences saying what each run
    # reports of its circuits (circuit_checks) and what it leaves to
    # verify_circuit, and the suppress field naming those rules too.
    # Measured 17,895.
    # Raised by about 50 characters for the reasons a circuit is stated as not
    # checked, and the suppress field saying a circuit check never blocks.
    # Measured 17,943.
    # Reset to the measured size when the old ways of reading on were removed
    # (was 17943): 17783.
    # Raised by about 80 characters for execution.simulator saying what a run
    # without it uses and which setting sets that build. Measured 17,862.
    "run_experiments": 17862,
    # Five actions, each advertised as its own branch: one flat property list
    # could not say which action takes which field, so it said nothing and the
    # server decided after the fact. Stating it costs roughly 2.3 KB more.
    # Run-field projection exposes full native provenance on explicit request:
    # measured 5,187 characters. The budget pointer names its guide section:
    # measured 5,203.
    # Resume adds selection, authority and dwell fields.
    # place_beside_sheet is a seventh action, a branch with one field of its
    # own (case_id), and a sentence in the description: measured 7,442.
    # Published as one flat object since: Claude's API refuses a top-level
    # allOf, and a client then drops the tool. Which action takes which field,
    # which the branches used to show, is one generated sentence of the tool's
    # description, which the compact listing keeps. Measured 4,583.
    # Reset to the measured size when the old ways of reading on were removed
    # (was 4600): 4445.
    "jobs": 4445,
    # Twenty-odd recipe branches; the largest schema on the surface. The
    # description carries the recipe roster with plain synonyms, because a host
    # that matches a request against tool descriptions cannot otherwise route
    # "phase margin" or "distortion" to this tool at all. Each of the three
    # dormant branches spends about 75 characters more than the rest: its
    # pointer names the MCP reference lookup with the query that finds it, and
    # it carries the marker that keeps that one sentence on the compact
    # listing, where the branch has nothing else at all.
    # The multi-field and keyed recipes each state in the schema itself that
    # 'field' is required once 'reduce' or 'spec' is given (dependentRequired),
    # so the rule survives the compact listing.
    # include.fields says a bare name reads under value.
    # Raised by 100 characters so the include description says which four
    # names the bare list takes and that the row projection is the object
    # form only: the old sentence listed 'fields' among the names, and two
    # sessions in one day wrote include: ["fields"] and lost a turn each.
    # Raised by about 160 characters so value's 'expr' and 'at' say what they
    # take: a field named for an expression, with no description, was read as
    # one, and 'at' being required on a multi-sample axis was stated nowhere.
    # Raised by about 110 characters so the description says a signal is one
    # trace or V(a,b) and where other trace math goes, before a recipe is
    # chosen rather than in the error after an expression fails.
    # Raised by about 260 characters for signal_stats' 'quantiles': the levels'
    # bounds and count, and one sentence naming the q-keyed fields they add,
    # which a 'field' has to spell to reduce or spec one; plus "percentiles"
    # on the roster, so a host routes that word here. Measured 19,621.
    # Raised by about 40 characters so its guide pointers name a section.
    # Measured 19,659.
    # Explicit plot/dialect selection and imported log sources also
    # contribute to the schema bound.
    # Raised by about 120 characters so spec.allow_incomplete says it also
    # judges past runs with no number for the field, which a spec now counts
    # and holds indeterminate for instead of passing over. Measured 20,360.
    # Raised by about 600 characters for the tone recipe, amplitude and phase
    # at one frequency: its branch, a frequency_hz description that states
    # the window rule and the phase convention (on a full listing the only
    # place a caller reads which sine and which time zero phase_deg is
    # measured from), and its entry on the roster. Measured 20,959.
    # Raised by about 220 characters for a job source's other_raw, which reads
    # a case's frequency response analysis results or a transient's operating
    # point by job and case instead of by path. Measured 21,185.
    # Raised by about 95 characters for bode_crossing's ref_hz, which measures
    # a crossing from the gain at a chosen frequency in one call instead of a
    # bode_point read and a second crossing. Measured 21,281.
    # Raised by about 40 characters: thd's harmonics is held at its cap rather
    # than refused, so its description names the cap the dropped maximum
    # stated, and what the count is. Measured 21,321.
    # Raised by about 165 characters for tone's frequency_param, which reads
    # each case of a frequency sweep at its own frequency in one recipe instead
    # of one recipe per frequency with case filters. Measured 21,494.
    # Raised by about 615 characters for the time_steps recipe, which reports
    # each run's smallest time step and where it falls, and the steps below a
    # size, in one call instead of loading every run's time axis into numpy;
    # its reduce, field and spec let a sweep be judged on its smallest step.
    # Measured 22,110.
    # Raised by about 55 characters for the queries list its reference
    # pointers now carry: the flat inspect(kind=...) they named is refused.
    # Measured 22,204.
    # Raised by about 35 characters: the reference pointers are built by the
    # one helper that writes inspect calls, with JSON quoting. Measured 22,238.
    # Raised by about 600 characters for transient_response's event_time, band,
    # band_pct and band_of: a load step is read from the level before its event
    # with the band the caller names, in one recipe. Measured 22,840.
    # Reset to the measured size when the old ways of reading on were removed
    # (was 22840), then raised by about 250 characters for the plot recipe's
    # palette, the colour scale plot_waveform takes, so the Python API draws
    # the same colours, and the length bounds of its title. Measured 22,258.
    "analyze_results": 22258,
    # Ten query kinds, each with its own argument shape — including the
    # reference lookup, which is what a session on the compact listing uses to
    # learn a branch's fields at all.
    # Raised by about 400 characters for the capabilities 'fields' selector: a
    # caller checking a config edit wanted two keys and was sent the whole
    # report. Most of it is the enum of report keys, which is also what a
    # compact-listing client reads in place of the stripped description.
    # Raised by about 40 characters so the capabilities description says it
    # reports each simulator's executable and the build its last run reported:
    # that report is where a caller finds which build this server runs.
    # Raised by about 480 characters for the 'guide' kind, the MCP door to the
    # guide's core and sections: a client that cannot read resources
    # had no way to reach the guide at all. Measured 9,138.
    # The named_executables report key, the builds execution.simulator can
    # select by name, adds about 45 characters within this: measured 9,122.
    # About 30 characters more so the capabilities description says it
    # reports which simulators a run can select: a detected simulator can be
    # one this host cannot run, and run_experiments sends a caller here to
    # find out. Measured 9,151.
    # Results inventory, signal/table pages and log facts also
    # contribute to the merged schema bound.
    # Raised by about 200 characters for the 'open_in_ltspice' kind and the
    # open_window_sync report key: a request about "this circuit" had nowhere
    # to start without a path, and LTspice can now be asked what is in front.
    # The kind takes no arguments, so this is its name, its one-line
    # description and its branch. Measured 10,739.
    # Raised by about 500 characters for the 'simulator_docs' kind, the door to
    # the reference documents LTspice installs: the keyboard shortcuts, menus
    # and waveform viewer are questions about the program that the guide does
    # not answer, and a client that cannot read files had no way to the
    # vendor's own account of them. Its name and cursor arguments are most of
    # the cost. Measured 11,246.
    # Raised by about 85 characters so a hierarchy query can name the LTspice
    # build its spellings are for ('ltspice:xvii'): XVII's .save takes a name
    # inside a subcircuit only without each instance's X. Measured 11,331.
    # Raised by about 225 characters for the results query's other_raw, which
    # reads a case's FRA results or a transient's operating point by job and
    # case, as analyze_results does, where only their path could. Measured
    # 11,557.
    # Raised by about 95 characters for minLength on each query's path (six
    # queries take one): an empty path names no file. Measured 11,631.
    # Raised by about 40 characters for the capabilities report's
    # simulator_capabilities key (the capability table's view for the detected
    # families) and the sentence in its description. Measured 11,694.
    # Raised by about 440 characters for open_in_ltspice's path, pid and
    # cursor: where a window's copy of a sheet differs from the file in more
    # than 25 entries a side, the listing counted the rest and no call read
    # them. Most of it is the three fields' structure. Measured 12,134.
    # Raised by about 400 characters for the symbol query's rotation (its
    # eight-name enum) and the guide query's heading, which ask for one
    # placement's pins or one heading's part instead of all eight or the whole
    # section. Measured 12,540.
    # Raised by about 200 characters for ``letter_unknown``, which names the
    # sheet parts a prefix filter could not place because their element letter
    # is undecided, instead of dropping them silently. Measured 12,743.
    # Reset to the measured size when the old ways of reading on were removed
    # (was 12745): 12139.
    "inspect": 12139,
    # The typed op union — twelve ops, each its own branch — plus the compare
    # object, in its one spelling. Rendering lives on verify_circuit, whose
    # policy is the more capable one, so no render argument is advertised here.
    # compare is verify_circuit's spec: the mode field rides along.
    # Raised by about 200 characters for the 'preexisting' view and its cursor:
    # an edit to an existing sheet reports only what the batch introduced or
    # named, and those two are how the rest is listed. Raised by about 40 more
    # for wire_pins' {x, y} endpoint, the one way to end a route on a wire's
    # interior (a T-junction), which from_pin names beside the SpiceOrder form.
    # Measured 12,038.
    # Raised by about 1,030 characters for set_plot_panes, the twelfth op: the
    # waveform panes LTspice opens for the sheet, written to the .plt beside
    # it. Most of it is the pane model's structure (a trace list and two scale
    # enums); the descriptions are a line each. Measured 13,070.
    # Raised by about 15 characters for two more analyses on set_plot_panes, a
    # DC sweep and a noise run: a run of either had no way to open in LTspice
    # with its traces drawn. Measured 13,085.
    # Raised by about 80 characters to say where set_component_value puts a
    # KEY=VALUE: where the part already gives the key, else in SpiceLine. It
    # used to put every one in SpiceLine, which wrote a Schmitt trigger's
    # thresholds twice; the op now says where the value lands. Measured 13,162.
    # Raised by about 1,600 characters for move, the thirteenth op: one offset
    # for any mix of parts, wires, labels and texts, chosen by name or by a
    # region, optionally dragging attached wires. Most of it is the op's
    # structure (seven selectors, a region and a wire shape); the descriptions
    # are a line each. Measured 14,768.
    # Raised by about 15 characters for minLength on path: an empty path names
    # no file. Measured 14,781.
    # Raised by about 410 characters for replace_directive, the fourteenth op:
    # one directive or comment's text changed in place, where a remove and an
    # add lost its place, size and justification and needed the old text
    # typed whole. Its descriptions are a line each; the rest is the op's
    # three fields. Measured 15,605.
    # Raised by 125 characters for replace_directive's optional x and y, which
    # pick one of several texts its instruction names: two identical texts
    # could not be told apart, so the op's own undo failed on them. Measured
    # 15,730.
    # Raised by about 660 characters for replace_component, the fifteenth op:
    # a part's symbol changed in place with its wiring kept, where a removal,
    # an addition and a wire per pin took a dozen ops. Its descriptions are a
    # line each; the rest is the op's four fields. Measured 16,387.
    # Raised by about 250 characters for replace_directive's find, which
    # changes only the words it names: one value in a block of .param lines
    # needed the whole block retyped, which risked changing its other lines.
    # Measured 16,634.
    # Raised by about 100 characters for remove_component's cleanup, whose
    # result now names the wires and labels it took and the wires it kept, so
    # the removal can be checked and undone; it used to give only a count.
    # Measured 16,732.
    "edit_schematic": 16750,
    # Checks, the render policy and the compare spec (each with the
    # verify-only fields on a subclass), each in one spelling. The checks are
    # named in the tool's own description because a caller cannot ask for what
    # the description does not say it looks at.
    # Raised by 30 characters so render.format says a PNG also needs native
    # Cairo and that inspect capabilities reports whether it works here: the
    # extra was the only requirement it named, and a host with the extra but
    # no libcairo had no way to find out before a render fell back to SVG.
    # Raised by about 160 characters for in_ltspice, which opens the checked
    # file in the LTspice window the user already has: the argument, and a
    # clause in the description so a host asked to "open it in LTspice" finds
    # it here. Measured 5,037.
    # Raised by about 30 characters: in_ltspice now says that LTspice is
    # started if none is open. A caller should know before it asks that the
    # argument can bring a program to the front. Measured 5,068.
    # Raised by 40 characters for the byte order mark the quality check
    # reports, named in the description beside the other things that check
    # looks at, for the reason above. Measured 5,103 with both.
    # Raised by about 60 characters for the four facts the layout and quality
    # checks gained when the sheet rules became one list for both tools: a
    # dangling label and a wire drawn twice, a label inside a part and stacked
    # directives. They are named for the reason the others are. Measured 5,165 with all three.
    # Raised by about 55 characters for a parameter given twice, which the
    # quality check now reports on a netlist and on a sheet: an edit that set
    # one copy left the other behind, and nothing but a reference compare
    # showed it. Named for the reason the others are. Measured 5,223.
    # Raised by about 15 characters for minLength on path: an empty path names
    # no file. Measured 5,238.
    # Raised by about 110 characters for findings_cursor, which lists a rule's
    # findings past the cap of 25 a reply lists: a list cut short says how to
    # read the rest, through the tool and without run_code. Measured 5,357.
    # Reset to the measured size when the old ways of reading on were removed
    # (was 5360): 5218.
    # Raised by about 30 characters for the preflight check, which says whether
    # a run with no execution starts the circuit: its name in the checks enum
    # and one sentence on the checks argument; the rest was spent by shortening
    # the compare argument's description. Measured 5,247.
    "verify_circuit": 5247,
    # Job/case addressing, windowing, and delivery flags.
    # Raised by about 500 characters for what the model gets back: the
    # description says the reply summarizes each trace and that attach_plot
    # adds a PNG, and three arguments were added or reworded — panels (a
    # hand-made panel layout, since the automatic split goes by unit and never
    # by scale), attach_plot, and open, whose default now comes from
    # [analysis] open_plot. Measured 3,695 characters.
    # Explicit plot and dialect selection also contribute to the schema bound.
    # Raised by about 200 characters for in_ltspice, which opens the run in
    # the LTspice window the user already has, with the plotted traces drawn:
    # the argument, and a clause in the description so that a host asked to
    # "show it in LTspice" finds it. Measured 4,294.
    # Raised by about 110 characters for one sentence on in_ltspice: a sheet's
    # run is opened from the sheet, and its results replace those beside the
    # sheet. That is a file written beside the caller's circuit, which a caller
    # has to be told before it asks. Measured 4,408.
    # About 20 more for the same reason as on verify_circuit: in_ltspice says
    # that LTspice is started if none is open. Measured 4,429.
    # About 20 more for three words on the same argument: a plot of the
    # sheet's results that is open is reopened, which closes a pane the user
    # may have added traces to. Measured 4,451.
    # Raised by about 190 characters for other_raw, which plots a case's FRA
    # results by job and case, where only their path could. Measured 4,656.
    # Raised by about 320 characters so step takes the {axis, value} selector
    # analyze_results takes, and plot_index takes null, as in every other
    # tool. Measured 4,977.
    # Raised by about 390 characters for runs, which draws several cases of a
    # job in one chart in the grammar an analyze_results source takes (its
    # union with the {case_ids} object is most of it), and a clause in the
    # description so a host asked to compare a sweep's cases finds it.
    # Measured 5,366.
    # Raised by about 1,090 characters for title, marks and palette: a chart
    # names itself without an id, marks the values recipes measured, and
    # takes a colour scale. A mark is published as a stub (key, metric,
    # signal and a pointer), not a second copy of the recipes, which measured
    # 3.6 KB. Measured 6,461.
    # Raised by about 900 characters for sources, which draws two runs in one
    # chart: an analyze_results source, published by its fields' names and
    # types only (analyze_results describes them). Measured 7,358.
    "plot_waveform": 7423,
}

# Recipe branches no recorded workload has ever called (measured over 477
# campaign transcripts, MCP and the Python API — .claude/plans/u3_recipe_census.md). Their
# advertised schema is a discriminant-plus-pointer stub; the branch itself
# stays fully callable. A metric may join this tuple only with a fresh census
# showing zero use; a metric the census showed used may never be stubbed.
DORMANT_WIRE_STUBS: tuple[str, ...] = ("noise_integral", "periodic", "return_loss")


def _recipe_def_name(metric: str) -> str:
    """The $defs key for one recipe metric, read off the live union."""
    from ltspice_mcp.lib.recipes import RECIPE_MODELS, _discriminant_of

    return next(m for m in RECIPE_MODELS if _discriminant_of(m) == metric).__name__


class TestDormantRecipeWireStubs:
    """The dormant-branch diet: the wire shrinks, the capability does not."""

    @staticmethod
    def _analyze_defs() -> dict[str, Any]:
        return _registered()["analyze_results"].input_schema["$defs"]

    @pytest.mark.parametrize("metric", DORMANT_WIRE_STUBS)
    def test_stubbed_branch_advertises_only_discriminant_and_pointer(self, metric: str):
        body = self._analyze_defs()[_recipe_def_name(metric)]
        assert set(body["properties"]) == {"metric"}
        assert body["properties"]["metric"]["const"] == metric
        # All three discovery channels are named, the MCP lookup first because
        # it is the one every client on this surface can call; and the stub
        # must stay permissive so a client pre-validating a full call against
        # the wire still sends it.
        assert _reference_lookup(metric).search(body["description"])
        assert _api_reference_call("analyze_results").search(body["description"])
        assert _names_guide_section(body["description"], "tools")
        assert "additionalProperties" not in body

    def test_no_branch_the_census_showed_used_is_stubbed(self):
        from ltspice_mcp.lib.recipes import RECIPE_MODELS, _discriminant_of

        defs = self._analyze_defs()
        for model in RECIPE_MODELS:
            metric = _discriminant_of(model)
            if metric in DORMANT_WIRE_STUBS:
                continue
            body = defs[model.__name__]
            assert set(body.get("properties", {})) != {"metric"}, (
                f"{metric} is stubbed on the wire but is not in DORMANT_WIRE_STUBS — "
                "stubbing a used branch needs a fresh census, not just the model config"
            )

    def test_stubbed_branches_still_validate_their_full_field_tree(self):
        from ltspice_mcp.lib.recipes import RECIPE_ADAPTER

        full_calls = [
            {
                "key": "n",
                "metric": "noise_integral",
                "signal": "V(onoise)",
                "from_hz": 10.0,
                "to_hz": "1Meg",
            },
            {
                "key": "p",
                "metric": "periodic",
                "signal": "V(out)",
                "window": {"start": 1e-3, "end": 2e-3},
                "reduce": ["mean"],
                "field": "frequency",
            },
            {"key": "r", "metric": "return_loss", "signal": "V(in)/I(Rin)", "z0": 75.0},
        ]
        for call in full_calls:
            recipe = RECIPE_ADAPTER.validate_python(call)
            assert recipe.key == call["key"]

    @staticmethod
    def _member_segment(text: str, metric: str) -> str:
        """The catalogue lines belonging to one recipe-union member."""
        marker = f"metric='{metric}'"
        rest = text[text.index(marker) + len(marker) :]
        nxt = rest.find("metric='")
        return rest if nxt < 0 else rest[:nxt]

    def test_reference_still_renders_the_stubbed_field_trees(self):
        from ltspice_mcp.api import _reference
        from ltspice_mcp.lib.recipes import dormant_pointer

        text = _reference.reference("analyze_results")
        # The catalogue renders from the live models; the wire stub appearing
        # here would mean the renderer started reading the advertised schema —
        # exactly the regression that would also erase the field trees.
        assert dormant_pointer("noise_integral") not in text
        for metric, fields in {
            "noise_integral": ("from_hz", "to_hz"),
            "periodic": ("signal", "window"),
            "return_loss": ("z0",),
        }.items():
            segment = self._member_segment(text, metric)
            for field in fields:
                assert field in segment, f"{metric} lost {field} in the catalogue"


class TestAdvertisedProseIsTheSource:
    """A client is shown exactly the prose the source declares.

    Nothing filters descriptions between the registered definition and the
    advertised one, so a reader of the models knows what ships. The surface
    stays small because each description is written short — the size pins
    below are what holds that — not because some of them are hidden. A
    transform that started dropping or rewriting prose on the way out would
    fail here.
    """

    @pytest.mark.parametrize("name", REGISTERED_TOOLS)
    def test_advertised_descriptions_equal_the_source(self, name: str):
        source = _source_definitions()[name]
        advertised = _registered()[name]
        assert advertised.description == source.description
        source_fields = schema_descriptions(source.input_schema)
        advertised_fields = schema_descriptions(advertised.input_schema)
        assert set(advertised_fields) == set(source_fields), (
            f"{name}: the advertised schema documents different places than the "
            "source does — the two definitions must carry the same descriptions"
        )
        for where, text in source_fields.items():
            assert advertised_fields[where] == text, f"{name}: {where} differs from the source"


def _wire_sizes() -> dict[str, int]:
    """Serialized length of each advertised definition, as a client receives it."""
    return {
        name: len(tool_def.model_dump_json(by_alias=True, exclude_none=True))
        for name, tool_def in _registered().items()
    }


class TestAdvertisedSurfaceBudget:
    """Each advertised tool definition stays under its size bound."""

    @pytest.mark.parametrize("name", REGISTERED_TOOLS)
    def test_tool_stays_within_its_pin(self, name: str):
        actual = _wire_sizes()[name]
        budget = _SURFACE_BUDGET_CHARS[name]
        assert actual <= budget, (
            f"{name}: advertised definition grew to {actual} chars (pinned at "
            f"{budget}). Every client pays this before calling anything — either "
            "spend the growth somewhere else in the schema or raise the pin "
            "deliberately."
        )

    def test_whole_surface_is_pinned(self):
        assert set(_wire_sizes()) == set(_SURFACE_BUDGET_CHARS), (
            "the consolidated profile changed shape — every advertised tool needs a size pin"
        )


class TestStableErrorCodesAndIsError:
    """path_denied is the canonical code; isError is call-level only."""

    async def test_verify_path_denied_is_a_call_level_failure(self, state_no_sim):
        result = await handle_verify_circuit(
            VerifyCircuitInput(path="/etc/definitely_denied.cir"), state_no_sim
        )
        assert result.is_error is True
        data = result.structured_content
        assert data is not None
        codes = {finding["rule_id"] for finding in data["findings"]}
        assert "path_denied" in codes
        assert data["outcome"] == "failed"

    async def test_inspect_path_denied_isolates_to_the_item(self, state_no_sim):
        result = await handle_inspect(
            InspectInput.model_validate(
                {"queries": [{"kind": "components", "path": "/etc/denied.net"}]}
            ),
            state_no_sim,
        )
        # A per-item failure is NOT a call-level failure.
        assert not result.is_error
        data = result.structured_content
        assert data is not None
        # ...but it does move the call-level outcome to partial.
        assert data["outcome"] == "partial"
        (item,) = data["results"]
        assert item["ok"] is False
        assert item["error"]["code"] == "path_denied"


class TestCursorTamperOnEveryPaginatedInput:
    """Every paginated surface rejects a malformed/tampered/cross-bound cursor
    through its own decode path rather than crashing."""

    def test_jobs_cursor_rejects_garbage(self):
        with pytest.raises(InvalidCursorError) as exc:
            open_record("not-a-cursor", kind="job_runs")
        assert exc.value.code == "invalid_cursor"

    def test_analyze_cursor_rejects_garbage(self, tmp_path):
        from ltspice_mcp.lib import presenter
        from ltspice_mcp.lib.store import Store
        from ltspice_mcp.tools.analyze import OUTPUT_SCHEMA

        with pytest.raises(InvalidCursorError):
            presenter.open_page(
                "not-a-cursor",
                OUTPUT_SCHEMA,
                tool="analyze_results",
                store=Store(tmp_path),
                gone="",
            )

    def test_shared_view_paginator_rejects_garbage(self):
        # Backs both inspect (net/symbols/components/model) and edit_schematic
        # view pages through the shared codec.
        with pytest.raises(PageCursorError):
            paginate_view([1, 2, 3], "bind:x", cursor="tampered", limit=2)

    def test_shared_view_paginator_rejects_cross_binding(self):
        good = paginate_view([1, 2, 3, 4], "bind:a", cursor=None, limit=2)
        cursor = good.get("next_cursor")
        assert cursor is not None
        with pytest.raises(PageCursorError):
            paginate_view([1, 2, 3, 4], "bind:b", cursor=cursor, limit=2)

    def test_edit_schematic_view_cursor_rejects_garbage(self):
        with pytest.raises(InvalidCursorError):
            _validate_view_cursors(EditViewCursors(pin_legend="tampered"))


# ---------------------------------------------------------------------------
# Static backstop: adapters cannot construct dependency readers
# ---------------------------------------------------------------------------

# Services own captured input and process containment. A threaded timeout around
# one of these calls cannot stop a dependency parser that never returns.
_FORBIDDEN_DIRECT = {
    "OffsetAwareRawRead",
    "RawRead",
    "LTSpiceLogReader",
    "opLogReader",
    "load_raw_sync",
    "load_logs_sync",
    "make_log_reader",
    "read_device_op_points",
    "parse_measurements",
    "parse_fourier_data",
    "parse_step_iterations",
    "extract_log_diagnostics",
    "extract_error_context",
}
_SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "ltspice_mcp"
_PARSER_ADAPTERS = sorted(
    path.relative_to(_SOURCE_ROOT)
    for package in ("tools", "api")
    for path in (_SOURCE_ROOT / package).glob("*.py")
)


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


class TestParserBoundaryBackstop:
    """Catch known direct parser calls; process/service tests prove containment."""

    @pytest.mark.parametrize("relative_path", _PARSER_ADAPTERS, ids=str)
    def test_adapters_use_parser_services(self, relative_path: Path):
        path = _SOURCE_ROOT / relative_path
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        offenders: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node)
            if name is not None and name in _FORBIDDEN_DIRECT:
                offenders.add(name)
        assert not offenders, (
            f"{relative_path}: calls {sorted(offenders)} directly; "
            "use services.load_raw/load_logs for contained artifact decoding."
        )


# Claude Code silently truncates both a tool description and the server
# instructions at this many characters. Truncation is invisible: the client
# shows nothing, the server logs nothing, and what is lost is the tail — which
# on this surface is where the caveats and the recovery routes are written.
CLIENT_TEXT_TRUNCATION_CHARS = 2048


class TestTextFitsTheClientTruncation:
    """No description or instruction block reaches the client half-read."""

    @pytest.mark.parametrize("name", REGISTERED_TOOLS)
    def test_tool_description_fits(self, name: str):
        description = _registered()[name].description or ""
        assert len(description) <= CLIENT_TEXT_TRUNCATION_CHARS, (
            f"{name}: description is {len(description)} chars; a client truncating "
            f"at {CLIENT_TEXT_TRUNCATION_CHARS} would silently drop the tail"
        )

    def test_the_instructions_constant_fits(self):
        """The runtime simulator prefix is measured separately, in
        tests/test_server.py, across every prefix shape. This pins the constant
        itself so a text edit is caught where the text lives."""
        from ltspice_mcp.server import CONSOLIDATED_INSTRUCTIONS

        assert len(CONSOLIDATED_INSTRUCTIONS) <= CLIENT_TEXT_TRUNCATION_CHARS


class TestAnalyzeDescriptionNamesEveryRecipe:
    """A host that routes on tool descriptions can only find a metric the
    description names.

    ``analyze_results`` answers twenty-two different questions behind one name,
    and the compact tool listing strips the per-branch schema prose, so this
    text is the only place the metric names appear. A recipe added to the union
    without joining the roster is a capability nothing can route to — which is
    why this is derived from the live discriminants rather than from a list.
    """

    def test_every_discriminant_appears_in_the_description(self):
        description = _registered()["analyze_results"].description or ""
        missing = [metric for metric in DISCRIMINANTS if not names(description, metric)]
        assert not missing, (
            f"analyze_results' description does not name {', '.join(missing)}; add "
            "each with the plain words a caller would search for"
        )

    def test_the_plain_synonyms_that_route_to_this_tool_are_present(self):
        """A sample of the words a caller types instead of a discriminant. They
        are what makes description-matching reach the right tool at all."""
        description = flat(_registered()["analyze_results"].description or "")
        for phrase in (
            "phase margin",
            "gain margin",
            "distortion",
            "bias point",
            "rise/fall time",
            "propagation delay",
            "overshoot",
            "duty cycle",
            "vswr",
            "bandwidth",
        ):
            assert phrase in description, f"the roster no longer names {phrase!r}"

    def test_it_points_at_the_reference_lookup(self):
        description = _registered()["analyze_results"].description or ""
        assert _reference_lookup().search(description)

    def test_it_says_a_signal_is_not_an_expression(self):
        """Names the V(a,b) form and points at the guide's trace-math section,
        never at the gated run_code."""
        from ltspice_mcp.lib import guide

        description = _registered()["analyze_results"].description or ""
        assert re.search(r"V\(\s*a\s*,\s*b\s*\)", description)
        assert _names_guide_section(description, "signals")
        assert has_heading(guide.read("signals"), "trace math"), (
            "the description sends trace math to a guide section that no longer covers it"
        )
        assert not names(description, "run_code")
