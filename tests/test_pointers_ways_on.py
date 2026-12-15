"""Every code a reply can carry names its way on from one table.

``lib/pointers.WAY_ON`` classifies each code by how its reply goes on
(``Way``). The table holds exactly the codes of the six families a reply
carries, each read from its own source; the reply check
(``tests/reply_check.py``) fails a reply that carries a code the table lacks,
and holds every reply's ``OWN_MESSAGE`` codes to their text.
"""

from __future__ import annotations

import ast
import typing
from pathlib import Path

import ltspice_mcp
from ltspice_mcp import errors
from ltspice_mcp.lib import circuit_checks, lint_rules, sheet_findings
from ltspice_mcp.lib.experiment_runner import StopReason
from ltspice_mcp.lib.experiment_types import OWNER_STOPPED
from ltspice_mcp.lib.pointers import (
    FAMILIES,
    POINTERS,
    STORED_ONLY_CODES,
    WAY_ON,
    Way,
    way_on,
)
from tests._source_scan import modules
from tests.call_check import calls_named
from tests.test_error_codes import FROZEN_ERROR_CODES, _codes_in_sources, _error_classes

_PACKAGE = Path(ltspice_mcp.__file__).parent


def _tree(module: str) -> ast.Module:
    return ast.parse((_PACKAGE / module).read_text(encoding="utf-8"))


def _text(node: ast.expr) -> str | None:
    """The string a literal spells, or None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _literals_in(node: ast.expr) -> set[str]:
    """The strings an expression can evaluate to where it is written as
    literals: itself, either arm of ``a if c else b``, or an operand of
    ``a or b``."""
    if isinstance(node, ast.IfExp):
        return _literals_in(node.body) | _literals_in(node.orelse)
    if isinstance(node, ast.BoolOp):
        return set().union(*(_literals_in(value) for value in node.values))
    code = _text(node)
    return set() if code is None else {code}


#: The calls that mark a run failed with a ``code`` argument.
_MARKING_CALLS = ("_mark_case", "_append_terminal_cases")


def _run_failure_codes() -> set[str]:
    """Every code a run's failure row can carry (``failure_row``): the causes
    ``log_parser.classify_failure_code`` returns, the reasons a run is stopped
    (``experiment_runner.StopReason``), and each literal written as a run's
    failure code, as a ``failure_code`` or as the ``code`` of a call that marks
    a run failed."""
    function = next(
        node
        for node in ast.walk(_tree("lib/log_parser.py"))
        if isinstance(node, ast.FunctionDef) and node.name == "classify_failure_code"
    )
    found = {
        code
        for node in ast.walk(function)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Tuple)
        and (code := _text(node.value.elts[0])) is not None
    }
    found |= set(typing.get_args(typing.get_args(StopReason)[0]))
    found.add(OWNER_STOPPED)
    for tree in modules().values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                called = node.func.attr if isinstance(node.func, ast.Attribute) else None
                called = called or (node.func.id if isinstance(node.func, ast.Name) else None)
                for keyword in node.keywords:
                    if keyword.arg == "failure_code" or (
                        keyword.arg == "code" and called in _MARKING_CALLS
                    ):
                        found |= _literals_in(keyword.value)
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Attribute) and target.attr == "failure_code"
                for target in node.targets
            ):
                found |= _literals_in(node.value)
    return found


def _rule_ids_written(module: str) -> set[str]:
    """Every rule id a module writes as a literal: ``rule_id="..."``, or a
    ``rule_id, severity = "...", ...`` assignment."""
    found: set[str] = set()
    for node in ast.walk(_tree(module)):
        if (
            isinstance(node, ast.keyword)
            and node.arg == "rule_id"
            and (rule_id := _text(node.value)) is not None
        ):
            found.add(rule_id)
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Tuple)
            and isinstance(node.targets[0].elts[0], ast.Name)
            and node.targets[0].elts[0].id == "rule_id"
            and isinstance(node.value, ast.Tuple)
            and (rule_id := _text(node.value.elts[0])) is not None
        ):
            found.add(rule_id)
    return found


def _sources() -> dict[str, set[str]]:
    """Each family's codes, read from where they are written."""
    return {
        # A code only a stored record still carries keeps its entry.
        "errors": set(FROZEN_ERROR_CODES) | set(STORED_ONLY_CODES),
        "lint rules": set(lint_rules.RULES_BY_ID),
        "sheet rules": set(sheet_findings.RULES),
        "run failures": _run_failure_codes() - set(FROZEN_ERROR_CODES),
        "circuit checks": set(circuit_checks.NETLIST_RULES)
        | _rule_ids_written("lib/circuit_checks.py"),
        "verify_circuit rules": _rule_ids_written("tools/verify.py"),
    }


def _canonical(code: str) -> str:
    """The table's key for a code: itself, or the lint rule it spells."""
    if code in WAY_ON:
        return code
    return lint_rules.lint_rule_of(code) or code


#: Codes whose way on is something to do that their present text does not
#: say in a form the reply check can verify (a call that validates, or an
#: argument or reply field in backticks). Each waits for its remedy; the reply
#: check holds every other ``OWN_MESSAGE`` code to its text. Only shrinks.
WAITS_FOR_REMEDY: tuple[str, ...] = (
    "ambiguous_target",
    "analysis_deadline",
    "analysis_failed",
    "artifact_too_large",
    "asc_export_unavailable",
    "batch_job_error",
    "bsource-value-prefix",
    "byte_order_mark",
    "cancel_failed",
    "cancel_not_authorized",
    "cancel_unavailable",
    "card_unreadable",
    "case_cap",
    "case_cap_exceeded",
    "case_id_required",
    "case_not_found",
    "case_not_produced",
    "circuit_id_derived",
    "circuits_empty",
    "coarse_compressed_waveform",
    "commit_failed",
    "compressed_transient",
    "convergence_failed",
    "copy_failed",
    "dangling_node",
    "data_file_missing",
    "data_file_outside_allowed_paths",
    "data_file_unestablished",
    "data_file_unstaged",
    "deadline",
    "deck_sets_simulator_seed",
    "device_op_points_absent",
    "device_table_request_unknown",
    "directive_syntax",
    "downsampled",
    "duplicate-param",
    "duplicate_assignment_target",
    "duplicate_circuit_id",
    "duplicate_native_family",
    "element-arity",
    "execution_failed",
    "expected_sha256_required",
    "extreme_value",
    "failures_truncated",
    "first_run_read",
    "floating_net",
    "hierarchy_write_conflict",
    "idempotency_conflict",
    "image_unavailable",
    "include-not-read",
    "include_unstaged",
    "instance_parameter_not_taken",
    "instance_parameter_unestablished",
    "invalid_arguments",
    "invalid_assignment_value",
    "invalid_at",
    "invalid_circuit_id",
    "invalid_instance_param_target",
    "invalid_prefix",
    "invalid_query",
    "invalid_resume_request",
    "job_deadline",
    "jobs_failed",
    "kill_unconfirmed",
    "kill_unconfirmed_capacity",
    "lib-section-ltspice",
    "lib-sections-dropped-ngspice",
    "lib-without-section-ngspice",
    "lint_blocked",
    "load_time_exhausted",
    "mark_recipe_warning",
    "max_points_not_applied",
    "meas-function-ltspice",
    "meas-name-ltspice",
    "meas-unclosed-paren-ltspice",
    "meas_batch_abort",
    "meas_parse_error",
    "memory_limit",
    "merged_corners",
    "mismatch_geometry_unresolved",
    "mismatch_inside_subcircuit_unmodelled",
    "mismatch_target_missing",
    "missing_circuit_id",
    "missing_include",
    "model-missing",
    "model_missing",
    "multiple_random_variations",
    "multiple_stochastic_families",
    "multiplier_rewrite_changed",
    "multiplier_rewrite_stops",
    "ngspice_lib_section",
    "ngspice_mode_mismatch",
    "no_chart",
    "no_table",
    "node-control-byte-ltspice",
    "node-non-ascii-ngspice",
    "not_found",
    "op_failed",
    "open_failed",
    "open_window_differs",
    "open_windows_unreachable",
    "overlapping_assignment",
    "overlapping_mismatch_rules",
    "parse_error",
    "path_denied",
    "pdk_native_preparation",
    "pdk_native_request",
    "pdk_native_validation",
    "plot_not_found",
    "preexisting_mismatch",
    "random_nominal_unavailable",
    "raster_unavailable",
    "read_error",
    "recipe_failed",
    "recovery_case_selection",
    "recovery_control_unsupported",
    "recovery_directive_unsupported",
    "recovery_expression_unsupported",
    "recovery_external_module",
    "recovery_external_reader",
    "recovery_live_dependency",
    "recovery_ngbehavior_unsupported",
    "recovery_owner_active",
    "recovery_persistence_required",
    "recovery_process_active",
    "recovery_random_unsupported",
    "recovery_seed_analysis_unsupported",
    "recovery_seed_unsupported",
    "recovery_simulator_unavailable",
    "recovery_stale_parent",
    "recovery_startup_unsupported",
    "recovery_syntax_unsupported",
    "repeated-reference",
    "request_gate_busy",
    "results_not_placed",
    "resume_not_authorized",
    "review_against_plot",
    "revision_conflict",
    "run_not_found",
    "run_timeout",
    "save-meas-coverage",
    "save-name-not-stored",
    "saves_not_stored",
    "search_error",
    "selector_conflict",
    "semantic_profile_required",
    "server_restarted",
    "sheet_changed",
    "sheet_locked",
    "sheet_not_open",
    "signals_not_found",
    "simulator_docs_unavailable",
    "simulator_draws_unsupported",
    "singular_matrix",
    "source_drift",
    "source_unavailable",
    "sources_not_rechecked",
    "sparse_sweep",
    "staging_collision",
    "step-without-values-ltspice",
    "step_not_found",
    "stored_answer_not_kept",
    "subcircuit_nodes_not_saved",
    "subckt-defined-twice",
    "submission_failed",
    "symbol_unresolved",
    "too_large",
    "too_large_to_decode",
    "undefined_reference",
    "unknown_document",
    "unknown_heading",
    "unknown_section",
    "unmet_request",
    "unreadable-card",
    "unsupported_file",
    "unsupported_model",
    "unsupported_variant",
    "unwrap_warning",
    "value-expression-remnant",
    "value-keyword-ltspice",
    "value-suffix-mojibake",
    "value-suffix-nonascii",
    "value_suffix_micro_sign",
    "widget_unavailable",
    "window_empty",
    "window_not_chosen",
    "window_not_discarded",
    "window_not_saved",
    "window_refused",
    "windows_native_storage_unavailable",
)

#: Codes the table holds that no reply of the suite carried, in a run of the
#: whole suite with neither ngspice nor LTspice installed: their entries are
#: read from their source, not from a reply.
NEVER_CARRIED: tuple[str, ...] = (
    "analysis-count-ltspice",
    "asymptotic_reading",
    "batch_job_error",
    "bsource-value-prefix",
    "cancel_failed",
    "cancelled",
    "case_cap",
    "case_cap_exceeded",
    "circuits_empty",
    "completeness_mismatch",
    "copy_failed",
    "dangling_request_index_replaced",
    "data_file_outside_allowed_paths",
    "data_file_unestablished",
    "data_file_unstaged",
    "deadline",
    "deck_sets_simulator_seed",
    "detached_owner",
    "dialect_not_named",
    "duplicate_assignment_target",
    "duplicate_native_family",
    "external_cancellation_requested",
    "hierarchy_write_conflict",
    "include-relative",
    "invalid_assignment_value",
    "invalid_instance_param_target",
    "invalid_resume_request",
    "job_deadline",
    "kill_attempt_failed",
    "kill_unconfirmed",
    "kill_unconfirmed_capacity",
    "late_simulator_exit",
    "lf_integrator",
    "lib-section-ltspice",
    "lib-sections-dropped-ngspice",
    "lib-without-section-ngspice",
    "library_error",
    "library_file_read",
    "live_data_file",
    "load_time_exhausted",
    "meas-function-ltspice",
    "meas-name-ltspice",
    "meas-subckt-node-unsaved-ltspice",
    "meas-unclosed-paren-ltspice",
    "memory_limit",
    "merged_corners",
    "mismatch_target_missing",
    "missing_circuit_id",
    "missing_completion",
    "missing_include",
    "model-missing",
    "model_missing",
    "multiple_stochastic_families",
    "multiplier_rewrite_changed",
    "multiplier_rewrite_stops",
    "native_log_output",
    "ngspice_mode_mismatch",
    "node-non-ascii-ngspice",
    "non_minimum_phase",
    "not_recoverable",
    "open_failed",
    "order_disagreement",
    "overlapping_assignment",
    "overlapping_mismatch_rules",
    "owner_liveness_unknown",
    "ownership_failed",
    "parse_error",
    "parser_cleanup_failed",
    "partial_raw",
    "plot_not_found",
    "preexisting_mismatch",
    "random_nominal_unavailable",
    "raster_unavailable",
    "rational_fit",
    "raw_holds_no_point",
    "raw_not_produced",
    "recovery_artifact_invalid",
    "recovery_artifact_missing",
    "recovery_attempt_invalid",
    "recovery_case_selection",
    "recovery_closure_incomplete",
    "recovery_control_unsupported",
    "recovery_directive_unsupported",
    "recovery_execution_changed",
    "recovery_execution_invalid",
    "recovery_execution_unknown",
    "recovery_expression_unsupported",
    "recovery_external_module",
    "recovery_input_drift",
    "recovery_input_unavailable",
    "recovery_journal_invalid",
    "recovery_journal_missing",
    "recovery_journal_write_failed",
    "recovery_launch_cancelled",
    "recovery_live_dependency",
    "recovery_native_preparation",
    "recovery_native_unprepared",
    "recovery_ngbehavior_unsupported",
    "recovery_output_drift",
    "recovery_owner_active",
    "recovery_owner_unknown",
    "recovery_path_escape",
    "recovery_persistence_failed",
    "recovery_persistence_required",
    "recovery_process_active",
    "recovery_random_unsupported",
    "recovery_record_invalid",
    "recovery_record_missing",
    "recovery_refused",
    "recovery_retained",
    "recovery_seed_analysis_unsupported",
    "recovery_seed_unsupported",
    "recovery_stale_parent",
    "recovery_startup_drift",
    "recovery_startup_io",
    "recovery_startup_stale",
    "recovery_syntax_unsupported",
    "repeated-reference",
    "review_against_plot",
    "run_not_found",
    "save-meas-spelling-unestablished",
    "save-pattern-unrecorded",
    "search_error",
    "semantic_profile_required",
    "sheet_locked",
    "signals_chosen",
    "signals_not_found",
    "simulation_failed",
    "simulator_build_not_recorded",
    "simulator_not_in_session",
    "simulator_not_recorded",
    "staging_collision",
    "startup_policy",
    "step-without-values-ltspice",
    "step_not_found",
    "stored_answer_not_kept",
    "subckt-defined-twice",
    "symbol_unresolved",
    "too_large",
    "too_large_to_decode",
    "transport_delay",
    "unjoined_crossing",
    "unwrap_warning",
    "value-expression-remnant",
    "value-keyword-ltspice",
    "window_chosen",
    "window_empty",
    "window_empty_steps",
    "window_refused",
    "worker_crashed",
)


def test_the_table_holds_every_code_of_its_sources_and_nothing_else():
    sources = _sources()
    every = {_canonical(code) for codes in sources.values() for code in codes}
    assert set(WAY_ON) == every
    for family, codes in sources.items():
        for code in codes:
            assert way_on(code) is not None, (family, code)


def test_a_code_only_stored_records_carry_is_written_by_no_code():
    assert set(STORED_ONLY_CODES) <= {"source_not_found"}, "the list only shrinks"
    assert not set(STORED_ONLY_CODES) & set(_codes_in_sources())
    assert not set(STORED_ONLY_CODES) & set(FROZEN_ERROR_CODES)


def test_each_family_holds_only_codes_of_its_source():
    sources = _sources()
    for family, table in FAMILIES.items():
        canonical = {_canonical(code) for code in sources[family]}
        assert set(table) <= canonical, (family, set(table) - canonical)
    assert sum(len(table) for table in FAMILIES.values()) == len(WAY_ON)


def test_a_lint_rule_spelled_as_verify_circuit_writes_it_is_its_rules_entry():
    for rule_id in lint_rules.RULES_BY_ID:
        spelled = lint_rules.finding_rule_id(rule_id)
        assert lint_rules.lint_rule_of(spelled) == rule_id
        if spelled not in WAY_ON:
            assert way_on(spelled) == WAY_ON[rule_id]
    assert lint_rules.lint_rule_of("dangling_node") is None


def test_a_code_of_its_own_is_not_read_as_the_lint_rule_it_spells():
    """``model_missing`` is a variation's error code and also how
    ``verify_circuit`` would spell lint rule ``model-missing``; the table's
    own entry answers it."""
    assert lint_rules.lint_rule_of("model_missing") == "model-missing"
    assert way_on("model_missing") == WAY_ON["model_missing"]
    assert WAY_ON["model_missing"] != WAY_ON["model-missing"]


def test_every_code_the_package_emits_is_classified():
    unclassified = {code for code in _codes_in_sources() if way_on(code) is None}
    assert unclassified == set()


def test_a_new_code_in_a_module_is_named_as_unclassified():
    """A module that writes a code the table lacks is named by the scan."""
    scratch = 'def emit():\n    return {"code": "scratch_condition", "detail": "x"}\n'
    found = _codes_in_sources(extra={"scratch_module.py": scratch})
    assert found["scratch_condition"] == {"scratch_module.py"}
    unclassified = {code for code in found if way_on(code) is None}
    assert unclassified == {"scratch_condition"}


def test_each_entry_says_its_way():
    for code, (way, said) in WAY_ON.items():
        assert said.strip(), code
        if way is Way.POINTER:
            assert said in POINTERS, code
        if way is Way.ENDS_NO_PATH:
            assert said.endswith("."), (code, "a reason is a sentence")


def test_an_error_hint_entry_is_its_classes_family_hint():
    classes = {cls.__name__: cls for cls in _error_classes()}
    for code, (way, name) in WAY_ON.items():
        if way is not Way.ERROR_HINT:
            continue
        cls = classes[name]
        assert cls.code == code, (code, name)
        assert errors.hint_for_type(cls), (code, name)


def test_the_rules_that_wait_for_their_remedy():
    assert len(WAITS_FOR_REMEDY) == 190
    assert list(WAITS_FOR_REMEDY) == sorted(set(WAITS_FOR_REMEDY))
    for code in WAITS_FOR_REMEDY:
        assert WAY_ON[code][0] is Way.OWN_MESSAGE, code


def test_the_codes_no_reply_of_the_suite_carries():
    assert len(NEVER_CARRIED) == 150
    assert list(NEVER_CARRIED) == sorted(set(NEVER_CARRIED))
    assert set(NEVER_CARRIED) <= set(WAY_ON)


def test_a_rule_points_at_its_remedy_exactly_when_it_has_one():
    """A lint or sheet rule with a remedy is said through its remedy pointer,
    whose text is the rule's id and its remedy, and every call that text
    writes is one of the pointer's calls; a rule with none is not."""
    remedies = {rule.rule_id: rule.remedy for rule in lint_rules.RULES} | {
        rule_id: rule.remedy for rule_id, rule in sheet_findings.RULES.items()
    }
    for rule_id, remedy in remedies.items():
        pointer = f"remedy:{rule_id}"
        if remedy is None:
            assert pointer not in POINTERS, rule_id
            assert WAY_ON[rule_id] != (Way.POINTER, pointer), rule_id
            continue
        assert WAY_ON[rule_id] == (Way.POINTER, pointer), rule_id
        said = POINTERS[pointer].text()
        assert said == f"{rule_id}: {remedy}"
        assert set(calls_named(said)) <= set(POINTERS[pointer].calls()), rule_id
