"""The error codes a client sees are a typed contract, not message matching."""

from __future__ import annotations

import ast
import asyncio
import errno
import importlib
import os
import pkgutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

import ltspice_mcp
from ltspice_mcp.errors import (
    AnalysisDeadlineExceeded,
    LTSpiceMCPError,
    NetlistError,
    NoAxisError,
    ResultError,
    SymbolResolutionError,
    raise_site_code,
)
from ltspice_mcp.lib import result_store, services
from ltspice_mcp.lib.deck_staging import DeckStagingError
from ltspice_mcp.lib.experiment_runner import CancelNotAuthorized, ExperimentCancellationError
from ltspice_mcp.lib.netlist_graph import PortArityMismatch, flatten_graph, parse_netlist_graph
from ltspice_mcp.lib.raw_parser import query_point_value
from ltspice_mcp.lib.schematic_ops import make_editor
from ltspice_mcp.lib.symbol_library import SymbolLibrary
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import analyze as analyze_mod
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from ltspice_mcp.tools.jobs import _jobs_error_details
from tests.conftest import FIXTURES_DIR, LTSPICE_READER


def _copy_raw(work_dir: Path, name: str) -> Path:
    """Copy a recorded raw under ``name`` so the path text is under test control."""
    target = work_dir / name
    target.write_bytes((FIXTURES_DIR / "ltspice_tran_rc.raw").read_bytes())
    return target


async def _analyze(
    state: SessionState, raw: Path, recipes: list[dict[str, Any]]
) -> dict[str, Any]:
    args = AnalyzeResultsInput.model_validate(
        {"sources": [{"path": str(raw), "label": "dut"}], "recipes": recipes}
    )
    result = await handle_analyze_results(args, state)
    assert result.structured_content is not None
    return result.structured_content


def _out_of_quota(path: Path) -> str:
    raise OSError(errno.EDQUOT, os.strerror(errno.EDQUOT), str(path))


def _failure_codes(data: dict[str, Any]) -> set[str]:
    return {
        str(failure["code"]) for failure in data.get("failures", []) if isinstance(failure, dict)
    }


class TestAnalysisDeadlineIsTyped:
    """Only a real deadline is reported as ``analysis_deadline``."""

    async def test_case_cap_message_is_not_a_deadline(self):
        # A cap error says "exceeded" and is not a deadline. Classifying by
        # message text cannot tell the two apart; classifying by type can.
        cap = ResultError("Variation expansion exceeded the configured maximum of 64 cases")
        assert not isinstance(cap, AnalysisDeadlineExceeded)
        assert isinstance(AnalysisDeadlineExceeded("out of time"), ResultError)

    async def test_unreadable_source_named_deadline_is_source_drift(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        # The file name lands in the OSError text, so a source named after a
        # deadline study used to be reported as a deadline of our own.
        raw = _copy_raw(work_dir, "deadline_probe.raw")
        run = analyze_mod._ResolvedRun(
            "m1", "dut", services.source_for_raw_path(raw, state_no_sim), None
        )
        manifest = analyze_mod._manifest_for(
            run, await services.load_artifacts(run.source, state_no_sim, require_raw=False)
        )
        raw.unlink()
        failures = await analyze_mod._verify_direct_sources(
            [manifest],
            {"m1"},
            asyncio.get_running_loop().time() + 60.0,
            state=state_no_sim,
        )
        assert failures["m1"].code == "source_drift"

    async def test_real_deadline_still_reports_analysis_deadline(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = _copy_raw(work_dir, "probe.raw")
        loop = asyncio.get_running_loop()
        run = analyze_mod._ResolvedRun(
            "m1", "dut", services.source_for_raw_path(raw, state_no_sim), None
        )
        manifest = analyze_mod._manifest_for(
            run, await services.load_artifacts(run.source, state_no_sim, require_raw=False)
        )
        failures = await analyze_mod._verify_direct_sources(
            [manifest], {"m1"}, loop.time() - 1.0, state=state_no_sim
        )
        assert failures["m1"].code == "analysis_deadline"

    async def test_same_size_same_mtime_rewrite_is_source_drift(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = _copy_raw(work_dir, "probe.raw")
        run = analyze_mod._ResolvedRun(
            "m1", "dut", services.source_for_raw_path(raw, state_no_sim), None
        )
        manifest = analyze_mod._manifest_for(
            run, await services.load_artifacts(run.source, state_no_sim, require_raw=False)
        )
        stamp = raw.stat()
        original = raw.read_bytes()
        # The binary payload changes while size and timestamps stay equal.
        raw.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        os.utime(raw, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert raw.stat().st_size == stamp.st_size
        assert raw.stat().st_mtime_ns == stamp.st_mtime_ns
        failures = await analyze_mod._verify_direct_sources(
            [manifest],
            {"m1"},
            asyncio.get_running_loop().time() + 60.0,
            state=state_no_sim,
        )
        assert failures["m1"].code == "source_drift"

    async def test_manifest_digest_out_of_quota_is_source_unavailable(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # A full filesystem reports "Disk quota exceeded" (EDQUOT). That is a
        # storage fault, not a deadline, and the manifest must say so.
        raw = _copy_raw(work_dir, "probe.raw")
        parser_root = state_no_sim.store.parser_dir("quota-probe").parent
        real_mkdir = Path.mkdir
        attempted: list[Path] = []

        # Fail only scratch allocation; keep capture service and public relay live.
        def quota_on_capture(path: Path, *args: Any, **kwargs: Any) -> None:
            if path.parent == parser_root:
                attempted.append(path)
                _out_of_quota(path)
            real_mkdir(path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", quota_on_capture)
        data = await _analyze(state_no_sim, raw, [{"key": "summary", "metric": "summary"}])
        assert attempted
        assert _failure_codes(data) == {"source_unavailable"}
        assert any(observation["code"] == "log_unread" for observation in data["observations"])

    async def test_signal_named_deadline_is_recipe_failed(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        # The requested signal name is echoed into the not-found message, so a
        # node named after a timing study used to read as a deadline of ours.
        raw = _copy_raw(work_dir, "probe.raw")
        data = await _analyze(
            state_no_sim,
            raw,
            [{"key": "stats", "metric": "signal_stats", "signal": "V(deadline)"}],
        )
        assert _failure_codes(data) == {"recipe_failed"}

    async def test_artifact_publish_out_of_quota_is_publish_failure(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        raw = _copy_raw(work_dir, "probe.raw")
        real = result_store.sha256_file

        def _quota_on_artifacts(path: Path) -> str:
            # The sources hash fine; only publishing the CSV runs out of room.
            if path.suffix in {".raw", ".log"}:
                return real(path)
            return _out_of_quota(path)

        monkeypatch.setattr(result_store, "sha256_file", _quota_on_artifacts)
        data = await _analyze(
            state_no_sim,
            raw,
            [
                {
                    "key": "wave",
                    "metric": "waveform",
                    "signals": ["V(out)"],
                    "format": "csv",
                }
            ],
        )
        assert _failure_codes(data) == {"artifact_publish_failed"}


class TestCancellationCodeIsTyped:
    """A refusal to cancel is told by its type, not by the words it used."""

    def test_wording_alone_does_not_make_it_an_authorization_failure(self):
        # A coordinator that is gone is a different failure from a caller who
        # holds no authority, however the sentence is phrased.
        exc = ExperimentCancellationError(
            "Experiment job j1 is not owned by a live coordinator in this "
            "process, so it is not authorized to stop its cases"
        )
        assert _jobs_error_details(exc)[0] == "cancel_failed"

    def test_authorization_refusal_keeps_its_code_when_reworded(self):
        exc = CancelNotAuthorized("cancellation refused: the control token does not match")
        assert _jobs_error_details(exc) == ("cancel_not_authorized", "cancellation", False)


class TestStageOutranksTheClassDefault:
    """A class code is the default; the stage that failed may still name it."""

    def test_class_default_is_not_a_raise_site_code(self):
        # ResultError.code exists, but nothing chose it for this failure, so
        # a handler reporting its own stage keeps that name (a result read
        # that fails while staging a deck is a submission failure).
        assert ResultError.code == "result_unreadable"
        assert raise_site_code(ResultError("unreadable")) is None

    def test_a_code_named_at_the_raise_site_wins(self):
        assert raise_site_code(DeckStagingError("include_missing", "no such include")) == (
            "include_missing"
        )


class TestSchematicDependencyIsTyped:
    """A missing schematic and a missing dependency are told apart structurally."""

    def test_missing_schematic_whose_name_mentions_asy_is_file_not_found(
        self, work_dir: Path, asc_symbols: Path
    ):
        missing = work_dir / "opamp.asy.asc"
        with pytest.raises(NetlistError) as exc:
            make_editor(missing)
        assert not isinstance(exc.value, SymbolResolutionError)
        assert "File not found" in str(exc.value)

    def test_missing_symbol_of_a_blocks_sheet_is_a_dependency_failure(
        self, work_dir: Path, asc_symbols: Path
    ):
        # A block whose own sheet places a symbol that is gone: the schematic
        # opened, so the failure is its dependency's, named in the message. A
        # missing model library is none: no reader of a sheet needs one, and
        # the sheet opens (test_symbol_library.py).
        (work_dir / "myblock.asy").write_text(
            "Version 4\nSymbolType BLOCK\nPIN 0 0 LEFT 8\nPINATTR PinName A\n",
            encoding="utf-8",
        )
        (work_dir / "myblock.asc").write_text(
            "Version 4\nSHEET 1 880 680\nSYMBOL nosuch 0 0 R0\nSYMATTR InstName X1\n",
            encoding="utf-8",
        )
        sheet = work_dir / "top.asc"
        sheet.write_text(
            "Version 4\nSHEET 1 880 680\nSYMBOL myblock 0 0 R0\nSYMATTR InstName X1\n",
            encoding="utf-8",
        )
        with pytest.raises(SymbolResolutionError) as exc:
            make_editor(sheet, SymbolLibrary().for_sheet(sheet))
        assert "'nosuch'" in str(exc.value)


class TestNoAxisIsTyped:
    """An operating-point raw has no axis; that is a type, not a sentence."""

    def test_query_at_a_point_on_an_op_raw_raises_no_axis(self):
        from spicelib.raw.raw_read import RawRead

        raw = RawRead(str(FIXTURES_DIR / "op_extreme_node.raw"))
        with pytest.raises(NoAxisError):
            query_point_value(raw, raw.get_trace_names()[0], 0.0)


class TestPortArityIsTyped:
    """Recovering from an arity mismatch keys on the type, not the message."""

    def test_flatten_raises_the_arity_type(self):
        graph = parse_netlist_graph(
            "Vin in 0 5\nXU1 in out THREEPORT\n.subckt THREEPORT a b c\n"
            "R1 a b 1k\n.ends THREEPORT\n.end\n",
            reader=LTSPICE_READER,
        )
        with pytest.raises(PortArityMismatch):
            flatten_graph(graph)


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------

# Constructors whose FIRST positional argument is the wire code, so the scan
# below reads codes out of them. The list names constructors, never codes: the
# codes themselves are always read from the source.
_CODE_FIRST_CONSTRUCTORS = frozenset(
    {
        "SourceFault",
        "_JobsActionError",
        "_QueryError",
        "VariationError",
        "DeckStagingError",
        "MismatchPlanError",
        "NotPlaced",
        "RecoveryError",
        "_Construct",
        "_Refused",
    }
)


def _string_literals(node: ast.AST, constants: Mapping[str, set[str]]) -> set[str]:
    """Every string a value expression can evaluate to, where that is decidable:
    a literal, or a module constant that holds one (``OWNER_STOPPED``)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name) and node.id.isupper():
        return set(constants.get(node.id, ()))
    if isinstance(node, ast.IfExp):
        return _string_literals(node.body, constants) | _string_literals(node.orelse, constants)
    if isinstance(node, ast.BoolOp):
        return set().union(*(_string_literals(value, constants) for value in node.values))
    return set()


def _string_constants(trees: list[ast.Module]) -> dict[str, set[str]]:
    """The package's module-level constants that hold a string, by name: what
    a code written as a named constant (``code=OWNER_STOPPED``) emits."""
    found: dict[str, set[str]] = {}
    for tree in trees:
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target, value = node.targets[0], node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                target, value = node.target, node.value
            else:
                continue
            if (
                isinstance(target, ast.Name)
                and target.id.isupper()
                and isinstance(value, ast.Constant)
                and isinstance(value.value, str)
            ):
                found.setdefault(target.id, set()).add(value.value)
    return found


def _classifier_returns(tree: ast.AST) -> set[ast.Return]:
    """Tuple returns of functions whose first parameter is an exception.

    ``_circuit_error(exc, ...)`` and ``_jobs_error_details(exc)`` answer with
    ``(code, stage, ...)``. Keying on the parameter name keeps the scan off the
    many other functions in these modules that return a tuple whose first member
    is a plain string (a field name, a unit).
    """
    out: set[ast.Return] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        args = node.args.posonlyargs + node.args.args
        if not args or args[0].arg != "exc":
            continue
        out.update(child for child in ast.walk(node) if isinstance(child, ast.Return))
    return out


def _codes_in_sources(extra: Mapping[str, str] | None = None) -> dict[str, set[str]]:
    """Read the emitted codes out of the whole package rather than listing them.

    Every module, not a hand-kept list of directories: a code's membership in
    the frozen vocabulary has to follow where it is EMITTED, not which file it
    happened to be typed in. Scanning only ``tools/`` let seven client-visible
    codes land in ``api/`` and ``lib/`` with no gate at all.

    ``extra`` adds modules by name and source text, read as if they were in
    the package.
    """
    found: dict[str, set[str]] = {}
    package_dir = Path(ltspice_mcp.__file__).parent
    trees = {
        str(path.relative_to(package_dir)): ast.parse(path.read_text(encoding="utf-8"))
        for path in sorted(package_dir.rglob("*.py"))
    }
    trees.update({name: ast.parse(text) for name, text in (extra or {}).items()})
    constants = _string_constants(list(trees.values()))
    for path, tree in trees.items():
        classifier_returns = _classifier_returns(tree)
        for node in ast.walk(tree):
            values: set[str] = set()
            if isinstance(node, ast.Dict):
                for key, value in zip(node.keys, node.values, strict=True):
                    # A key named like a code holds one, as a ``*_code`` name
                    # does below: a manifest's ``digest_code`` becomes a
                    # failure row's code.
                    if isinstance(key, ast.Constant) and (
                        key.value == "code" or str(key.value).endswith("_code")
                    ):
                        values |= _string_literals(value, constants)
            elif isinstance(node, ast.keyword) and node.arg == "code":
                values |= _string_literals(node.value, constants)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and (
                        target.id == "code" or target.id.endswith("_code")
                    ):
                        values |= _string_literals(node.value, constants)
            elif isinstance(node, ast.Call):
                func = node.func
                name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
                if name in _CODE_FIRST_CONSTRUCTORS and node.args:
                    values |= _string_literals(node.args[0], constants)
            elif (
                isinstance(node, ast.Return)
                and node in classifier_returns
                and isinstance(node.value, ast.Tuple)
                and node.value.elts
            ):
                values |= _string_literals(node.value.elts[0], constants)
            for value in values:
                found.setdefault(value, set()).add(path)
    return found


def _error_classes() -> list[type[LTSpiceMCPError]]:
    """Every error class in the package, with every module imported first."""
    for module in pkgutil.walk_packages(ltspice_mcp.__path__, "ltspice_mcp."):
        if module.name.endswith("__main__"):
            continue
        importlib.import_module(module.name)

    def descend(cls: type[LTSpiceMCPError]):
        for sub in cls.__subclasses__():
            # A subclass a test defines to exercise the hierarchy is not one of
            # the package's, however long it stays alive in this process.
            if sub.__module__.startswith("ltspice_mcp."):
                yield sub
            yield from descend(sub)

    return [LTSpiceMCPError, *descend(LTSpiceMCPError)]


# Every error code the server can emit: the `code` on each error class, plus the
# codes built into the failure and observation records anywhere in the package.
# The scan follows the whole tree rather than a list of directories, so a code's
# membership follows where it is emitted — the tools, the analysis metrics, the
# experiment coordinator, the variation and staging code, and the Python
# API's detached hand-off all reach a client through one of these.
#
# ADDING a code is fine — add it here in the same commit and the test passes.
# RENAMING or REMOVING one is a public, client-visible change: a caller that
# branches on `error.code` or reads an observation code has no way to notice,
# so it needs a changelog fragment (changelog.d/) saying which code changed and
# what replaced it.
FROZEN_ERROR_CODES = (
    "ambiguous_target",
    "analysis_deadline",
    "analysis_failed",
    "artifact_publish_failed",
    "artifact_too_large",
    "asc_export_unavailable",
    "asymptotic_reading",
    "attached_analysis_not_rendered",
    "batch_job_error",
    "budget_not_met",
    "build_differs_from_last_job",
    "cancel_failed",
    "cancel_not_authorized",
    "cancel_unavailable",
    "cancelled",
    "card_unreadable",
    "case_cap",
    "case_cap_exceeded",
    "case_id_required",
    "case_not_found",
    "case_not_produced",
    "circuit_id_derived",
    "circuit_not_found",
    "circuits_empty",
    "coarse_compressed_waveform",
    "commit_failed",
    "completeness_mismatch",
    "compressed_transient",
    "constant_window",
    "control_write_injected",
    "copy_failed",
    "dangling_request_index_replaced",
    "data_file_missing",
    "data_file_outside_allowed_paths",
    "data_file_unestablished",
    "data_file_unstaged",
    "deadline",
    "deck_sets_simulator_seed",
    "detached_owner",
    "device_op_log_precision",
    "device_op_points_absent",
    "device_table_request_unknown",
    "dialect_not_named",
    "downsampled",
    "duplicate_assignment_target",
    "duplicate_circuit_id",
    "duplicate_native_family",
    "eight_bit_names",
    "execution_failed",
    "expected_sha256_required",
    "experiment_index_invalid",
    "experiment_index_write_failed",
    "external_cancellation_requested",
    "extreme_value",
    "failures_truncated",
    "first_run_read",
    "first_step_read",
    "fra_margin_differs",
    "fra_margin_not_checked",
    "gain_margins_not_drawn",
    "group_by_unknown",
    "hierarchy_write_conflict",
    "idempotency_conflict",
    "identical_samples",
    "image_unavailable",
    "include_mode_not_checked",
    "include_unstaged",
    "instance_parameter_not_taken",
    "instance_parameter_unestablished",
    "internal_error",
    "invalid_arguments",
    "invalid_assignment_value",
    "invalid_at",
    "invalid_circuit_id",
    "invalid_cursor",
    "invalid_instance_param_target",
    "invalid_prefix",
    "invalid_query",
    "invalid_resume_request",
    "job_deadline",
    "job_not_found",
    "job_not_terminal",
    "job_record_unreadable",
    "jobs_failed",
    "kill_attempt_failed",
    "kill_unconfirmed",
    "kill_unconfirmed_capacity",
    "late_simulator_exit",
    "lf_integrator",
    "library_error",
    "library_file_read",
    "lint_blocked",
    "live_data_file",
    "live_include",
    "load_time_exhausted",
    "log_error",
    "log_of_another_run",
    "log_pairing_not_checked",
    "log_unread",
    "logopinfo_withheld",
    "mark_recipe_warning",
    "max_points_not_applied",
    "meas_batch_abort",
    "meas_failed_in_every_run",
    "meas_parse_error",
    "measurements_not_read",
    "memory_limit",
    "merged_corners",
    "micro_sign_folded",
    "mismatch_geometry_unresolved",
    "mismatch_inside_subcircuit_unmodelled",
    "mismatch_target_missing",
    "missing_circuit_id",
    "missing_completion",
    "missing_required_raw",
    "model_missing",
    "multiple_random_variations",
    "multiple_stochastic_families",
    "multiplier_rewrite_changed",
    "multiplier_rewrite_stops",
    "native_log_output",
    "netlist_invalid",
    "ngspice_lib_path_space",
    "ngspice_lib_section",
    "ngspice_mode_mismatch",
    "ngspice_mode_unverified",
    "no_axis",
    "no_chart",
    "no_table",
    "non_finite",
    "non_minimum_phase",
    "not_found",
    "not_ltspice",
    "not_recoverable",
    "off_log_axis",
    "op_failed",
    "open_failed",
    "open_window_differs",
    "open_windows_unavailable",
    "open_windows_unreachable",
    "order_disagreement",
    "other_raw_not_written",
    "overlapping_assignment",
    "overlapping_mismatch_rules",
    "owner_liveness_unknown",
    "ownership_failed",
    "parse_error",
    "parser_cleanup_failed",
    "partial_progress",
    "partial_raw",
    "path_denied",
    "path_without_deck_provenance",
    "pdk_native_request",
    "phase_unwrapped",
    "plot_not_found",
    "post_commit_failed",
    "preexisting_mismatch",
    "process_owned_job",
    "random_nominal_unavailable",
    "raster_unavailable",
    "rational_fit",
    "raw_count_not_written",
    "raw_holds_no_point",
    "raw_holds_no_signal",
    "raw_names_disagree",
    "raw_not_produced",
    "read_as_windows_1252",
    "read_error",
    "receipt_failed",
    "recipe_failed",
    "recipe_invalid",
    "recovered_runs_withdrawn",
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
    "recovery_external_reader",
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
    "recovery_simulator_unavailable",
    "recovery_stale_parent",
    "recovery_startup_drift",
    "recovery_startup_io",
    "recovery_startup_stale",
    "recovery_startup_unsupported",
    "recovery_syntax_unsupported",
    "request_gate_busy",
    "result_file_not_found",
    "result_unreadable",
    "results_belong_to_sheet",
    "results_missing",
    "results_not_beside_sheet",
    "results_not_placed",
    "results_placed_beside_sheet",
    "results_tail_not_read",
    "resume_not_authorized",
    "review_against_plot",
    "revision_conflict",
    "run_end_unknown",
    "run_not_ended",
    "run_not_finished",
    "run_not_found",
    "run_progress",
    "run_stopped_on_failure",
    "samples_not_compared",
    "saves_not_stored",
    "search_error",
    "selector_conflict",
    "semantic_profile_required",
    "server_restarted",
    "several_cases_per_sheet",
    "sheet_changed",
    "sheet_locked",
    "sheet_missing",
    "sheet_not_open",
    "signals_chosen",
    "signals_not_found",
    "simulation_failed",
    "simulator_build_not_recorded",
    "simulator_docs_unavailable",
    "simulator_draws_unsupported",
    "simulator_not_in_session",
    "simulator_not_recorded",
    "solve_failure",
    "source_drift",
    "source_modified_after_staging",
    "source_unavailable",
    "source_unavailable_after_staging",
    "sources_not_rechecked",
    "sparse_sweep",
    "staging_collision",
    "startup_policy",
    "step_not_found",
    "step_value_unavailable",
    "steps_not_as_recorded",
    "steps_read_for_group_by",
    "stored_answer_not_kept",
    "subcircuit_nodes_not_saved",
    "submission_committed",
    "submission_failed",
    "sweep_values_missing",
    "symbol_not_found",
    "symbol_unresolved",
    "time_steps_coverage",
    "too_large",
    "too_large_to_decode",
    "trace_unit_unknown",
    "transport_delay",
    "unknown_document",
    "unknown_heading",
    "unknown_section",
    "unmet_request",
    "unpersisted_runs_recovered",
    "unsupported_file",
    "unsupported_model",
    "unsupported_variant",
    "unwrap_warning",
    "value_read_otherwise",
    "view_too_large",
    "widget_unavailable",
    "window_chosen",
    "window_empty",
    "window_empty_steps",
    "window_not_chosen",
    "window_not_discarded",
    "window_not_saved",
    "window_refused",
    "windows_native_storage_unavailable",
    "worker_crashed",
)


class TestErrorCodeVocabulary:
    def test_every_error_class_declares_its_own_code(self):
        missing = [cls.__name__ for cls in _error_classes() if "code" not in vars(cls)]
        assert not missing, (
            "These error classes inherit their wire code instead of naming one: "
            f'{sorted(missing)}. Declare `code = "..."` on each, and add it to '
            "FROZEN_ERROR_CODES."
        )

    def test_error_class_codes_are_distinct(self):
        by_code: dict[str, list[str]] = {}
        for cls in _error_classes():
            by_code.setdefault(vars(cls)["code"], []).append(cls.__name__)
        collisions = {code: names for code, names in by_code.items() if len(names) > 1}
        assert not collisions, f"One code, two meanings: {collisions}"

    def test_vocabulary_matches_the_frozen_list(self):
        emitted = set(_codes_in_sources()) | {vars(cls)["code"] for cls in _error_classes()}
        frozen = set(FROZEN_ERROR_CODES)
        added = sorted(emitted - frozen)
        gone = sorted(frozen - emitted)
        assert not added, (
            f"New error codes are not in FROZEN_ERROR_CODES: {added}. Adding a code "
            "is fine — list it there (sorted) in the same commit."
        )
        assert not gone, (
            f"These error codes are no longer emitted: {gone}. Renaming or removing "
            "a code is a client-visible change: add a changelog fragment under "
            "changelog.d/ naming the old code and its replacement, then update "
            "FROZEN_ERROR_CODES."
        )

    def test_frozen_list_is_sorted_and_unique(self):
        assert list(FROZEN_ERROR_CODES) == sorted(set(FROZEN_ERROR_CODES))


def test_a_record_of_services_that_carries_a_code_takes_it_by_keyword():
    """The vocabulary scan reads a code passed as ``code=`` (or in a ``code``
    key); a code passed by position is invisible to it, which is how a code
    once looked unemitted while it was. So each dataclass of ``lib/services.py``
    with a ``code`` field is keyword-only, and a positional code cannot be
    written there. The scan counts every ``code=`` such a record is built with.

    Dataclasses elsewhere that carry a ``code`` (``analyze.Failure``,
    ``analyze.Observation``, ``jobs._JobsError``, ``log_conditions._Rule`` and
    others) predate this rule and are not held to it here."""
    from tests._source_scan import PACKAGE, parsed

    tree = parsed(PACKAGE / "lib" / "services.py")
    positional: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        decorators = [d for d in node.decorator_list if "dataclass" in ast.unparse(d)]
        fields = {
            item.target.id
            for item in node.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }
        if decorators and "code" in fields and "kw_only=True" not in ast.unparse(decorators[0]):
            positional.append(node.name)
    assert positional == []
