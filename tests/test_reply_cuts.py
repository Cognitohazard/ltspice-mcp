"""Every list in a reply declares how it may be cut, and only the reply layer
knows about reply size.

Design principle "Jobs and results are stored on disk and requests are repeatable" (``docs/DESIGN.md``):
a reply too long to send whole is cut, stored, and read on, the same way in
every tool. That needs every list to say how it may be cut
(``lib/reply_cuts.py``), one writer of the sentence that says how to read the
rest (``lib/continuation.py``), and operations that return their whole answer
and leave the cut to the reply layer. This file holds the three to it:

- the completeness test: every list in every declared output schema carries a
  declaration, and a list of rows names key fields its rows have;
- the table of lists sent whole, each with what bounds it where it is made;
- the agreement with the heuristic in
  ``tests/test_capped_lists_say_how_to_continue.py``: a list that is cut today
  is declared cuttable, and a list declared never cut is not cut today;
- the scan for code outside the reply layer that knows about cursors or reply
  budgets, with today's sites allowed by function until their tool moves;
- the scan for continuation sentences written by hand.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import pytest

from ltspice_mcp.lib.continuation import Unfilled, call_to_continue, mcp_call, python_call
from ltspice_mcp.lib.reply_cuts import (
    CUT,
    ITEMS,
    NEVER,
    ReplyList,
    read_cut,
    rows,
    schema_lists,
    series,
)
from tests._source_scan import PACKAGE, parsed, scopes
from tests.conftest import declared_output_schemas
from tests.test_capped_lists_say_how_to_continue import _cut_lists

# ---------------------------------------------------------------------------
# The schemas
# ---------------------------------------------------------------------------


def _handler_name(module: ModuleType, handler: Any) -> str:
    return f"{module.__name__.rsplit('.', 1)[-1]}.{handler.__name__}"


def _schemas() -> dict[str, dict[str, Any]]:
    """Every declared output schema, registered or delegated, by
    ``module.handler``."""
    return {
        _handler_name(module, handler): schema
        for module, handler, schema in declared_output_schemas()
    }


def _lists() -> Iterator[tuple[str, ReplyList]]:
    for name, schema in sorted(_schemas().items()):
        for found in schema_lists(schema):
            yield name, found


def _unbranched(path: str) -> str:
    """A path without its union branches: the jobs actions share their lists."""
    return re.sub(r"<(?:anyOf|oneOf|allOf)\d+>", "", path).replace("..", ".").lstrip(".")


def _reachable(value: Any, into: set[int]) -> None:
    """Add to ``into`` the id of every dict reachable from ``value``."""
    if isinstance(value, dict):
        if id(value) in into:
            return
        into.add(id(value))
        for item in value.values():
            _reachable(item, into)
    elif isinstance(value, list):
        for item in value:
            _reachable(item, into)


#: The one tool whose lists are not declared yet: the schematic editor moves
#: onto the shared sheet model first, and its replies are pinned byte for byte
#: by ``tests/fixtures/sheet_edit_record.json``. A list made in
#: ``tools/schematic_edit.py`` is exempt; one it shares with another module is
#: not.
_EXEMPT_HANDLER = "schematic_edit.handle_edit_schematic"


def _made_in_schematic_edit() -> set[int]:
    """The ids of the schema dicts made in ``tools/schematic_edit.py``: those
    its own constants reach and no other module's constants or schemas do."""
    import sys

    import ltspice_mcp.tools.schematic_edit as schematic_edit

    own: set[int] = set()
    for name, value in vars(schematic_edit).items():
        if name.lstrip("_").isupper():
            _reachable(value, own)
    elsewhere: set[int] = set()
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("ltspice_mcp.") or module is schematic_edit:
            continue
        for name, value in vars(module).items():
            if isinstance(value, (dict, list)) and name.lstrip("_").isupper():
                _reachable(value, elsewhere)
    for name, schema in _schemas().items():
        if name != _EXEMPT_HANDLER:
            _reachable(schema, elsewhere)
    return own - elsewhere


# ---------------------------------------------------------------------------
# The vocabulary
# ---------------------------------------------------------------------------


def test_the_four_declarations_read_back():
    assert read_cut("a", {"type": "array", CUT: NEVER}).kind == "never"
    assert read_cut("a", {"type": "array", CUT: ITEMS}).kind == "items"
    row = read_cut("a", {"type": "array", CUT: rows("case_id", "run_index")})
    assert (row.kind, row.keys, row.projected_by) == ("rows", ("case_id", "run_index"), None)
    projected = read_cut("a", {"type": "array", CUT: rows("k", projected_by="run_fields")})
    assert projected.projected_by == "run_fields"
    sampled = read_cut("a", {"type": "array", CUT: series("waveform")})
    assert (sampled.kind, sampled.series) == ("series", "waveform")
    assert read_cut("a", {"type": "array"}).kind is None


@pytest.mark.parametrize(
    "declared",
    ["sometimes", {"rows": []}, {"rows": ["k"], "extra": 1}, {"series": ""}, {"items": True}],
)
def test_a_malformed_declaration_is_refused(declared):
    with pytest.raises(ValueError, match="x-cut"):
        read_cut("a.b", {"type": "array", CUT: declared})


def test_the_walk_finds_every_list_where_it_sits():
    schema = {
        "type": "object",
        "$defs": {"Row": {"type": "object", "properties": {"tags": {"type": "array"}}}},
        "properties": {
            "rows": {"type": "array", CUT: ITEMS, "items": {"$ref": "#/$defs/Row"}},
            "by_name": {"type": "object", "additionalProperties": {"type": ["array", "null"]}},
        },
        "oneOf": [{"properties": {"other": {"type": "array", CUT: NEVER}}}],
    }
    found = {(item.path, item.kind) for item in schema_lists(schema)}
    assert found == {
        ("rows", "items"),
        ("rows[].tags", None),
        ("by_name.*", None),
        ("<oneOf0>.other", "never"),
    }


def test_the_walk_finds_the_lists_of_every_tool():
    # A walk that found nothing would pass every test below.
    found = {(name, _unbranched(item.path)) for name, item in _lists()}
    for expected in (
        ("jobs.handle_jobs", "runs.items[].diagnostics"),
        ("experiments.handle_run_experiments", "runs.items"),
        ("verify.handle_verify_circuit", "findings"),
        ("analyze.handle_analyze_results", "results.*.per_run.items[].value.failed_measurements"),
        ("inspect_tools.handle_inspect", "results[].data.measurements"),
        ("analysis.handle_plot_waveform", "traces"),
        ("inspect_tools.handle_trace_net", "pins"),
    ):
        assert expected in found, sorted(found)


# ---------------------------------------------------------------------------
# 1. Every list is declared
# ---------------------------------------------------------------------------


def test_every_list_in_every_reply_declares_how_it_may_be_cut():
    exempt = _made_in_schematic_edit()
    undeclared = [
        f"{name}: {item.path}"
        for name, item in _lists()
        if item.kind is None and not (name == _EXEMPT_HANDLER and id(item.schema) in exempt)
    ]
    assert not undeclared, (
        f"Declare how each of these lists may be cut ({CUT}: never, items, rows(...) or "
        f"series(...), lib/reply_cuts.py), on the shared schema where it has one: {undeclared}"
    )


def test_the_exemption_covers_only_the_schematic_editor_lists():
    exempt = _made_in_schematic_edit()
    shared = [
        f"{name}: {item.path}"
        for name, item in _lists()
        if name != _EXEMPT_HANDLER and id(item.schema) in exempt
    ]
    assert not shared
    # The exemption is in use: when it is not, delete it.
    assert any(
        name == _EXEMPT_HANDLER and item.kind is None and id(item.schema) in exempt
        for name, item in _lists()
    )


def test_a_list_of_rows_names_key_fields_its_rows_carry():
    wrong = []
    for name, item in _lists():
        if item.kind != "rows":
            continue
        row = item.row
        properties = row.get("properties", {})
        required = set(row.get("required", ()))
        for key in item.keys:
            if key not in properties:
                wrong.append(f"{name}: {item.path} names {key!r}, which its rows do not declare")
            elif key not in required and item.projected_by is None:
                wrong.append(
                    f"{name}: {item.path} names {key!r}, which its rows do not require; "
                    "require it, or name the argument that projects the row (projected_by)"
                )
    assert not wrong, wrong


def test_lists_of_one_series_sit_in_one_object():
    # A series is thinned together, so its lists are siblings of one reply object.
    # One schema fragment used in two places (a recipe's per_run rows and
    # its values) is one object: its lists are siblings in either place.
    parents: dict[tuple[str, str], set[int]] = {}
    for name, item in _lists():
        if item.kind == "series":
            assert item.series is not None
            parents.setdefault((name, item.series), set()).add(id(item.parent))
    assert parents
    assert all(len(found) == 1 for found in parents.values()), parents


# ---------------------------------------------------------------------------
# 2. What bounds a list sent whole
# ---------------------------------------------------------------------------

_UNBOUNDED = "unbounded: no cap where it is made"
_STEP_PARAMETERS = "one per .step parameter of the case's deck"

#: Each list declared ``never``, by handler and path (union branches left out),
#: with what bounds it where it is made. A list with no bound says so; it is
#: listed to be bounded, not cut.
_DIAGNOSTICS = "one per diagnostic code and channel (lib/log_conditions.py)"
_MEASUREMENT_NAMES = "one per .meas the deck names"
_STEP_INDICES = "at most one per step of the run's .step sweep"
_CASE_FAILURES = (
    "one per failure code and message with its numbers folded "
    "(receipts._collapse_case_failures); no cap on distinct reasons"
)
_CASE_IDS = "receipts._FAILURE_CASE_ID_CAP (10), with count the true number"

_NOT_COMPARED = (
    "one line for connections, one for included files, and one per name a deck "
    "defines more than once in one scope (netlist_diff.structural_delta)"
)

_READ_OTHERWISE = "one per build and kind of reading: at most four (stored_values.summaries)"
_READ_OTHERWISE_FILES = "stored_values.FILES (3), with files the true number"
_READ_OTHERWISE_EXAMPLES = "stored_values.EXAMPLES (3), with count the true number"
_READ_OTHERWISE_EVIDENCE = "the recordings that show the readings: at most five"

_SOURCES_STAMPED = "one per source file the answer was computed from and stamped"

NEVER_BOUNDS: dict[tuple[str, str], str] = {
    **{
        (handler, at): _SOURCES_STAMPED
        for handler, at in (
            ("verify.handle_verify_circuit", "source_changed.changed"),
            ("analyze.handle_analyze_results", "source_changed.changed"),
            ("jobs.handle_jobs", "source_changed.changed"),
            ("jobs.handle_jobs", "analysis.result.source_changed.changed"),
            ("experiments.handle_run_experiments", "analysis.result.source_changed.changed"),
            ("inspect_tools.handle_inspect", "results[].source_changed.changed"),
        )
    },
    **{
        (handler, f"{at}{key}"): bound
        for handler, at in (
            ("inspect_tools.handle_inspect", "results[].data.values_read_otherwise"),
            ("verify.handle_verify_circuit", "comparison.values_read_otherwise"),
            (
                "schematic_edit.handle_edit_schematic",
                "verification.comparison.values_read_otherwise",
            ),
        )
        for key, bound in (
            ("", _READ_OTHERWISE),
            ("[].by_file", _READ_OTHERWISE_FILES),
            ("[].by_file[].examples", _READ_OTHERWISE_EXAMPLES),
            ("[].evidence", _READ_OTHERWISE_EVIDENCE),
        )
    },
    **{
        (handler, f"{at}_not_checked"): "one per side of a comparison: at most two"
        for handler, at in (
            ("verify.handle_verify_circuit", "comparison.values_read_otherwise"),
            (
                "schematic_edit.handle_edit_schematic",
                "verification.comparison.values_read_otherwise",
            ),
        )
    },
    **{
        (handler, f"{at}{key}"): "the parts of one deck that share a name without "
        "LTspice's §: one per place the § can stand in that name"
        for handler, at, keys in (
            ("verify.handle_verify_circuit", "comparison.", ("ambiguous", "components_ambiguous")),
            ("verify.handle_verify_circuit", "export.diff_vs_prior.", ("components_ambiguous",)),
            (
                "schematic_edit.handle_edit_schematic",
                "verification.comparison.",
                ("ambiguous", "components_ambiguous"),
            ),
        )
        for list_key in keys
        for key in (
            (f"{list_key}[].reference_refs", f"{list_key}[].candidate_refs")
            if list_key == "ambiguous"
            else (f"{list_key}[].before", f"{list_key}[].after")
        )
    },
    ("inspect_tools.handle_inspect", "results[].data.letter_unknown"): (
        "the parts of one sheet, those whose element letter no Prefix decides"
    ),
    ("verify.handle_verify_circuit", "comparison.not_compared"): _NOT_COMPARED,
    ("verify.handle_verify_circuit", "export.diff_vs_prior.not_compared"): _NOT_COMPARED,
    ("schematic_edit.handle_edit_schematic", "verification.comparison.not_compared"): (
        _NOT_COMPARED
    ),
    **{
        ("schematic_edit.handle_edit_schematic", f"results[].{key}"): (
            "the wires and labels reached from one part's own pins"
        )
        for key in ("removed_wires", "removed_labels", "kept_wires")
    },
    **{
        ("schematic_edit.handle_edit_schematic", f"views.{view}.items[].pins"): (
            "the pins of one part's symbol"
        )
        for view in ("touched", "pin_legend")
    },
    **{
        (handler, path): _UNBOUNDED
        for handler in (
            "analysis.handle_plot_waveform",
            "analyze.handle_analyze_results",
            "experiments.handle_run_experiments",
            "inspect_tools.handle_inspect",
            "inspect_tools.handle_trace_net",
            "jobs.handle_jobs",
            "run_code.handle_run_code",
            "verify.handle_verify_circuit",
        )
        for path in ("observations", "warnings")
        if (handler, path) != ("inspect_tools.handle_trace_net", "observations")
        and (handler, path) != ("run_code.handle_run_code", "observations")
    },
    ("analyze.handle_analyze_results", "results.*.warnings"): _UNBOUNDED,
    ("experiments.handle_run_experiments", "analysis.observations"): _UNBOUNDED,
    ("jobs.handle_jobs", "analysis.observations"): _UNBOUNDED,
    ("inspect_tools.handle_inspect", "results[].data.observations"): _UNBOUNDED,
    # Run diagnostics, failed and non-finite measurements.
    ("experiments.handle_run_experiments", "runs.items[].diagnostics"): _DIAGNOSTICS,
    ("jobs.handle_jobs", "runs.items[].diagnostics"): _DIAGNOSTICS,
    ("jobs.handle_jobs", "items[].diagnostics"): _DIAGNOSTICS,
    ("analyze.handle_analyze_results", "results.*.per_run.items[].value.diagnostics"): (
        _DIAGNOSTICS
    ),
    ("analyze.handle_analyze_results", "results.*.values[].value.diagnostics"): _DIAGNOSTICS,
    (
        "analyze.handle_analyze_results",
        "results.*.per_run.items[].value.failed_measurements",
    ): _MEASUREMENT_NAMES,
    ("analyze.handle_analyze_results", "results.*.values[].value.failed_measurements"): (
        _MEASUREMENT_NAMES
    ),
    ("inspect_tools.handle_inspect", "results[].data.failed_measurements"): _MEASUREMENT_NAMES,
    **{
        (handler, f"{rows}.{field}"): bound
        for handler, rows in (
            ("experiments.handle_run_experiments", "runs.items[]"),
            ("jobs.handle_jobs", "runs.items[]"),
            ("jobs.handle_jobs", "items[]"),
        )
        for field, bound in (
            ("failed_measurements", _MEASUREMENT_NAMES),
            ("failed_measurement_steps.*", _STEP_INDICES),
            ("measurements_not_established.*", _STEP_INDICES),
            ("measurements_not_printed", _MEASUREMENT_NAMES),
        )
    },
    (
        "analyze.handle_analyze_results",
        "results.*.per_run.items[].value.not_established.*.steps",
    ): _STEP_INDICES,
    (
        "analyze.handle_analyze_results",
        "results.*.values[].value.not_established.*.steps",
    ): _STEP_INDICES,
    (
        "analyze.handle_analyze_results",
        "results.*.per_run.items[].value.unreadable.*.steps",
    ): _STEP_INDICES,
    (
        "analyze.handle_analyze_results",
        "results.*.values[].value.unreadable.*.steps",
    ): _STEP_INDICES,
    ("inspect_tools.handle_inspect", "results[].data.measurements[].unreadable.steps"): (
        _STEP_INDICES
    ),
    # Failures.
    ("experiments.handle_run_experiments", "failures"): _CASE_FAILURES,
    ("jobs.handle_jobs", "failures"): _CASE_FAILURES,
    ("experiments.handle_run_experiments", "failures[].case_ids"): _CASE_IDS,
    ("jobs.handle_jobs", "failures[].case_ids"): _CASE_IDS,
    ("analyze.handle_analyze_results", "failures"): (
        "one per code, stage and folded message, capped at analyze._FAILURE_CAP (100) "
        "with a failures_truncated observation naming the rest"
    ),
    ("analyze.handle_analyze_results", "failures[].wheres"): (
        "analyze._FAILURE_WHERE_CAP (10), with count the true number"
    ),
    ("analyze.handle_analyze_results", "signals_available[].signals"): (
        "the traces one raw file holds: the file bounds them, and the list of "
        "sources they sit in is cut"
    ),
    ("analyze.handle_analyze_results", "results.*.reduced"): (
        "one row per field and statistic the recipe asks for; never cut, so a "
        "summary is never missing while its rows are shown"
    ),
    **{
        ("analyze.handle_analyze_results", f"results.*.{rows}[].value.series[].*"): (
            "a signal's samples, at most the recipe's max_points; thinned with the "
            "series that holds them, never cut apart from its axis"
        )
        for rows in ("per_run.items", "values")
    },
    ("inspect_tools.handle_inspect", "results[].entries_not_shown.*.entries"): (
        "not_shown.NAMED (3) entries over every list of the entry, and the whole part "
        "inspect_tools._NOT_SHOWN_BOUND_TOKENS"
    ),
    ("inspect_tools.handle_inspect", "results[].entries_not_shown.*.entries[].kinds"): (
        "not_shown.KINDS_PER_ENTRY (2)"
    ),
    ("inspect_tools.handle_inspect", "results[].data.warnings"): (
        "one per argument of the query that does nothing for its kind"
    ),
    ("inspect_tools.handle_inspect", "results[].data.components[].subcircuit"): (
        "one per .subckt body the card is nested in"
    ),
    ("inspect_tools.handle_inspect", "results[].data.instances[].instance"): (
        "one per level of the instance's path in the deck's hierarchy"
    ),
    ("inspect_tools.handle_inspect", "results[].data.inputs"): (
        "one per file the deck reads: itself, its includes and its libraries"
    ),
    ("inspect_tools.handle_inspect", "results[].data.precedence"): (
        "one per symbol folder searched: the sheet's, each configured one, and the "
        "LTspice build's"
    ),
    ("inspect_tools.handle_inspect", "results[].data.pins_by_rotation.*"): (
        "the pins of one symbol at one of its eight rotations"
    ),
    ("inspect_tools.handle_inspect", "results[].data.diagnostics"): (
        "one per problem the server met at startup: a configured path missing, a "
        "simulator that fell back to another, a detection"
    ),
    ("inspect_tools.handle_inspect", "results[].data.allowed_paths"): (
        "one per folder in [security] allowed_paths"
    ),
    ("analyze.handle_analyze_results", "rows_not_shown.*.rows"): (
        "not_shown.NAMED (3) rows over every recipe, and the whole part "
        "analyze.ROWS_NOT_SHOWN_BOUND_TOKENS"
    ),
    ("analyze.handle_analyze_results", "rows_not_shown.*.rows[].kinds"): (
        "not_shown.KINDS_PER_ENTRY (2)"
    ),
    ("verify.handle_verify_circuit", "failures"): "one per check that failed",
    # What a check looked at, what a write did, and fixed shapes.
    ("verify.handle_verify_circuit", "checks_run"): "one per check verify_circuit has",
    ("verify.handle_verify_circuit", "checks_skipped"): "one per check verify_circuit has",
    ("verify.handle_verify_circuit", "scene.bbox"): "four numbers",
    ("analysis.handle_plot_waveform", "window_used"): "two numbers",
    ("analysis.handle_plot_waveform", "ltspice.panes"): (
        "one per panel the call asks for, at most analysis._MAX_PANELS (8)"
    ),
    ("analysis.handle_plot_waveform", "ltspice.panes[]"): (
        "the signals the call asks for in that panel; no cap"
    ),
    ("analysis.handle_plot_waveform", "ltspice.saved_panes"): _UNBOUNDED,
    ("analysis.handle_plot_waveform", "cases_not_drawn[].run_indices"): (
        "at most _UNMATCHED_NAMED (5), the total in the row's count"
    ),
    ("analysis.handle_plot_waveform", "cases_not_drawn[].case_ids"): (
        "at most _UNMATCHED_NAMED (5), the total in the row's count"
    ),
    ("analysis.handle_plot_waveform", "signals_not_in_cases"): "one per signal drawn",
    ("experiments.handle_run_experiments", "runs.items[].steps.parameters"): _STEP_PARAMETERS,
    ("jobs.handle_jobs", "items[].steps.parameters"): _STEP_PARAMETERS,
    ("jobs.handle_jobs", "runs.items[].steps.parameters"): _STEP_PARAMETERS,
    ("analysis.handle_plot_waveform", "signals_not_in_cases[].case_ids"): (
        "one per case drawn, bounded by the job's cases"
    ),
    ("analysis.handle_plot_waveform", "ltspice.saved_panes[].traces"): _UNBOUNDED,
    ("inspect_tools.handle_inspect", "results"): "one per query in the call, at most 64",
    ("inspect_tools.handle_inspect", "results[].error.supported"): (
        "the values the refused argument accepts"
    ),
    ("jobs.handle_jobs", "files"): "one per file the run wrote beside its results",
    **{
        (handler, path): bound
        for handler in ("experiments.handle_run_experiments", "jobs.handle_jobs")
        for path, bound in (
            (
                "runs_not_shown.runs",
                "receipts.NOT_SHOWN_NAMED (3) runs over every kind, and the whole note "
                "receipts.NOT_SHOWN_BOUND_TOKENS",
            ),
            ("runs_not_shown.runs[].kinds", "receipts.NOT_SHOWN_KINDS_PER_RUN (2)"),
        )
    },
    # What a job's request named, which a standing note's said_before shortens.
    **{
        (handler, path): bound
        for handler in ("experiments.handle_run_experiments", "jobs.handle_jobs")
        for path, bound in (
            ("source", "one per circuit the request names"),
            ("lint", "one per circuit the request names"),
            (
                "circuit_checks.not_checked",
                "one per circuit the request names and reason a check did not run "
                "(circuit_checks.run_checks: at most six)",
            ),
            ("circuit_checks.not_checked[].parts", "one per part of the circuit's sheet"),
            (
                "circuit_checks.not_checked[].subcircuits",
                "one per subcircuit the circuit's deck calls",
            ),
            (
                "circuit_checks.not_checked[].symbols",
                "one per symbol the circuit's sheet places",
            ),
            (
                "circuit_checks.not_checked[].symbols[].parts",
                "one per part of the circuit's sheet",
            ),
            (
                "circuit_checks.findings[].evidence.cases",
                "one per case of the circuit, given only when a finding holds in some",
            ),
            ("artifacts", "one per artifact the job recorded beside its runs"),
            ("simulator_notes", "one per code of job_simulator.NOTE_CODES (3)"),
        )
    },
    ("jobs.handle_jobs", "items[].unreadable_jobs"): (
        "one per job of the circuit whose record could not be read at that read, "
        "usually none; each names a job the reply would otherwise leave out"
    ),
    ("jobs.handle_jobs", "items[].recent_jobs[].simulator_notes"): (
        "one per code of job_simulator.NOTE_CODES (3)"
    ),
    ("jobs.handle_jobs", "not_checked"): (
        "at most four: the digest or the included files not compared, a netlist's "
        "window, a dotted netlist's name, the files left in place"
    ),
    ("jobs.handle_jobs", "left_in_place"): (
        "at most one per file beside a circuit its run goes to (sheet_results.ResultFiles.every)"
    ),
    ("analysis.handle_plot_waveform", "ltspice.not_checked"): (
        "a sheet's placement: at most two, the digest or the included files not "
        "compared, and the files left in place"
    ),
    ("analysis.handle_plot_waveform", "ltspice.left_in_place"): (
        "at most one per file beside a sheet its run goes to (sheet_results.ResultFiles.every)"
    ),
    # A repeated reference's own parts: one per card that carries it, and one
    # per .subckt body it is nested in.
    **{
        (handler, f"{at}repeated_references[].{key}"): bound
        for handler, at in (
            ("inspect_tools.handle_inspect", "results[].data."),
            ("verify.handle_verify_circuit", "comparison."),
            ("schematic_edit.handle_edit_schematic", "verification.comparison."),
        )
        for key, bound in (
            ("lines", "one per card of one scope that carries the reference"),
            ("subcircuit", "one per .subckt body the scope is nested in"),
        )
    },
    # A sheet finding's own parts, in edit_schematic's preexisting view.
    ("schematic_edit.handle_edit_schematic", "views.preexisting.items[].refs"): _UNBOUNDED,
    ("schematic_edit.handle_edit_schematic", "views.preexisting.items[].points"): _UNBOUNDED,
}


#: The analysis attached to a run is an answer of analyze_results, declared
#: by that tool's schema: each list in it is bounded as that tool's is.
_ATTACHED = "analysis.result."
NEVER_BOUNDS.update(
    {
        (handler, _ATTACHED + path): bound
        for handler in ("experiments.handle_run_experiments", "jobs.handle_jobs")
        for (tool, path), bound in list(NEVER_BOUNDS.items())
        if tool == "analyze.handle_analyze_results"
    }
)


def test_every_list_sent_whole_states_its_bound():
    declared = {(name, _unbranched(item.path)) for name, item in _lists() if item.kind == "never"}
    missing = sorted(declared - NEVER_BOUNDS.keys())
    stale = sorted(NEVER_BOUNDS.keys() - declared)
    assert not missing, f"State what bounds each list sent whole: {missing}"
    assert not stale, f"These are no longer lists sent whole: {stale}"


# ---------------------------------------------------------------------------
# 3. Agreement with the heuristic
# ---------------------------------------------------------------------------

#: What the inspect page counters count: the data lists an item pages.
_INSPECT_PAGED = tuple(
    f"results[].data.{key}"
    for key in (
        "docs",
        "sections",
        "designs",
        "only_in_window",
        "only_in_file",
        "plots",
        "signals",
        "table",
        "native_tables",
        "measurements",
    )
)

#: Each place the heuristic finds a cut (an object with a ``truncated`` flag, or
#: a count of what a list left out), with the lists it cuts.
CUT_TODAY: dict[tuple[str, str], tuple[str, ...]] = {
    ("inspect_tools.handle_inspect", "results[].data.designs[]:difference_omitted"): (
        "results[].data.designs[].only_in_window",
        "results[].data.designs[].only_in_file",
    ),
    ("inspect_tools.handle_inspect", "results[].page"): _INSPECT_PAGED,
    ("inspect_tools.handle_inspect", "results[].page.collections.*"): _INSPECT_PAGED,
    ("verify.handle_verify_circuit", "findings_omitted.*:omitted"): ("findings",),
    ("experiments.handle_run_experiments", "runs"): ("runs.items",),
    ("schematic_edit.handle_edit_schematic", "wiring.label_only_pins"): (
        "wiring.label_only_pins.items",
    ),
    ("schematic_edit.handle_edit_schematic", "views.touched"): ("views.touched.items",),
    ("schematic_edit.handle_edit_schematic", "views.pin_legend"): ("views.pin_legend.items",),
    ("schematic_edit.handle_edit_schematic", "views.preexisting"): ("views.preexisting.items",),
    ("analysis.handle_plot_waveform", "<root>:traces_truncated"): ("traces",),
    ("analysis.handle_plot_waveform", "<root>:cases_not_drawn_truncated"): ("cases_not_drawn",),
    # What run_code cuts is its captured output, a string, not a list.
    ("run_code.handle_run_code", "<root>"): (),
    ("analyze.handle_analyze_results", "coverage.missing_cases"): (
        "coverage.missing_cases.items",
    ),
    ("analyze.handle_analyze_results", "results.*.spec.fail_cases"): (
        "results.*.spec.fail_cases.items",
    ),
    ("analyze.handle_analyze_results", "results.*.per_run"): ("results.*.per_run.items",),
    **{
        ("jobs.handle_jobs", f"<oneOf{branch}>.runs"): (f"<oneOf{branch}>.runs.items",)
        for branch in (0, 1, 5)
    },
    **{
        ("jobs.handle_jobs", f"<oneOf{branch}>"): (f"<oneOf{branch}>.items",)
        for branch in (2, 3, 4)
    },
}


def test_the_lists_cut_today_are_named():
    found = {(name, path) for name, schema in _schemas().items() for path, _ in _cut_lists(schema)}
    assert found == CUT_TODAY.keys(), (
        f"Name the lists each cut cuts: new {sorted(found - CUT_TODAY.keys())}, "
        f"gone {sorted(CUT_TODAY.keys() - found)}"
    )


def test_a_list_cut_today_is_declared_cuttable():
    exempt = _made_in_schematic_edit()
    lists = {(name, item.path): item for name, item in _lists()}
    wrong = []
    for (name, _), paths in CUT_TODAY.items():
        for path in paths:
            item = lists.get((name, path))
            if item is None:
                wrong.append(f"{name}: {path} is not a list")
            elif item.kind is None and id(item.schema) in exempt:
                continue
            elif item.kind not in ("items", "rows"):
                # Cut today by a page and its cursor: what a series thinning
                # leaves out could not be read on.
                wrong.append(f"{name}: {path} is paged today and declared {item.kind}")
    assert not wrong, wrong


def test_a_list_sent_whole_carries_no_sign_of_a_cut():
    # A count of what a list left out is named for it (rows_omitted,
    # rows_truncated), or sits in its entries.
    wrong = []
    for name, schema in _schemas().items():
        for item in schema_lists(schema):
            if item.kind != "never":
                continue
            field = item.path.rpartition(".")[2].removesuffix("[]")
            siblings = (item.parent or {}).get("properties", {})
            for sign in (f"{field}_omitted", f"{field}_truncated"):
                if sign in siblings:
                    wrong.append(f"{name}: {item.path} has {sign}")
            entry = item.row.get("properties", {})
            if "truncated" in entry or "omitted" in entry:
                wrong.append(f"{name}: {item.path} entries say they were cut")
    assert not wrong, wrong


# ---------------------------------------------------------------------------
# 4. Only the reply layer knows about reply size
# ---------------------------------------------------------------------------

#: The modules whose code is the reply-size machinery. ``cursor_codec`` also
#: holds the canonical hash, so only its cursor names count. ``presenter`` is
#: the reply layer's own, which ``tools/_base.py`` calls.
_MACHINERY_MODULES = frozenset(
    {"response_budget", "pagination", "cursor_codec", "presenter", "not_shown"}
)
_WHOLLY_MACHINERY = frozenset({"response_budget", "pagination", "presenter"})

#: Names of the machinery: the response budget, the shared page schema, the
#: paginator in ``lib/pin_legend.py``, and the cursor functions of
#: ``lib/result_store.py`` and ``lib/cursor_codec.py``.
_MACHINERY_NAMES = frozenset(
    {
        "ResponseBudget",
        "resolve_response_budget",
        "page_schema",
        "PageCursorError",
        "encode_page_cursor",
        "decode_page_cursor",
        "paginate_view",
        "encode_cursor",
        "decode_cursor",
        "reencode_cursor",
        "cursor_result_set_id",
        "cursor_view",
        "CursorError",
    }
)

#: The attached analysis's page objects, cut as analyze_results cuts them, in
#: a run receipt and in each jobs reply that carries a receipt.
_ATTACHED_BRANCHES = {
    "experiments.handle_run_experiments": ("",),
    "jobs.handle_jobs": ("<oneOf0>.", "<oneOf1>.", "<oneOf5>."),
}
CUT_TODAY.update(
    {
        (handler, f"{branch}{_ATTACHED}{place}"): tuple(
            f"{branch}{_ATTACHED}{path}" for path in paths
        )
        for handler, branches in _ATTACHED_BRANCHES.items()
        for branch in branches
        for (tool, place), paths in list(CUT_TODAY.items())
        if tool == "analyze.handle_analyze_results"
    }
)


#: Names a cursor or a reply budget goes by, as a parameter, an argument, a
#: field read or a variable. Matched whole: ``analysis_budget_s`` and the
#: parser's memory budgets are other things.
_CURSOR_NAMES = frozenset({"cursor", "next_cursor", "view_cursors", "findings_cursor", "budget"})

#: The tool modules of the six operations; ``lib/`` is scanned whole.
_OPERATION_MODULES = (
    "tools/experiments.py",
    "tools/receipts.py",
    "tools/jobs.py",
    "tools/analyze.py",
    "tools/inspect_tools.py",
    "tools/schematic_edit.py",
    "tools/verify.py",
)

#: The machinery itself, which is the reply layer's until it moves there.
_MACHINERY_SCOPES = frozenset(
    {
        *(f"lib/pin_legend.py:{name}" for name in _MACHINERY_NAMES),
        "lib/pin_legend.py:_window",
        *(f"lib/result_store.py:{name}" for name in _MACHINERY_NAMES),
        "lib/result_store.py:_decode_cursor_body",
    }
)


def _mentions(tree: ast.AST) -> dict[str, list[str]]:
    """Each scope of ``tree`` that mentions the reply-size machinery, with
    what it mentions."""
    found: dict[str, list[str]] = {}
    for scope, nodes in scopes(tree):
        said: list[str] = []
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                module = (node.module or "").rsplit(".", 1)[-1]
                if module in _WHOLLY_MACHINERY:
                    said.append(f"import from {module}")
                said.extend(
                    f"import {alias.name}"
                    for alias in node.names
                    if alias.name in _MACHINERY_NAMES | _MACHINERY_MODULES
                )
            elif isinstance(node, ast.Import):
                said.extend(
                    f"import {alias.name}"
                    for alias in node.names
                    if alias.name.rsplit(".", 1)[-1] in _MACHINERY_MODULES
                )
            elif isinstance(node, ast.Name) and node.id in (
                _MACHINERY_NAMES | _WHOLLY_MACHINERY | _CURSOR_NAMES
            ):
                said.append(node.id)
            elif isinstance(node, ast.Attribute) and node.attr in (
                _MACHINERY_NAMES | _CURSOR_NAMES
            ):
                said.append(f".{node.attr}")
            elif isinstance(node, ast.arg) and node.arg in _CURSOR_NAMES:
                said.append(f"parameter {node.arg}")
            elif isinstance(node, ast.keyword) and node.arg in _CURSOR_NAMES:
                said.append(f"{node.arg}=")
        if said:
            found[scope] = sorted(set(said))
    return found


def _scanned() -> dict[str, ast.Module]:
    paths = [
        *sorted((PACKAGE / "lib").rglob("*.py")),
        *(PACKAGE / name for name in _OPERATION_MODULES),
    ]
    return {
        path.relative_to(PACKAGE).as_posix(): parsed(path)
        for path in paths
        if path.stem not in _MACHINERY_MODULES
    }


#: Functions where a name the scan matches means something else.
_OTHER_MEANINGS: dict[str, str] = {
    "lib/parser_capture.py:_copy_file": "budget: the bytes the parser may copy",
    "lib/parser_capture.py:capture_inputs": "budget: the bytes the parser may copy",
    "lib/raw_header.py:_Scanner.line": "budget: the bytes a header line may take",
    "lib/spice_lex_views.py:_runs_without": "cursor: a position in a netlist line",
}


def _sites() -> dict[str, list[str]]:
    sites: dict[str, list[str]] = {}
    for module, tree in _scanned().items():
        for scope, said in _mentions(tree).items():
            site = f"{module}:{scope}"
            if site not in _MACHINERY_SCOPES and site not in _OTHER_MEANINGS:
                sites[site] = said
    return sites


#: Each function that knows about cursors or reply budgets today, with the tool
#: whose move onto the reply layer takes it off this list. The list only
#: shrinks.
REPLY_SIZE_SITES: dict[str, str] = {
    "lib/pin_legend.py:<module>": "edit_schematic",
    "tools/schematic_edit.py:<module>": "edit_schematic",
    "tools/schematic_edit.py:EditSchematicInput": "edit_schematic",
    "tools/schematic_edit.py:_preexisting_block": "edit_schematic",
    "tools/schematic_edit.py:_requested_views": "edit_schematic",
    "tools/schematic_edit.py:_present_edit_views": "edit_schematic",
    "tools/schematic_edit.py:_present_edit_views.page": "edit_schematic",
    "tools/schematic_edit.py:_evaluate_edit_schematic": "edit_schematic",
    "tools/schematic_edit.py:_validate_view_cursors": "edit_schematic",
}


_BUDGET_ARGUMENT = (
    "the budget argument, which now sets the presenter's target; kept until the "
    "next breaking release"
)
_HANDS_BUDGET_ON = (
    "hands the call's budget to the reply layer (tools/_base.present_job_answer); "
    "kept with the argument until the next breaking release"
)
_READS_ON = (
    "the cursor argument, which now takes the presenter's cursor; kept until the "
    "next breaking release"
)
_PAGE_FIELDS = (
    "the page fields of per_run, coverage.missing_cases and spec.fail_cases, which "
    "the cut fills; kept until the next breaking release"
)

#: Each function of a tool already on the presenter that still names a cursor
#: or a budget, with why. Each goes at the next breaking release.
KEPT_UNTIL_BREAKING: dict[str, str] = {
    "tools/experiments.py:<module>": (
        "imports the budget argument's type and resolver; " + _BUDGET_ARGUMENT
    ),
    "tools/experiments.py:AnalysisPerRun": (
        "the attached analysis's per_run cursor, refused at submission; " + _READS_ON
    ),
    "tools/experiments.py:RunExperimentsInput": _BUDGET_ARGUMENT,
    "tools/experiments.py:handle_run_experiments": _HANDS_BUDGET_ON,
    "tools/experiments.py:_dwell_and_respond": _HANDS_BUDGET_ON,
    "tools/experiments.py:_render_static_run_receipt": _HANDS_BUDGET_ON,
    "tools/experiments.py:_error_response": _HANDS_BUDGET_ON,
    "tools/experiments.py:_routing_failure_response": _HANDS_BUDGET_ON,
    "tools/experiments.py:_post_submit_error_response": _HANDS_BUDGET_ON,
    "tools/receipts.py:<module>": (
        "the run rows' record and the shared page schema of the runs block, which "
        "keeps its page fields until the next breaking release"
    ),
    "tools/jobs.py:<module>": (
        "the record cursor of the runs action and the list's stored pages, and the "
        "page schema of its page fields; kept until the next breaking release"
    ),
    "tools/jobs.py:JobsInput": _BUDGET_ARGUMENT,
    "tools/jobs.py:JobsListInput": (
        "the cursor argument, which now takes the presenter's cursor; kept until the "
        "next breaking release"
    ),
    "tools/jobs.py:JobsRunsInput": (
        "the cursor argument, which now takes the record cursor of the job's run "
        "rows; kept until the next breaking release"
    ),
    "tools/jobs.py:_jobs_page_schema": (
        "the page fields of the list, runs and cancel replies; kept until the next "
        "breaking release"
    ),
    "tools/jobs.py:handle_jobs": (
        "opens the runs cursor before any job is read; kept with the argument until "
        "the next breaking release"
    ),
    "tools/jobs.py:_list_page": (
        "hands the list cursor to the presenter's page reader; kept with the argument "
        "until the next breaking release"
    ),
    "tools/jobs.py:_runs_cursor": (
        "hands the runs cursor to the presenter's page reader, which reads where it "
        "reads on in the record; kept with the argument until the next breaking release"
    ),
    "tools/jobs.py:_present_jobs": _HANDS_BUDGET_ON,
    "tools/analyze.py:<module>": (
        "imports the budget argument's type and resolver, the shared page schema of "
        "its page fields and the presenter's types; kept until the next breaking release"
    ),
    "tools/analyze.py:PerRunInclude": _READS_ON,
    "tools/analyze.py:ContinueInput": _READS_ON,
    "tools/analyze.py:AnalyzeResultsInput": _BUDGET_ARGUMENT,
    "tools/analyze.py:_page_of": _PAGE_FIELDS,
    "tools/analyze.py:_read_on": (
        "hands the call's cursor and budget to the presenter's page reader "
        "(tools/_base.py); kept with the arguments until the next breaking release"
    ),
    "tools/analyze.py:handle_analyze_results": (
        "hands the call's budget to the reply layer, and a cursor to _read_on; kept "
        "with the arguments until the next breaking release"
    ),
    "tools/verify.py:VerifyCircuitInput": (
        "the findings_cursor argument, which now takes the presenter's cursor; "
        "kept until the next breaking release"
    ),
    "tools/verify.py:<module>": (
        "imports the presenter's record type, which the page reader may return, and "
        "the source stamps a stored answer keeps; kept until the next breaking release"
    ),
    "tools/verify.py:handle_verify_circuit": (
        "hands findings_cursor to the presenter's page reader (tools/_base.py); "
        "kept with the argument until the next breaking release"
    ),
    "tools/inspect_tools.py:<module>": (
        "imports the budget argument's resolver, the presenter's types and the shared "
        "part on the entries a cut left out, and registers the page reader with its "
        "cursor; kept until the next breaking release"
    ),
    **{
        f"tools/inspect_tools.py:{query}": (
            "the query's cursor argument, which takes the presenter's cursor of its "
            "answer; kept until the next breaking release"
        )
        for query in (
            "SymbolsQuery",
            "NetQuery",
            "ComponentsQuery",
            "HierarchyQuery",
            "ModelQuery",
            "ResultsQuery",
            "ReferenceQuery",
            "SimulatorDocsQuery",
            "OpenInLtspiceQuery",
        )
    },
    "tools/inspect_tools.py:InspectInput": _BUDGET_ARGUMENT,
    "tools/inspect_tools.py:_answer_batch": (
        "reads the call's budget and hands each query's cursor to the presenter's page "
        "reader (tools/_base.py); kept with the arguments until the next breaking release"
    ),
}


#: The page call, the one door that reads a page of any cut reply: its query
#: takes a cut entry's cursor and hands it to the reply layer
#: (``tools/_base.read_any_page``), and ``lib/continuation.page_call`` writes
#: the call. These stay: the page call is how every cut reply is read on.
PAGE_CALL_SITES: dict[str, str] = {
    "lib/continuation.py:page_call": "writes the page call around a cut entry's next",
    "tools/inspect_tools.py:PageQuery": "the page query's cursor, a cut entry's next",
    "tools/inspect_tools.py:_page_of_any_tool": (
        "hands the page query's cursor to the reply layer (tools/_base.read_any_page)"
    ),
}


def test_nothing_waits_for_a_breaking_release():
    # The old ways of reading on are gone: every function that still names a
    # cursor or a budget is either the call's target, the page call or the
    # schematic editor's views.
    assert not KEPT_UNTIL_BREAKING


def test_only_the_reply_layer_knows_about_reply_size():
    sites = _sites()
    allowed = REPLY_SIZE_SITES.keys() | KEPT_UNTIL_BREAKING.keys() | PAGE_CALL_SITES.keys()
    unlisted = {site: said for site, said in sites.items() if site not in allowed}
    assert not unlisted, (
        "An operation returns its whole answer; cutting it, cursors and reply budgets "
        f"are the reply layer's (tools/_base.py): {unlisted}"
    )


def test_each_allowed_site_waits_for_an_operation():
    operations = {
        "run_experiments",
        "jobs",
        "analyze_results",
        "inspect",
        "edit_schematic",
        "verify_circuit",
    }
    assert set(REPLY_SIZE_SITES.values()) <= operations


def test_a_tool_on_the_presenter_waits_for_no_move():
    moved = {"verify_circuit", "run_experiments", "jobs", "analyze_results", "inspect"}
    assert not moved & set(REPLY_SIZE_SITES.values())
    assert not set(KEPT_UNTIL_BREAKING) & set(REPLY_SIZE_SITES)


def test_the_check_returns_its_whole_answer():
    # The evaluation knows no cursor and no budget: what a reply holds of it
    # is the presenter's to decide.
    assert not any(site.startswith("tools/verify.py:evaluate_verify_circuit") for site in _sites())


def test_a_job_answer_is_computed_whole():
    # One function gives a job's complete answer at a moment, every run row
    # in it; it knows no cursor, no budget and no wait.
    whole = (
        "tools/receipts.py:render_receipt_snapshot",
        "tools/receipts.py:snapshot_receipt",
        "tools/receipts.py:project_receipt_runs",
        "tools/receipts.py:render_runs_envelope",
        "tools/jobs.py:evaluate_jobs",
    )
    assert not [site for site in _sites() if site.startswith(whole)]


def test_no_function_that_evaluates_a_recipe_knows_a_cursor_a_page_or_a_budget():
    # One evaluation gives the complete answer; what a reply holds of it, and
    # how the rest is read, is the reply layer's.
    evaluating = tuple(
        f"tools/analyze.py:{name}"
        for name in (
            "evaluate_analysis",
            "_evaluate_unit",
            "_evaluate_item",
            "_assemble",
            "_result_entry",
            "_spec",
            "_group_values",
            "complete_analysis",
            "capture_attached_analysis",
            "render_attached_analysis",
            "for_session",
            "for_api",
        )
    )
    assert not [site for site in _sites() if site.startswith(evaluating)]
    import inspect

    import ltspice_mcp.tools.analyze as analyze

    for name in evaluating:
        function = getattr(analyze, name.rsplit(":", 1)[1])
        taken = set(inspect.signature(function).parameters)
        assert not taken & {"cursor", "budget", "limit", "limits", "page_stop", "rung"}, name


def test_one_builder_names_the_entries_a_reply_left_out():
    # tools/receipts.py and tools/analyze.py both call lib/not_shown.py, and
    # neither counts kinds of fact or bounds the part on its own.

    for module in ("tools/receipts.py", "tools/analyze.py"):
        tree = parsed(PACKAGE / module)
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "not_shown"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "not_shown"
        ]
        assert calls, f"{module} does not call not_shown.not_shown"
        source = (PACKAGE / module).read_text(encoding="utf-8")
        for own in ("NOT_SHOWN_NAMED - len(", "counts[kind] = counts.get(kind, 0) + 1"):
            assert own not in source, f"{module} groups or bounds on its own: {own!r}"


def test_nothing_outside_the_presenter_cuts_a_verify_circuit_list():
    import ltspice_mcp.tools.verify as verify
    from tests._source_scan import modules
    from tests.test_capped_lists import _capping_functions

    for gone in (
        "FINDING_RULE_CAP",
        "FindingsCursor",
        "decode_findings_cursor",
        "findings_digest",
    ):
        assert not hasattr(verify, gone), gone
    capping = [
        name for name in _capping_functions(modules()) if name.startswith("tools/verify.py:")
    ]
    assert not capping, capping


def test_the_allowed_sites_still_need_their_place():
    stale = sorted((set(REPLY_SIZE_SITES) | set(KEPT_UNTIL_BREAKING)) - set(_sites()))
    assert not stale, f"These no longer mention reply size; take them off the list: {stale}"
    found = {
        f"{module}:{scope}" for module, tree in _scanned().items() for scope in _mentions(tree)
    }
    assert not set(_OTHER_MEANINGS) - found


def test_the_scan_catches_a_planted_mention():
    planted = ast.parse(
        "from ltspice_mcp.lib.pagination import page\n"
        "from ltspice_mcp.lib import response_budget\n"
        "from ltspice_mcp.lib.cursor_codec import canonical_hash\n"
        "def measure(rows, cursor=None):\n"
        "    return rows\n"
        "def trim(data):\n"
        "    return response_budget.estimate_tokens(data)\n"
        "def shape():\n"
        "    return page_schema()\n"
        "def read(query):\n"
        "    return query.findings_cursor\n"
        "def call(run):\n"
        "    return run(budget=4000)\n"
        "def other(analysis_budget_s, memory_budget_bytes):\n"
        "    return analysis_budget_s\n"
    )
    found = _mentions(planted)
    assert found == {
        "<module>": ["import from pagination", "import response_budget"],
        "measure": ["parameter cursor"],
        "trim": ["response_budget"],
        "shape": ["page_schema"],
        "read": [".findings_cursor"],
        "call": ["budget="],
    }


# ---------------------------------------------------------------------------
# 5. One writer of the sentence that says how to read the rest
# ---------------------------------------------------------------------------


def test_the_call_is_written_one_way_with_its_python_form():
    assert call_to_continue("jobs", {"action": "runs", "job_id": "j1", "cursor": "c2"}) == (
        'jobs(action="runs", job_id="j1", cursor="c2") '
        '(Python: api.jobs(action="runs", job_id="j1", cursor="c2", raw_page=True))'
    )
    resume = {"continue": {"result_set_id": "rs1", "cursor": Unfilled("next.cursor")}}
    assert mcp_call("analyze_results", resume) == (
        'analyze_results(continue={"result_set_id": "rs1", "cursor": <next.cursor>})'
    )
    assert python_call("analyze_results", resume) == (
        'api.analyze_results(raw_page=True, **{"continue": '
        '{"result_set_id": "rs1", "cursor": <next.cursor>}})'
    )
    queries = {"queries": [{"kind": "net", "cursor": "n1", "strict": True, "limit": None}]}
    assert python_call("inspect", queries) == (
        'api.inspect(queries=[{"kind": "net", "cursor": "n1", "strict": True, '
        '"limit": None}], raw_page=True)'
    )


#: An argument that continues a cut reply, written into a call.
_CONTINUATION_ARGUMENT = re.compile(
    r"(?<![\w.])(?:cursor|continue|findings_cursor|result_set_id)=(?!=)"
)

#: Where a continuation sentence may be written by hand: the writer itself, and
#: the schematic editor, whose reply text is pinned until it moves.
_WRITERS = frozenset({"lib/continuation.py", "tools/schematic_edit.py"})


def _docstrings(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
        ):
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def _hand_written(tree: ast.AST) -> list[str]:
    """Each string in ``tree``, not a docstring, that writes a continuation
    argument into a call."""
    skip = _docstrings(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(
                str(part.value) if isinstance(part, ast.Constant) else "{}" for part in node.values
            )
            for part in node.values:
                skip.add(id(part))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in skip:
                continue
            text = node.value
        else:
            continue
        if _CONTINUATION_ARGUMENT.search(text):
            found.append(f"line {node.lineno}: {text[:80]!r}")
    return found


def test_no_continuation_sentence_is_written_by_hand():
    written = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if name not in _WRITERS and (found := _hand_written(parsed(path))):
            written[name] = found
    assert not written, (
        f"Write the call that reads the rest with lib/continuation.call_to_continue: {written}"
    )


def _continuation_calls() -> Iterator[tuple[str, ast.Call]]:
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        for node in ast.walk(parsed(path)):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "call_to_continue"
            ):
                yield f"{name}:{node.lineno}", node


def test_every_continuation_names_arguments_the_tool_takes():
    # The calls are written at run time, so the referral scan over string
    # literals (tests/test_referrals.py) does not read them: each call site is
    # held to the tool's input model here.
    from tests.test_referrals import _Call, _check_tool_call

    problems: list[str] = []
    sites = list(_continuation_calls())
    # The page call (continuation.page_call), which every cut reply names, and
    # the sentences of the older arguments that still read pages.
    assert len(sites) >= 3
    for where, call in sites:
        tool, arguments = call.args
        if not isinstance(tool, ast.Constant) or not isinstance(tool.value, str):
            problems.append(f"{where}: name the tool as a literal")
            continue
        if isinstance(arguments, ast.Call):
            continue  # Unfilled(...): the caller fills in every argument
        if not isinstance(arguments, ast.Dict) or not all(
            isinstance(key, ast.Constant) for key in arguments.keys
        ):
            problems.append(f"{where}: write the arguments as a dict literal")
            continue
        keywords: dict[str, ast.AST] = {
            str(key.value): value  # type: ignore[union-attr]
            for key, value in zip(arguments.keys, arguments.values, strict=True)
        }
        problems += _check_tool_call(_Call(tool.value, [], keywords), where)
    assert not problems, problems


def test_the_argument_check_catches_a_misspelled_argument():
    from tests.test_referrals import _Call, _check_tool_call

    bad: dict[str, ast.AST] = {"findings_cursors": ast.Constant("c")}
    assert _check_tool_call(_Call("verify_circuit", [], bad), "planted")


def test_the_sentence_scan_catches_a_planted_sentence():
    planted = ast.parse(
        "def hint(job_id, cursor):\n"
        '    """Not this: cursor=c in a docstring."""\n'
        "    a = f\"continue with jobs(action='runs', job_id={job_id!r}, cursor={cursor!r}).\"\n"
        '    b = "call analyze_results with continue={result_set_id, cursor} from next"\n'
        '    c = "the cursor is stale"\n'
        "    return a, b, c\n"
    )
    found = _hand_written(planted)
    assert [line.split(":")[0] for line in found] == ["line 3", "line 4"]
