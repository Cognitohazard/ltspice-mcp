"""What the simulator said about a run, on every path that answers it.

Both LTspice builds ignore a model parameter they do not know and finish the
run (``log/unknown_model_param`` in the recordings): LTspice 26 writes
``<deck>(5): Ignoring unknown model parameter.`` once per step, LTspice XVII
writes ``Error on line 5 : .model ...`` and ``* Unrecognized parameter
"bogus" -- ignored``. Both are one condition, ``unknown_model_parameter``, and
the run still counts as produced. The answer is the same from the reader, the
decoded log, the ``summary`` recipe, a run row of ``run_experiments`` and of
``jobs``, and the Python API.

Every recorded log line is a known condition or routine output, so a run's
``unclassified`` count is zero on every recording; a line no rule knows is
counted, never dropped.
"""

from __future__ import annotations

import ast
import asyncio
import inspect
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, ClassVar

import pytest
from spicelib.simulators.ltspice_simulator import LTspice

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import log_conditions, wsl
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.log_parser import (
    classify_failure_code,
    count_op_iterations,
    extract_error_context,
    extract_log_diagnostics,
    parse_step_iterations,
    printed_measurements,
    prints_measurement,
    scan_op_step_log,
)
from ltspice_mcp.lib.services import AnalysisSource, load_logs_sync
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.jobs import JobsInput, handle_jobs
from tests import _ltspice_recorded as rec
from tests import _source_scan
from tests.conftest import FIXTURES_DIR, SyncApi, stand_in_program, terminal_experiment

_SRC = Path(__file__).resolve().parents[1] / "src" / "ltspice_mcp"
_NGSPICE_FIXTURES = (
    FIXTURES_DIR / "ngspice_ac_no_meas.log",
    *sorted((FIXTURES_DIR / "native_log_tables").glob("*.log")),
    *sorted((FIXTURES_DIR / "ngspice_runs").glob("*.log")),
)

# What each build said, as each path reports it: the first occurrence with its
# lines as written, how often, from the log, and the simulator's own word only
# where it wrote one (LTspice 26 writes none).
EXPECTED = {
    "ltspice26": {
        "diagnostics": [
            {
                "code": "unknown_model_parameter",
                "count": 3,
                "first_text": (
                    "C:\\recording\\unknown_model_param.cir(5): Ignoring unknown model "
                    "parameter. This may or may not be a problem.\n"
                    ".model DX D(Is=1e-14 Bogus=3)\n"
                    "                     ^^^^^^^"
                ),
                "channel": "log",
            }
        ]
    },
    "ltspice17": {
        "diagnostics": [
            {
                "code": "unknown_model_parameter",
                "count": 1,
                "first_text": (
                    "Error on line 5 : .model dx d(is=1e-14 bogus=3)\n"
                    '\t* Unrecognized parameter "bogus" -- ignored'
                ),
                "channel": "log",
                "severity": "Error",
            }
        ]
    },
}

# What the summary recipe's ``errors`` hold for the same logs: each condition
# of the run row the simulator wrote an error word on, as the row holds it
# (``log_conditions.said_as``). LTspice 26 writes none on the ignored
# parameter, so its summary has no errors.
SUMMARY_ERRORS = {
    "ltspice26": None,
    "ltspice17": [
        "Error on line 5 : .model dx d(is=1e-14 bogus=3)\n"
        '\t* Unrecognized parameter "bogus" -- ignored'
    ],
}

# The program each build runs as: XVII is known by its stock name, 26 by the
# banner its log opens with.
PROGRAM = {"ltspice26": "LTspice.exe", "ltspice17": "XVIIx64.exe"}
REPORTED = {
    "ltspice26": "LTspice 26.1.1 for Windows",
    "ltspice17": "Linear Technology Corporation LTspice XVII",
}


def _recorded_simulator(
    work_dir: Path, build: str, case: str = "unknown_model_param", exit_code: int = 0
) -> type:
    """A stand-in for ``build`` that writes the files it recorded for
    ``log/<case>`` and exits as it did."""
    recorded = rec.recorded(build, "log")

    class _Recorded(LTspice):
        spice_exe: ClassVar[list[str]] = []

        @classmethod
        def run(
            cls,
            netlist_file,
            cmd_line_switches=None,
            timeout=None,
            stdout=None,
            stderr=None,
            cwd=None,
            exe_log=False,
        ) -> int:
            netlist = Path(netlist_file)
            shutil.copy(recorded / f"{case}.log", netlist.with_suffix(".log"))
            shutil.copy(recorded / f"{case}.raw", netlist.with_suffix(".raw"))
            return exit_code

        @classmethod
        def valid_switch(cls, switch: str, path: str = "") -> list:
            return []

    program = stand_in_program(work_dir / "sim" / PROGRAM[build], build.encode())
    return type("LTspice", (_Recorded,), {"spice_exe": [str(program)]})


def _session(work_dir: Path, simulator: type) -> SessionState:
    config = ServerConfig(working_dir=work_dir, allowed_paths=[work_dir], simulator="ltspice")
    return SessionState.create(config, available={"ltspice": simulator})


def _row_diagnostics(row: dict[str, Any]) -> dict[str, Any]:
    """The diagnostics fields of a run row or a summary, as one value."""
    found: dict[str, Any] = {}
    if "diagnostics" in row:
        found["diagnostics"] = row["diagnostics"]
    if "diagnostics_coverage" in row:
        found["coverage"] = row["diagnostics_coverage"]
    return found


async def _summary(state: SessionState, job_id: str) -> dict[str, Any]:
    result = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [{"job_id": job_id, "label": "run"}],
                "recipes": [{"key": "s", "metric": "summary"}],
                "include": {"per_run": {"limit": 10}, "fields": ["value"]},
            }
        ),
        state,
    )
    data = result.structured_content
    assert data is not None, result.content
    (row,) = data["results"]["s"]["per_run"]["items"]
    return row["value"]


@pytest.mark.asyncio
@pytest.mark.parametrize("build", ["ltspice26", "ltspice17"])
async def test_the_recorded_unknown_model_parameter_on_every_path(
    build: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    # WSL interop is off whatever the host, as for every replayed LTspice.
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    expected = EXPECTED[build]
    recorded_log = rec.recorded(build, "log") / "unknown_model_param.log"
    producer = Producer("ltspice", REPORTED[build], PROGRAM[build])

    # The reader, over the decode the parser worker returns.
    conditions = extract_log_diagnostics(recorded_log)["conditions"]
    assert log_conditions.run_diagnostics(conditions, producer) == expected

    simulator = _recorded_simulator(work_dir, build)
    state = _session(work_dir, simulator)

    # The decoded log, read through the parser process.
    logs = await asyncio.to_thread(
        load_logs_sync,
        AnalysisSource(
            raw=None,
            log=recorded_log,
            netlist=None,
            dialect="ltspice",
            identity=None,
            trusted_job_artifact=True,
        ),
        state,
    )
    assert log_conditions.decoded_run_diagnostics(logs, producer) == expected

    deck = work_dir / "unknown_model_param.cir"
    shutil.copy(rec.INPUTS / "log" / "unknown_model_param.cir", deck)
    reply = await terminal_experiment(
        state,
        {
            "request_id": f"unknown-param-{build}",
            "circuits": [{"path": str(deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    # Both builds finish this run: the parameter is ignored, not refused.
    assert reply["status"] == "completed", reply
    (row,) = reply["runs"]["items"]
    assert row["status"] == "produced"
    assert row["simulator_version"] == REPORTED[build]
    assert _row_diagnostics(row) == expected

    runs = await handle_jobs(
        JobsInput.model_validate({"action": "runs", "job_id": reply["job_id"]}), state
    )
    assert runs.structured_content is not None
    (jobs_row,) = runs.structured_content["runs"]["items"]
    assert _row_diagnostics(jobs_row) == expected

    summary = await _summary(state, reply["job_id"])
    assert _row_diagnostics(summary) == expected
    assert summary.get("errors") == SUMMARY_ERRORS[build]
    assert "warnings" not in summary or not any(
        "unknown model parameter" in warning.lower() for warning in summary["warnings"]
    )

    api = SyncApi(state)
    api_runs = await asyncio.to_thread(api.jobs, action="runs", job_id=reply["job_id"])
    (api_row,) = api_runs["runs"]["items"]
    assert _row_diagnostics(api_row) == expected
    api_summary = await asyncio.to_thread(
        api.analyze_results,
        sources=[{"job_id": reply["job_id"], "label": "run"}],
        recipes=[{"key": "s", "metric": "summary"}],
        include={"per_run": {"limit": 10}, "fields": ["value"]},
    )
    (api_summary_row,) = api_summary["results"]["s"]["per_run"]["items"]
    assert _row_diagnostics(api_summary_row["value"]) == expected


async def _failed_run_on_every_path(build: str, work_dir: Path) -> dict[str, Any]:
    """The recorded transient whose time step collapses part way, run through
    a stand-in of ``build``, as every path reports the failed run."""
    case = "timestep_collapse_mid"
    recorded_log = rec.recorded(build, "log") / f"{case}.log"
    producer = Producer("ltspice", REPORTED[build], PROGRAM[build])
    exit_code = rec.entry(build, f"log/{case}")["exit_code"]
    state = _session(work_dir, _recorded_simulator(work_dir, build, case, exit_code))
    deck = work_dir / f"{case}.cir"
    shutil.copy(rec.INPUTS / "log" / f"{case}.cir", deck)
    reply = await terminal_experiment(
        state,
        {
            "request_id": f"collapse-{build}",
            "circuits": [{"path": str(deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    job_id = reply["job_id"]
    (row,) = reply["runs"]["items"]
    runs = await handle_jobs(JobsInput.model_validate({"action": "runs", "job_id": job_id}), state)
    assert runs.structured_content is not None
    (jobs_row,) = runs.structured_content["runs"]["items"]
    inspected = await handle_inspect(
        InspectInput.model_validate(
            {"queries": [{"kind": "results", "view": "signals", "job_id": job_id}]}
        ),
        state,
    )
    assert inspected.structured_content is not None
    (inspect_result,) = inspected.structured_content["results"]
    api = SyncApi(state)
    api_runs = await asyncio.to_thread(api.jobs, action="runs", job_id=job_id)
    (api_row,) = api_runs["runs"]["items"]
    diagnostics = extract_log_diagnostics(recorded_log)
    return {
        "reader": log_conditions.run_diagnostics(diagnostics["conditions"], producer),
        "failure_code": classify_failure_code(diagnostics["errors"])[0],
        "receipt": reply,
        "rows": [row, jobs_row, api_row],
        "inspect": inspect_result,
    }


def _convergence_entry(found: dict[str, Any]) -> dict[str, Any]:
    (entry,) = [e for e in found.get("diagnostics", ()) if e["code"] == "convergence_failed"]
    return entry


@pytest.mark.asyncio
async def test_a_time_step_that_collapses_part_way_is_the_same_failure_on_both_builds(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """LTspice 26 writes the collapse on a line of its own ("Convergence
    Failure: Time step too small; ..."); XVII writes it after its "Heightened
    Def Con from 5e-006 +++..." progress on the same line ("...+++Fatal Error:
    Analysis:  Time step too small; ..."). Both are one failure: every path
    that reports the run names convergence_failed and carries the error, with
    the same fields, and XVII's severity is its own word for it."""
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    found = {
        build: await _failed_run_on_every_path(build, work_dir / build)
        for build in ("ltspice26", "ltspice17")
    }
    written = {
        "ltspice26": "Convergence Failure:  Time step too small; time = 5e-06, timestep = "
        '1.25e-19: trouble with node "a"',
        "ltspice17": "Fatal Error: Analysis:  Time step too small; time = 5e-006, timestep = "
        '1.25e-019: trouble with node "a"',
    }
    for build, reading in found.items():
        assert reading["failure_code"] == "convergence_failed", build
        entries = [_convergence_entry(reading["reader"])] + [
            _convergence_entry(_row_diagnostics(row)) for row in reading["rows"]
        ]
        for entry in entries:
            assert entry["first_text"] == written[build], (build, entry)
        assert all(entry == entries[0] for entry in entries), (build, entries)
        (failure,) = reading["receipt"]["failures"]
        assert failure["code"] == "convergence_failed", (build, failure)
        assert failure["hint"] == found["ltspice26"]["receipt"]["failures"][0]["hint"]
        assert "(convergence_failed)" in reading["inspect"]["error"]["message"], build
    lt26 = _convergence_entry(found["ltspice26"]["reader"])
    xvii = _convergence_entry(found["ltspice17"]["reader"])
    assert xvii.pop("severity") == "Fatal Error"
    assert set(xvii) == set(lt26)
    assert xvii["count"] == 1


def _recorded_logs(build: str) -> list[Path]:
    return sorted((rec.FIXTURES / build).rglob("*.log"))


def _unclassified(path: Path, rules: str, console: Path | None = None) -> list[dict]:
    channels: dict[str, str] = {"log": read_spice_text(path)}
    if console is not None and console.exists():
        channels["console"] = read_spice_text(console)
    return [
        entry
        for entry in log_conditions.classify(channels, rules)  # type: ignore[arg-type]
        if entry["code"] == log_conditions.UNCLASSIFIED
    ]


_BRACES_ERROR = (
    "XVII follows the line with an Error line that is not an undefined symbol, "
    "so undefined_parameter does not take it, and no rule names what the error says."
)
_SINGULAR_EXPRESSION = (
    "XVII evaluates the expression to an infinity and runs on, and writes no "
    "word for how severe; no rule names a value evaluated to an infinity."
)
_ONE_STEP = (
    "XVII sweeps one point and says so with no word for how severe; no rule "
    "names a sweep cut to one step."
)
_ONE_STEP_THEN_INTERNAL_ERROR = (
    _ONE_STEP + " The run then stops at an internal error, which simulator_error "
    'takes; the two lines after it ("Please report this problem ...") are in no rule.'
)
_LARGE_CAPACITOR_ADVICE = (
    "simulator_warning takes the warning's first line, which names the capacitor "
    "and the resistance LTspice 26 puts across it; the second line, indented, is "
    "advice, and no rule follows a warning to it."
)
_LARGE_CAPACITOR_ADVICE_TEXT = (
    "         To avoid this, define parallel resistance Rpar for this capacitor, "
    "or add '.options gfarad=0' to the circuit."
)
_EMPTY_PIN_CURRENT = (
    "XVII names each subcircuit pin no current can flow through, when it saves "
    "every current; no rule reads the line, which says nothing went wrong."
)

#: The recorded lines no rule of ``log_conditions`` reads, by build and log:
#: each reaches the caller as one ``unclassified`` condition, with its count of
#: blocks and its first block's first line, and the reason no rule takes it.
LINES_NO_RULE_READS: dict[str, dict[str, tuple[int, str, str]]] = {
    "ltspice26": {
        "bench/capacitor_leak.log": (2, _LARGE_CAPACITOR_ADVICE_TEXT, _LARGE_CAPACITOR_ADVICE),
        "bench/capacitor_leak_ac.log": (2, _LARGE_CAPACITOR_ADVICE_TEXT, _LARGE_CAPACITOR_ADVICE),
        "bench/capacitor_leak_tran.log": (
            2,
            _LARGE_CAPACITOR_ADVICE_TEXT,
            _LARGE_CAPACITOR_ADVICE,
        ),
        "bench/loop_break_lfb_cfb.log": (
            1,
            _LARGE_CAPACITOR_ADVICE_TEXT,
            _LARGE_CAPACITOR_ADVICE,
        ),
        "bench/servo_ac_old_values.log": (
            1,
            _LARGE_CAPACITOR_ADVICE_TEXT,
            _LARGE_CAPACITOR_ADVICE,
        ),
        "raw/fra_flist.log": (
            1,
            'Instance @1: Missing parameter "fstart".',
            "LTspice 26 names the analyzer and the parameter it needs with no word for "
            "how severe, and stops; no rule reads the line.",
        ),
        "raw/msub_stored.log": (
            6,
            'Note that there is a sub-circuit with the same name "msub" defined,',
            "deck_error takes the line that names the card; LTspice 26 then writes "
            "four lines of a note before it quotes the card, so the source-and-caret "
            "follow does not reach the card, and no rule reads the note.",
        ),
    },
    "ltspice17": {
        "deck/libname/nested_sub/nested_sub_lib_both.log": (
            4,
            "Ignoring empty pin current: Ix(1:1)",
            _EMPTY_PIN_CURRENT,
        ),
        "deck/libname/nested_sub/nested_sub_lib_inc.log": (
            4,
            "Ignoring empty pin current: Ix(1:1)",
            _EMPTY_PIN_CURRENT,
        ),
        "deck/subckt_twice_inside_body.log": (
            2,
            "Ignoring empty pin current: Ix(2:1)",
            _EMPTY_PIN_CURRENT,
        ),
        "log/cond_grid_line_error_expression.log": (
            1,
            "v(a)+*2",
            "XVII quotes the expression it cannot read on a line of its own; no rule "
            "follows the error to it.",
        ),
        "log/cond_grid_line_error_model_type.log": (
            1,
            'Unknown model type "frobnitz" -- ignored',
            "XVII writes no word for how severe; no rule names a model type it ignores.",
        ),
        "bench/servo_op_regulator.log": (
            3,
            "Ignoring empty pin current: Ix(a:inp)",
            _EMPTY_PIN_CURRENT,
        ),
        "deck/expr_grid_divide_negative_by_zero.log": (
            1,
            'Singular deck expression: "lneg/rzero"=-1.#INF',
            _SINGULAR_EXPRESSION,
        ),
        "deck/expr_grid_divide_positive_by_zero.log": (
            1,
            'Singular deck expression: "lpos/rzero"=1.#INF',
            _SINGULAR_EXPRESSION,
        ),
        "deck/expr_grid_negative_to_a_fraction.log": (
            1,
            'Questionable use of curly braces in "v1 e01 0 {bneg**efrac}"',
            _BRACES_ERROR,
        ),
        "deck/expr_grid_zero_to_a_negative_power.log": (
            1,
            'Singular deck expression: "bzero**eneg"=1.#INF',
            _SINGULAR_EXPRESSION,
        ),
        "deck/number_grid_braces_letter_digits.log": (
            1,
            'Questionable use of curly braces in "v1 n01 0 {1v5}"',
            _BRACES_ERROR,
        ),
        "deck/number_grid_braces_overflow.log": (
            1,
            'Singular deck expression: "1e999"=1.#INF',
            _SINGULAR_EXPRESSION,
        ),
        "deck/number_grid_braces_underscore.log": (
            1,
            'Questionable use of curly braces in "v1 n01 0 {1_000}"',
            _BRACES_ERROR,
        ),
        "deck/pow_neg_base_cube_root.log": (
            1,
            'Questionable use of curly braces in "v1 e01 0 {p1}"',
            _BRACES_ERROR,
        ),
        "deck/pow_neg_base_square_root.log": (
            1,
            'Questionable use of curly braces in "v1 e01 0 {p1}"',
            _BRACES_ERROR,
        ),
        "raw/layout_grid_dc_one.log": (
            1,
            ".dc: Increment so large that there's only one step.",
            _ONE_STEP,
        ),
        "raw/layout_grid_dc_one_model.log": (
            3,
            ".dc: Increment so large that there's only one step.",
            _ONE_STEP_THEN_INTERNAL_ERROR,
        ),
        "raw/layout_grid_dc_one_param.log": (
            3,
            ".dc: Increment so large that there's only one step.",
            _ONE_STEP_THEN_INTERNAL_ERROR,
        ),
        "raw/layout_grid_dc_one_source.log": (
            3,
            ".dc: Increment so large that there's only one step.",
            _ONE_STEP_THEN_INTERNAL_ERROR,
        ),
        "raw/layout_grid_dc_one_temp.log": (
            3,
            ".dc: Increment so large that there's only one step.",
            _ONE_STEP_THEN_INTERNAL_ERROR,
        ),
    },
}


@pytest.mark.parametrize("build", ["ltspice26", "ltspice17"])
def test_every_recorded_ltspice_line_is_a_known_condition_or_routine(build: str):
    """Every line of every recorded log is routine output or a condition a rule
    names, except the lines of :data:`LINES_NO_RULE_READS`, held to exactly the
    ones the recordings show."""
    logs = _recorded_logs(build)
    assert len(logs) > 150, "the recordings were not found"
    leftover = {
        path.relative_to(rec.FIXTURES / build).as_posix(): [
            (entry["count"], entry["first_text"]) for entry in found
        ]
        for path in logs
        if (found := _unclassified(path, build))
    }
    pinned = {
        log: [(count, first_text)]
        for log, (count, first_text, _) in LINES_NO_RULE_READS[build].items()
    }
    assert leftover == pinned


#: Recorded lines a rule now reads, each with the condition every route names:
#: (build, log, code, said_as, a fragment of its first text).
_READ_ON_EVERY_ROUTE = [
    # XVII follows the error with one "Unrecognized parameter" line a parameter.
    (
        "ltspice17",
        "deck/decl_grid_model.log",
        "unknown_model_parameter",
        "error",
        '"vto" -- ignored',
    ),
    # XVII calls a stray .ends a card; LTspice 26 reads it as a deck error too.
    (
        "ltspice17",
        "deck/card_grid_ends_orphan.log",
        "deck_error",
        None,
        'Stray ".ends" card: .ends',
    ),
    ("ltspice17", "deck/card_grid_end_in_subckt.log", "deck_error", None, "card: .ends cgs"),
    ("ltspice26", "deck/card_grid_ends_orphan.log", "deck_error", None, "Expected device"),
    # The source with no value: both builds say what they assumed.
    ("ltspice17", "deck/element_grid_nothing_v.log", "deck_error", None, "assumed 0V @ DC"),
    ("ltspice26", "deck/element_grid_nothing_v.log", "deck_error", None, "assuming 0V @ DC"),
    # A form feed inside a card is no line break: the card stays one line.
    ("ltspice26", "deck/card_grid_form_feed.log", "unknown_instance_parameter", None, "1k\x0cR02"),
    ("ltspice17", "deck/card_grid_form_feed.log", "unknown_instance_parameter", "error", "r02"),
]


@pytest.mark.parametrize(("build", "log", "code", "said", "fragment"), _READ_ON_EVERY_ROUTE)
def test_a_recorded_line_is_the_same_condition_on_every_route(
    build: str, log: str, code: str, said: str | None, fragment: str
):
    """The condition reader, the log decode, the run row and the error or
    warning reading each name the recorded line as one condition, and leave
    nothing of it unclassified."""
    path = rec.FIXTURES / build / log
    text = read_spice_text(path)
    classified = log_conditions.classify({"log": text}, build)
    assert log_conditions.UNCLASSIFIED not in [entry["code"] for entry in classified]
    (condition,) = [entry for entry in classified if entry["code"] == code]
    assert fragment in condition["first_text"]
    decoded = extract_log_diagnostics(path)
    assert [entry for entry in decoded["conditions"][build] if entry["code"] == code] == [
        condition
    ]
    producer = Producer("ltspice", REPORTED[build], PROGRAM[build])
    row = log_conditions.run_diagnostics(decoded["conditions"], producer)
    (entry,) = [e for e in row.get("diagnostics", ()) if e["code"] == code]
    assert entry["first_text"] == condition["first_text"]
    assert log_conditions.said_as(entry) == said


def test_a_form_feed_is_no_line_break():
    """LTspice reads a card through a form feed (recorded: deck/card_grid_form_feed),
    so the log's lines split only at a carriage return, a line feed or both."""
    assert log_conditions.log_lines("R01 n01 0 1k\fR02 n01 0 1k\r\nnext\rlast\n") == [
        "R01 n01 0 1k\fR02 n01 0 1k",
        "next",
        "last",
    ]


@pytest.mark.parametrize(
    ("build", "log"),
    [("ltspice26", "raw/fra_step.log"), ("ltspice17", "log/meas_grid_ac_step_step_outcomes.log")],
)
def test_a_not_finite_table_row_is_measurement_output(build: str, log: str):
    """A stepped table's row whose value is not finite (``infdB``,
    ``(-1.#INFdB,0°)``) is a measurement row to the condition reader, which the
    measurement reader reads as a value or states as not read."""
    text = read_spice_text(rec.FIXTURES / build / log)
    rows = [
        line
        for line in log_conditions.log_lines(text)
        if re.match(r"^\s+\d+\t\S*(?:inf|#IN[FD])", line, re.IGNORECASE)
    ]
    assert rows
    for line in rows:
        assert log_conditions.classify({"log": line}, build) == [], line


@pytest.mark.parametrize("build", ["ltspice26", "ltspice17"])
def test_the_classifier_reads_a_measurement_line_as_the_measurement_reader_does(build: str):
    """A line is a printed measurement when the measurement reader reads one
    from it (log_parser.printed_measurements), and the classifier asks it: on
    every recorded log, a line the reader reads is routine output or a failed
    measurement, never unclassified, and a line it does not read, such as a
    Fourier block's ``N-Period=1``, is not one."""
    read: list[str] = []
    for path in _recorded_logs(build):
        for line in log_conditions.log_lines(read_spice_text(path)):
            if not printed_measurements(line):
                continue
            read.append(line.strip())
            codes = [entry["code"] for entry in log_conditions.classify({"log": line}, build)]
            assert set(codes) <= {"measurement_failed"}, (path.name, line, codes)
    assert len(read) > 50, "no measurement line was read"
    if build == "ltspice17":
        assert "t-fall: v(out)=0.5 AT 6.9672e-005" in read
    fourier = read_spice_text(rec.recorded(build, "log") / "fourier.log")
    periods = [line for line in fourier.splitlines() if line.startswith("N-Period=")]
    assert periods
    for period in periods:
        assert not printed_measurements(period)
        assert not prints_measurement(period)


#: The ngspice fixture lines no rule reads, by log, as in
#: :data:`LINES_NO_RULE_READS`.
NGSPICE_LINES_NO_RULE_READS: dict[str, tuple[int, str, str]] = {
    "tran_killed.log": (
        46,
        "Initial Transient Solution",
        "ngspice prints the operating point a transient starts from, a title, a "
        "header and one line per node and branch; no rule reads that table, so each "
        "of its lines is counted.",
    ),
}


def test_every_ngspice_fixture_line_is_a_known_condition_or_routine():
    leftover = {
        path.name: [(entry["count"], entry["first_text"]) for entry in found]
        for path in _NGSPICE_FIXTURES
        if (found := _unclassified(path, "ngspice", path.with_suffix(".exe.log")))
    }
    assert leftover == {
        log: [(count, first_text)]
        for log, (count, first_text, _) in NGSPICE_LINES_NO_RULE_READS.items()
    }


@pytest.mark.parametrize("build", ["ltspice26", "ltspice17"])
def test_a_line_no_rule_knows_is_counted_once_as_written(build: str):
    text = read_spice_text(rec.recorded(build, "log") / "unknown_model_param.log")
    added = "Something the simulator never said before: 42"
    lines = text.splitlines()
    lines.insert(2, added)
    found = log_conditions.classify({"log": "\n".join(lines)}, build)
    unknown = [entry for entry in found if entry["code"] == log_conditions.UNCLASSIFIED]
    assert unknown == [{"code": "unclassified", "count": 1, "first_text": added, "channel": "log"}]
    # The known condition is still read beside it.
    assert [entry["code"] for entry in found if entry["code"] != "unclassified"] == [
        "unknown_model_parameter"
    ]


def test_log_and_console_lines_keep_their_channel():
    directory = FIXTURES_DIR / "ngspice_runs"
    found = log_conditions.classify(
        {
            "log": read_spice_text(directory / "unknown_model_param.log"),
            "console": "Error: something only the console said\n",
        },
        "ngspice",
    )
    by_code = {entry["code"]: entry for entry in found}
    assert by_code["unknown_model_parameter"]["channel"] == "log"
    assert by_code["simulator_error"] == {
        "code": "simulator_error",
        "count": 1,
        "first_text": "Error: something only the console said",
        "channel": "console",
        "severity": "Error",
        "written": [{"text": "Error: something only the console said", "severity": "Error"}],
    }


def test_the_producer_chooses_the_rules_and_says_when_they_are_not_its_own():
    log = rec.recorded("ltspice26", "log") / "unknown_model_param.log"
    conditions = extract_log_diagnostics(log)["conditions"]
    # A family with no build the server has recordings of is read with every
    # recorded build's wording, and says so.
    unrecorded = log_conditions.run_diagnostics(
        conditions, Producer("ltspice", "LTspice 24.0.12 for Windows", "LTspice.exe")
    )
    assert unrecorded["coverage"] == "build_unrecorded"
    assert [entry["code"] for entry in unrecorded["diagnostics"]] == ["unknown_model_parameter"]
    # No known producer: classified by wording alone, and said.
    unknown = log_conditions.run_diagnostics(conditions, Producer(None, None, None))
    assert unknown["coverage"] == "producer_unknown"
    assert [entry["code"] for entry in unknown["diagnostics"]] == ["unknown_model_parameter"]
    # A simulator with no recordings is read by the line classifier's
    # patterns: what it lists as an error or a warning is counted under
    # simulator_error or simulator_warning, every other line as unclassified.
    xyce = log_conditions.run_diagnostics(conditions, Producer("xyce", None, None))
    assert xyce["coverage"] == "unverified"
    by_code = {entry["code"]: entry for entry in xyce["diagnostics"]}
    assert set(by_code) == {"simulator_error", "unclassified"}
    assert by_code["simulator_error"]["first_text"].endswith("^^^^"), by_code
    said = log_conditions.classify(
        {"log": "Xyce run\nError: no such model\nWarning: a note\ntime step too small\n"},
        "unverified",
    )
    assert [(c["code"], c.get("severity"), c["count"]) for c in said] == [
        ("unclassified", None, 1),
        ("simulator_error", "Error", 2),
        ("simulator_warning", "Warning", 1),
    ]
    # A log that was not read says so.
    assert log_conditions.run_diagnostics(None, Producer("ltspice", None, None)) == {
        "coverage": "log_unread"
    }


def test_a_run_with_nothing_to_report_carries_no_field():
    clean = rec.recorded("ltspice26", "raw") / "op.log"
    conditions = extract_log_diagnostics(clean)["conditions"]
    producer = Producer("ltspice", "LTspice 26.1.1 for Windows", "LTspice.exe")
    assert log_conditions.run_diagnostics(conditions, producer) == {}


def test_a_record_written_before_classification_says_its_log_was_not_classified(
    work_dir: Path,
):
    from ltspice_mcp.lib.experiment_types import ExperimentCase
    from ltspice_mcp.tools.receipts import runs_page

    def case(**fields: Any) -> ExperimentCase:
        return ExperimentCase(
            case_id="c",
            run_index=0,
            circuit="dut",
            circuit_path=work_dir / "dut.cir",
            staged_deck=work_dir / "dut.cir",
            deck_sha256="0" * 64,
            **fields,
        )

    old = case(status="produced", submitted_at=_now())
    unread = case(status="failed", submitted_at=_now(), log_diagnostics={"coverage": "log_unread"})
    clean = case(status="produced", submitted_at=_now(), log_diagnostics={})
    queued = case()
    rows = runs_page([old, unread, clean, queued])["items"]
    assert [_row_diagnostics(row) for row in rows] == [
        {"coverage": "not_classified"},
        {"coverage": "log_unread"},
        {},
        {},
    ]


def _now():
    from ltspice_mcp.lib import now

    return now()


def test_the_design_sentence_holds_for_every_reply_it_names():
    """``docs/design/mcp_surface.md``, "Simulator diagnostics", says the
    simulator's diagnostics are on the replies of ``run_experiments`` and
    ``jobs`` and on the ``summary`` recipe; each of those declares them."""
    from ltspice_mcp.tools.analyze import _ATTRIBUTED_VALUE_SCHEMA
    from ltspice_mcp.tools.receipts import RUN_RECORD_SCHEMA

    summary_schema = _ATTRIBUTED_VALUE_SCHEMA["properties"]["value"]

    surface = (_SRC.parents[1] / "docs" / "design" / "mcp_surface.md").read_text(encoding="utf-8")
    section = surface.split("**Simulator diagnostics.**", 1)[1].split("\n\n**", 1)[0]
    for name in ("run_experiments", "jobs", "summary", "diagnostics", "unclassified"):
        assert name in section, name
    for schema in (RUN_RECORD_SCHEMA, summary_schema):
        assert {"diagnostics", "diagnostics_coverage"} <= set(schema["properties"])
        item = schema["properties"]["diagnostics"]["items"]
        assert set(item["required"]) == {"code", "count", "first_text", "channel"}
        assert set(schema["properties"]["diagnostics_coverage"]["enum"]) == set(
            log_conditions.COVERAGE
        )


def test_the_producer_is_required_and_never_assumed():
    """The readers take the producer with no default, and no caller writes one
    that stands for LTspice."""
    for reader in (log_conditions.run_diagnostics, log_conditions.decoded_run_diagnostics):
        parameter = inspect.signature(reader).parameters["producer"]
        assert parameter.default is inspect.Parameter.empty, reader.__name__
    assumed = re.compile(r"Producer\(\s*(?:family\s*=\s*)?[\"']ltspice")
    offenders = [
        str(path.relative_to(_SRC))
        for path in _SRC.rglob("*.py")
        if assumed.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def _ngspice_version() -> str | None:
    program = shutil.which("ngspice")
    if program is None:
        return None
    done = subprocess.run([program, "-v"], capture_output=True, text=True, timeout=60, check=False)
    return next((line.strip("* ") for line in done.stdout.splitlines() if "ngspice-" in line), "")


@pytest.mark.asyncio
async def test_ngspice_names_the_same_condition_live(work_dir: Path):
    """ngspice ignores the parameter too and finishes. The recording's deck
    has a ``.step``, which ngspice does not run, so the live deck leaves it out."""
    version = _ngspice_version()
    if version is None:
        pytest.skip("ngspice is not on PATH")
    print(f"ngspice that ran: {version}")
    deck = work_dir / "unknown_model_param.cir"
    shutil.copy(FIXTURES_DIR / "ngspice_runs" / "unknown_model_param.cir", deck)
    config = ServerConfig(working_dir=work_dir, allowed_paths=[work_dir], simulator="ngspice")
    state = SessionState.create(config, available=detect_simulators(config))
    reply = await terminal_experiment(
        state,
        {
            "request_id": "unknown-param-ngspice",
            "circuits": [{"path": str(deck), "id": "dut"}],
            "execution": {"wait_s": 60},
            "lint": "off",
        },
    )
    assert reply["status"] == "completed", reply
    (row,) = reply["runs"]["items"]
    assert row["status"] == "produced"
    assert "diagnostics_coverage" not in row, row
    by_code = {entry["code"]: entry for entry in row["diagnostics"]}
    entry = by_code.pop("unknown_model_parameter")
    assert entry["severity"] == "Warning"
    assert entry["channel"] == "log"
    assert entry["first_text"].startswith("Warning: Model issue on line 5 :")
    assert "unrecognized parameter (bogus) - ignored" in entry["first_text"]
    # A build the fixtures do not record may say more than they show; its
    # lines are counted, not dropped, and printed here so a new wording is
    # seen and recorded (the fixture tests above hold every recorded line).
    if "unclassified" in by_code:
        print(f"unclassified in {version}: {by_code['unclassified']}")


def test_one_code_on_both_channels_is_one_entry_per_channel():
    found = log_conditions.classify(
        {"log": "Error: said in the log\n", "console": "Error: said on the console\n"},
        "ngspice",
    )
    assert [(entry["code"], entry["channel"], entry["count"]) for entry in found] == [
        ("simulator_error", "log", 1),
        ("simulator_error", "console", 1),
    ]


def test_a_case_that_has_not_ended_or_never_ran_says_nothing(work_dir: Path):
    """A retried case keeps no earlier attempt's answer on its row while it runs,
    and a case whose submission failed ran no simulator to say anything."""
    from ltspice_mcp.lib.experiment_types import ExperimentCase
    from ltspice_mcp.tools.receipts import runs_page

    stale = {"diagnostics": EXPECTED["ltspice26"]["diagnostics"]}

    def case(**fields: Any) -> ExperimentCase:
        return ExperimentCase(
            case_id="c",
            run_index=0,
            circuit="dut",
            circuit_path=work_dir / "dut.cir",
            staged_deck=work_dir / "dut.cir",
            deck_sha256="0" * 64,
            **fields,
        )

    rows = runs_page(
        [
            case(status="running", submitted_at=_now(), log_diagnostics=stale),
            case(status="queued", log_diagnostics=stale),
            case(status="failed", submitted_at=_now(), failure_code="submission_failed"),
        ]
    )["items"]
    assert [_row_diagnostics(row) for row in rows] == [{}, {}, {}]


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", [None, "ltspice"])
async def test_a_bare_paths_summary_reads_the_producer_its_files_name(
    dialect: str | None, work_dir: Path, state_no_sim: SessionState
):
    """A raw read by path has no case: the summary takes the simulator from the
    caller or the raw's header, and the build from the log's banner, so a
    recorded LTspice 26 run reads as its run row would."""
    for suffix in (".raw", ".log"):
        shutil.copy(
            rec.recorded("ltspice26", "log") / f"unknown_model_param{suffix}",
            work_dir / f"unknown_model_param{suffix}",
        )
    source: dict[str, Any] = {"path": str(work_dir / "unknown_model_param.raw"), "label": "p"}
    if dialect is not None:
        source["dialect"] = dialect
    result = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [source],
                "recipes": [{"key": "s", "metric": "summary"}],
                "include": {"per_run": {"limit": 10}, "fields": ["value"]},
            }
        ),
        state_no_sim,
    )
    data = result.structured_content
    assert data is not None, result.content
    (row,) = data["results"]["s"]["per_run"]["items"]
    assert _row_diagnostics(row["value"]) == EXPECTED["ltspice26"]


def test_a_result_set_stored_before_runs_named_their_producer_reads_as_a_bare_path():
    from ltspice_mcp.tools.analyze import _stored_producer

    assert _stored_producer(None) is None
    assert _stored_producer({"family": "ltspice"}) is None
    assert _stored_producer({"family": 3, "build": None, "program": None}) is None
    assert _stored_producer({"family": "ngspice", "build": None, "program": None}) == Producer(
        "ngspice", None, None
    )


def test_only_xvii_of_the_builds_before_24_reads_with_xviis_rules():
    assert log_conditions.rules_for(Producer("ltspice", None, "C:/LTC/XVIIx64.exe")) == (
        "ltspice17",
        None,
    )
    assert log_conditions.rules_for(Producer("ltspice", None, "C:/LTC/scad3.exe")) == (
        "ltspice",
        "build_unrecorded",
    )
    # A folder named for XVII does not make 17.1 the build the rules were recorded from.
    assert log_conditions.rules_for(
        Producer("ltspice", "LTspice 17.1.8 for Windows", "C:/LTspiceXVII/LTspice.exe")
    ) == ("ltspice", "build_unrecorded")
    assert log_conditions.rules_for(
        Producer("ltspice", "Linear Technology Corporation LTspice XVII", "LTspice.exe")
    ) == ("ltspice17", None)
    # The same reading of a build's name as every other answer about XVII.
    assert log_conditions.rules_for(Producer("ltspice", "LTSPICE  XVII", None)) == (
        "ltspice17",
        None,
    )


@pytest.mark.asyncio
async def test_a_produced_runs_log_is_read_once_it_lands_and_without_its_raw(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The read happens after the run's time limit stopped counting, not inside
    the completion the limit waits on, and copies only the log and console: a
    raw past the parser's input limit would refuse a read that captured it."""
    from ltspice_mcp.lib import services

    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    reads: list[AnalysisSource] = []
    real = services.load_logs_sync

    def recording(source: AnalysisSource, state: SessionState, **kwargs: Any):
        reads.append(source)
        return real(source, state, **kwargs)

    monkeypatch.setattr(services, "load_logs_sync", recording)
    state = _session(work_dir, _recorded_simulator(work_dir, "ltspice26"))
    deck = work_dir / "unknown_model_param.cir"
    shutil.copy(rec.INPUTS / "log" / "unknown_model_param.cir", deck)
    reply = await terminal_experiment(
        state,
        {
            "request_id": "read-once",
            "circuits": [{"path": str(deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    (row,) = reply["runs"]["items"]
    assert row["status"] == "produced"
    assert _row_diagnostics(row) == EXPECTED["ltspice26"]
    (read,) = [source for source in reads if source.log == Path(row["log"])]
    assert read.raw is None


@pytest.mark.asyncio
async def test_the_replaying_stand_in_leaves_the_log_read_to_the_runner(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The stand-in most run tests replay recordings through returns what the
    real completion returns for a run that produced, no log facts, so the read
    those tests cover is the runner's own: once, without the raw."""
    from ltspice_mcp.lib import services
    from tests.conftest import FakeSim, replaying_simulator

    reads: list[AnalysisSource] = []
    real = services.load_logs_sync

    def recording(source: AnalysisSource, state: SessionState, **kwargs: Any):
        reads.append(source)
        return real(source, state, **kwargs)

    monkeypatch.setattr(services, "load_logs_sync", recording)
    recorded = rec.recorded("ltspice26", "log")
    replaying_simulator(
        monkeypatch, recorded / "unknown_model_param.raw", recorded / "unknown_model_param.log"
    )
    state = SessionState.create(config, available={"ltspice": type("LTspice", (FakeSim,), {})})
    deck = work_dir / "unknown_model_param.cir"
    shutil.copy(rec.INPUTS / "log" / "unknown_model_param.cir", deck)
    reply = await terminal_experiment(
        state,
        {
            "request_id": "replayed",
            "circuits": [{"path": str(deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    (row,) = reply["runs"]["items"]
    assert _row_diagnostics(row) == EXPECTED["ltspice26"]
    (read,) = [source for source in reads if source.log == Path(row["log"])]
    assert read.raw is None


def test_a_form_feed_is_no_line_break_in_the_console_capture(tmp_path: Path):
    """The lines folded in from a run's console capture (``.exe.log``) break
    where the log's own lines do, so a card LTspice read through a form feed
    is one line whichever file it came from."""
    text = read_spice_text(rec.FIXTURES / "ltspice26" / "deck" / "card_grid_form_feed.log")
    in_log = tmp_path / "in_log.log"
    in_log.write_text(text, encoding="utf-8")
    in_capture = tmp_path / "in_capture.log"
    in_capture.write_text("", encoding="utf-8")
    in_capture.with_suffix(".exe.log").write_text(text, encoding="utf-8")
    from_log = extract_log_diagnostics(in_log)
    from_capture = extract_log_diagnostics(in_capture)
    assert from_log["errors"]
    assert from_capture["errors"] == from_log["errors"]
    assert from_capture["warnings"] == from_log["warnings"]


def test_every_log_reader_breaks_a_recorded_form_feed_card_where_the_log_does(tmp_path: Path):
    """The step, bias-point and excerpt readers of a log take its lines from
    ``log_conditions.log_lines``, as the condition readers do, so the card
    LTspice 26 read through a form feed (recorded: deck/card_grid_form_feed)
    is one line to each of them, and none of them splits a log with
    ``str.splitlines``. The recorded log holds no step or bias-point line, so
    the step and bias-point readers' answers here are those of any reading;
    the source scan below is what holds them to ``log_lines``."""
    log = tmp_path / "card_grid_form_feed.log"
    shutil.copyfile(rec.FIXTURES / "ltspice26" / "deck" / "card_grid_form_feed.log", log)
    text = read_spice_text(log)
    lines = log_conditions.log_lines(text)
    card = "R01 n01 0 1k\x0cR02 n01 0 1k"
    assert card in lines
    assert card in extract_error_context(log).split("\n")
    assert parse_step_iterations(text=text) == []
    assert count_op_iterations(text=text) == 0
    assert scan_op_step_log(text=text) == ([], 0)
    for module in ("lib/log_parser.py", "lib/log_decode.py"):
        calls = [
            node.lineno
            for node in ast.walk(_source_scan.parsed(_source_scan.PACKAGE / module))
            if isinstance(node, ast.Attribute) and node.attr == "splitlines"
        ]
        assert calls == [], f"{module} splits a log with str.splitlines at lines {calls}"
