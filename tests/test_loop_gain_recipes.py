"""Recipes for loop-gain work: one reader of a signal expression (``-``, ``A/B``,
``1/A``) behind every recipe that reads a ratio, ``tone`` of a ratio and at
each run's own frequency, and ``stability`` on a frequency response analysis
checked against the margin LTspice printed for it.

Each answer is read through ``analyze_results`` and through the Python API,
which share the evaluator but not the reply's rendering.
"""

from __future__ import annotations

import ast
import asyncio
import cmath
import math
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest
from pydantic import ValidationError

from ltspice_mcp.lib import trace_names
from ltspice_mcp.lib.decoded_log import _FraMargin
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.log_parser import printed_fra_margins
from ltspice_mcp.lib.recipes import RECIPE_MODELS
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from tests import _ltspice_recorded as rec
from tests import _source_scan
from tests.conftest import SyncApi, make_experiment_job, stage_recorded_fixture
from tests.test_analyze_results import _two_tone_raw

Reader = Callable[[SessionState, dict[str, Any]], Any]


async def _through_tool(state: SessionState, request: dict[str, Any]) -> dict[str, Any]:
    reply = await handle_analyze_results(AnalyzeResultsInput.model_validate(request), state)
    assert reply.structured_content is not None
    return reply.structured_content


async def _through_api(state: SessionState, request: dict[str, Any]) -> dict[str, Any]:
    # SyncApi runs each call on a loop of its own, which cannot nest in this one.
    return await asyncio.to_thread(SyncApi(state).analyze_results, **request)


ROUTES = pytest.mark.parametrize("read", [_through_tool, _through_api], ids=["tool", "api"])


def _rows(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    assert "failures" not in data, data.get("failures")
    return data["results"][key]["values"]


def _write_tran(path: Path, t: np.ndarray, traces: dict[str, np.ndarray]) -> None:
    from spicelib.raw.raw_write import RawWrite, Trace

    writer = RawWrite(plot_name="Transient Analysis")
    writer.add_trace(Trace("time", t, whattype="time"))
    for name, values in traces.items():
        writer.add_trace(Trace(name, values, whattype="voltage"))
    writer.save(path)


def _phasor(value: dict[str, Any]) -> complex:
    """A tone row as the complex amplitude of its sinusoid, referred to sin."""
    return cmath.rect(value["amplitude"], math.radians(value["phase_deg"]))


# ---------------------------------------------------------------------------
# tone at each run's own frequency
# ---------------------------------------------------------------------------

#: Three cases of one job, each injecting its own frequency: (FINJ as the case
#: assigns it, amplitude, phase in degrees).
_CASES = [("1k", 1.0, 30.0), (2500.0, 0.5, -45.0), ("4k", 0.25, 120.0)]


def _injection_job(state: SessionState, work_dir: Path) -> str:
    job = make_experiment_job(state, job_id="exp_finj", count=len(_CASES))
    t = np.linspace(0.0, 4e-3, 40_001)
    for case, (finj, amplitude, phase) in zip(job.cases, _CASES, strict=True):
        frequency = 1e3 * float(str(finj).rstrip("k")) if isinstance(finj, str) else finj
        case.assignments = {"FINJ": finj}
        out = 0.1 + amplitude * np.sin(2 * np.pi * frequency * t + math.radians(phase))
        assert case.raw_file is not None
        _write_tran(case.raw_file, t, {"V(out)": out})
    return job.job_id


@ROUTES
async def test_one_tone_recipe_reads_each_case_at_its_own_frequency(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    """A sweep's cases each inject their own frequency, named by an assignment;
    one recipe reads every case at the frequency that case assigns."""
    job_id = _injection_job(state_no_sim, work_dir)
    data = await read(
        state_no_sim,
        {
            "sources": [{"job_id": job_id}],
            "recipes": [
                {"key": "inj", "metric": "tone", "signal": "V(out)", "frequency_param": "finj"}
            ],
        },
    )
    rows = _rows(data, "inj")
    assert [row["assignments"]["FINJ"] for row in rows] == [finj for finj, _, _ in _CASES]
    for row, (_, amplitude, phase) in zip(rows, _CASES, strict=True):
        assert row["value"]["frequency_hz"] == pytest.approx(
            {"1k": 1e3, "4k": 4e3}.get(row["assignments"]["FINJ"], 2500.0)
        )
        assert row["value"]["amplitude"] == pytest.approx(amplitude, rel=1e-4)
        assert row["value"]["phase_deg"] == pytest.approx(phase, abs=0.01)


@ROUTES
async def test_tone_takes_a_stepped_runs_frequency_from_the_step(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    """In a stepped deck the parameter's value is the step's."""
    raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw), "label": "rc"}],
            "recipes": [
                {"key": "t", "metric": "tone", "signal": "V(out)", "frequency_param": "R"}
            ],
            "step": {"axis": "r", "value": 680},
        },
    )
    (row,) = _rows(data, "t")
    assert row["value"]["frequency_hz"] == 680.0


@ROUTES
async def test_tone_refuses_a_run_that_does_not_give_the_parameter(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(_two_tone_raw(work_dir)), "label": "dut"}],
            "recipes": [
                {"key": "t", "metric": "tone", "signal": "V(out)", "frequency_param": "FINJ"}
            ],
        },
    )
    (failure,) = data["failures"]
    assert "'FINJ'" in failure["message"]
    assert "frequency_hz" in failure["message"]


def test_frequency_param_and_frequency_hz_exclude_each_other():
    from ltspice_mcp.lib.recipes import validate_recipe

    base = {"key": "t", "metric": "tone", "signal": "V(out)"}
    with pytest.raises(ValueError, match="frequency_hz"):
        validate_recipe({**base, "frequency_hz": "1k", "frequency_param": "FINJ"})
    with pytest.raises(ValueError, match="frequency_param"):
        validate_recipe(base)


# ---------------------------------------------------------------------------
# tone of a ratio
# ---------------------------------------------------------------------------

_TONE = {"metric": "tone", "frequency_hz": "1k", "window": {"start": "0.37m"}}


@ROUTES
async def test_tone_of_a_ratio_is_the_quotient_of_the_two_tones(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    raw = _two_tone_raw(work_dir)
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw), "label": "dut"}],
            "recipes": [
                {"key": "out", "signal": "V(out)", **_TONE},
                {"key": "in", "signal": "V(in)", **_TONE},
                {"key": "gain", "signal": "V(out)/V(in)", **_TONE},
                {"key": "inverse", "signal": "-1/V(out)", **_TONE},
            ],
        },
    )
    (out,) = (row["value"] for row in _rows(data, "out"))
    (into,) = (row["value"] for row in _rows(data, "in"))
    (gain,) = (row["value"] for row in _rows(data, "gain"))
    (inverse,) = (row["value"] for row in _rows(data, "inverse"))
    quotient = _phasor(out) / _phasor(into)
    assert _phasor(gain) == pytest.approx(quotient, rel=1e-9)
    assert gain["amplitude"] == pytest.approx(0.5, rel=1e-3)
    assert gain["phase_deg"] == pytest.approx(-60.0, abs=0.03)
    assert (gain["t_start"], gain["t_end"], gain["n_cycles"]) == (
        out["t_start"],
        out["t_end"],
        out["n_cycles"],
    )
    assert _phasor(inverse) == pytest.approx(-1 / _phasor(out), rel=1e-9)


@ROUTES
async def test_tone_of_a_ratio_reports_a_denominator_with_no_such_tone(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    t = np.linspace(0.0, 4e-3, 4001)
    raw = work_dir / "flat.raw"
    _write_tran(raw, t, {"V(out)": np.sin(2 * np.pi * 1e3 * t), "V(dc)": np.full_like(t, 2.0)})
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw), "label": "dut"}],
            "recipes": [
                {"key": "g", "metric": "tone", "signal": "V(out)/V(dc)", "frequency_hz": "1k"}
            ],
        },
    )
    (failure,) = data["failures"]
    assert "singular" in failure["message"]
    assert "V(dc)" in failure["message"]


# ---------------------------------------------------------------------------
# The forms an AC recipe reads
# ---------------------------------------------------------------------------


@ROUTES
async def test_the_reciprocal_of_an_ac_response_is_its_reciprocal(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    raw = stage_recorded_fixture(work_dir, "ltspice_ac_rc")
    point = {"metric": "bode_point", "at_hz": "3k"}
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw), "label": "rc"}],
            "recipes": [
                {"key": "a", "signal": "V(out)", **point},
                {"key": "inv", "signal": "1/V(out)", **point},
                {"key": "neg_inv", "signal": "-1/V(out)", **point},
            ],
            "include": {"fields": ["value"]},
        },
    )
    (a,) = (row["value"]["points"][0] for row in _rows(data, "a"))
    (inv,) = (row["value"]["points"][0] for row in _rows(data, "inv"))
    (neg_inv,) = (row["value"]["points"][0] for row in _rows(data, "neg_inv"))
    assert inv["magnitude_db"] == pytest.approx(-a["magnitude_db"], abs=1e-9)
    assert inv["phase_deg"] == pytest.approx(-a["phase_deg"], abs=1e-9)
    assert neg_inv["magnitude_db"] == pytest.approx(-a["magnitude_db"], abs=1e-9)
    # The same angle as 180 - phase, wrapped into the range the recipe gives.
    turned = math.remainder(neg_inv["phase_deg"] - (180.0 - a["phase_deg"]), 360.0)
    assert turned == pytest.approx(0.0, abs=1e-9)


#: The arguments, beyond its signal, each recipe that reads a signal needs on
#: the recorded RC low-pass (ltspice_ac_rc, 10 Hz to 100 kHz).
_ARGUMENTS: dict[str, dict[str, Any]] = {
    "bode_point": {"at_hz": "3k"},
    "bode_crossing": {"level_db": -3.0},
    "bode_slope": {"from_hz": "10k", "to_hz": "100k"},
    "tone": {"frequency_hz": "1k"},
    "transient_response": {"mode": "step"},
}

#: Every form the reader takes, each spelled a second way that names the same
#: quantity on that run, whose V(in) is exactly 1.
_FORMS = [
    ("-V(out)", "-V(out)/V(in)"),
    ("V(in)/V(out)", "1/V(out)"),
    ("1/V(out)", "V(in)/V(out)"),
    ("-1/V(out)", "-V(in)/V(out)"),
]


def _signal_recipes() -> list[str]:
    return sorted(
        get_args(model.model_fields["metric"].annotation)[0]
        for model in RECIPE_MODELS
        if "signal" in model.model_fields
    )


def _without_signal(entry: dict[str, Any]) -> Any:
    if "failures" in entry:
        return [failure["message"] for failure in entry["failures"]]
    return [
        {key: value for key, value in row["value"].items() if key != "signal"}
        for row in entry["results"]["r"]["values"]
    ]


def _assert_close(first: Any, second: Any, where: Any) -> None:
    if isinstance(first, dict):
        assert isinstance(second, dict) and first.keys() == second.keys(), where
        for key in first:
            _assert_close(first[key], second[key], (*where, key))
    elif isinstance(first, list):
        assert isinstance(second, list) and len(first) == len(second), where
        for index, (one, other) in enumerate(zip(first, second, strict=True)):
            _assert_close(one, other, (*where, index))
    elif isinstance(first, float):
        assert second == pytest.approx(first, rel=1e-9, abs=1e-9), where
    else:
        assert first == second, where


async def test_every_recipe_that_reads_an_ac_signal_reads_every_form(
    state_no_sim: SessionState, work_dir: Path
):
    """Every recipe that answers on an AC sweep and not on a transient reads
    ``-A``, ``A/B``, ``1/A`` and ``-1/A``, each as the same quantity as its
    other spelling; and those recipes are the ones the guide names."""
    raw = stage_recorded_fixture(work_dir, "ltspice_ac_rc")
    tran = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    reads_ac = []
    for metric in _signal_recipes():
        recipe = {"key": "r", "metric": metric, **_ARGUMENTS.get(metric, {})}
        on_ac, on_tran = [
            await _through_tool(
                state_no_sim,
                {"sources": [{"path": str(path)}], "recipes": [{**recipe, "signal": "V(out)"}]},
            )
            for path in (raw, tran)
        ]
        if "failures" in on_ac or "failures" not in on_tran:
            continue
        reads_ac.append(metric)
        for form, other in _FORMS:
            first, second = [
                await _through_tool(
                    state_no_sim,
                    {"sources": [{"path": str(raw)}], "recipes": [{**recipe, "signal": signal}]},
                )
                for signal in (form, other)
            ]
            assert "failures" not in first, (metric, form, first["failures"])
            _assert_close(_without_signal(first), _without_signal(second), (metric, form))
    assert reads_ac == [
        "ac_structure",
        "bode_crossing",
        "bode_filter",
        "bode_point",
        "bode_slope",
        "resonance",
        "return_loss",
        "stability",
    ]


def test_the_reader_reads_each_form_and_refuses_the_rest():
    def parts(signal: str) -> tuple[str | None, str | None, bool] | None:
        expression = trace_names.parse_expression(signal)
        if expression is None:
            return None
        return expression.numerator, expression.denominator, expression.negated

    assert parts("V(out)") is None
    assert parts(" - V(out) ") == ("V(out)", None, True)
    assert parts("V(out)/V(in,0)") == ("V(out)", "V(in,0)", False)
    assert parts("-V(out) / V(in)") == ("V(out)", "V(in)", True)
    assert parts("1/V(out)") == (None, "V(out)", False)
    assert parts("-1/gain_1") == (None, "gain_1", True)
    # A '/' inside parentheses belongs to a name, not to a ratio.
    assert parts("V(a/b)") is None
    assert parts("V(a/b)/V(c)") == ("V(a/b)", "V(c)", False)
    for bad, said in (
        ("-", "names nothing"),
        ("--V(out)", "more than one leading '-'"),
        ("V(a)/V(b)/V(c)", "two operands and one '/'"),
        ("V(out)/", "two operands and one '/'"),
        ("/V(out)", "two operands and one '/'"),
        ("V(a)/-V(b)", "write '-V(a)/V(b)'"),
        ("1/1", "divides by 1"),
    ):
        with pytest.raises(trace_names.MalformedExpression, match=re.escape(said)):
            trace_names.parse_expression(bad)


#: Code that reads a leading ``-`` or a ``/`` in a string, whatever it names.
_OPERATOR_TESTS = re.compile(
    r"""\.(?:startswith|lstrip|removeprefix)\(\s*['"]-['"]"""
    r"""|\.(?:split|partition|rpartition|rsplit)\(\s*['"]/['"]"""
    r"""|['"][-/]['"]\s+(?:not\s+)?in\s"""
    r"""|\[0\]\s*==\s*['"]-['"]""",
)

#: The scopes that read such an operator in something that is not a signal,
#: each with what it reads.
_NOT_A_SIGNAL = {
    "lib/trace_names.py:parse_expression": "the one reader of a signal's operators",
    "lib/chart_style.py:signed": "a formatted number's sign",
    "lib/export_nets.py:named_by_export": "a hierarchical net name's path",
    "lib/log_parser.py:_printed_real": "a number as the log prints it",
    "lib/netlist_graph.py:_anchor_nets.inside": "the instance path of a net inside one",
    "lib/pdk_native.py:_relative_identity": "a relative file path",
    "lib/presenter.py:_segments": "a JSON pointer",
    "lib/recovery_records.py:_strict_fields": "a JSON Schema reference",
    "lib/reply_cuts.py:schema_lists.walk": "a JSON Schema reference",
    "lib/symbol_library.py:spellings": "a symbol's library path",
    "lib/symbol_library.py:_walk": "a symbol's library path, one folder at a time",
    "tools/_schema.py:_referenced_defs": "a JSON Schema reference",
}


def _operator_readers() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for name, tree in _source_scan.modules().items():
        for scope, nodes in _source_scan.scopes(tree):
            for node in nodes:
                if isinstance(node, ast.Call | ast.Compare):
                    text = ast.unparse(node)
                    if _OPERATOR_TESTS.search(text):
                        found.setdefault(f"{name}:{scope}", []).append(text)
    return found


def test_only_the_reader_looks_for_an_operator_in_a_signal():
    """No code but ``trace_names.parse_expression`` tests a string for a leading ``-``
    or splits one at ``/``, except where the string is not a signal: a second
    reader would let one recipe read a form another refuses, or read it
    differently. A scope that reads these in something else is listed with
    what it reads."""
    found = _operator_readers()
    assert sorted(set(found) - set(_NOT_A_SIGNAL)) == []
    assert "lib/trace_names.py:parse_expression" in found, "the scan no longer sees the reader"


# ---------------------------------------------------------------------------
# stability on a frequency response analysis
# ---------------------------------------------------------------------------


def _fra_job(state: SessionState, work_dir: Path, run: str) -> str:
    """A job whose one case ran the recorded frequency response analysis."""
    for suffix in (".raw", ".log", ".fra_1.raw"):
        name = f"{run}{suffix}"
        shutil.copyfile(rec.recorded("ltspice26", f"raw/{name}"), work_dir / name)
    job = make_experiment_job(state, job_id=f"exp_{run}", raw=work_dir / f"{run}.raw")
    job.cases[0].other_raws = ["fra_1"]
    return job.job_id


def _megahertz_fra_job(
    state: SessionState, work_dir: Path, log_edit: tuple[str, str] | None = None
) -> str:
    """A job whose one case ran raw/fra_crossover_mhz, whose log is recorded
    and whose .fra_1.raw is not.

    The results file is DERIVED from raw/fra's: the same loop a thousand times
    slower, so its gains are this one's at a thousandth of the frequencies.
    Its frequencies are multiplied by 1000 and its title names this deck,
    which the check that the log is this run's reads. ``log_edit`` replaces
    one text of the recorded log."""
    name = "fra_crossover_mhz"
    recorded = rec.recorded("ltspice26", "raw/fra.fra_1.raw").read_bytes()
    marker = "Binary:\n".encode("utf-16-le")
    split = recorded.index(marker) + len(marker)
    header = recorded[:split].decode("utf-16-le")
    assert header.count("fra.cir") == 1 and "No. Variables: 3" in header
    points = np.frombuffer(recorded[split:], dtype="<c16").reshape(-1, 3).copy()
    points[:, 0] *= 1000
    derived = header.replace("fra.cir", f"{name}.cir").encode("utf-16-le") + points.tobytes()
    (work_dir / f"{name}.fra_1.raw").write_bytes(derived)
    shutil.copyfile(rec.recorded("ltspice26", f"raw/{name}.raw"), work_dir / f"{name}.raw")
    log = rec.recorded("ltspice26", f"raw/{name}.log").read_bytes().decode("utf-8")
    if log_edit is not None:
        assert log.count(log_edit[0]) == 1
        log = log.replace(*log_edit)
    (work_dir / f"{name}.log").write_bytes(log.encode("utf-8"))
    job = make_experiment_job(state, job_id=f"exp_{name}", raw=work_dir / f"{name}.raw")
    job.cases[0].other_raws = ["fra_1"]
    return job.job_id


async def _stability(
    read: Reader, state: SessionState, source: dict[str, Any], signal: str, **extra: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The recipe's rows, and the observations the reply makes of them."""
    data = await read(
        state,
        {
            "sources": [source],
            "recipes": [{"key": "loop", "metric": "stability", "signal": signal}],
            **extra,
        },
    )
    made = [
        observation
        for observation in data.get("observations", [])
        if observation["code"].startswith("fra_margin")
    ]
    return [row["value"] for row in _rows(data, "loop")], made


@ROUTES
async def test_stability_on_the_form_ltspice_measured_says_nothing_more(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    job_id = _fra_job(state_no_sim, work_dir, "fra")
    source = {"job_id": job_id, "other_raw": "fra_1"}
    (value,), made = await _stability(read, state_no_sim, source, "-gain_1")
    assert value["phase_margin_worst_deg"] == pytest.approx(90.6, abs=0.05)
    assert made == []


@pytest.mark.parametrize("signal", ["gain_1", "1/gain_1", "-1/gain_1"])
@ROUTES
async def test_stability_on_another_form_says_its_margin_is_not_ltspices(
    read: Reader, signal: str, state_no_sim: SessionState, work_dir: Path
):
    """LTspice prints the crossover and phase margin of the loop it measured.
    A form whose margin differs from it beyond the printed digits is not that
    loop, and the reply gives both and names the form that agrees."""
    job_id = _fra_job(state_no_sim, work_dir, "fra")
    source = {"job_id": job_id, "other_raw": "fra_1"}
    (value,), (observation,) = await _stability(read, state_no_sim, source, signal)
    assert observation["code"] == "fra_margin_differs"
    assert observation["kind"] == "reconciliation"
    evidence = observation["evidence"]
    assert evidence["recipe"] == "loop"
    if "rows" in evidence:
        # The Python API names every row it was made of, by its position too.
        assert evidence["rows"] == [
            {"source": "exp_fra", "index": 0, "case_id": "case-0000", "step_index": 0}
        ]
    else:
        # An MCP reply gives the count alone when every row carries it.
        assert (evidence["row_count"], evidence["every_row"]) == (1, True)
    assert evidence["printed"] == {
        "analyzer": "@1",
        "crossover_hz": 15900.0,
        "phase_margin_deg": 90.6,
    }
    assert evidence["found"]["phase_margin_deg"] == value["phase_margin_worst_deg"]
    assert evidence["agreeing_forms"] == ["-gain_1"]
    assert "-gain_1" in observation["detail"]
    assert "90.6" in observation["detail"]


@ROUTES
async def test_stability_agrees_with_a_crossover_printed_in_megahertz(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    """LTspice 26 prints ``F(0dB) = 15.900 Megahertz`` for this loop. The
    results file is derived (:func:`_megahertz_fra_job`)."""
    source = {"job_id": _megahertz_fra_job(state_no_sim, work_dir), "other_raw": "fra_1"}
    (value,), made = await _stability(read, state_no_sim, source, "-gain_1")
    assert value["phase_margin_worst_deg"] == pytest.approx(90.6, abs=0.05)
    assert made == []


@ROUTES
async def test_stability_on_another_form_differs_from_a_crossover_in_megahertz(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    """As for the crossover in kilohertz; the results file is derived
    (:func:`_megahertz_fra_job`)."""
    source = {"job_id": _megahertz_fra_job(state_no_sim, work_dir), "other_raw": "fra_1"}
    _, (observation,) = await _stability(read, state_no_sim, source, "gain_1")
    assert observation["code"] == "fra_margin_differs"
    assert observation["evidence"]["printed"] == {
        "analyzer": "@1",
        "crossover_hz": 15.9e6,
        "phase_margin_deg": 90.6,
    }
    assert observation["evidence"]["agreeing_forms"] == ["-gain_1"]


@pytest.mark.parametrize("unit", ["MHz", "GHz"])
@ROUTES
async def test_stability_quotes_a_margin_printed_in_a_form_no_recording_shows(
    read: Reader, unit: str, state_no_sim: SessionState, work_dir: Path
):
    """No recording shows LTspice print ``MHz`` or ``GHz`` here, so the line is
    not read as one, nor said to be missing: the reply quotes it."""
    job_id = _fra_job(state_no_sim, work_dir, "fra")
    log = work_dir / "fra.log"
    text = log.read_bytes().decode("utf-8")
    assert text.count("15.900 kHz") == 1
    log.write_bytes(text.replace("15.900 kHz", f"15.900 {unit}").encode("utf-8"))
    source = {"job_id": job_id, "other_raw": "fra_1"}
    _, (observation,) = await _stability(read, state_no_sim, source, "-gain_1")
    assert observation["code"] == "fra_margin_not_checked"
    detail = observation["detail"]
    assert f"FRA Instance @1: F(0dB) = 15.900 {unit}, Phase Margin = 90.6 degrees" in detail
    assert "a form no recording shows, so it was not read" in detail
    assert "no finite margin" not in detail


@ROUTES
async def test_a_stepped_fra_run_is_checked_step_by_step(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    job_id = _fra_job(state_no_sim, work_dir, "fra_step")
    source = {"job_id": job_id, "other_raw": "fra_1"}
    right, right_made = await _stability(read, state_no_sim, source, "-gain_1", all_steps=True)
    wrong, wrong_made = await _stability(read, state_no_sim, source, "gain_1", all_steps=True)
    assert (len(right), len(wrong), right_made) == (2, 2, [])
    assert [observation["code"] for observation in wrong_made] == ["fra_margin_differs"] * 2
    assert [observation["evidence"]["rows"][0]["step_index"] for observation in wrong_made] == [
        0,
        1,
    ]
    assert [observation["evidence"]["printed"] for observation in wrong_made] == [
        {"analyzer": "@1", "crossover_hz": 15900.4, "phase_margin_deg": 90.6295},
        {"analyzer": "@1", "crossover_hz": 8007.62, "phase_margin_deg": 90.1991},
    ]


@ROUTES
async def test_stability_on_fra_results_with_no_printed_margin_says_it_did_not_check(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    """Read by its path, the results file has no log beside it to compare with."""
    raw = work_dir / "fra.fra_1.raw"
    shutil.copyfile(rec.recorded("ltspice26", "raw/fra.fra_1.raw"), raw)
    _, (observation,) = await _stability(read, state_no_sim, {"path": str(raw)}, "-gain_1")
    assert observation["code"] == "fra_margin_not_checked"
    assert observation["kind"] == "coverage"
    assert "no log" in observation["detail"]
    assert "-gain_N" in observation["detail"]


@pytest.mark.parametrize("signal", ["gain_1", "-gain_1", "1/gain_1", "-1/gain_1"])
@ROUTES
async def test_stability_on_a_reversed_fra_analyzer_says_ltspice_printed_no_finite_margin(
    read: Reader, signal: str, state_no_sim: SessionState, work_dir: Path
):
    """With the analyzer's nodes swapped (``@1 b a``), LTspice prints the
    crossover and phase margin as inf. The reply said the log printed no
    margin for the analyzer and that the loop gain's form was not
    established; the recording establishes it as ``-1/gain_1``, whose margin
    is the one LTspice printed for raw/fra."""
    job_id = _fra_job(state_no_sim, work_dir, "fra_reversed")
    source = {"job_id": job_id, "other_raw": "fra_1"}
    (value,), (observation,) = await _stability(read, state_no_sim, source, signal)
    assert observation["code"] == "fra_margin_not_checked"
    detail = observation["detail"]
    assert "no finite margin printed for analyzer @1" in detail
    assert "-1/gain_N" in detail
    assert "not established" not in detail
    if signal == "-1/gain_1":
        assert value["phase_margin_worst_deg"] == pytest.approx(90.6, abs=0.05)


async def test_stability_on_an_ac_sweep_compares_with_nothing(
    state_no_sim: SessionState, work_dir: Path
):
    raw = stage_recorded_fixture(work_dir, "ltspice_ac_rc")
    (_,), made = await _stability(_through_tool, state_no_sim, {"path": str(raw)}, "-V(out)")
    assert made == []


@ROUTES
async def test_tone_of_a_ratio_warns_of_a_denominator_with_little_of_the_tone(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    t = np.linspace(0.0, 4e-3, 4001)
    raw = work_dir / "faint.raw"
    faint = 2.0 + 1e-5 * np.sin(2 * np.pi * 1e3 * t)
    _write_tran(raw, t, {"V(out)": np.sin(2 * np.pi * 1e3 * t), "V(dc)": faint})
    data = await read(
        state_no_sim,
        {
            "sources": [{"path": str(raw), "label": "dut"}],
            "recipes": [
                {"key": "g", "metric": "tone", "signal": "V(out)/V(dc)", "frequency_hz": "1k"}
            ],
        },
    )
    (row,) = _rows(data, "g")
    assert row["value"]["amplitude"] == pytest.approx(1e5, rel=1e-3)
    assert any("little of it is at that frequency" in w for w in data["results"]["g"]["warnings"])


def test_the_printed_margins_are_read_with_their_digits(tmp_path: Path):
    """LTspice 26 prints an unstepped run's margin on one line and a stepped
    run's in a table; each is read with the last digit it was printed to."""
    plain = rec.decode_log("ltspice26", "raw/fra", tmp_path / "plain").value("fra_margins")
    stepped = rec.decode_log("ltspice26", "raw/fra_step", tmp_path / "step").value("fra_margins")
    assert plain == [
        {
            "analyzer": "@1",
            "step": 0,
            "crossover_hz": 15900.0,
            "crossover_digit_hz": 1.0,
            "phase_margin_deg": 90.6,
            "phase_margin_digit_deg": pytest.approx(0.1),
        }
    ]
    assert [(m["step"], m["crossover_hz"], m["phase_margin_deg"]) for m in stepped] == [
        (0, 15900.4, 90.6295),
        (1, 8007.62, 90.1991),
    ]
    assert [m["phase_margin_digit_deg"] for m in stepped] == pytest.approx([1e-4, 1e-4])
    assert [m["crossover_digit_hz"] for m in stepped] == pytest.approx([0.1, 0.01])


#: Null numbers, as an entry not read has them.
_NO_NUMBERS = dict.fromkeys(
    ("crossover_hz", "crossover_digit_hz", "phase_margin_deg", "phase_margin_digit_deg")
)


@pytest.mark.parametrize(
    ("log", "crossover", "digit"),
    [
        ("raw/fra_crossover_hz", 15.9, 0.1),
        ("raw/fra_crossover_mhz", 15.9e6, 1000.0),
        ("raw/layout_grid_text_fra_no", 15885.0, 1.0),
    ],
)
def test_each_recorded_unit_of_a_crossover_is_read(
    log: str, crossover: float, digit: float, tmp_path: Path
):
    (margin,) = rec.decode_log("ltspice26", log, tmp_path).value("fra_margins")
    assert margin["crossover_hz"] == pytest.approx(crossover)
    assert margin["crossover_digit_hz"] == pytest.approx(digit)
    assert margin["phase_margin_digit_deg"] == pytest.approx(0.1)


def test_no_recorded_log_holds_a_margin_the_server_does_not_read(tmp_path: Path):
    """Every form LTspice was recorded printing is read, or known to say there
    is no crossover (raw/fra_reversed; step 1 of raw/layout_grid_fra_temp)."""
    unread = []
    printed = 0
    for build in rec.BUILDS:
        for path in sorted((rec.recorded(build, "raw/fra.log").parents[1]).rglob("*.log")):
            margins = printed_fra_margins(read_spice_text(path))
            printed += len(margins)
            unread += [(path.name, entry["unread"]) for entry in margins if "unread" in entry]
    assert printed >= 8
    assert unread == []


def test_a_step_with_no_crossover_is_kept_as_not_finite(tmp_path: Path):
    margins = rec.decode_log("ltspice26", "raw/layout_grid_fra_temp", tmp_path).value(
        "fra_margins"
    )
    assert margins[0] == {"analyzer": "@1", "step": 0, **_NO_NUMBERS, "not_finite": True}
    assert (margins[1]["step"], margins[1]["crossover_hz"]) == (1, 8085.03)


@pytest.mark.parametrize(
    ("log", "line", "edited", "step"),
    [
        # A crossover with an exponent, which no table was recorded with.
        ("raw/fra_step", "1\t90.6295°\t15900.4", "1\t90.6295°\t1.59e+07", 0),
        # One of the two finite and the other not.
        ("raw/fra_step", "2\t90.1991°\t8007.62", "2\t90.1991°\tinf", 1),
        ("raw/fra", "Phase Margin = 90.6 degrees", "Phase Margin = inf degrees", None),
        ("raw/fra", "15.900 kHz", "1.59e+07 Hz", None),
    ],
)
def test_a_margin_in_another_form_is_kept_as_printed(
    log: str, line: str, edited: str, step: int | None, tmp_path: Path
):
    """Through the parser process and its record: the entry has the text and no
    number, and the other step of the table is read as before. A line names no
    step, so its entry has none."""
    whole = read_spice_text(rec.recorded("ltspice26", f"{log}.log"))
    assert whole.count(line) == 1
    path = tmp_path / "edited.log"
    path.write_text(whole.replace(line, edited), encoding="utf-8")
    before = printed_fra_margins(whole)
    after = rec.decode_log_file(path, tmp_path).value("fra_margins")
    printed = next(one.strip() for one in path.read_text("utf-8").splitlines() if edited in one)
    assert after == [
        {"analyzer": "@1", "step": step, **_NO_NUMBERS, "unread": printed}
        if step is None or entry["step"] == step
        else entry
        for entry in before
    ]


@pytest.mark.parametrize(
    ("line", "edited", "quoted"),
    [
        # A row that names no step can be the margin of any of them.
        ("     2\t90.1991°\t8007.62", "  two\t90.1991°\t8007.62", "two\t90.1991°\t8007.62"),
        # A line that names no analyzer can be the margin of any of them.
        (
            "FRA Instance @1: F(0dB) = 15.900 kHz",
            "FRA Instance: F(0dB) = 15.900 kHz",
            "FRA Instance: F(0dB) = 15.900 kHz",
        ),
    ],
    ids=["no_step", "no_analyzer"],
)
async def test_a_text_that_does_not_say_whose_margin_it_is_is_quoted(
    line: str, edited: str, quoted: str, state_no_sim: SessionState, work_dir: Path
):
    run = "fra_step" if "\t" in line else "fra"
    source = {"job_id": _fra_job(state_no_sim, work_dir, run), "other_raw": "fra_1"}
    log = work_dir / f"{run}.log"
    text = log.read_bytes().decode("utf-8")
    assert text.count(line) == 1
    log.write_bytes(text.replace(line, edited).encode("utf-8"))
    extra = {"all_steps": True} if run == "fra_step" else {}
    _, (observation,) = await _stability(_through_tool, state_no_sim, source, "-gain_1", **extra)
    assert observation["code"] == "fra_margin_not_checked"
    assert quoted in observation["detail"]


_LINE = (
    "FRA Instance @1: F(0dB) = 15.900 kHz, Phase Margin = 90.6 degrees, Gain Margin not found "
    "(phase does not cross 0 degrees)."
)
_TABLE = (
    "Measurement: PhaseMargin_1\r\n  step\tPhaseMargin\tat\r\n"
    "     1\t90.6295°\t15900.4\r\n     2\t90.1991°\t8007.62\r\n"
)
_ROW_2 = "2\t90.1991°\t8007.62"


def _to_the_end(text: str) -> str:
    """``text`` as the regular expression that takes the log from there on."""
    return re.escape(text) + r"[\s\S]*"


@pytest.mark.parametrize(
    ("run", "taken", "put", "quoted"),
    [
        ("fra", "FRA Instance", "FRA  Instance", _LINE.replace("FRA I", "FRA  I")),
        ("fra", "FRA Instance", "fra instance", _LINE.replace("FRA I", "fra i")),
        ("fra", "FRA Instance", "  FRA\tInstance", _LINE.replace("FRA I", "FRA\tI")),
        ("fra", _to_the_end(_LINE), "FRA Inst", "FRA Inst"),
        ("fra", _to_the_end("s, Gain Margin"), "", _LINE.partition("s, Gain")[0]),
        ("fra_step", "Measurement: PhaseMargin_1", "Measurement: phasemargin_1", _ROW_2),
        ("fra_step", "Measurement: PhaseMargin_1", "MEASUREMENT :  PhaseMargin_1", _ROW_2),
        ("fra_step", _ROW_2, "2 90.1991° 8007.62", "2 90.1991° 8007.62"),
        # The whole table with blanks for its tabs: its column heading is a
        # text not read too, and the row of the step asked for is quoted.
        ("fra_step", re.escape(_TABLE), _TABLE.replace("\t", " "), "2 90.1991° 8007.62"),
        # Its columns named the other way round: no row is read by the old order.
        ("fra_step", "step\tPhaseMargin\tat", "step\tat\tPhaseMargin", _ROW_2),
        ("fra_step", "PhaseMargin\tat\r\n", "PhaseMargin\tat\r\n\r\n", _ROW_2),
        # Cut before its first row, inside its heading, and inside a number.
        ("fra_step", _to_the_end("     1\t90.6295"), "", "Measurement: PhaseMargin_1"),
        ("fra_step", _to_the_end("Margin_1\r\n  step\tPhaseM"), "", "Measurement: Phase"),
        ("fra_step", _to_the_end("07.62"), "", "2\t90.1991°\t80"),
    ],
)
@ROUTES
async def test_stability_quotes_the_line_of_the_step_asked_for_in_any_unrecorded_form(
    read: Reader,
    run: str,
    taken: str,
    put: str,
    quoted: str,
    state_no_sim: SessionState,
    work_dir: Path,
):
    """A line that is one of the analysis's, in any letter case and spacing or
    cut short, is not read as a recorded one and not said to be missing."""
    source = {"job_id": _fra_job(state_no_sim, work_dir, run), "other_raw": "fra_1"}
    log = work_dir / f"{run}.log"
    text, count = re.subn(taken, lambda _: put, log.read_bytes().decode("utf-8"))
    assert count == 1
    log.write_bytes(text.encode("utf-8"))
    extra = {"all_steps": True} if run == "fra_step" else {}
    _, made = await _stability(read, state_no_sim, source, "-gain_1", **extra)
    assert made[-1]["code"] == "fra_margin_not_checked"
    detail = made[-1]["detail"]
    assert f'its log prints "{quoted}" for analyzer @1, a form no recording shows' in detail
    assert "no finite margin" not in detail


def _own_table(name: str, columns: str = "MAX(V(a))\tFROM\tTO", row: str = "3\t0\t4") -> str:
    """The table LTspice prints for a stepped ``.meas`` of the deck's own."""
    return f"Measurement: {name}\r\n  step\t{columns}\r\n     1\t{row}\r\n     2\t{row}\r\n\r\n"


@pytest.mark.parametrize("before", [True, False], ids=["before", "after"])
@pytest.mark.parametrize(
    "own",
    [
        _own_table("phasemargin_1"),
        _own_table("phasemargin_1", "V(a)\tat", "12.5\t3"),
        _own_table("phasemargin_1", "V(a)=1", "12.5"),
        # Its columns in no recorded form: quoted alone, but not over LTspice's.
        _own_table("phasemargin_1", "V(a)\tnear", "12.5\t3"),
    ],
    ids=["from_to", "at", "value", "unrecorded"],
)
@ROUTES
async def test_ltspices_own_margin_is_the_answer_beside_a_measurement_of_its_name(
    read: Reader, own: str, before: bool, state_no_sim: SessionState, work_dir: Path
):
    """The log is an EDITED COPY of raw/fra_step's: step 0 has no crossover and
    the deck's own table is put beside LTspice's. Whether LTspice prints both
    is not recorded (raw/fra_step_meas_named_margin waits for it)."""
    source = {"job_id": _fra_job(state_no_sim, work_dir, "fra_step"), "other_raw": "fra_1"}
    log = work_dir / "fra_step.log"
    text = log.read_bytes().decode("utf-8")
    table = _TABLE.replace("90.6295°\t15900.4", "inf°\tinf") + "\r\n"
    assert text.count(_TABLE + "\r\n") == 1
    text = text.replace(_TABLE + "\r\n", own + table if before else table + own)
    log.write_bytes(text.encode("utf-8"))
    _, (observation,) = await _stability(read, state_no_sim, source, "-gain_1", all_steps=True)
    assert observation["code"] == "fra_margin_not_checked"
    assert "no finite margin printed for analyzer @1" in observation["detail"]
    assert "its log prints" not in observation["detail"]


@pytest.mark.parametrize("name", ["phasemargin", "phasemargin_1"])
@ROUTES
async def test_a_measurement_named_as_the_margin_is_not_quoted_as_ltspices(
    read: Reader, name: str, state_no_sim: SessionState, work_dir: Path
):
    """The log is an EDITED COPY of raw/fra_step's, with the deck's own table in
    place of LTspice's."""
    source = {"job_id": _fra_job(state_no_sim, work_dir, "fra_step"), "other_raw": "fra_1"}
    log = work_dir / "fra_step.log"
    text = log.read_bytes().decode("utf-8")
    assert text.count(_TABLE + "\r\n") == 1
    log.write_bytes(text.replace(_TABLE + "\r\n", _own_table(name)).encode("utf-8"))
    _, made = await _stability(read, state_no_sim, source, "-gain_1", all_steps=True)
    assert made
    for observation in made:
        assert "its log prints no margin for analyzer @1," in observation["detail"]


def test_every_recorded_measurement_of_a_decks_own_has_no_margin_under_the_margins_name():
    """The tables of the recorded decks, each renamed as LTspice's margin is
    in the lower case it prints a deck's names in."""
    tables = 0
    for build in rec.BUILDS:
        for path in sorted((rec.recorded(build, "raw/fra.log").parents[1]).rglob("*.log")):
            text = read_spice_text(path)
            if "Measurement: PhaseMargin_" in text:
                continue
            renamed, count = re.subn(
                r"(?m)^Measurement: \S+(?=\r?$)", "Measurement: phasemargin_1", text
            )
            if not count:
                continue
            tables += count
            assert printed_fra_margins(renamed) == [], path.name
    assert tables > 300


async def test_no_finite_margin_is_said_only_where_the_log_prints_inf(
    state_no_sim: SessionState, work_dir: Path
):
    """A log that ends before the margins are printed says nothing of them."""
    source = {"job_id": _fra_job(state_no_sim, work_dir, "fra"), "other_raw": "fra_1"}
    log = work_dir / "fra.log"
    log.write_bytes(log.read_bytes().partition(b"FRA Instance")[0])
    _, (observation,) = await _stability(_through_tool, state_no_sim, source, "-gain_1")
    assert "its log prints no margin for analyzer @1," in observation["detail"]
    assert "no finite margin" not in observation["detail"]


@ROUTES
async def test_a_quoted_margin_is_cut_and_says_so(
    read: Reader, state_no_sim: SessionState, work_dir: Path
):
    source = {"job_id": _fra_job(state_no_sim, work_dir, "fra"), "other_raw": "fra_1"}
    log = work_dir / "fra.log"
    log.write_bytes(log.read_bytes().replace(b"kHz", b"k" * 60_000))
    _, (observation,) = await _stability(read, state_no_sim, source, "-gain_1")
    length = len(_LINE) - len("kHz") + 60_000
    assert f"kkk… [cut at 200 of {length} characters]" in observation["detail"]
    assert len(observation["detail"]) < 1000


def test_every_recorded_row_of_a_margin_table_ends_with_a_line_end():
    """So a last row without one can be cut inside a number."""
    rows = []
    for build in rec.BUILDS:
        for path in sorted((rec.recorded(build, "raw/fra.log").parents[1]).rglob("*.log")):
            text = path.read_bytes().decode("utf-8", "replace")
            if "Measurement: PhaseMargin_" in text:
                rows += [one for one in text.splitlines(True) if re.match(r" *\d+\t.*°\t", one)]
    assert len(rows) >= 8
    assert all(row.endswith("\r\n") for row in rows)


@pytest.mark.parametrize("name", ["phase", "phasemax", "fra", "peak"])
def test_a_measurement_of_the_decks_own_is_no_margin(name: str):
    text = f"Measurement: {name}\n  step\tMAX(v(a))\n     1\t12.5\n{name}: MAX(v(a))=1\n"
    assert printed_fra_margins(text) == []


def test_a_table_of_another_measurement_holds_no_margin():
    """The gain margin's table follows the phase margin's; here with no blank
    line between, so its heading alone ends the one before."""
    text = (
        "Measurement: PhaseMargin_1\n  step\tPhaseMargin\tat\n     1\t90.6295°\t15900.4\n"
        "Measurement: GainMargin_1\n     1\t12.5\t15900.4\n"
    )
    assert [entry["crossover_hz"] for entry in printed_fra_margins(text)] == [15900.4]


@pytest.mark.parametrize(
    ("fields", "said"),
    [
        ({"phase_margin_deg": None}, "has every field, or the text not read"),
        ({"unread": "FRA Instance @1"}, "not finite or was not read has no numbers"),
        ({"not_finite": True}, "not finite or was not read has no numbers"),
        ({"step": None}, "names its analyzer and its step"),
        ({**_NO_NUMBERS, "not_finite": True, "unread": "x"}, "not known to be infinite"),
    ],
)
def test_a_margins_record_has_its_numbers_or_the_text_not_read(fields: dict[str, Any], said: str):
    (read,) = printed_fra_margins(
        "FRA Instance @1: F(0dB) = 15.900 kHz, Phase Margin = 90.6 degrees, Gain"
    )
    assert _FraMargin.model_validate(read).model_dump() == read
    with pytest.raises(ValidationError, match=said):
        _FraMargin.model_validate({**read, **fields})


async def test_a_fit_description_stays_in_the_value(state_no_sim: SessionState, work_dir: Path):
    """Only an observation that says whether a row answers what was asked is
    lifted to the reply: ac_structure's description of its fit is not."""
    raw = stage_recorded_fixture(work_dir, "ltspice_ac_rc")
    data = await _through_tool(
        state_no_sim,
        {
            "sources": [{"path": str(raw)}],
            "recipes": [{"key": "s", "metric": "ac_structure", "signal": "V(out)"}],
        },
    )
    assert all(item.get("kind") for item in data.get("observations", []))
    assert not [
        item for item in data.get("observations", []) if item.get("evidence", {}).get("recipe")
    ]
