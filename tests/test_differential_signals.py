"""A node-pair voltage ``V(a,b)`` reads as ``V(a) - V(b)`` on every signal reader.

No simulator writes a ``V(a,b)`` trace, so the shared resolver builds it from
the two node voltages the raw does carry: one raw, one step, one axis. Every
test here runs a recorded raw through a real reader and checks the answer
against the two operand traces read on their own.
"""

from __future__ import annotations

import asyncio
import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.api import ApiCallError, RawResult
from ltspice_mcp.api._primitives import load_raw_result
from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.recipes import RECIPE_MODELS, _discriminant_of
from ltspice_mcp.server import call_tool
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    SyncApi,
    call_tool_params,
    fake_request_context,
    stage_recorded_fixture,
    staged_raw_result,
    tool_text,
)
from tests.test_analyze_results import EXECUTION_CASES, _analyze
from tests.test_plot_waveform import _data_blob, _plot, _read


def _raw(state: SessionState, work_dir: Path, fixture: str) -> RawResult:
    return SyncApi(state).load_raw(stage_recorded_fixture(work_dir, fixture))


def _drop(raw: RawResult, step: int = 0) -> np.ndarray:
    """V(in) - V(out), read as two traces: the oracle for ``V(in,out)``."""
    return raw.trace("V(in)", step=step) - raw.trace("V(out)", step=step)


def _value(data: dict[str, Any], key: str) -> dict[str, Any]:
    assert "failures" not in data
    return data["results"][key]["values"][0]["value"]


def _failure_message(data: dict[str, Any]) -> str:
    # A recipe that failed returns no rows, and a reply leaves out an empty map.
    assert all(not result.get("values") for result in data.get("results", {}).values())
    assert len(data["failures"]) == 1
    return data["failures"][0]["message"]


def _csv_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _nearest(axis: np.ndarray, x: float) -> int:
    return int(np.argmin(np.abs(axis - x)))


# ---------------------------------------------------------------------------
# RawResult.trace — the Python API reads the same resolver
# ---------------------------------------------------------------------------


class TestRawResultTrace:
    def test_differential_is_the_per_step_difference(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = _raw(state_no_sim, work_dir, "ltspice_step_tran")
        assert raw.step_count == 3
        for step in range(raw.step_count):
            plus, minus = raw.trace("V(a)", step=step), raw.trace("V(out)", step=step)
            expected = plus.astype(np.float64) - minus.astype(np.float64)
            got = raw.trace("V(a,out)", step=step)
            assert got.shape == raw.axis(step=step).shape
            np.testing.assert_array_equal(got, expected)
        # Different steps carry different data, so a step mix-up cannot pass.
        assert not np.array_equal(raw.trace("V(a,out)", step=0), raw.trace("V(a,out)", step=2))

    def test_ac_differential_subtracts_complex_values(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = _raw(state_no_sim, work_dir, "ltspice_ac_rc")
        got = raw.trace("V(in,out)")
        assert np.iscomplexobj(got)
        np.testing.assert_array_equal(got, _drop(raw))
        # V(in) - V(out) is the drop across R1; its phase is not V(in)'s phase
        # minus a magnitude, which is what a real-part-only subtraction gives.
        assert np.any(np.abs(np.imag(got)) > 0)

    @pytest.mark.parametrize("spelling", ["V(out,0)", "V(out,gnd)", "v( OUT , GND )"])
    def test_ground_operand_reads_as_the_node_voltage(
        self, state_no_sim: SessionState, work_dir: Path, spelling: str
    ):
        raw = _raw(state_no_sim, work_dir, "ltspice_tran_rc")
        np.testing.assert_array_equal(raw.trace(spelling), raw.trace("V(out)"))

    def test_missing_operand_is_named(self, state_no_sim: SessionState, work_dir: Path):
        raw = _raw(state_no_sim, work_dir, "ltspice_tran_rc")
        with pytest.raises(ApiCallError, match=r"V\(nowhere\)") as refused:
            raw.trace("V(in,nowhere)")
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)
        # The operand that exists is not blamed.
        assert "'V(in)'" not in str(refused.value).split("Available")[0]

    # A .noise raw holds densities and no node voltages, so a pair of nodes it
    # lacks is refused for the same reason as a pair of its density traces.
    @pytest.mark.parametrize("spelling", ["V(onoise,inoise)", "V(a,b)"])
    def test_noise_densities_do_not_subtract(
        self, state_no_sim: SessionState, work_dir: Path, spelling: str
    ):
        raw = _raw(state_no_sim, work_dir, "ltspice_noise_rc")
        with pytest.raises(ApiCallError, match="spectral densit") as refused:
            raw.trace(spelling)
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)


# ---------------------------------------------------------------------------
# analyze_results recipes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestRecipes:
    async def test_value_on_a_transient(self, state_no_sim: SessionState, work_dir: Path):
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_tran_rc")
        axis = raw.axis()
        index = _nearest(axis, 900e-6)

        data = await _analyze(
            state_no_sim,
            path,
            [{"key": "drop", "metric": "value", "expr": "V(in,out)", "at": "900u"}],
        )
        value = _value(data, "drop")
        assert value["signal"] == "V(in,out)"
        assert value["value"] == pytest.approx(float(_drop(raw)[index]), rel=1e-12, abs=1e-15)
        assert value["actual_x"] == pytest.approx(float(axis[index]))
        assert value["unit"] == "V"

    async def test_value_reads_each_step_on_its_own_axis(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_step_tran")
        data = await _analyze(
            state_no_sim,
            path,
            [{"key": "v", "metric": "value", "expr": "V(a,out)", "at": "900u"}],
            all_steps=True,
            include={"per_run": {"limit": 10}},
        )
        assert "failures" not in data
        rows = data["results"]["v"]["per_run"]["items"]
        assert [row["step_index"] for row in rows] == [0, 1, 2]
        for row in rows:
            step = row["step_index"]
            index = _nearest(raw.axis(step=step), 900e-6)
            expected = raw.trace("V(a)", step=step)[index] - raw.trace("V(out)", step=step)[index]
            assert row["value"]["value"] == pytest.approx(float(expected), rel=1e-12, abs=1e-15)

    async def test_value_on_an_ac_run_is_the_complex_difference(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_ac_rc")
        freq = float(raw.axis()[40])
        expected = complex(_drop(raw)[40])

        data = await _analyze(
            state_no_sim,
            path,
            [{"key": "v", "metric": "value", "expr": "V(in,out)", "at": repr(freq)}],
        )
        value = _value(data, "v")
        assert value["magnitude_linear"] == pytest.approx(abs(expected), rel=1e-9)
        assert value["phase_deg"] == pytest.approx(np.angle(expected, deg=True), abs=1e-9)

    async def test_signal_stats(self, state_no_sim: SessionState, work_dir: Path):
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state_no_sim, path, [{"key": "s", "metric": "signal_stats", "signal": "V(in,out)"}]
        )
        stats = _value(data, "s")
        assert stats["max"] == pytest.approx(float(np.max(_drop(raw))))
        assert stats["min"] == pytest.approx(float(np.min(_drop(raw))))

    async def test_ratio_over_a_differential_denominator(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        # Across an RC low-pass, V(out)/V(in,out) = 1/(sRC): an integrator whose
        # phase is -90 degrees everywhere and whose unity-gain frequency is the
        # low-pass corner. A wrong subtraction cannot produce both.
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_ac_rc")
        index = 70  # a decade above the corner, where |H| is far from 0 dB
        freq = float(raw.axis()[index])
        h = complex(raw.trace("V(out)")[index] / _drop(raw)[index])

        data = await _analyze(
            state_no_sim,
            path,
            [
                {"key": "corner", "metric": "bode_filter", "signal": "V(out)"},
                {"key": "loop", "metric": "stability", "signal": "V(out)/V(in,out)"},
                {
                    "key": "point",
                    "metric": "bode_point",
                    "signal": "V(out)/V(in,out)",
                    "at_hz": freq,
                },
            ],
        )
        corner, loop, point = (_value(data, key) for key in ("corner", "loop", "point"))
        assert loop["unity_gain_hz"] == pytest.approx(corner["cutoff_high_hz"], rel=0.02)
        assert loop["phase_margin_worst_deg"] == pytest.approx(90.0, abs=0.5)
        assert point["signal"] == "V(out)/V(in,out)"
        assert 20 * np.log10(abs(h)) < -10
        assert point["magnitude_db"] == pytest.approx(20 * np.log10(abs(h)), abs=1e-6)

    async def test_inline_waveform(self, state_no_sim: SessionState, work_dir: Path):
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state_no_sim, path, [{"key": "w", "metric": "waveform", "signals": ["V(in,out)"]}]
        )
        series = _value(data, "w")["series"][0]
        assert series["signal"] == "V(in,out)"
        np.testing.assert_allclose(series["y"], _drop(raw))

    async def test_csv_waveform(self, state_no_sim: SessionState, work_dir: Path):
        path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state_no_sim,
            path,
            [{"key": "w", "metric": "waveform", "signals": ["V(in,out)"], "format": "csv"}],
        )
        rows = await asyncio.to_thread(_csv_rows, Path(_value(data, "w")["artifact"]["path"]))
        assert rows[0][-1] == "V(in,out)"
        np.testing.assert_allclose([float(row[-1]) for row in rows[1:]], _drop(raw))

    async def test_value_at_a_bias_point(self, state_no_sim: SessionState, work_dir: Path):
        raw = work_dir / "pair_op.raw"
        raw.write_text(
            "Title: * operating point\n"
            "Plotname: Operating Point\nFlags: real\n"
            "No. Variables: 3\nNo. Points: 1\n"
            "Command: Linear Technology Corporation LTspice\nVariables:\n"
            "\t0\tV(inp)\tvoltage\n"
            "\t1\tV(inn)\tvoltage\n"
            "\t2\tI(R1)\tdevice_current\n"
            "Values:\n0\t1.25\n\t1.2497\n\t0.001\n",
            encoding="utf-8",
            newline="\n",
        )
        data = await _analyze(
            state_no_sim,
            raw,
            [
                {"key": "offset", "metric": "value", "expr": "V(inp,inn)"},
                {"key": "inp", "metric": "value", "expr": "V(inp)"},
                {"key": "inn", "metric": "value", "expr": "V(inn)"},
            ],
        )
        value = _value(data, "offset")
        assert value["signal"] == "V(inp,inn)"
        # The raw stores single precision; the pair is exactly the difference of
        # the two node voltages this same recipe reads.
        assert value["value"] == _value(data, "inp")["value"] - _value(data, "inn")["value"]
        assert value["value"] == pytest.approx(3e-4, rel=1e-3)
        assert value["unit"] == "V"

    async def test_missing_operand_fails_naming_it(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        path = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state_no_sim,
            path,
            [{"key": "v", "metric": "value", "expr": "V(nowhere,out)", "at": "900u"}],
        )
        assert "V(nowhere)" in _failure_message(data)


# ---------------------------------------------------------------------------
# plot_waveform
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plot_waveform_draws_the_difference(state_no_sim: SessionState, work_dir: Path):
    path, raw = await staged_raw_result(state_no_sim, work_dir, "ltspice_tran_rc")
    data = await _plot(state_no_sim, path=str(path), signals=["V(in,out)"])
    assert data["signals"] == ["V(in,out)"]
    blob = _data_blob(await asyncio.to_thread(_read, Path(data["path"])))
    (panel,) = blob["panels"]
    assert [s["label"] for s in panel["series"]] == ["V(in,out)"]
    np.testing.assert_allclose(panel["tables"][0][1], _drop(raw))


# ---------------------------------------------------------------------------
# Trace math that is not a node pair points at Python
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
class TestExpressionPointer:
    async def test_analyze_results_names_run_code(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        assert "run_code" in state_no_sim.tool_dispatch
        path = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state_no_sim,
            path,
            [{"key": "v", "metric": "value", "expr": "V(in)-V(out)", "at": "900u"}],
        )
        message = _failure_message(data)
        assert "run_code" in message
        assert "r.trace(" in message
        assert "api.load_raw(" in message
        assert "compute_signal_stats(t, y)" in message

    async def test_names_the_library_when_run_code_is_off(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        state = SessionState.create(replace(state_no_sim.config, run_code=False), available={})
        assert "run_code" not in state.tool_dispatch
        path = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state, path, [{"key": "s", "metric": "signal_stats", "signal": "2*V(out)"}]
        )
        message = _failure_message(data)
        assert "run_code" not in message
        assert "from ltspice_mcp.api import Api" in message
        assert "r.trace(" in message

    async def test_tool_error_names_run_code(self, state_no_sim: SessionState, work_dir: Path):
        path = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        result = await call_tool(
            fake_request_context(state_no_sim),
            call_tool_params(
                "plot_waveform",
                {"path": str(path), "signals": ["abs(V(out))"], "open": False},
            ),
        )
        assert result.is_error
        text = tool_text(result)
        assert "run_code" in text
        assert "r.trace(" in text
        # The generic "check the job" hint would misdirect here.
        assert result.structured_content is not None
        assert 'jobs (action:"status")' not in result.structured_content.get("hint", "")

    async def test_the_route_survives_a_solve_failure_rewrap(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        # A log reporting a failed solve makes the AC metrics re-raise their
        # error with that failure appended; the route must come along.
        path = stage_recorded_fixture(work_dir, "ltspice_ac_rc")
        path.with_suffix(".log").write_text("gmin stepping failed\n", encoding="utf-8")
        data = await _analyze(
            state_no_sim, path, [{"key": "f", "metric": "bode_filter", "signal": "abs(V(out))"}]
        )
        message = _failure_message(data)
        assert "gmin stepping" in message
        assert message.endswith("run_code runs it with api in scope.")

    @pytest.mark.parametrize("name", ["V(in-)", "V(nowhere)", "I(Q1)"])
    async def test_a_plain_missing_trace_gets_no_pointer(
        self, state_no_sim: SessionState, work_dir: Path, name: str
    ):
        # A sign inside the parentheses is part of a node name, not an operator.
        path = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        data = await _analyze(
            state_no_sim, path, [{"key": "v", "metric": "value", "expr": name, "at": "900u"}]
        )
        message = _failure_message(data)
        assert "not found" in message
        assert "run_code" not in message
        assert "r.trace(" not in message


class TestPythonApiReadsTheMessageAsIs:
    """A library caller is already in Python; the tool is not named to it."""

    def test_raw_result_trace(self, state_no_sim: SessionState, work_dir: Path):
        raw = _raw(state_no_sim, work_dir, "ltspice_tran_rc")
        with pytest.raises(ApiCallError, match=r"r\.trace\(") as refused:
            raw.trace("V(in)-V(out)")
        assert refused.value.code == "result_unreadable"
        assert isinstance(refused.value.__cause__, ResultError)
        assert "run_code" not in str(refused.value)

    def test_analyze_results(self, state_no_sim: SessionState, work_dir: Path):
        path = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
        data = SyncApi(state_no_sim).analyze_results(
            sources=[{"path": str(path), "label": "dut"}],
            recipes=[{"key": "v", "metric": "value", "expr": "V(in)-V(out)", "at": "900u"}],
        )
        message = _failure_message(data)
        assert "r.trace(" in message
        assert "run_code" not in message
        assert "from ltspice_mcp.api import Api" not in message


# ---------------------------------------------------------------------------
# Every signal-taking recipe reads through the resolver
# ---------------------------------------------------------------------------

#: The request fields through which a recipe names a signal.
_SIGNAL_FIELDS = {"signal", "signals", "expr", "input", "from", "to"}

#: Each recipe that names a signal, on a raw of the run type it reads: the
#: shared execution cases that name one, plus the forms they do not cover.
SIGNAL_RECIPES = [
    *(case for case in EXECUTION_CASES if _SIGNAL_FIELDS & case[2].keys()),
    (
        "transient_response",
        "ltspice_tran_rc",
        {"signal": "V(out)", "mode": "disturbance", "input": "V(in)"},
    ),
    ("waveform", "ltspice_ac_rc", {"signals": ["V(out)"], "max_points": 25}),
    ("noise_integral", "ltspice_noise_rc", {"signal": "V(onoise)"}),
]


def test_the_sweep_names_every_recipe_that_takes_a_signal():
    # A recipe added with a signal field and left out of the list above would
    # never be shown to read a node pair; this is what notices.
    takes_signal = {
        _discriminant_of(model)
        for model in RECIPE_MODELS
        if _SIGNAL_FIELDS & {info.alias or name for name, info in model.model_fields.items()}
    }
    assert takes_signal == {metric for metric, _, _ in SIGNAL_RECIPES}


def _respell(fields: Any, spellings: dict[str, str]) -> Any:
    if isinstance(fields, str):
        return spellings.get(fields, fields)
    if isinstance(fields, list):
        return [_respell(item, spellings) for item in fields]
    if isinstance(fields, dict):
        return {key: _respell(item, spellings) for key, item in fields.items()}
    return fields


@pytest.mark.asyncio
@pytest.mark.parametrize(("metric", "fixture_name", "fields"), SIGNAL_RECIPES)
async def test_a_ground_operand_answers_exactly_like_the_trace(
    state_no_sim: SessionState, work_dir: Path, metric: str, fixture_name: str, fields: dict
):
    path = stage_recorded_fixture(work_dir, fixture_name)
    grounded = _respell(
        fields, {"V(out)": "V(out,0)", "V(in)": "V(in,gnd)", "V(onoise)": "V(onoise,0)"}
    )
    data = await _analyze(
        state_no_sim,
        path,
        [
            {"key": "trace", "metric": metric, **fields},
            {"key": "pair", "metric": metric, **grounded},
        ],
    )
    # Some metrics echo the signal as it was asked for, and a chart lands at a
    # path of its own; every number agrees.
    echoes = {"signal", "signal_a", "signal_b", "artifact"}
    pair = {k: v for k, v in _value(data, "pair").items() if k not in echoes}
    assert pair == {k: v for k, v in _value(data, "trace").items() if k not in echoes}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metric", "fixture_name", "fields"),
    [case for case in SIGNAL_RECIPES if case[0] != "noise_integral"],
)
async def test_a_node_pair_runs_on_every_signal_recipe(
    state_no_sim: SessionState, work_dir: Path, metric: str, fixture_name: str, fields: dict
):
    path = stage_recorded_fixture(work_dir, fixture_name)
    pair = _respell(fields, {"V(out)": "V(in,out)"})
    data = await _analyze(state_no_sim, path, [{"key": "pair", "metric": metric, **pair}])
    assert "failures" not in data


@pytest.mark.asyncio
async def test_noise_integral_refuses_a_genuine_pair(state_no_sim: SessionState, work_dir: Path):
    path = stage_recorded_fixture(work_dir, "ltspice_noise_rc")
    data = await _analyze(
        state_no_sim, path, [{"key": "n", "metric": "noise_integral", "signal": "V(onoise,R1)"}]
    )
    assert "spectral densities" in _failure_message(data)


# ---------------------------------------------------------------------------
# One node pair, every route
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_one_node_pair_reads_alike_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    """``raw/tran`` (R1 from in to out, C1 from out to ground) as each LTspice
    build wrote it. ``V(in,out)``, the drop across R1, is V(in) - V(out)
    through RawResult.trace, RawResult.compare (one build's run against the
    other's), the value recipe and plot_waveform."""
    paths = {build: rec.stage_run(build, "raw/tran", work_dir / build) for build in rec.BUILDS}
    raws = {
        build: await load_raw_result(
            state=state_no_sim, raw_path=path, job_id=None, run_index=0, case_id=None
        )
        for build, path in paths.items()
    }
    # A pair is subtracted in 64 bits, whichever width its traces are stored in.
    drops = {
        build: raw.trace("V(in)").astype(np.float64) - raw.trace("V(out)").astype(np.float64)
        for build, raw in raws.items()
    }

    for build, raw in raws.items():
        np.testing.assert_array_equal(raw.trace("V(in,out)"), drops[build])

        axis = raw.axis()
        index = _nearest(axis, 900e-6)
        data = await _analyze(
            state_no_sim,
            paths[build],
            [{"key": "drop", "metric": "value", "expr": "V(in,out)", "at": "900u"}],
        )
        value = _value(data, "drop")
        assert (value["signal"], value["actual_x"]) == ("V(in,out)", float(axis[index]))
        assert value["value"] == float(drops[build][index])

        plotted = await _plot(state_no_sim, path=str(paths[build]), signals=["V(in,out)"])
        (trace,) = plotted["traces"]
        assert trace["signal"] == "V(in,out)"
        assert (trace["min"], trace["max"], trace["final"]) == pytest.approx(
            (drops[build].min(), drops[build].max(), drops[build][-1]), rel=1e-12, abs=1e-15
        )

    here, there = rec.BUILDS
    compared = raws[here].compare(raws[there], signals=["V(in,out)"])
    (name,) = compared["signals"]
    entry = compared["signals"][name]
    assert name == "V(in,out)"
    axis, other_axis = raws[here].axis(), raws[there].axis()
    at = int(np.flatnonzero(axis == entry["at"])[0])
    assert entry["value"] == float(drops[here][at])
    assert entry["other"] == pytest.approx(
        float(np.interp(entry["at"], other_axis, drops[there])), rel=1e-9, abs=1e-12
    )
    assert entry["max_abs"] == pytest.approx(abs(entry["value"] - entry["other"]), abs=1e-15)


@pytest.mark.asyncio
async def test_one_node_pair_at_a_bias_point_reads_alike_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    """``raw/op``, a 1k over 4k divider from 5 V, as each build wrote it: the
    drop across R1, ``V(in,out)``, is 1 V through RawResult.value,
    RawResult.compare and the value recipe, which reads a run with no axis off
    its bias point. A plot has no axis to draw it on."""
    paths = {build: rec.stage_run(build, "raw/op", work_dir / build) for build in rec.BUILDS}
    raws = {
        build: await load_raw_result(
            state=state_no_sim, raw_path=path, job_id=None, run_index=0, case_id=None
        )
        for build, path in paths.items()
    }
    for build, raw in raws.items():
        drop = raw.value("V(in)") - raw.value("V(out)")
        assert drop == pytest.approx(1.0, rel=1e-6)
        assert raw.value("V(in,out)") == drop
        data = await _analyze(
            state_no_sim,
            paths[build],
            [{"key": "drop", "metric": "value", "expr": "V(in,out)"}],
        )
        value = _value(data, "drop")
        assert (value["signal"], value["value"], value["unit"]) == ("V(in,out)", drop, "V")

    here, there = rec.BUILDS
    entry = raws[here].compare(raws[there], signals=["V(in,out)"])["signals"]["V(in,out)"]
    assert (entry["at"], entry["value"], entry["other"]) == (
        None,
        raws[here].value("V(in,out)"),
        raws[there].value("V(in,out)"),
    )
