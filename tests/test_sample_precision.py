"""An analysis gives the same numbers whether a result stores its samples in
32 bits, as LTspice stores a transient trace, or in 64, as ngspice does.

numpy computes on a 32-bit array in 32 bits and rounds the Python numbers it is
combined with, so a ripple on a large level loses its digits unless the samples
are widened first (``signal_analysis.widened``).
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
import pytest

from ltspice_mcp import api
from ltspice_mcp.lib import guide, metrics
from ltspice_mcp.lib.ac_analysis import integrate_noise
from ltspice_mcp.lib.signal_analysis import compute_signal_stats, window_and_clean
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import SyncApi, dispatched, ngspice_binary_raw, read_on, staged_raw_result

_T = np.linspace(0.0, 10e-3, 10_001)
_SINE = 1e-3 * np.sin(2 * np.pi * 1e3 * _T)
#: The spread of a 1 mV sine over whole periods.
_SINE_STD = 1e-3 / np.sqrt(2)

#: The rise of a sine from its trough to its crest, in seconds.
_RISE = (0.75e-3, 1.25e-3)
#: A small signal on a large level, with a level it crosses both ways (away
#: from the middle, so the threshold is no stored sample) and a span that holds
#: one rising edge.
_SIGNALS: dict[str, tuple[np.ndarray, float, tuple[float, float]]] = {
    "sine on 12 V": (12 + _SINE, 12.0003, _RISE),
    "sine on 48 V": (48 + _SINE, 48.0003, _RISE),
    "sine on 400 V": (400 + _SINE, 400.0003, _RISE),
    # A mean that no 32-bit number is near, unlike a whole number of volts.
    "sine on 400.01 V": (400.01 + _SINE, 400.0103, _RISE),
    "sine on -12 V": (-12 + _SINE, -11.9997, _RISE),
    "sine on a ramp": (5 + 1e-3 * _T / _T[-1] + _SINE, 5.0006, _RISE),
    # The output falls 20 mV in 100 us and recovers by 5 ms.
    "load step": (
        np.interp(_T, [0, 2e-3, 2.1e-3, 5e-3, 10e-3], [5, 5, 4.98, 5, 5]),
        4.9931,
        (2.1e-3, 10e-3),
    ),
}


def _numbers(answer: Any, at: str = "") -> dict[str, Any]:
    """Every number of an answer, by its place."""
    if isinstance(answer, dict):
        return {k: v for key, x in answer.items() for k, v in _numbers(x, f"{at}.{key}").items()}
    if isinstance(answer, (list, tuple)):
        return {k: v for i, x in enumerate(answer) for k, v in _numbers(x, f"{at}[{i}]").items()}
    if isinstance(answer, (int, float)) and not isinstance(answer, bool):
        return {at: answer}
    return {}


def _assert_same_numbers(from_32: Any, from_64: Any) -> None:
    single, double = _numbers(from_32), _numbers(from_64)
    assert double, "the answer holds no number to compare"
    assert single == pytest.approx(double, rel=1e-6, abs=0.0)


# --- the functions a script calls ------------------------------------------

#: What a function answers for ``(samples, level, span of the rising edge)``.
_Call = Callable[[np.ndarray, float, slice], Any]


def _over(span: tuple[float, float]) -> slice:
    return slice(*np.searchsorted(_T, span))


#: Each function the guide gives to scripts for a transient trace.
_FUNCTIONS: dict[str, _Call] = {
    "window_and_clean": lambda y, _level, _rise: compute_signal_stats(
        *window_and_clean(_T, y, 1e-3, None)[:2]
    ),
    "compute_signal_stats": lambda y, _level, _rise: api.compute_signal_stats(_T, y),
    "time_weighted_quantiles": lambda y, _level, _rise: api.time_weighted_quantiles(
        _T, y, [0.01, 0.5, 0.99]
    ),
    "analyze_edge": lambda y, _level, rise: api.analyze_edge(_T[rise], y[rise]),
    "analyze_pulse_response": lambda y, _level, rise: api.analyze_pulse_response(
        _T[rise], y[rise]
    ),
    "analyze_disturbance_response": lambda y, _level, _rise: api.analyze_disturbance_response(
        _T, y, event_time=2e-3
    ),
    "analyze_timing_between": lambda y, level, _rise: api.analyze_timing_between(
        _T, y, y, threshold_a=level, threshold_b=level, direction_b="falling"
    ),
    "analyze_periodic": lambda y, level, _rise: api.analyze_periodic(_T, y, threshold=level),
    "analyze_thd": lambda y, _level, _rise: api.analyze_thd(_T, y, fundamental=1e3),
    "analyze_tone": lambda y, _level, _rise: api.analyze_tone(_T, y, 1e3),
}


def test_every_transient_function_the_guide_gives_to_scripts_is_compared():
    text = guide.read("python")
    listed = text[text.index("- Transient: ") : text.index("- AC: ")].split("Over the table")[0]
    names = set(re.findall(r"`(\w+)`", listed))
    # It reads a table of measurement values, which are 64-bit numbers.
    assert names - {"compute_measurement_stats"} == set(_FUNCTIONS)


@pytest.mark.parametrize(
    ("name", "signal"),
    # A load step crosses its level once each way, so it has no period.
    [(f, s) for f in _FUNCTIONS for s in _SIGNALS if (f, s) != ("analyze_periodic", "load step")],
)
def test_a_function_answers_32_bit_samples_as_the_same_values_in_64(name: str, signal: str):
    samples, level, rise = _SIGNALS[signal]
    stored = samples.astype(np.float32)
    call = _FUNCTIONS[name]
    span = _over(rise)
    _assert_same_numbers(call(stored, level, span), call(stored.astype(np.float64), level, span))


def test_a_small_noise_density_in_32_bits_integrates_as_in_64():
    """LTspice stores a noise spectrum in 32 bits, where the square of a
    density under 1e-19 has fewer digits, and under 1e-23 is 0."""
    freqs = np.linspace(1.0, 1e3, 1000)
    density = np.full(freqs.size, 5e-22, dtype=np.float32)
    total = integrate_noise(freqs, density, None, None)["total_rms"]
    assert total == pytest.approx(5e-22 * np.sqrt(999.0), rel=1e-6, abs=0.0)


def test_a_window_holds_its_samples_in_64_bits_and_keeps_complex_ones():
    """What a script computes itself on a window has the analyses' precision."""
    window = window_and_clean(_T, _SINE.astype(np.float32), None, None)
    assert window[1].dtype == np.float64
    ac = np.array([1 + 2j, 3 - 4j, 5j], dtype=np.complex64)
    _, kept, _ = window_and_clean(np.array([1.0, 2.0, 3.0]), ac, None, None)
    np.testing.assert_array_equal(kept, ac)


# --- the spread itself ------------------------------------------------------


def test_the_spread_of_a_ripple_does_not_depend_on_its_level():
    for level in (0.0, 3.3, 12.0, 48.0, 400.0):
        for dtype in (np.float32, np.float64):
            std = compute_signal_stats(_T, (level + _SINE).astype(dtype))["std"]
            assert std == pytest.approx(_SINE_STD, rel=2e-3), (level, dtype)


def test_a_constant_trace_stored_in_32_bits_has_no_spread():
    """None of the three levels is a 32-bit number, and the steps are uneven,
    so the mean is rounded; what is left is far below the stored digits."""
    t = np.cumsum(np.linspace(1e-9, 1e-6, 5000))
    for level in (0.1, -12.3, 400.7):
        std = compute_signal_stats(t, np.full(t.size, level, dtype=np.float32))["std"]
        assert 0.0 <= std <= 1e-12 * abs(level)


# --- the recipes, on result files -------------------------------------------

_WINDOW = {"start": "1m"}


def _recipes(level: float, rise: tuple[float, float]) -> dict[str, dict[str, Any]]:
    """Each recipe that reads the samples of a transient trace."""
    return {
        "value": {"expr": "V(out)", "at": "2.05m"},
        "signal_stats": {"signal": "V(out)", "quantiles": [0.01, 0.5], "window": _WINDOW},
        "edges": {
            "signal": "V(out)",
            "edge": "rising",
            "levels": {"low": level - 2e-4, "high": level + 2e-4},
            "window": {"start": rise[0], "end": rise[1]},
        },
        "timing": {
            "from": {"signal": "V(out)", "level": level},
            "to": {"signal": "V(out)", "edge": "falling", "level": level},
        },
        "periodic": {"signal": "V(out)"},
        "transient_response": {"signal": "V(out)", "mode": "disturbance", "input": "V(load)"},
        "thd": {"signal": "V(out)", "fundamental_hz": 1e3},
        "tone": {"signal": "V(out)", "frequency_hz": 1e3},
        "time_steps": {},
    }


#: The recipes that read no sample of a transient trace: a log, a bias point, a
#: listing, or a spectrum.
_OTHER_RECIPES = {
    "summary",
    "measurements",
    "bode_filter",
    "bode_point",
    "bode_crossing",
    "bode_slope",
    "stability",
    "ac_structure",
    "resonance",
    "return_loss",
    "noise_integral",
    "operating_point",
}


def test_every_recipe_that_reads_a_transient_trace_is_compared():
    every = {get_args(model.model_fields["metric"].annotation)[0] for model in metrics.METRICS}
    assert every - _OTHER_RECIPES == set(_recipes(0.0, _RISE))


def _raw_in_32_bits(path: Path, traces: dict[str, np.ndarray]) -> Path:
    """A raw in LTspice's layout: the time in 64 bits and each trace in 32."""
    from spicelib.raw.raw_write import RawWrite, Trace

    writer = RawWrite(plot_name="Transient Analysis")
    writer.add_trace(Trace("time", _T, whattype="time"))
    for name, samples in traces.items():
        writer.add_trace(Trace(name, samples, whattype="voltage"))
    writer.save(path)
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", _SIGNALS)
async def test_a_recipe_answers_a_32_bit_result_as_the_same_values_in_64(
    signal: str, state_no_sim: SessionState, work_dir: Path
):
    samples, level, rise = _SIGNALS[signal]
    # The load that steps, on a level of its own: its edge is found in 32 bits too.
    load = 12 + np.interp(_T, [0, 2e-3, 2.1e-3, 10e-3], [0, 0, 1e-3, 1e-3])
    traces = {"V(out)": samples.astype(np.float32), "V(load)": load.astype(np.float32)}
    single = _raw_in_32_bits(work_dir / "single.raw", traces)
    double = work_dir / "double.raw"
    double.write_bytes(
        ngspice_binary_raw(
            list(zip(_T, *traces.values(), strict=True)), ["time", *traces], declared=_T.size
        )
    )
    recipes = [
        {"key": metric, "metric": metric, **fields}
        for metric, fields in _recipes(level, rise).items()
        if (metric, signal) != ("periodic", "load step")
    ]
    answers = []
    stores: list[tuple[Path, Literal["ltspice", "ngspice"], type]] = [
        (single, "ltspice", np.float32),
        (double, "ngspice", np.float64),
    ]
    for path, dialect, dtype in stores:
        loaded = await asyncio.to_thread(SyncApi(state_no_sim).load_raw, path, dialect=dialect)
        assert loaded.trace("V(out)").dtype == dtype, "the premise: how the file stores it"
        source = {"path": str(path), "dialect": dialect}
        reply = await dispatched(
            state_no_sim, "analyze_results", sources=[source], recipes=recipes
        )
        assert "failures" not in reply, reply["failures"]
        rows = {key: entry["values"][0]["value"] for key, entry in reply["results"].items()}
        answers.append(rows)
    assert set(answers[0]) == {recipe["key"] for recipe in recipes}
    _assert_same_numbers(*answers)


@pytest.mark.asyncio
async def test_signal_stats_reads_a_millivolt_ripple_on_12_volts(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _raw_in_32_bits(work_dir / "ripple.raw", {"V(out)": (12 + _SINE).astype(np.float32)})
    request: dict[str, Any] = {
        "sources": [{"path": str(raw)}],
        "recipes": [{"key": "s", "metric": "signal_stats", "signal": "V(out)"}],
    }
    tool = await dispatched(state_no_sim, "analyze_results", **request)
    python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).analyze_results(**request))
    loaded = await asyncio.to_thread(SyncApi(state_no_sim).load_raw, raw)
    script = api.compute_signal_stats(loaded.axis(), loaded.trace("V(out)"))
    for reply in (tool, python):
        value = reply["results"]["s"]["values"][0]["value"]
        assert value["std"] == pytest.approx(0.000707107, rel=2e-3)
        assert value["std"] == script["std"]


@pytest.mark.asyncio
async def test_a_node_pair_keeps_the_ripple_of_one_side(
    state_no_sim: SessionState, work_dir: Path
):
    """At 395 V a 32-bit number steps by 31 uV, so a pair subtracted in 32 bits
    has the ripple in 65 levels; both sides hold it finer."""
    traces = {"V(out)": 5 + _SINE, "V(hv)": np.full(_T.size, 400.0)}
    raw = _raw_in_32_bits(
        work_dir / "pair.raw", {name: y.astype(np.float32) for name, y in traces.items()}
    )
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw)}],
        recipes=[
            *(
                {"key": name, "metric": "signal_stats", "signal": name}
                for name in ("V(out)", "V(out,hv)")
            ),
            {
                "key": "wave",
                "metric": "waveform",
                "signals": ["V(out,hv)"],
                "window": {"end": "5u"},
            },
        ],
    )
    single, pair = (reply["results"][key]["values"][0]["value"] for key in ("V(out)", "V(out,hv)"))
    assert pair["std"] == pytest.approx(single["std"], rel=1e-6)
    loaded = await asyncio.to_thread(SyncApi(state_no_sim).load_raw, raw)
    np.testing.assert_array_equal(
        loaded.trace("V(out,hv)"),
        loaded.trace("V(out)").astype(np.float64) - loaded.trace("V(hv)").astype(np.float64),
    )
    # Printed at the digits its two traces are stored with, not at a double's.
    (series,) = reply["results"]["wave"]["values"][0]["value"]["series"]
    printed = [str(y) for y in loaded.trace("V(out,hv)")[:6].astype(np.float32)]
    assert [json.dumps(y) for y in series["y"]] == printed


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["ltspice_dc_div", "ltspice_noise_rc"])
async def test_signal_stats_of_a_recorded_sweep_stored_in_32_bits(
    name: str, state_no_sim: SessionState, work_dir: Path
):
    path, loaded = await staged_raw_result(state_no_sim, work_dir, name)
    signal = loaded.signals[-1]
    stored = loaded.trace(signal)
    assert stored.dtype == np.float32, "the premise: how the file stores it"
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(path)}],
        recipes=[{"key": "s", "metric": "signal_stats", "signal": signal}],
    )
    value = reply["results"]["s"]["values"][0]["value"]
    assert (value["min"], value["max"]) == (float(stored.min()), float(stored.max()))
    if value["analysis_type"] == "dc":  # A mean over frequency is not given.
        mean, _ = _in_64_bits(loaded.axis(), stored)
        assert value["mean"] == pytest.approx(mean, rel=1e-6, abs=0.0)


def test_a_downward_sweep_in_32_bits_has_the_statistics_of_the_upward_one():
    x = np.linspace(0.0, 5.0, 501) ** 2 / 5.0  # Denser at the low end.
    y = (400.01 + 1e-3 * x).astype(np.float32)
    down = window_and_clean(x[::-1], y[::-1], None, None, allow_descending=True)
    stats = compute_signal_stats(*down[:2])
    mean, std = _in_64_bits(x, y)
    assert (stats["mean"], stats["std"]) == pytest.approx((mean, std), rel=1e-6, abs=0.0)
    assert (stats["t_at_min"], stats["t_at_max"]) == (x[np.argmin(y)], x[np.argmax(y)])


# --- the recorded results ---------------------------------------------------


def _in_64_bits(t: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The mean and spread of ``y`` over ``t`` with each sample weighted by
    half the steps beside it, which is what the trapezoid rule sums."""
    step = np.diff(t)
    weight = (np.append(step, 0.0) + np.insert(step, 0, 0.0)) / 2
    y = y.astype(np.float64)
    mean = np.sum(weight * y) / np.sum(weight)
    return float(mean), float(np.sqrt(np.sum(weight * (y - mean) ** 2) / np.sum(weight)))


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_spread_of_every_recorded_transient_trace(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """Read by the file's path, through the tool and the Python API: the spread
    is that of the stored values in 64 bits, and at most half the peak-to-peak,
    which no signal exceeds."""
    host = SyncApi(state_no_sim)
    root = work_dir / build
    shutil.copytree(rec.FIXTURES / build, root)
    refused = {root / f"raw/{stem}.raw" for stem in rec.refused_raws(build)}
    compared = 0
    for path in sorted(set(root.rglob("*.raw")) - refused):
        try:
            loaded = host.load_raw(path)
        except api.ApiCallError:
            continue  # A run that failed, whose raw holds no result.
        if loaded.descriptor["analysis"] != "transient":
            continue
        steps = range(loaded.step_count)
        axes = [loaded.axis(step=step) for step in steps]
        if min(axis.size for axis in axes) < 3:
            continue  # Too few points for statistics, which the recipe refuses.
        request: dict[str, Any] = {
            "sources": [{"path": str(path)}],
            "recipes": [
                {"key": name, "metric": "signal_stats", "signal": name} for name in loaded.signals
            ],
            "all_steps": True,
            "include": {"per_run": True},
        }

        async def by_the_tool(request: dict[str, Any] = request) -> dict[str, Any]:
            return await read_on(
                state_no_sim, await dispatched(state_no_sim, "analyze_results", **request)
            )

        tool, python = asyncio.run(by_the_tool()), host.analyze_results(**request)
        for name in loaded.signals:
            rows = [
                [row["value"] for row in reply["results"][name]["per_run"]["items"]]
                for reply in (tool, python)
            ]
            assert rows[0] == rows[1], (path.name, name)
            assert len(rows[0]) == len(axes)
            for step, value in enumerate(rows[0]):
                mean, std = _in_64_bits(axes[step], loaded.trace(name, step=step))
                level = max(abs(value["min"]), abs(value["max"]))
                where = (path.name, name, step)
                assert value["mean"] == pytest.approx(mean, rel=1e-6, abs=1e-12 * level), where
                assert value["std"] == pytest.approx(std, rel=1e-6, abs=1e-12 * level), where
                assert value["std"] <= value["peak_to_peak"] / 2 + 1e-12 * level, where
                compared += 1
    assert compared > 1000
