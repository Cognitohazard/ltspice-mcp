"""A chart draws the signal expressions the recipes read.

A signal string names a stored trace, a node pair, or one of the forms
``-A``, ``A/B``, ``1/A``, ``-A/B``, ``-1/A`` (``trace_names.read_name``). The
chart (``plot_waveform`` and the ``plot`` recipe at both doors) draws every
form on an AC or FRA result and ``-A`` on the other results with a sampled
axis except ``.noise``, from the same complex values the AC recipes read; a
stability mark on a computed series reads the same values, so its numbers
equal ``analyze_results``' and its dot lies on the drawn phase curve.

Expected values come from the recordings: LTspice printed a phase margin of
90.6295° at 15900.4 Hz and 90.1991° at 8007.62 Hz for ``-gain_1`` of
``raw/fra_step`` (its log); ``raw/step_ac`` drives its input with ``AC 1``,
so ``V(in)`` is exactly 1 and ``V(out)/V(in)`` is ``V(out)`` sample for sample.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pytest

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib import chart_style as cs
from ltspice_mcp.lib.recipes import RECIPE_MODELS
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analysis import PlotWaveformInput, handle_plot_waveform
from tests import _ltspice_recorded as rec
from tests.call_check import (
    _arguments,  # pyright: ignore[reportPrivateUsage]
    calls_named,
    calls_refused,
)
from tests.conftest import SyncApi, dispatched, make_experiment_job
from tests.test_plot_look import _analyze, _blob, _blob_of, _plot, _rows, _write_tran

#: What LTspice printed for analyzer @1 of raw/fra_step, step by step:
#: (crossover in Hz, its last digit; phase margin in degrees, its last digit).
_PRINTED = [(15900.4, 0.1, 90.6295, 1e-4), (8007.62, 0.01, 90.1991, 1e-4)]


def _stage_fra(work_dir: Path, run: str = "fra_step") -> Path:
    """The recorded frequency response analysis ``run`` (LTspice 26), with
    its log beside it."""
    for suffix in (".fra_1.raw", ".raw", ".log"):
        shutil.copyfile(
            rec.recorded("ltspice26", f"raw/{run}{suffix}"), work_dir / f"{run}{suffix}"
        )
    return work_dir / f"{run}.fra_1.raw"


def _stage(work_dir: Path, build: str, case: str, name: str | None = None) -> Path:
    """The raw (and log) LTspice ``build`` wrote for recording ``case``."""
    stem = name or Path(case).name
    for suffix in (".raw", ".log"):
        if rec.has(build, f"{case}{suffix}"):
            shutil.copyfile(rec.recorded(build, f"{case}{suffix}"), work_dir / f"{stem}{suffix}")
    return work_dir / f"{stem}.raw"


async def _refused(state: SessionState, **arguments: Any) -> str:
    """The message of the refusal of a plot_waveform call."""
    arguments.setdefault("open", False)
    with pytest.raises(ResultError) as refused:
        await handle_plot_waveform(PlotWaveformInput(**arguments), state)
    return str(refused.value)


def _series(spec: dict[str, Any], panel: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Each series of a panel of a written spec: its label, x and y."""
    found: list[tuple[str, np.ndarray, np.ndarray]] = []
    entries = iter(spec["panels"][panel]["series"])
    for table in spec["panels"][panel]["tables"]:
        x = np.array(table[0], dtype=float)
        for column in table[1:]:
            y = np.array([np.nan if v is None else v for v in column], dtype=float)
            found.append((next(entries)["label"], x, y))
    return found


def _curve_of(spec: dict[str, Any], panel: int, index: int) -> tuple[np.ndarray, np.ndarray]:
    """The x and y of the series ``index`` (its index in the chart) of a panel."""
    labels = spec["panels"][panel]["series"]
    position = next(k for k, entry in enumerate(labels) if entry["index"] == index)
    _, x, y = _series(spec, panel)[position]
    return x, y


def _phase_panel(spec: dict[str, Any]) -> int:
    return next(k for k, p in enumerate(spec["panels"]) if p["y"]["kind"] == "deg")


def _dots_lie_on_their_curves(spec: dict[str, Any]) -> list[tuple[float, float]]:
    """Each phase dot's y and the drawn phase curve's y at its x."""
    panel = _phase_panel(spec)
    pairs = []
    for mark in spec["panels"][panel].get("marks", []):
        if mark["type"] != "dot":
            continue
        x, y = _curve_of(spec, panel, mark["series"])
        pairs.append((mark["y"], float(np.interp(math.log10(mark["x"]), np.log10(x), y))))
    assert pairs, "the premise: the phase panel carries a dot"
    return pairs


# ---------------------------------------------------------------------------
# The loop gain of a frequency response analysis, drawn with its margin
# ---------------------------------------------------------------------------


async def test_a_chart_of_the_negated_fra_gain_marks_the_margins_ltspice_printed(
    state_no_sim: SessionState, work_dir: Path
):
    """``-gain_1`` is the loop gain whose margin LTspice printed: the chart
    draws it, and its stability mark gives LTspice's crossover and margin at
    each step, equal to analyze_results' rows, with no ``fra_margin_differs``,
    each phase dot on the drawn curve and the legend's cells in the printed
    values."""
    raw = _stage_fra(work_dir)
    mark = {"key": "st", "metric": "stability", "signal": "-gain_1"}
    chart = await _plot(state_no_sim, path=str(raw), signals=["-gain_1"], marks=[mark])
    analysis = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw)}],
        recipes=[mark],
        all_steps=True,
        include={"fields": ["value"]},
    )
    assert chart["signals"] == ["-gain_1"]
    assert [t["signal"] for t in chart["traces"]] == ["-gain_1", "-gain_1"]
    for row, said, (crossover, crossover_digit, margin, margin_digit) in zip(
        chart["marks"], _rows(analysis, "st"), _PRINTED, strict=True
    ):
        (found,) = row["value"]["phase_margins"]
        assert abs(found["frequency_hz"] - crossover) <= 0.505 * crossover_digit
        assert abs(found["margin_deg"] - margin) <= 0.505 * margin_digit
        # A mark row leaves out a field that says nothing, as it does for a
        # stored trace; every other field is the row's.
        assert row["value"] == {
            k: v for k, v in said["value"].items() if k != "warnings" and v not in (None, [])
        }
    codes = {o["code"] for o in chart.get("observations", [])}
    assert "fra_margin_differs" not in codes
    assert "fra_margin_differs" not in {o["code"] for o in analysis.get("observations", [])}
    spec = _blob(chart)
    for dot, curve in _dots_lie_on_their_curves(spec):
        assert dot == pytest.approx(curve, abs=1.0)
    assert spec["title"] == "-gain_1 · Frequency response"
    cells = [row["cells"] for row in spec["legend"]["rows"]]
    assert cells == [
        ["90.6°", "15.90 kHz", cs.NO_VALUE, cs.NO_VALUE],
        ["90.2°", "8.01 kHz", cs.NO_VALUE, cs.NO_VALUE],
    ]


async def test_a_stability_dot_lies_on_the_phase_curve_of_a_stored_trace(
    state_no_sim: SessionState, work_dir: Path
):
    """The phase of ``gain_1`` is drawn near +90° at its crossover, and its
    margin is -89.37° there: the dot and the end of the bar are drawn at the
    margin less 180° plus the turn that puts them on the drawn curve (+90.63°),
    not 360° below it."""
    raw = _stage_fra(work_dir)
    mark = {"key": "st", "metric": "stability", "signal": "gain_1"}
    spec = _blob(await _plot(state_no_sim, path=str(raw), signals=["gain_1"], marks=[mark]))
    for dot, curve in _dots_lie_on_their_curves(spec):
        assert dot == pytest.approx(curve, abs=1.0)
    panel = spec["panels"][_phase_panel(spec)]
    bars = [m for m in panel["marks"] if m["type"] == "bar"]
    # Each bar runs from the -180° line of the dot's own turn to the dot.
    assert [(m["y0"], round(m["y1"], 2)) for m in bars] == [(180.0, 90.63), (180.0, 90.2)]


@pytest.mark.parametrize("door", ["tool", "api"])
async def test_the_plot_recipe_draws_the_negated_gain_beside_its_stability_rows(
    door: str, state_no_sim: SessionState, work_dir: Path
):
    """One analyze_results call with a plot recipe and a stability recipe on
    ``-gain_1`` answers both, at the MCP door and the Python door, and the
    chart it writes draws the series plot_waveform draws."""
    raw = _stage_fra(work_dir)
    request = {
        "sources": [{"path": str(raw)}],
        "recipes": [
            {"metric": "plot", "key": "p", "signals": ["-gain_1"]},
            {"metric": "stability", "key": "st", "signal": "-gain_1"},
        ],
        "all_steps": True,
        "include": {"fields": ["value"]},
    }
    if door == "tool":
        data = await dispatched(state_no_sim, "analyze_results", **request)
    else:
        data = await asyncio.to_thread(SyncApi(state_no_sim).analyze_results, **request)
    assert "failures" not in data, data.get("failures")
    (plotted,) = _rows(data, "p")
    margins = [row["value"]["phase_margins"][0]["margin_deg"] for row in _rows(data, "st")]
    assert [round(m, 4) for m in margins] == [90.6295, 90.1991]
    artifact = Path(plotted["value"]["artifact"]["path"])
    recipe_spec = _blob_of(await asyncio.to_thread(artifact.read_text, "utf-8"))
    tool_spec = _blob(await _plot(state_no_sim, path=str(raw), signals=["-gain_1"]))
    for panel in range(2):
        drawn = _series(recipe_spec, panel)
        assert len(drawn) == 2
        for (label, x, y), (other_label, other_x, other_y) in zip(
            drawn, _series(tool_spec, panel), strict=True
        ):
            assert label == other_label
            np.testing.assert_array_equal(x, other_x)
            np.testing.assert_array_equal(y, other_y)


# ---------------------------------------------------------------------------
# Ratios on a stepped AC run, on both builds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", ["ltspice26", "ltspice17"])
async def test_a_ratio_on_a_stepped_ac_run_is_drawn_from_the_complex_values(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``V(in)`` of raw/step_ac is exactly 1: ``V(out)/V(in)`` draws
    ``V(out)``'s magnitude and phase sample for sample, step by step;
    ``1/V(out)`` draws their negatives; ``-V(out)/V(in)`` turns the phase by
    180° (a low-pass's phase lies in (-90°, 0°], so its negative starts at
    +180° less it and stays on that branch)."""
    raw = _stage(work_dir, build, "raw/step_ac")
    drawn = {}
    for signal in ("V(out)", "V(out)/V(in)", "1/V(out)", "-V(out)/V(in)"):
        reply = await _plot(state_no_sim, path=str(raw), signals=[signal])
        spec = _blob(reply)
        drawn[signal] = [_series(spec, 0), _series(spec, 1)]
        assert reply["signals"] == [signal]
        assert [label.replace(signal, "").strip(" ·") for label, _, _ in drawn[signal][0]] == [
            "r 1000",
            "r 2000",
            "r 4000",
        ]
    magnitude, phase = drawn["V(out)"]
    for k in range(3):
        np.testing.assert_array_equal(drawn["V(out)/V(in)"][0][k][2], magnitude[k][2])
        np.testing.assert_array_equal(drawn["V(out)/V(in)"][1][k][2], phase[k][2])
        np.testing.assert_allclose(drawn["1/V(out)"][0][k][2], -magnitude[k][2], atol=1e-9)
        np.testing.assert_allclose(drawn["1/V(out)"][1][k][2], -phase[k][2], atol=1e-9)
        np.testing.assert_allclose(drawn["-V(out)/V(in)"][1][k][2], phase[k][2] + 180.0, atol=1e-9)
        assert np.all((phase[k][2] <= 0.0) & (phase[k][2] > -90.0)), "the premise"


async def test_a_stability_mark_on_a_ratio_says_what_it_says_of_its_numerator(
    state_no_sim: SessionState, work_dir: Path
):
    """The RC low-pass never reaches unity loop gain from above: a stability
    mark on ``V(out)/V(in)`` is not drawn at any step, for the reason the
    same mark on ``V(out)`` gives, which equals it sample for sample."""
    raw = _stage(work_dir, "ltspice26", "raw/step_ac")

    async def not_drawn(signal: str) -> list[tuple[Any, ...]]:
        mark = {"key": "st", "metric": "stability", "signal": signal}
        reply = await _plot(state_no_sim, path=str(raw), signals=[signal], marks=[mark])
        return [(row.get("step"), row["reason"]) for row in reply["marks_not_drawn"]]

    ratio = await not_drawn("V(out)/V(in)")
    assert [step for step, _ in ratio] == [0, 1, 2]
    assert ratio == await not_drawn("V(out)")


async def test_a_ratio_and_its_numerator_go_to_panels_of_their_own_units(
    state_no_sim: SessionState, work_dir: Path
):
    """Without ``panels``, each unit gets its panels: ``V(out)`` is in V and
    ``V(out)/V(in)`` in V/V, so they are drawn in two magnitude-and-phase
    pairs; ``gain_1`` and ``-gain_1`` have no unit the raw declares, so they
    share one pair, and the reply names both as of no known unit."""
    raw = _stage(work_dir, "ltspice26", "raw/step_ac")
    spec = _blob(await _plot(state_no_sim, path=str(raw), signals=["V(out)", "V(out)/V(in)"]))
    assert len(spec["panels"]) == 4
    fra = _stage_fra(work_dir)
    reply = await _plot(state_no_sim, path=str(fra), signals=["gain_1", "-gain_1"])
    assert len(_blob(reply)["panels"]) == 2
    (unknown,) = [o for o in reply["observations"] if o["code"] == "trace_unit_unknown"]
    assert unknown["detail"].endswith("gain_1, -gain_1.")


# ---------------------------------------------------------------------------
# Two sources, and a source that lacks an operand
# ---------------------------------------------------------------------------


async def test_a_ratio_from_two_builds_pairs_each_step_with_its_pair(
    state_no_sim: SessionState, work_dir: Path
):
    """raw/step_ac from LTspice XVII and LTspice 26 as two sources: each
    build's three steps are drawn, each paired with the other build's step of
    the same r in one colour; drawn beside ``V(out)`` in one panel, the ratio
    and ``V(out)`` are two colour groups."""
    sources = [
        {"path": str(_stage(work_dir, "ltspice17", "raw/step_ac", "xvii")), "label": "xvii"},
        {"path": str(_stage(work_dir, "ltspice26", "raw/step_ac", "lt26")), "label": "lt26"},
    ]
    spec = _blob(await _plot(state_no_sim, sources=sources, signals=["V(out)/V(in)"]))
    roles = [entry["role"] for entry in spec["panels"][0]["series"]]
    assert len(roles) == 6
    # Each role is shared by exactly one series of each source.
    paired = {}
    for entry in spec["panels"][0]["series"]:
        key = tuple(sorted((k, v) for k, v in entry["role"].items() if k != "first_source"))
        paired.setdefault(key, []).append(entry["label"])
    assert sorted(len(labels) for labels in paired.values()) == [2, 2, 2]
    both = _blob(await _plot(state_no_sim, sources=sources, panels=[["V(out)/V(in)", "V(out)"]]))
    by_signal: dict[str, set[Any]] = {}
    for entry in both["panels"][0]["series"]:
        signal = "V(out)/V(in)" if "V(out)/V(in)" in entry["label"] else "V(out)"
        by_signal.setdefault(signal, set()).add(entry["role"]["step"])
    assert len(by_signal) == 2
    assert by_signal["V(out)/V(in)"].isdisjoint(by_signal["V(out)"])


def _write_ac(path: Path, traces: dict[str, np.ndarray], freq: np.ndarray) -> None:
    from spicelib.raw.raw_write import RawWrite, Trace

    writer = RawWrite(plot_name="AC Analysis", fastacces=False)
    writer.add_trace(
        Trace("frequency", freq.astype(complex), whattype="frequency", numerical_type="complex")
    )
    for name, values in traces.items():
        writer.add_trace(Trace(name, values, whattype="voltage", numerical_type="complex"))
    writer.save(path)


_F = np.logspace(1, 5, 41)
_H = 1 / (1 + 1j * _F / 1e3)


@pytest.mark.parametrize("build", ["ltspice26", "ltspice17"])
async def test_a_source_that_lacks_an_operand_is_named_as_it_is_for_a_stored_trace(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """Two AC results each build wrote as sources: ``raw/step_ac`` holds
    ``V(in)`` and ``V(out)``, ``bench/servo_ac`` ``V(out)`` and no ``V(in)``.
    The ratio is drawn from the first, and the second is named as one that
    lacks it, as it is named for ``V(in)`` itself."""
    sources = [
        {"path": str(_stage(work_dir, build, "raw/step_ac")), "label": "both"},
        {"path": str(_stage(work_dir, build, "bench/servo_ac")), "label": "out"},
    ]
    ratio = await _plot(state_no_sim, sources=sources, signals=["V(out)/V(in)"])
    stored = await _plot(state_no_sim, sources=sources, signals=["V(in)"])
    assert ratio["signals_not_in_sources"] == [{"signal": "V(out)/V(in)", "source": "out"}]
    assert stored["signals_not_in_sources"] == [{"signal": "V(in)", "source": "out"}]
    assert ratio["series_count"] == stored["series_count"]


# ---------------------------------------------------------------------------
# A stored name that holds '/' or '-' reads its trace on every route
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stored", ["a/b", "-x"])
async def test_the_rule_that_a_stored_name_is_read_before_a_form(
    stored: str, state_no_sim: SessionState, work_dir: Path
):
    """The rule, stated on written files: a whole stored name is read before
    a form, as a literal ``V(a,b)`` trace is read before the pair. No
    simulator recorded here writes a bare stored name with a ``/`` or a
    leading ``-`` (ngspice writes ``v(a/b)`` and ``v(-x)``, read live
    below); the rule is what a reader of such a name gets. Each route reads
    the stored trace, not a ratio or a negation of the traces beside it
    (``a``, ``b``, ``x``), which give other values: ``tone`` on a transient
    result, ``bode_point`` on an AC result, plot_waveform and the plot
    recipe."""
    signal = stored
    t = np.linspace(0.0, 4e-3, 4001)
    tone = 0.5 * np.sin(2 * np.pi * 1e3 * t)
    others = {"a": 3 * tone, "b": tone, "x": 2 * tone, "V(a)": 4 * tone, "V(b)": tone}
    _write_tran(work_dir / "t.raw", t, {stored: tone, **others})
    found = await _analyze(
        state_no_sim,
        {"path": str(work_dir / "t.raw")},
        {"key": "k", "metric": "tone", "signal": signal, "frequency_hz": "1k"},
    )
    (row,) = _rows(found, "k")
    assert row["value"]["amplitude"] == pytest.approx(0.5, rel=1e-4)
    loop = 10 / (1 + 1j * _F / 1e3) ** 2
    ac_others = {name: 3 * loop for name in ("a", "b", "x", "V(a)", "V(b)", "V(x)")}
    _write_ac(work_dir / "f.raw", {stored: loop, **ac_others}, _F)
    point = await _analyze(
        state_no_sim,
        {"path": str(work_dir / "f.raw")},
        {"key": "k", "metric": "bode_point", "signal": signal, "at_hz": "10"},
    )
    (row,) = _rows(point, "k")
    assert row["value"]["points"][0]["magnitude_db"] == pytest.approx(
        20 * math.log10(abs(10 / (1 + 0.01j) ** 2)), abs=1e-6
    )
    chart = await _plot(state_no_sim, path=str(work_dir / "f.raw"), signals=[signal])
    assert chart["signals"] == [stored]
    recipe = await _analyze(
        state_no_sim,
        {"path": str(work_dir / "f.raw")},
        {"key": "p", "metric": "plot", "signals": [signal]},
    )
    assert "failures" not in recipe


_NGSPICE_NAMES_AC = """* stored names that hold a slash and a sign
V1 a/b 0 AC 1
R1 a/b -x 1k
C1 -x 0 159n
V2 a 0 AC 3
V3 b 0 AC 1
V4 x 0 AC 2
.ac dec 10 10 100k
.end
"""

_NGSPICE_NAMES_TRAN = """* stored names that hold a slash and a sign
V1 a/b 0 SIN(0 0.5 1k)
R1 a/b -x 1k
R2 -x 0 1k
V2 a 0 SIN(0 1.5 1k)
V3 b 0 SIN(0 0.5 1k)
V4 x 0 SIN(0 1 1k)
.tran 1u 4m
.end
"""


async def test_the_names_ngspice_writes_for_nodes_with_a_slash_and_a_sign_read_their_traces(
    state_no_sim: SessionState, work_dir: Path
):
    """ngspice run on decks with nodes ``a/b`` and ``-x`` writes ``v(a/b)``
    and ``v(-x)``, each sign or slash inside the parentheses. ``tone``, the
    ``bode_point`` recipe and the chart each read those traces, not a form of
    the nodes ``a``, ``b`` and ``x`` beside them (``v(a)/v(b)`` is 3,
    ``-v(x)`` has amplitude 1 in the transient run and 2 in the AC run)."""
    from tests._ngspice_decks import run_ngspice

    decks = work_dir / "decks"
    decks.mkdir()
    (decks / "names_tran.cir").write_text(_NGSPICE_NAMES_TRAN, encoding="utf-8")
    (decks / "names_ac.cir").write_text(_NGSPICE_NAMES_AC, encoding="utf-8")
    tran = run_ngspice(decks / "names_tran.cir", work_dir / "ran", text=False)
    ac = run_ngspice(decks / "names_ac.cir", work_dir / "ran", text=False)
    for signal, amplitude in (("v(a/b)", 0.5), ("v(-x)", 0.25)):
        found = await _analyze(
            state_no_sim,
            {"path": str(tran), "dialect": "ngspice"},
            {"key": "k", "metric": "tone", "signal": signal, "frequency_hz": "1k"},
        )
        (row,) = _rows(found, "k")
        # ngspice samples the run at a hundredth of its stop time (ngspice_copy).
        assert row["value"]["amplitude"] == pytest.approx(amplitude, rel=2e-2), signal
    rc = 1e3 * 159e-9
    for signal, magnitude in (("v(a/b)", 1.0), ("v(-x)", abs(1 / (1 + 2j * math.pi * 10 * rc)))):
        point = await _analyze(
            state_no_sim,
            {"path": str(ac), "dialect": "ngspice"},
            {"key": "k", "metric": "bode_point", "signal": signal, "at_hz": "10"},
        )
        (row,) = _rows(point, "k")
        assert row["value"]["points"][0]["magnitude_db"] == pytest.approx(
            20 * math.log10(magnitude), abs=1e-3
        ), signal
    chart = await _plot(state_no_sim, path=str(ac), dialect="ngspice", signals=["v(a/b)", "v(-x)"])
    assert chart["signals"] == ["v(a/b)", "v(-x)"]


# ---------------------------------------------------------------------------
# -A on a transient result; what the chart refuses, and the call it names
# ---------------------------------------------------------------------------


async def test_the_negative_of_a_transient_trace_is_its_samples_negated(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage(work_dir, "ltspice26", "raw/tran")
    (_, x, y) = _series(_blob(await _plot(state_no_sim, path=str(raw), signals=["V(out)"])), 0)[0]
    reply = await _plot(state_no_sim, path=str(raw), signals=["-V(out)"])
    (label, negative_x, negative) = _series(_blob(reply), 0)[0]
    assert label == "-V(out)"
    np.testing.assert_array_equal(negative_x, x)
    np.testing.assert_array_equal(negative, -y)
    (trace,) = reply["traces"]
    assert trace["unit"] == "V"


async def _follow(
    state: SessionState,
    call: str,
    refused: dict[str, Any],
    placeholders: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``call`` as a refusal writes it, through the server: each
    ``<placeholder>`` filled from ``placeholders``, and where it writes
    ``...``, the arguments of the ``refused`` call."""
    assert calls_refused(call) == [], call
    for name, value in (placeholders or {}).items():
        assert f"<{name}>" in call, (name, call)
        call = call.replace(f"<{name}>", json.dumps(value))
    tool, _, rest = call.partition("(")
    written = _arguments(rest[:-1])
    arguments = {**refused, **written.arguments} if written.elides_arguments else written.arguments
    return await dispatched(state, tool, **arguments)


async def test_a_mark_on_a_form_not_drawn_offers_a_signal_list_that_draws_it(
    state_no_sim: SessionState, work_dir: Path
):
    raw = str(_stage_fra(work_dir))
    mark = {"key": "st", "metric": "stability", "signal": "-gain_1"}
    said = await _refused(state_no_sim, path=raw, signals=["gain_1"], marks=[mark])
    assert said.endswith("Pass a signal it draws, or add '-gain_1' to signals.")
    reply = await _plot(state_no_sim, path=raw, signals=["gain_1", "-gain_1"], marks=[mark])
    margins = [row["value"]["phase_margins"][0]["margin_deg"] for row in reply["marks"]]
    assert [round(m, 2) for m in margins] == [90.63, 90.20]


@pytest.mark.parametrize(
    ("signal", "said", "works"),
    [
        ("V(out)/-V(in)", "write '-V(out)/V(in)'", "-V(out)/V(in)"),
        ("V(out)/1", "name 'V(out)' alone", "V(out)"),
        ("--V(out)", "one '-' negates the whole expression", "-V(out)"),
        (
            "V(out)/V(inn)",
            "In 'V(out)/V(inn)': Signal 'V(inn)' not found. Did you mean 'V(in)'?",
            "V(out)/V(in)",
        ),
        ("V(a/b)/V(in)", "In 'V(a/b)/V(in)': Signal 'V(a/b)' not found.", "V(out)/V(in)"),
        ("-frequency", "'frequency' is the sweep axis", "-V(out)"),
    ],
)
async def test_a_malformed_form_is_refused_with_the_form_that_reads(
    signal: str, said: str, works: str, state_no_sim: SessionState, work_dir: Path
):
    raw = str(_stage(work_dir, "ltspice26", "raw/step_ac"))
    assert said in await _refused(state_no_sim, path=raw, signals=[signal])
    assert (await _plot(state_no_sim, path=raw, signals=[works]))["signals"] == [works]


async def test_a_ratio_on_a_transient_result_names_the_tone_recipe_and_the_python_route(
    state_no_sim: SessionState, work_dir: Path
):
    """A ratio sample by sample is not what any recipe reads on a transient
    result, so the chart refuses it and names the tone recipe, which reads
    the gain at one frequency, and the Python route, which divides the
    samples; both answer."""
    raw = _stage(work_dir, "ltspice26", "raw/tran")
    said = await _refused(state_no_sim, path=str(raw), signals=["V(out)/V(in)"])
    assert "is a ratio, which a chart draws on an AC or FRA result" in said
    await _follow_ratio_routes(state_no_sim, said)


async def _follow_ratio_routes(state: SessionState, said: str) -> None:
    """The tone call and the Python line a refusal of a ratio on a
    transient result writes, each run as written (only the frequency is the
    caller's): the tone recipe answers, and the line divides the samples."""
    (call,) = [c for c in calls_named(said) if c.startswith("analyze_results(")]
    reply = await _follow(state, call, {}, {"a frequency in Hz": "1k"})
    assert "failures" not in reply, reply.get("failures")
    (row,) = reply["results"]["ratio"]["values"]
    assert row["value"]["amplitude"] > 0
    loading, _, form = said.partition("In Python, divide the samples: ")[2].partition("; ")
    assert loading.startswith("r = api.load_raw(") and "<" not in loading, loading
    scope: dict[str, Any] = {"api": SyncApi(state)}
    await asyncio.to_thread(exec, loading, scope)
    assert form == "r.trace('V(out)') / r.trace('V(in)')"
    result = scope["r"]
    out, inp = result.trace("V(out)"), result.trace("V(in)")
    with np.errstate(divide="ignore", invalid="ignore"):
        # The form as the refusal wrote it.
        ratio = eval(form, scope)
    # The line divides sample by sample: where V(in) is not 0 each sample is
    # the quotient of the two stored samples.
    held = inp != 0
    assert held.any()
    assert np.allclose(ratio[held] * inp[held], out[held], rtol=1e-12)


async def test_a_ratio_charted_by_job_names_the_job_s_case_in_its_calls(
    state_no_sim: SessionState, work_dir: Path
):
    """A chart of a job's case names that case in the tone call and in the
    Python line, not a path the caller never gave; both run as written."""
    raw = _stage(work_dir, "ltspice26", "raw/tran")
    job = make_experiment_job(state_no_sim, job_id="exp_tran", raw=raw)
    case_id = job.cases[0].case_id
    said = await _refused(state_no_sim, job_id=job.job_id, signals=["V(out)/V(in)"])
    assert f"this is a transient result (case {case_id!r} of job 'exp_tran')." in said
    assert f"api.load_raw(job_id='exp_tran', case_id={case_id!r})" in said
    assert str(raw) not in said
    await _follow_ratio_routes(state_no_sim, said)
    # The plot recipe of the job names the case as the chart does.
    recipe = await _analyze(
        state_no_sim,
        {"job_id": job.job_id},
        {"key": "p", "metric": "plot", "signals": ["V(out)/V(in)"]},
    )
    (failure,) = recipe["failures"]
    assert f"(case {case_id!r} of job 'exp_tran')" in failure["message"], failure
    assert f"api.load_raw(job_id='exp_tran', case_id={case_id!r})" in failure["message"]


async def test_of_two_sources_a_ratio_is_refused_naming_the_source_that_refused_it(
    state_no_sim: SessionState, work_dir: Path
):
    """Two transient results: ``raw/fra`` holds neither operand of
    ``V(out)/V(in)``, ``raw/tran`` holds both. The refusal is the ratio's,
    naming ``raw/tran``, whose calls read it; the first source lacking the
    traces is not the way on."""
    fra = _stage(work_dir, "ltspice26", "raw/fra")
    tran = _stage(work_dir, "ltspice26", "raw/tran")
    sources = [{"path": str(fra), "label": "fra"}, {"path": str(tran), "label": "tran"}]
    said = await _refused(state_no_sim, sources=sources, signals=["V(out)/V(in)"])
    assert f"this is a transient result ({str(tran)!r})." in said, said
    assert str(fra) not in said
    await _follow_ratio_routes(state_no_sim, said)


async def test_a_form_of_noise_densities_names_the_densities_drawn_as_they_are(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage(work_dir, "ltspice26", "raw/noise")
    for signal in ("-V(onoise)", "V(onoise)/V(inoise)"):
        said = await _refused(state_no_sim, path=str(raw), signals=[signal])
        assert "spectral densities" in said
        (call,) = calls_named(said)
        reply = await _follow(state_no_sim, call, {"path": str(raw), "open": False})
        assert reply["signals"]


async def test_a_form_of_noise_densities_drawn_by_panels_names_the_panels_of_the_densities(
    state_no_sim: SessionState, work_dir: Path
):
    """Drawn by ``panels``, the call it names puts the densities in the
    form's place, so sent with the call's other arguments it draws them."""
    raw = str(_stage(work_dir, "ltspice26", "raw/noise"))
    asked = {"path": raw, "panels": [["-V(onoise)"]], "open": False}
    said = await _refused(state_no_sim, **asked)
    (call,) = calls_named(said)
    assert "signals" not in call, call
    reply = await _follow(state_no_sim, call, asked)
    assert reply["signals"] == ["v(onoise)"]


async def test_a_difference_of_two_node_voltages_names_the_node_pair(
    state_no_sim: SessionState, work_dir: Path
):
    raw = str(_stage(work_dir, "ltspice26", "raw/tran"))
    said = await _refused(state_no_sim, path=raw, signals=["V(in)-V(out)"])
    assert "reads as an expression" in said
    assert "read V(in,out)" in said
    assert (await _plot(state_no_sim, path=raw, signals=["V(in,out)"]))["signals"] == ["V(in,out)"]


async def test_in_ltspice_with_a_form_is_refused_and_named_without_it(
    state_no_sim: SessionState, work_dir: Path
):
    """No recording shows LTspice's window reading a form from a plot
    settings file, so in_ltspice with one is refused before anything is
    opened, and the same call without in_ltspice draws it."""
    raw = str(_stage_fra(work_dir))
    said = await _refused(state_no_sim, path=raw, signals=["-gain_1"], in_ltspice=True)
    assert "LTspice's window is not recorded reading '-gain_1' from a plot settings file" in said
    (call,) = calls_named(said)
    reply = await _follow(
        state_no_sim,
        call,
        {"path": raw, "signals": ["-gain_1"], "in_ltspice": True, "open": False},
    )
    assert reply["signals"] == ["-gain_1"]


async def test_a_ratio_whose_denominator_is_zero_where_it_is_drawn_is_refused(
    state_no_sim: SessionState, work_dir: Path
):
    """``V(out)/V(null)`` where ``V(null)`` is 0 at 1 kHz: refused, as the AC
    recipes refuse it, naming the step; a window that leaves the null out
    draws it."""
    null = np.where(np.isclose(_F, 1e3), 0.0, 1.0).astype(complex)
    assert np.count_nonzero(null == 0) == 1, "the premise"
    _write_ac(work_dir / "n.raw", {"V(out)": _H, "V(null)": null}, _F)
    raw = str(work_dir / "n.raw")
    said = await _refused(state_no_sim, path=raw, signals=["V(out)/V(null)"])
    assert (
        "Ratio V(out)/V(null) is singular at step 0, at 1 of 41 frequencies (e.g. 1000 Hz)" in said
    )
    (call,) = calls_named(said)
    recipe = await _analyze(
        state_no_sim,
        {"path": raw},
        {"key": "k", "metric": "stability", "signal": "V(out)/V(null)"},
    )
    (failure,) = recipe["failures"]
    assert "Ratio V(out)/V(null) is singular" in failure["message"]
    reply = await _follow(
        state_no_sim,
        call,
        {"path": raw, "signals": ["V(out)/V(null)"], "open": False},
        {"a frequency above the null": "2k"},
    )
    assert reply["signals"] == ["V(out)/V(null)"]


async def test_a_transient_mark_on_a_negated_trace_names_the_mark_on_its_trace(
    state_no_sim: SessionState, work_dir: Path
):
    """transient_response reads one trace or a node pair: a mark of it on
    ``-V(out)`` is refused, and the refusal names the call that marks
    ``V(out)`` and draws both; that call draws them and marks ``V(out)``."""
    raw = str(_stage(work_dir, "ltspice26", "raw/tran"))
    mark = {"key": "tr", "metric": "transient_response", "signal": "-V(out)", "mode": "step"}
    said = await _refused(state_no_sim, path=raw, signals=["-V(out)"], marks=[mark])
    assert said.startswith(
        "marks: 'tr' reads '-V(out)'; transient_response reads one trace or a node pair."
    )
    (call,) = calls_named(said)
    reply = await _follow(state_no_sim, call, {"path": raw, "open": False})
    assert reply["signals"] == ["-V(out)", "V(out)"]
    (row,) = reply["marks"]
    assert row["value"]["signal"] == "V(out)"


async def test_a_transient_mark_on_a_negated_trace_drawn_by_panels_names_the_panels(
    state_no_sim: SessionState, work_dir: Path
):
    """Drawn by ``panels``, the call it names adds ``V(out)`` to the panel of
    ``-V(out)``, so sent with the call's other arguments it draws both and
    marks ``V(out)``."""
    raw = str(_stage(work_dir, "ltspice26", "raw/tran"))
    mark = {"key": "tr", "metric": "transient_response", "signal": "-V(out)", "mode": "step"}
    asked = {"path": raw, "panels": [["-V(out)"]], "marks": [mark], "open": False}
    said = await _refused(state_no_sim, **asked)
    (call,) = calls_named(said)
    assert "signals" not in call, call
    reply = await _follow(state_no_sim, call, asked)
    assert reply["signals"] == ["-V(out)", "V(out)"]
    (row,) = reply["marks"]
    assert row["value"]["signal"] == "V(out)"


# ---------------------------------------------------------------------------
# Which recipes read a form
# ---------------------------------------------------------------------------


def _signal_metrics() -> list[str]:
    return sorted(
        get_args(model.model_fields["metric"].annotation)[0]
        for model in RECIPE_MODELS
        if "signal" in model.model_fields
    )


#: The arguments, beyond its signal, a recipe needs on the recorded runs.
_ARGUMENTS: dict[str, dict[str, Any]] = {
    "bode_point": {"at_hz": "1k"},
    "bode_crossing": {"level_db": -3.0},
    "bode_slope": {"from_hz": "10k", "to_hz": "100k"},
    "tone": {"frequency_hz": "1k"},
    "transient_response": {"mode": "step"},
}


async def test_only_the_ac_recipes_and_tone_read_a_negated_signal(
    state_no_sim: SessionState, work_dir: Path
):
    """Guards the flag each route passes to the one reader: every recipe
    with a signal, given ``-V(out)`` on a plot of an analysis it reads
    ``V(out)`` on, reads it or refuses it as an expression, and the ones that
    read it are exactly the AC recipes and tone. A reader that read forms for
    every route would make transient_response read ``-V(out)`` here."""
    sources = [
        str(_stage(work_dir, "ltspice26", "raw/step_ac")),
        str(_stage(work_dir, "ltspice26", "raw/tran")),
        str(_stage(work_dir, "ltspice26", "raw/noise")),
    ]
    readers = set()
    for metric in _signal_metrics():
        recipe = {"key": "r", "metric": metric, **_ARGUMENTS.get(metric, {})}
        for path in sources:
            plain = await _analyze(state_no_sim, {"path": path}, {**recipe, "signal": "V(out)"})
            if "failures" in plain or path.endswith("noise.raw"):
                continue
            negated = await _analyze(state_no_sim, {"path": path}, {**recipe, "signal": "-V(out)"})
            if "failures" in negated:
                (failure,) = negated["failures"]
                assert re.search("reads as an expression", failure["message"]), (metric, failure)
            else:
                readers.add(metric)
    assert sorted(readers) == [
        "ac_structure",
        "bode_crossing",
        "bode_filter",
        "bode_point",
        "bode_slope",
        "resonance",
        "return_loss",
        "stability",
        "tone",
    ]


def test_the_header_estimate_counts_a_form_whose_operands_the_header_holds():
    """The cell estimate read from a header counts a form as one more signal
    drawn where the header holds each operand by name, and nothing where it
    lacks one, so the count stays a lower bound."""
    from ltspice_mcp.lib.device_names import fold_name
    from ltspice_mcp.tools.analysis import _held_names  # pyright: ignore[reportPrivateUsage]

    variables = ["frequency", "V(out)", "V(in)"]
    assert _held_names(variables, ["-V(out)", "V(out)/V(in)", "V(out)/V(x)", "1/V(in)"]) == [
        fold_name("-V(out)"),
        fold_name("V(out)/V(in)"),
        fold_name("1/V(in)"),
    ]


async def test_a_ratio_on_a_dc_sweep_names_only_the_python_route(
    state_no_sim: SessionState, work_dir: Path
):
    """On a .dc sweep no recipe reads a ratio sample by sample (tone reads a
    transient result), so the refusal writes no call, only the Python line."""
    raw = _stage(work_dir, "ltspice26", "raw/dc")
    said = await _refused(state_no_sim, path=str(raw), signals=["V(out)/V(in)"])
    assert (
        "is a ratio, which a chart draws on an AC or FRA result; "
        f"this is a dc result ({str(raw)!r})." in said
    )
    assert calls_named(said) == []
    assert "r.trace('V(out)') / r.trace('V(in)')" in said
