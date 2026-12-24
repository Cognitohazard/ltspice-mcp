"""The points of a chart and of a reply are thinned in the scale of the axis.

A frequency axis is drawn logarithmic, so its points are thinned in equal
ratios: every decade of a dense sweep keeps its share, in the picture, in the
widget, in an inline ``waveform`` value and in that value when a reply thins
it again. Every other axis is thinned in equal steps. Each sweep here is a
formula, so the curve its points must follow is known.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.plot_html import TICK_JS
from ltspice_mcp.lib.result_kinds import AC_SHAPED, Analysis, axis_scale
from ltspice_mcp.lib.signal_analysis import downsample_minmax, downsample_minmax_traces
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analyze import (
    AnalyzeResultsInput,
    handle_analyze_results,
    redraw_series,
)
from tests.conftest import ngspice_binary_raw, stage_recorded_fixture
from tests.test_plot_look import _blob, _plot_result, _ui_caps, _widget_spec
from tests.test_plot_two_sources import _node_with_playwright

#: 200 points a decade over seven decades, 1 Hz to 10 MHz.
_F = np.geomspace(1.0, 1e7, 1401)
_CORNER = 1e3


def _low_pass(f: np.ndarray) -> np.ndarray:
    return 1 / (1 + 1j * f / _CORNER)


def _db(f: Any) -> np.ndarray:
    return -10 * np.log10(1 + (np.asarray(f) / _CORNER) ** 2)


def _per_decade(x: Any, decades: int = 7) -> list[int]:
    return np.histogram(np.log10(x), bins=np.arange(decades + 1))[0].tolist()


def _write(
    path: Path, plot: str, f: np.ndarray, traces: dict[str, np.ndarray]
) -> Path:
    """An ngspice binary result file holding ``traces`` over ``f``."""
    is_complex = any(np.iscomplexobj(y) for y in traces.values())
    kind = "complex" if is_complex else "real"
    variables = "".join(f"\t{k}\t{name}\tvoltage\n" for k, name in enumerate(traces, 1))
    header = (
        f"Title: t\nDate: Thu Jan  1 00:00:00 2026\nPlotname: {plot}\nFlags: {kind}\n"
        f"No. Variables: {len(traces) + 1}\nNo. Points: {len(f)}\n"
        f"Variables:\n\t0\tfrequency\tfrequency\n{variables}Binary:\n"
    )
    table = np.column_stack([f, *traces.values()]).astype("<c16" if is_complex else "<f8")
    path.write_bytes(header.encode() + table.tobytes())
    return path


async def _inline(state: SessionState, raw: Path, signals: list[str], **recipe: Any) -> dict:
    args = AnalyzeResultsInput.model_validate(
        {
            "sources": [{"path": str(raw), "dialect": "ngspice"}],
            "recipes": [{"key": "w", "metric": "waveform", "signals": signals, **recipe}],
            "budget": 200_000,
        }
    )
    data = (await handle_analyze_results(args, state)).structured_content
    assert data is not None
    ((row,),) = [entry["values"] for entry in data["results"].values()]
    return row["value"]


def _follows(x: Any, y: Any, spans: int, curve: Callable[[Any], np.ndarray]) -> None:
    """Each point kept is a sample's value written at an edge of the span the
    sample lies in, so it is on the curve somewhere within one span of the
    frequency it is written at. ``curve`` never rises."""
    ratio = (x[-1] / x[0]) ** (1 / spans)
    slack = 1e-9
    assert np.all(np.asarray(y) <= curve(np.asarray(x) / ratio) + slack)
    assert np.all(np.asarray(y) >= curve(np.asarray(x) * ratio) - slack)


# --- the thinning itself -----------------------------------------------------


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("budget", [1400, 400, 70])
def test_every_decade_of_a_dense_sweep_keeps_its_share_of_the_points(budget: int, descending: bool):
    f = _F[::-1] if descending else _F
    x, y = downsample_minmax(f, _db(f), budget, "log")

    assert len(x) <= budget
    counts = _per_decade(x)
    assert min(counts) >= 0.9 * budget / 7, counts
    assert (x[0], x[-1]) == (f[0], f[-1])
    if descending:
        assert np.all(np.diff(x) <= 0)
        x, y = x[::-1], y[::-1]
    _follows(x, y, budget // 2, _db)


def test_a_sweep_in_linear_steps_is_thinned_in_the_logarithmic_scale_it_is_drawn_in():
    f = np.linspace(1.0, 1e5, 20_001)
    x, y = downsample_minmax(f, _db(f), 1400, "log")
    assert len(x) <= 1400
    # In 5 Hz steps the first decade holds two samples (1 and 6 Hz) and the
    # second 18, each kept as its own pair; no decade above has much less than
    # its share.
    counts = _per_decade(x, 5)
    assert counts[0] == 4 and counts[1] >= 2 * 18 and min(counts[2:]) >= 0.45 * 1400 / 5, counts
    _follows(x, y, 700, _db)


def test_traces_on_one_axis_are_returned_at_the_same_points():
    traces = [_db(_F), np.sin(np.log(_F) * 40), np.where(_F[17] == _F, 9.0, 0.0)]
    x, kept = downsample_minmax_traces(_F, traces, 400, "log")
    for before, after in zip(traces, kept, strict=True):
        alone = downsample_minmax(_F, before, 400, "log")
        np.testing.assert_array_equal(alone[0], x)
        np.testing.assert_array_equal(alone[1], after)
        assert (after.min(), after.max()) == (before.min(), before.max())


@pytest.mark.parametrize("below", [[0.0], [-30.0, -20.0, 0.0]])
@pytest.mark.parametrize("descending", [False, True])
def test_points_at_or_below_zero_share_one_group_and_leave_the_rest_as_it_was(
    below: list[float], descending: bool
):
    """No logarithmic axis has a place for them: their extremes are kept, in
    the budget, and each positive decade keeps its share."""
    f = np.concatenate((below, _F))
    y = np.concatenate((np.arange(len(below)) + 50.0, _db(_F)))
    if descending:
        f, y = f[::-1], y[::-1]
    x, ys = downsample_minmax(f, y, 400, "log")
    if descending:
        x, ys = x[::-1], ys[::-1]
    assert len(x) <= 400
    assert x[:2].tolist() == [below[0], below[-1]]
    assert ys[:2].tolist() == [50.0, 50.0 + len(below) - 1]
    alone = downsample_minmax(_F, _db(_F), 398, "log")
    np.testing.assert_array_equal(x[2:], alone[0])
    np.testing.assert_array_equal(np.sort(ys[2:]), np.sort(alone[1]))


@pytest.mark.parametrize("axis", [[-3.0, -2.0, -1.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0]])
def test_an_axis_with_no_span_to_divide_keeps_its_extremes(axis: list[float]):
    x, y = downsample_minmax(np.array(axis), np.array([1.0, 3.0, 2.0]), 2, "log")
    assert (x.tolist(), y.tolist()) == ([axis[0], axis[-1]], [1.0, 3.0])


def _in_equal_steps(x: np.ndarray, y: np.ndarray, budget: int) -> tuple[list, list]:
    """The thinning of a linear axis written out sample by sample."""
    spans = min(budget // 2, len(x))
    edges = np.linspace(x[0], x[-1], spans + 1)
    held: dict[int, list[float]] = {}
    for at, value in zip(x, y, strict=True):
        held.setdefault(sum(1 for e in edges[1:-1] if e <= at), []).append(value)
    xs = [edge for k in held for edge in (edges[k], edges[k + 1])]
    return xs, [v for values in held.values() for v in (min(values), max(values))]


async def test_a_transient_is_thinned_in_equal_steps_of_time(
    state_no_sim: SessionState, work_dir: Path
):
    """A recorded transient over its budget: the values a reply sent before a
    frequency axis was thinned apart: each value exactly, at the same times."""
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    args = {"sources": [{"path": str(raw)}], "budget": 200_000}

    async def value(points: int) -> dict[str, Any]:
        recipe = {"key": "w", "metric": "waveform", "signals": ["V(out)"], "max_points": points}
        data = (
            await handle_analyze_results(
                AnalyzeResultsInput.model_validate({**args, "recipes": [recipe]}), state_no_sim
            )
        ).structured_content
        assert data is not None
        return data["results"]["w"]["values"][0]["value"]

    whole, thin = await value(2000), await value(100)
    assert whole["points_returned"] == whole["points_total"] > 100
    assert "x_scale" not in whole and "x_scale" not in thin
    x, y = np.array(whole["x"]), np.array(whole["series"][0]["y"])
    expected = _in_equal_steps(x, y, 100)
    assert thin["x"] == pytest.approx(expected[0], rel=1e-12)
    assert thin["series"][0]["y"] == expected[1]


# --- the scale ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("analysis", "quantity", "log_x", "scale"),
    [
        *((shaped, "frequency", asked, "log") for shaped in sorted(AC_SHAPED) for asked in (None, True, False)),
        ("noise", "frequency", None, "log"),
        ("noise", "frequency", False, "linear"),
        ("disto", "frequency", None, "log"),
        ("sens_ac", "frequency", None, "log"),
        ("transient", "time", None, "linear"),
        ("transient", "time", True, "log"),
        ("dc", "swept_variable", None, "linear"),
    ],
)
def test_the_scale_an_axis_is_drawn_in(
    analysis: Analysis, quantity: str, log_x: bool | None, scale: str
):
    assert axis_scale(analysis, quantity, log_x=log_x) == scale


# --- the chart and the replies ------------------------------------------------

_SWEEPS: dict[str, tuple[str, Callable[[np.ndarray], np.ndarray], Callable[[Any], np.ndarray]]] = {
    "AC Analysis": ("magnitude_db", _low_pass, _db),
    "Frequency Response Analysis": ("magnitude_db", _low_pass, _db),
    "Noise Spectral Density Curves": (
        "y",
        lambda f: np.abs(_low_pass(f)),
        lambda f: np.abs(_low_pass(np.asarray(f))),
    ),
}


@pytest.mark.parametrize("plot", _SWEEPS)
@pytest.mark.parametrize("budget", [1400, 4000])
async def test_the_chart_draws_every_decade(
    state_no_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    plot: str,
    budget: int,
):
    """At each limit a chart is drawn at, for a sweep of one point more than
    the picture's and for one over the widget's too."""
    monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
    _, response, curve = _SWEEPS[plot]
    for points in (1401, 7001):
        f = np.geomspace(1.0, 1e7, points)
        raw = _write(work_dir / f"s{points}.raw", plot, f, {"v(out)": response(f)})
        spec = _widget_spec(
            await _plot_result(
                state_no_sim,
                path=str(raw),
                dialect="ngspice",
                signals=["v(out)"],
                max_points=budget,
            )
        )
        assert spec is not None and spec["x"]["scale"] == "log"
        x, y = spec["panels"][0]["tables"][0]
        assert len(x) == points if points <= budget else len(x) <= budget
        assert min(_per_decade(x)) >= 0.9 * min(points, budget) / 7
        _follows(np.array(x), np.array(y), min(points, budget) // 2, curve)


async def test_a_margin_mark_lies_on_the_thinned_curve(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A loop that crosses over at 43 Hz, in a decade the chart kept no point
    of when it was thinned in equal steps."""
    monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
    loop = 5 / ((1 + 1j * _F / 10) * (1 + 1j * _F / 100) * (1 + 1j * _F / 1000))
    raw = _write(work_dir / "loop.raw", "AC Analysis", _F, {"v(out)": loop})
    spec = _widget_spec(
        await _plot_result(
            state_no_sim,
            path=str(raw),
            dialect="ngspice",
            signals=["v(out)"],
            max_points=1400,
            marks=[{"key": "m", "metric": "stability", "signal": "v(out)"}],
        )
    )
    assert spec is not None
    seen = 0
    for panel in spec["panels"]:
        x, y = (np.array(row) for row in panel["tables"][0])
        order = np.argsort(x, kind="stable")
        for mark in panel["marks"]:
            if mark["type"] != "dot":
                continue
            drawn = np.interp(np.log(mark["x"]), np.log(x[order]), y[order])
            # One span is 0.01 decade; no curve here is steeper than 60 dB or
            # 180 degrees a decade, so two spans are under 2 of either.
            assert mark["y"] == pytest.approx(drawn, abs=2.0)
            seen += 1
    assert seen >= 2


@pytest.mark.parametrize("plot", _SWEEPS)
@pytest.mark.parametrize("descending", [False, True])
async def test_a_reply_keeps_every_decade_when_it_is_thinned_and_thinned_again(
    state_no_sim: SessionState, work_dir: Path, plot: str, descending: bool
):
    field, response, _ = _SWEEPS[plot]
    f = _F[::-1] if descending else _F
    peak = response(f).copy()
    peak[np.argmin(abs(f - 20.0))] *= 30  # one sample, in the second decade
    raw = _write(work_dir / "s.raw", plot, f, {"v(a)": response(f), "v(b)": peak})

    whole = await _inline(state_no_sim, raw, ["v(a)", "v(b)"])
    first = await _inline(state_no_sim, raw, ["v(a)", "v(b)"], max_points=400)
    second = redraw_series(json.loads(json.dumps(first)), 100)

    assert whole["points_returned"] == 1401 and whole["x_scale"] == "log"
    for value, budget in ((first, 400), (second, 100)):
        assert value["x_scale"] == "log"
        assert value["points_returned"] == len(value["x"]) <= budget
        assert min(_per_decade(value["x"])) >= 0.8 * budget / 7
        for full, thin in zip(whole["series"], value["series"], strict=True):
            assert len(thin[field]) == len(value["x"])
            assert (min(thin[field]), max(thin[field])) == (min(full[field]), max(full[field]))


async def test_a_value_stored_before_it_named_its_scale_is_thinned_as_it_was(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _write(work_dir / "s.raw", "AC Analysis", _F, {"v(out)": _low_pass(_F)})
    value = await _inline(state_no_sim, raw, ["v(out)"])
    del value["x_scale"]
    y = np.array(value["series"][0]["magnitude_db"])
    kept, expected = downsample_minmax(np.array(value["x"]), y, 100, "linear")
    again = redraw_series(value, 100)
    assert again["x"] == kept.tolist()
    assert again["series"][0]["magnitude_db"] == expected.tolist()


async def test_each_step_is_thinned_on_the_points_its_steps_share(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A stepped sweep: every step has the same axis, so the chart sends it
    once, thinned, for all of them. Each step holds 81 points."""
    monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
    raw = stage_recorded_fixture(work_dir, "ltspice_step_ac")
    whole, thin = [
        _widget_spec(
            await _plot_result(
                state_no_sim, path=str(raw), signals=["V(out)"], max_points=points
            )
        )
        for points in (4000, 40)
    ]
    assert whole is not None and thin is not None
    for before, after in zip(whole["panels"], thin["panels"], strict=True):
        assert len(after["series"]) == len(before["series"]) > 1
        assert len(after["tables"]) == len(before["tables"]) == 1
        assert len(after["tables"][0][0]) <= 40 < len(before["tables"][0][0])
        ratios = np.diff(np.log(after["tables"][0][0][0::2]))
        assert ratios == pytest.approx(ratios[0], rel=1e-6)
        for full, kept in zip(before["tables"][0][1:], after["tables"][0][1:], strict=True):
            assert (min(kept), max(kept)) == (min(full), max(full))


async def test_a_chart_of_two_sources_is_thinned_and_drawn_in_the_logarithmic_scale(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
    sources = []
    for label in ("before", "after"):
        raw = _write(work_dir / f"{label}.raw", "AC Analysis", _F, {"v(out)": _low_pass(_F)})
        sources.append({"path": str(raw), "dialect": "ngspice", "label": label})
    spec = _widget_spec(
        await _plot_result(state_no_sim, sources=sources, signals=["v(out)"], max_points=1400)
    )
    assert spec is not None and spec["x"]["scale"] == "log"
    for panel in spec["panels"]:
        assert panel["x_scale"] == "log" and len(panel["series"]) == 2
        for table in panel["tables"]:
            assert len(table[0]) <= 1400 and min(_per_decade(table[0])) >= 0.9 * 200


@pytest.mark.parametrize(("log_x", "scale"), [(None, "log"), (True, "log"), (False, "linear")])
async def test_the_plot_recipe_draws_noise_in_the_scale_it_asks_for(
    state_no_sim: SessionState, work_dir: Path, log_x: bool | None, scale: str
):
    raw = _write(
        work_dir / "n.raw", "Noise Spectral Density Curves", _F, {"v(out)": abs(_low_pass(_F))}
    )
    recipe = {"key": "p", "metric": "plot", "signals": ["v(out)"], "log_x": log_x}
    args = AnalyzeResultsInput.model_validate(
        {"sources": [{"path": str(raw), "dialect": "ngspice"}], "recipes": [recipe]}
    )
    data = (await handle_analyze_results(args, state_no_sim)).structured_content
    assert data is not None
    ((row,),) = [entry["values"] for entry in data["results"].values()]
    assert _blob({"path": row["value"]["artifact"]["path"]})["x"]["scale"] == scale


# --- points a logarithmic axis has no place for --------------------------------


def _noise_from(path: Path, *start: float) -> Path:
    """A noise result whose sweep starts with ``start``, then 100 Hz to 100 kHz."""
    f = np.concatenate((start, np.geomspace(100.0, 1e5, 301)))
    y = 1e-6 / np.sqrt(1 + (f / 3e3) ** 2)
    return _write(path, "Noise Spectral Density Curves", f, {"v(out)": y})


def _transient(path: Path) -> Path:
    """1,001 points of a transient from t = 0."""
    t = np.linspace(0.0, 1e-3, 1001)
    path.write_bytes(
        ngspice_binary_raw(
            list(zip(t.tolist(), (1 - np.exp(-t / 1e-4)).tolist(), strict=True)),
            ["time", "v(out)"],
            declared=len(t),
        )
    )
    return path


async def _plot_recipe(state: SessionState, raw: Path, **recipe: Any) -> dict[str, Any]:
    args = AnalyzeResultsInput.model_validate(
        {
            "sources": [{"path": str(raw), "dialect": "ngspice"}],
            "recipes": [{"key": "p", "metric": "plot", "signals": ["v(out)"], **recipe}],
        }
    )
    data = (await handle_analyze_results(args, state)).structured_content
    assert data is not None
    return data


async def _off_axis_page(state: SessionState, work_dir: Path, source: str) -> tuple[Path, str]:
    """The page drawn for ``source`` and what its reply says of the points left out."""
    if source == "transient":
        data = await _plot_recipe(state, _transient(work_dir / "t.raw"), log_x=True)
        entry = data["results"]["p"]
        (said,) = entry["warnings"]
        return Path(entry["values"][0]["value"]["artifact"]["path"]), said
    reply = await _chart(state, path=str(_noise_from(work_dir / "n.raw", 0.0)), dialect="ngspice")
    (said,) = [o["detail"] for o in reply["observations"] if o["code"] == "off_log_axis"]
    return Path(reply["path"]), said


async def _chart(state: SessionState, **kwargs: Any) -> dict[str, Any]:
    data = (await _plot_result(state, signals=["v(out)"], **kwargs)).structured_content
    assert data is not None
    return data


@pytest.mark.parametrize(("source", "drawn"), [("transient", 1000), ("noise", 301)])
async def test_a_chart_on_a_logarithmic_axis_draws_the_points_above_zero_and_counts_the_rest(
    state_no_sim: SessionState, work_dir: Path, source: str, drawn: int
):
    page, said = await _off_axis_page(state_no_sim, work_dir, source)
    spec = _blob({"path": str(page)})
    assert spec["x"]["scale"] == "log"
    ((x, y),) = [panel["tables"][0] for panel in spec["panels"]]
    assert len(x) == len(y) == drawn and min(x) > 0
    assert said.startswith("1 point(s) at or below 0 on the x axis are not drawn")

    # The limits the page takes from those points give its ticks.
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the page's tick functions are not run")
    script = work_dir / "ticks.js"
    script.write_text(
        f"{TICK_JS}\nprocess.stdout.write(JSON.stringify("
        f"[logTicks({min(x)!r}, {max(x)!r}), logMinorTicks({min(x)!r}, {max(x)!r})]));\n",
        encoding="utf-8",
    )
    done = await asyncio.to_thread(
        subprocess.run, [node, str(script)], capture_output=True, check=True, timeout=60
    )
    major, minor = json.loads(done.stdout)
    assert len(major) >= 3 and len(minor) > len(major)
    assert all(min(x) <= tick <= max(x) * (1 + 1e-9) for tick in (*major, *minor))


@pytest.mark.parametrize("source", ["transient", "noise"])
async def test_the_page_of_a_chart_with_a_point_at_zero_holds_a_chart(
    state_no_sim: SessionState, work_dir: Path, source: str
):
    node = _node_with_playwright()
    page, _ = await _off_axis_page(state_no_sim, work_dir, source)
    script = work_dir / "open.js"
    script.write_text(
        """
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(process.argv[2]);
  await page.waitForFunction(() => document.querySelectorAll('.legend').length > 0);
  const inked = await page.evaluate(() => {
    const canvas = document.querySelector('.u-wrap canvas');
    if (!canvas) return 0;
    const px = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
    let count = 0;
    for (let i = 3; i < px.length; i += 4) if (px[i]) count += 1;
    return count;
  });
  await browser.close();
  process.stdout.write(JSON.stringify({ errors, inked }));
})();
""",
        encoding="utf-8",
    )
    done = await asyncio.to_thread(
        subprocess.run,
        [node, str(script), page.as_uri()],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    found = json.loads(done.stdout)
    assert found["errors"] == []
    assert found["inked"] > 1000


async def test_the_picture_draws_the_points_the_page_draws(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A point at 0 Hz changes no byte of the picture, and no point of the page
    or the widget: each is that of the same sweep without it."""
    monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
    drawn = []
    for name, start in (("with", (0.0,)), ("without", ())):
        folder = work_dir / name
        folder.mkdir()
        raw = _noise_from(folder / "n.raw", *start)
        result = await _plot_result(
            state_no_sim, path=str(raw), dialect="ngspice", signals=["v(out)"], attach_plot=True
        )
        data = result.structured_content
        assert data is not None and data["image_path"]
        assert ("off_log_axis" in {o["code"] for o in data.get("observations", [])}) == bool(start)
        page = _blob(data)
        assert _widget_spec(result) == page
        drawn.append((await asyncio.to_thread(Path(data["image_path"]).read_bytes), page))
    assert drawn[0] == drawn[1]


async def test_a_chart_on_a_logarithmic_axis_with_no_point_above_zero_is_refused(
    state_no_sim: SessionState, work_dir: Path
):
    f = np.array([-3.0, -2.0, -1.0, 0.0])
    raw = _write(work_dir / "n.raw", "Noise Spectral Density Curves", f, {"v(out)": f + 9})
    with pytest.raises(ResultError, match=r"No point to draw has a .* above 0"):
        await _chart(state_no_sim, path=str(raw), dialect="ngspice")
    data = await _plot_recipe(state_no_sim, raw, log_x=False)
    page = data["results"]["p"]["values"][0]["value"]["artifact"]["path"]
    assert _blob({"path": page})["panels"][0]["tables"][0][0] == f.tolist()


async def test_a_source_with_no_point_above_zero_is_named_and_the_other_drawn(
    state_no_sim: SessionState, work_dir: Path
):
    f = np.array([-2.0, -1.0, 0.0])
    below = _write(work_dir / "b.raw", "Noise Spectral Density Curves", f, {"v(out)": f + 9})
    sources = [
        {"path": str(raw), "dialect": "ngspice", "label": label}
        for raw, label in ((below, "below"), (_noise_from(work_dir / "n.raw"), "above"))
    ]
    data = await _chart(state_no_sim, sources=sources)
    (said,) = [o["detail"] for o in data["observations"] if o["code"] == "off_log_axis"]
    assert said.startswith("3 point(s)") and "No other point is held by below step 0." in said
    (panel,) = _blob(data)["panels"]
    assert len(panel["series"]) == 1 and min(panel["tables"][0][0]) == 100.0


async def test_an_ac_chart_refuses_a_point_at_zero_that_a_transient_and_a_noise_chart_leave_out(
    state_no_sim: SessionState, work_dir: Path
):
    f = np.concatenate(([0.0], np.geomspace(1.0, 1e5, 101)))
    raw = _write(work_dir / "ac.raw", "AC Analysis", f, {"v(out)": _low_pass(f)})
    with pytest.raises(ResultError, match="zero or negative frequencies"):
        await _chart(state_no_sim, path=str(raw), dialect="ngspice")
    for source in ("transient", "noise"):
        page, _ = await _off_axis_page(state_no_sim, work_dir, source)
        assert _blob({"path": str(page)})["panels"][0]["tables"][0][0][0] > 0
