"""What a chart shows: its title, legend, colours and marks.

``plot_waveform`` and the ``plot`` recipe of ``analyze_results`` draw one plot
spec three ways (the widget, the HTML file, the SVG behind the PNG). These
tests run real calls over results files written here, read the spec the HTML
file carries and the SVG drawn from it, and hold them to the rules of the
chart: no run or case id is drawn, no legend label is cut, a series' colour
follows what the points drawn are, and a mark draws only a value the recipe
that ``analyze_results`` runs returned.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import shutil
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from pydantic import ValidationError

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib import chart_style as cs
from ltspice_mcp.lib import now, services
from ltspice_mcp.lib.experiment_types import (
    Completeness,
    ExperimentCase,
    ExperimentJob,
    SourceRecord,
)
from ltspice_mcp.lib.plot_svg import render_plot_svg
from ltspice_mcp.lib.signal_analysis import downsample_minmax
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analysis import PlotWaveformInput, handle_plot_waveform
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from tests import _ltspice_recorded as rec
from tests.conftest import SyncApi, dispatched
from tests.test_plot_waveform import _ui_caps, _widget_spec

_SVG = "{http://www.w3.org/2000/svg}"
_FREQ = np.logspace(1, 7, 601)


def _w(f: float) -> float:
    return 2 * math.pi * f


_S = 2j * math.pi * _FREQ


def _loop(p2: float) -> np.ndarray:
    """A three-pole loop gain of 60 dB whose second pole moves with the load."""
    return 1000 / ((1 + _S / _w(100)) * (1 + _S / _w(p2)) * (1 + _S / _w(2e6)))


#: Five loads given out of order, each with the second pole it moves the loop's to.
_LOADS = {"100m": 500e3, "1m": 20e3, "30m": 200e3, "3m": 50e3, "10m": 100e3}


def _write_ac(path: Path, traces: dict[str, np.ndarray]) -> None:
    from spicelib.raw.raw_write import RawWrite, Trace

    # spicelib writes a complex plot point by point under a fastaccess flag
    # (docs/spicelib_bugs.md, Bug 49).
    writer = RawWrite(plot_name="AC Analysis", fastacces=False)
    writer.add_trace(
        Trace("frequency", _FREQ.astype(complex), whattype="frequency", numerical_type="complex")
    )
    for name, values in traces.items():
        writer.add_trace(Trace(name, values, whattype="voltage", numerical_type="complex"))
    writer.save(path)


def _write_tran(path: Path, t: np.ndarray, traces: dict[str, np.ndarray]) -> None:
    from spicelib.raw.raw_write import RawWrite, Trace

    writer = RawWrite(plot_name="Transient Analysis")
    writer.add_trace(Trace("time", t, whattype="time"))
    for name, values in traces.items():
        writer.add_trace(Trace(name, values, whattype="voltage"))
    writer.save(path)


_T = np.linspace(0.0, 40e-6, 20_001)
#: The load step: 3.3 V until 10 us, a fall over 1 us to 3.1964 V, a linear
#: recovery that enters the ±1 % band of its final 3.3014 V at 11.98 us, then
#: flat. Settling is 1.98 us after the event, the deviation 103.6 mV.
_BAND_LOW = 3.3014 * 0.99
_RISE_END = 11e-6 + (11.98e-6 - 11e-6) * (3.3014 - 3.1964) / (_BAND_LOW - 3.1964)
_LOAD_STEP = np.interp(_T, [0, 10e-6, 11e-6, _RISE_END, 40e-6], [3.3, 3.3, 3.1964, 3.3014, 3.3014])

_STEP_MARK = {
    "key": "ld",
    "metric": "transient_response",
    "signal": "V(out)",
    "mode": "disturbance",
    "event_time": "10u",
    "band_pct": 1,
    "band_of": "final_value",
}
_PM_MARK = {"key": "pm", "metric": "stability", "signal": "V(loop)"}


async def _job(
    state: SessionState,
    work_dir: Path,
    job_id: str,
    cases: list[tuple[dict[str, Any], Callable[[Path], None]]],
) -> ExperimentJob:
    """A finished job whose cases' results ``cases`` write, each with its
    assignments, in a folder of its own."""
    deck = state.working_dir / f"{job_id}.cir"
    deck.write_text(".tran 1m\n.end\n", encoding="utf-8")
    built: list[ExperimentCase] = []
    for index, (assignments, write) in enumerate(cases):
        folder = work_dir / f"{job_id}-{index}"
        folder.mkdir()
        raw = folder / f"ldo_results_{index}.raw"
        write(raw)
        built.append(
            ExperimentCase(
                case_id=f"case-{index:04d}",
                run_index=index,
                circuit="dut",
                circuit_path=deck,
                staged_deck=deck,
                deck_sha256="a" * 64,
                assignments=dict(assignments),
                status="produced",
                raw_file=raw,
                log_file=raw.with_suffix(".log"),
            )
        )
    count = len(built)
    job = ExperimentJob(
        job_id=job_id,
        request_id=f"request-{job_id}",
        fingerprint="fingerprint",
        canonicalizer_version=1,
        control_token="control-token",
        store_path=state.working_dir / f"{job_id}.json",
        cases=built,
        sources=[
            SourceRecord(
                circuit="dut", path=deck, sha256="a" * 64, staged_deck=deck, simulator="ltspice"
            )
        ],
        simulator="LTspice",
        completeness=Completeness(declared=count, expanded=count, submitted=count, produced=count),
        status="completed",
        completed_at=now(),
    )
    for case in job.cases:
        case.steps = await services.read_steps(job, case, state)
    state.add_experiment_job(job, already_persisted=True)
    return job


async def _five_loads(state: SessionState, work_dir: Path, job_id: str = "exp_loads") -> str:
    await _job(
        state,
        work_dir,
        job_id,
        [
            ({"iload": load}, lambda p, p2=p2: _write_ac(p, {"V(loop)": _loop(p2)}))
            for load, p2 in _LOADS.items()
        ],
    )
    return job_id


async def _tran_cases(
    state: SessionState, work_dir: Path, job_id: str, assignments: list[dict[str, Any]]
) -> str:
    t = np.linspace(0.0, 1e-3, 101)
    await _job(
        state,
        work_dir,
        job_id,
        [
            (values, lambda p, k=k: _write_tran(p, t, {"V(out)": np.sin(t * 1e4) + k}))
            for k, values in enumerate(assignments)
        ],
    )
    return job_id


async def _plot_result(state: SessionState, **kwargs: Any):
    kwargs.setdefault("open", False)
    return await handle_plot_waveform(PlotWaveformInput(**kwargs), state)


async def _plot(state: SessionState, **kwargs: Any) -> dict[str, Any]:
    result = await _plot_result(state, **kwargs)
    assert result.structured_content is not None
    return result.structured_content


def _read(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _html(data: dict[str, Any]) -> str:
    return _read(data["path"])


def _blob_of(html: str) -> dict[str, Any]:
    start = html.index('type="application/json">') + len('type="application/json">')
    return json.loads(html[start : html.index("</script>", start)].replace("<\\/", "</"))


def _blob(data: dict[str, Any]) -> dict[str, Any]:
    return _blob_of(_html(data))


def _svg(spec: dict[str, Any]) -> ET.Element:
    return ET.fromstring(render_plot_svg(spec))


def _texts(root: ET.Element) -> list[str]:
    return ["".join(t.itertext()) for t in root.iter(_SVG + "text")]


def _of_class(root: ET.Element, tag: str, cls: str) -> list[ET.Element]:
    return [e for e in root.iter(_SVG + tag) if cls in (e.get("class") or "").split()]


def _roles(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Each series' role, from the first panel (the panels of a Bode pair draw
    the same series)."""
    return [series["role"] for series in spec["panels"][0]["series"]]


def _legend_labels(spec: dict[str, Any]) -> list[str]:
    return [row["label"] for row in spec["legend"]["rows"]]


def _chart_words(spec: dict[str, Any], root: ET.Element) -> list[str]:
    """Every word a reader sees on the chart: the SVG's text and the spec's
    title, subtitle, legend and mark labels the widget draws."""
    words = [*_texts(root), spec["title"], *spec.get("subtitle", [])]
    legend = spec["legend"]
    words += legend.get("columns", [])
    for row in legend["rows"]:
        words += [row["label"], *row.get("cells", [])]
    for panel in spec["panels"]:
        words += [mark.get("label", "") for mark in panel.get("marks", [])]
    return words


async def _analyze(state: SessionState, source: dict, recipe: dict) -> dict[str, Any]:
    """analyze_results over ``source`` with ``recipe``, each row's value whole
    (``include.fields`` naming it), as a mark row returns it."""
    reply = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [source],
                "recipes": [recipe],
                "include": {"fields": ["case_id", "assignments", "value"]},
            }
        ),
        state,
    )
    assert reply.structured_content is not None
    return reply.structured_content


def _rows(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    assert "failures" not in data, data.get("failures")
    return data["results"][key]["values"]


class TestTitle:
    async def test_a_chart_of_one_case_names_no_id(
        self, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        job = await _tran_cases(state_no_sim, work_dir, "exp_ldo_6ef92733", [{"R": 1}])
        data = await _plot(state_no_sim, job_id=job, case_id="case-0000", signals=["V(out)"])
        spec = _blob(data)
        assert spec["title"] == "V(out) · Transient"
        html = _html(data)
        assert "<title>V(out) · Transient</title>" in html
        assert "<h1>V(out) · Transient</h1>" in html
        monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
        widget = _widget_spec(
            await _plot_result(state_no_sim, job_id=job, case_id="case-0000", signals=["V(out)"])
        )
        assert widget is not None
        drawn = [*_texts(_svg(spec)), *_chart_words(widget, _svg(widget))]
        drawn += re.findall(r"<title>(.*?)</title>|<h1>(.*?)</h1>", html)[0]
        for word in drawn:
            for name in (job, "case-0000", "ldo_results_0"):
                assert name not in word, (name, word)

    async def test_a_title_given_is_drawn_as_given_and_escaped(
        self, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        job = await _tran_cases(state_no_sim, work_dir, "exp_t", [{"R": 1}])
        for title in ("Load step", "</script><b>x"):
            data = await _plot(state_no_sim, job_id=job, signals=["V(out)"], title=title)
            html = _html(data)
            assert f"<title>{_esc(title)}</title>" in html
            assert f"<h1>{_esc(title)}</h1>" in html
            assert "</script><b>" not in html
            spec = _blob(data)
            assert spec["title"] == title
            assert title in _texts(_svg(spec))
        monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
        widget = _widget_spec(
            await _plot_result(state_no_sim, job_id=job, signals=["V(out)"], title="Load step")
        )
        assert widget is not None and widget["title"] == "Load step"

    def test_a_title_over_120_characters_is_refused(self):
        with pytest.raises(ValidationError, match="at most 120 characters"):
            PlotWaveformInput(path="x.raw", title="x" * 121)


def _esc(text: str) -> str:
    import html

    return html.escape(text)


class TestLegend:
    async def test_long_labels_are_drawn_whole_below_the_plots(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _tran_cases(
            state_no_sim,
            work_dir,
            "exp_long",
            [
                {"Rload_external": "4.7k", "Cout_esr_series": 0.001},
                {"Rload_external": "10k", "Cout_esr_series": 0.002},
            ],
        )
        data = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(out)"])
        spec = _blob(data)
        svg = render_plot_svg(spec)
        assert "…" not in svg
        root = ET.fromstring(svg)
        texts = _texts(root)
        for label in _legend_labels(spec):
            assert label in texts
            assert "Rload_external" in label and "Cout_esr_series" in label
        bottom = max(
            float(r.get("y", 0)) + float(r.get("height", 0))
            for r in _of_class(root, "rect", "plot-area")
        )
        for text in _of_class(root, "text", "legend-label"):
            assert float(text.get("y", 0)) > bottom

    async def test_an_ordered_sweep_is_blue_in_value_order(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(loop)"])
        spec = _blob(data)
        assert data["palette"] == "blue"
        # Drawn in case order 100m, 1m, 30m, 3m, 10m; coloured in value order.
        assert [r["step"] for r in _roles(spec)] == [8, 0, 6, 2, 4]
        assert {r["scale"] for r in _roles(spec)} == {"blue"}
        assert _legend_labels(spec) == [
            "iload 1m",
            "iload 3m",
            "iload 10m",
            "iload 30m",
            "iload 100m",
        ]
        assert spec["title"] == "V(loop) · AC response"
        assert "iload 1m to 100m, 5 cases" in " ".join(spec["subtitle"])

    async def test_two_signals_in_a_panel_are_coloured_by_signal(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        t = np.linspace(0.0, 1e-3, 101)
        await _job(
            state_no_sim,
            work_dir,
            "exp_two",
            [
                (
                    {"iload": load},
                    lambda p, k=k: _write_tran(p, t, {"V(a)": t * 0 + k, "V(b)": t * 0 - k}),
                )
                for k, load in enumerate(("1m", "2m", "3m"))
            ],
        )
        data = await _plot(state_no_sim, job_id="exp_two", runs="all", panels=[["V(a)", "V(b)"]])
        spec = _blob(data)
        assert data["palette"] == "spectrum"
        series = spec["panels"][0]["series"]
        steps = {s["label"].split(" ")[0]: set() for s in series}
        for s in series:
            steps[s["label"].split(" ")[0]].add(s["role"]["step"])
        assert steps == {"V(a)": {0}, "V(b)": {8}}
        labels = _legend_labels(spec)
        assert len(labels) == 6
        for label in labels:
            assert ("V(a)" in label or "V(b)" in label) and "iload" in label

    async def test_fifty_monte_carlo_cases_are_one_faded_colour(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _tran_cases(
            state_no_sim,
            work_dir,
            "exp_mc",
            [{"R1": 1000 + 1.7 * k, "C1": 1e-9 * (1 + 0.01 * k)} for k in range(50)],
        )
        data = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(out)"])
        spec = _blob(data)
        assert data["palette"] == "many"
        assert {json.dumps(r) for r in _roles(spec)} == {'{"scale": "many", "step": 0}'}
        assert _legend_labels(spec) == ["50 cases"]
        root = _svg(spec)
        for path in _of_class(root, "path", "trace"):
            assert path.get("stroke") == cs.THEMES["light"]["categorical"][0]
            assert float(path.get("stroke-opacity", "1")) == pytest.approx(cs.MANY_OPACITY)


class TestColours:
    @pytest.mark.parametrize(
        ("assignments", "palette", "steps"),
        [
            ([{"corner": c} for c in ("tt", "ff", "ss")], "spectrum", [0, 4, 8]),
            ([{"part": p} for p in ("BSS138", "2N7002", "IRLML6344")], "spectrum", [0, 4, 8]),
            (
                [{"corner": c, "temp": t} for c in ("tt", "ff", "ss") for t in (27, 125)],
                "distinct",
                [0, 1, 2, 3, 4, 5],
            ),
            ([{"p": n} for n in "abcde"], "spectrum", [0, 2, 4, 6, 8]),
            ([{"r": str(k)} for k in range(1, 13)], "many", [0] * 12),
        ],
        ids=["corners", "part names", "corner and temperature", "five unordered", "twelve swept"],
    )
    async def test_the_default_follows_what_the_points_are(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        assignments: list[dict],
        palette: str,
        steps: list[int],
    ):
        job = await _tran_cases(state_no_sim, work_dir, "exp_c", assignments)
        data = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(out)"])
        assert data["palette"] == palette
        assert [r["step"] for r in _roles(_blob(data))] == steps

    async def test_one_series_is_the_middle_blue_and_auto_is_the_default(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _tran_cases(state_no_sim, work_dir, "exp_one", [{"R": 1}])
        omitted = _blob(await _plot(state_no_sim, job_id=job, signals=["V(out)"]))
        auto = _blob(await _plot(state_no_sim, job_id=job, signals=["V(out)"], palette="auto"))
        assert _roles(omitted) == [{"scale": "blue", "step": 4}]
        assert omitted == auto

    async def test_four_signals_in_a_panel_follow_the_order_asked(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        t = np.linspace(0.0, 1e-3, 101)
        raw = work_dir / "four.raw"
        _write_tran(
            raw, t, {name: t * 0 + k for k, name in enumerate(("V(a)", "V(b)", "V(c)", "V(d)"))}
        )
        data = await _plot(state_no_sim, path=str(raw), panels=[["V(d)", "V(a)", "V(c)", "V(b)"]])
        spec = _blob(data)
        assert data["palette"] == "spectrum"
        by_signal = {s["label"]: s["role"]["step"] for s in spec["panels"][0]["series"]}
        assert by_signal == {"V(d)": 0, "V(a)": 3, "V(c)": 5, "V(b)": 8}

    @pytest.mark.parametrize(
        ("palette", "scale", "steps"),
        [
            ("blue", "blue", [8, 0, 6, 2, 4]),
            ("spectrum", "spectrum", [8, 0, 6, 2, 4]),
            ("distinct", "distinct", [4, 0, 3, 1, 2]),
        ],
    )
    async def test_a_named_palette_on_the_five_loads(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        palette: str,
        scale: str,
        steps: list[int],
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(
            state_no_sim, job_id=job, runs="all", signals=["V(loop)"], palette=palette
        )
        assert data["palette"] == palette
        roles = _roles(_blob(data))
        assert {r["scale"] for r in roles} == {scale}
        assert [r["step"] for r in roles[:5]] == steps

    async def test_blue_on_corners_follows_drawing_order(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _tran_cases(
            state_no_sim, work_dir, "exp_k", [{"corner": c} for c in ("tt", "ff", "ss")]
        )
        data = await _plot(
            state_no_sim, job_id=job, runs="all", signals=["V(out)"], palette="blue"
        )
        assert [r["step"] for r in _roles(_blob(data))] == [0, 4, 8]

    async def test_a_palette_that_cannot_colour_the_chart_is_refused_before_drawing(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        with pytest.raises(
            ValidationError, match="palette must be one of auto, blue, spectrum, distinct"
        ):
            PlotWaveformInput(path="x.raw", palette="rainbow")  # type: ignore[arg-type]
        job = await _tran_cases(
            state_no_sim, work_dir, "exp_12", [{"r": str(k)} for k in range(1, 13)]
        )
        out = work_dir / "charts"
        for palette, size, groups, cases in (
            ("blue", 9, 12, "all"),
            ("distinct", 8, 9, list(range(9))),
        ):
            with pytest.raises(ResultError) as refused:
                await _plot(
                    state_no_sim,
                    job_id=job,
                    runs=cases,
                    signals=["V(out)"],
                    palette=palette,
                    out_dir=str(out),
                )
            message = str(refused.value)
            assert f'palette="{palette}" has {size} colours' in message
            assert f"{groups} series groups" in message and 'palette="auto"' in message
        assert not out.exists() or not any(out.iterdir())


class TestStabilityMarks:
    async def test_crossovers_are_marked_with_the_recipe_values(
        self, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(
            state_no_sim, job_id=job, runs="all", signals=["V(loop)"], marks=[_PM_MARK]
        )
        expected = _rows(
            await _analyze(state_no_sim, {"job_id": job, "runs": "all"}, _PM_MARK), "pm"
        )
        by_case = {row["case_id"]: row for row in expected}
        assert len(data["marks"]) == 5
        for row in data["marks"]:
            assert row["key"] == "pm" and row["metric"] == "stability"
            said = by_case[row["case_id"]]["value"]
            # Warnings are said once in the reply's observations.
            assert row["value"] == {k: v for k, v in said.items() if k != "warnings"}

        spec = _blob(data)
        root = _svg(spec)
        frequencies = sorted(
            margin["frequency_hz"]
            for row in expected
            for field in ("phase_margins", "gain_margins")
            for margin in row["value"][field]
        )
        assert len(frequencies) == 10
        for panel in ("magnitude", "phase"):
            dots = [
                e
                for e in _of_class(root, "circle", "mark-dot")
                if e.get("data-panel-kind") == panel
            ]
            assert sorted(float(e.get("data-x", "nan")) for e in dots) == pytest.approx(
                frequencies
            )
        legend = spec["legend"]
        assert legend["columns"] == [
            "Phase margin",
            "Crossover",
            "Gain margin",
            "Phase crossing",
        ]
        by_label = {row["label"]: row["cells"] for row in legend["rows"]}
        for load in _LOADS:
            case = next(c for c in expected if c["assignments"]["iload"] == load)
            margin, crossover, gain_margin, crossing = by_label[f"iload {load}"]
            assert float(margin.rstrip("°")) == pytest.approx(
                case["value"]["phase_margin_worst_deg"], abs=0.05
            )
            assert float(gain_margin.removesuffix(" dB").replace("−", "-")) == pytest.approx(
                case["value"]["gain_margin_worst_db"], abs=0.05
            )
            for text, field in ((crossover, "phase_margins"), (crossing, "gain_margins")):
                number, unit = text.split(" ")
                scale = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6}[unit]
                # A column's numbers share a prefix and decimals: half its last digit.
                half = 0.5 * 10.0 ** -len(number.partition(".")[2]) * scale
                assert half <= 500.0
                assert float(number) * scale == pytest.approx(
                    case["value"][field][0]["frequency_hz"], rel=1e-9, abs=half
                )
        # A mark draws a value the recipe returned, and only such a value.
        rows = {(r["case_id"]): r for r in data["marks"]}
        for panel in spec["panels"]:
            for mark in panel.get("marks", []):
                if "field" in mark:
                    row = rows[mark["case_id"]]
                    assert row["value"].get(mark["field"]), mark
        assert not any(w for w in _chart_words(spec, root) if _judgement(w)), (
            "a judgement is drawn"
        )
        monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
        widget = _widget_spec(
            await _plot_result(
                state_no_sim, job_id=job, runs="all", signals=["V(loop)"], marks=[_PM_MARK]
            )
        )
        assert widget is not None
        assert not any(w for w in _chart_words(widget, _svg(widget)) if _judgement(w))

    async def test_a_loop_crossing_unity_at_a_peak_marks_each_crossing_signed(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """The gain falls through 0 dB near 100 kHz, and its peak at 2 MHz
        crosses back over and down again, less than a tenth of a decade apart."""
        raw = work_dir / "peak.raw"
        h = (
            1000
            / (1 + _S / _w(100))
            / (1 + _S / (100 * _w(2e6)) + (_S / _w(2e6)) ** 2)
            * np.exp(-_S * 150e-9)
        )
        _write_ac(raw, {"V(loop)": h})
        data = await _plot(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_PM_MARK])
        (row,) = data["marks"]
        margins = [pm["margin_deg"] for pm in row["value"]["phase_margins"]]
        assert len(margins) == 3 and min(margins) < 0 < max(margins)
        spec = _blob(data)
        root = _svg(spec)
        bars = _of_class(root, "line", "mark-bar")
        # The gain margins' bars start on the 0 dB line, in the magnitude panel.
        gains = [b for b in bars if float(b.get("data-y0", "nan")) == 0.0]
        assert [float(b.get("data-y1", "nan")) for b in gains] == pytest.approx(
            [-gm["margin_db"] for gm in row["value"]["gain_margins"]]
        )
        bars = [b for b in bars if b not in gains]
        assert len(bars) == 3
        # A bar ends on the phase curve, which the delay takes past -360 degrees
        # by the last crossing: a turn below that margin's own -180.
        ends = [float(b.get("data-y1", "nan")) for b in bars]
        assert ends == pytest.approx([margins[0] - 180, margins[1] - 180, margins[2] - 180 - 360])
        assert min(margins) == margins[1]
        (cells,) = [r["cells"] for r in spec["legend"]["rows"]]
        assert cells[0] == ", ".join(f"{m:.1f}°".replace("-", "−") for m in margins)
        assert not any(w for w in _chart_words(spec, root) if _judgement(w))

    async def test_a_loop_below_unity_draws_no_crossover(
        self, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        raw = work_dir / "low.raw"
        _write_ac(raw, {"V(loop)": 0.5 / (1 + _S / _w(1e3))})
        data = await _plot(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_PM_MARK])
        assert data["marks_not_drawn"] == [
            {"key": "pm", "mark": "crossover", "reason": "no_unity_crossing"}
        ]
        spec = _blob(data)
        root = _svg(spec)
        assert not _of_class(root, "circle", "mark-dot")
        assert not _of_class(root, "line", "mark-bar")
        assert spec["legend"]["rows"][0]["cells"] == [cs.NO_VALUE] * 4
        monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
        widget = _widget_spec(
            await _plot_result(state_no_sim, path=str(raw), signals=["V(loop)"], marks=[_PM_MARK])
        )
        assert widget is not None
        kinds = {mark["type"] for panel in widget["panels"] for mark in panel.get("marks", [])}
        assert not kinds & {"dot", "bar"}

    async def test_reference_labels_and_texts_stay_clear(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(
            state_no_sim, job_id=job, runs="all", signals=["V(loop)"], marks=[_PM_MARK]
        )
        root = _svg(_blob(data))
        traces = [_points(p.get("d", "")) for p in _of_class(root, "path", "trace")]
        labels = _of_class(root, "text", "ref-label")
        assert {"".join(t.itertext()) for t in labels} == {"0 dB", "−180°"}
        for label in labels:
            box = _box(label)
            for line in traces:
                assert not _crosses(box, line), "".join(label.itertext())
        _assert_no_overlap(root)

    async def test_each_series_draws_its_gain_margin_in_its_own_colour(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(
            state_no_sim, job_id=job, runs="all", signals=["V(loop)"], marks=[_PM_MARK]
        )
        spec = _blob(data)
        margins = {r["case_id"]: r["value"]["gain_margins"][0]["margin_db"] for r in data["marks"]}
        assert len(set(margins.values())) == 5
        magnitude = spec["panels"][0]
        bars = [m for m in magnitude["marks"] if m["type"] == "bar"]
        assert {m["case_id"]: m["y1"] for m in bars} == {c: -gm for c, gm in margins.items()}
        roles = {s["index"]: s["role"] for s in magnitude["series"]}
        assert len({m["series"] for m in bars}) == 5
        assert all(m["role"] == roles[m["series"]] for m in bars)


class TestStepMarks:
    async def test_the_load_step_is_marked_with_the_recipe_values(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "load_step.raw"
        _write_tran(raw, _T, {"V(out)": _LOAD_STEP})
        data = await _plot(state_no_sim, path=str(raw), signals=["V(out)"], marks=[_STEP_MARK])
        (row,) = data["marks"]
        value = row["value"]
        assert value["settling_time"] == pytest.approx(1.98e-6, rel=1e-3)
        spec = _blob(data)
        root = _svg(spec)
        (dot,) = _of_class(root, "circle", "mark-dot")
        assert float(dot.get("data-x", "nan")) == value["min_time"]
        assert float(dot.get("data-y", "nan")) == value["min_value"]
        (band,) = _of_class(root, "rect", "mark-band")
        assert float(band.get("data-x0", "nan")) == value["event_time"]
        assert float(band.get("data-y0", "nan")) == pytest.approx(
            value["final_value"] - value["band"]
        )
        assert float(band.get("data-y1", "nan")) == pytest.approx(
            value["final_value"] + value["band"]
        )
        (dim,) = _of_class(root, "line", "mark-dim")
        assert float(dim.get("data-x0", "nan")) == value["event_time"]
        assert float(dim.get("data-x1", "nan")) == pytest.approx(
            value["event_time"] + value["settling_time"]
        )
        texts = _texts(root)
        assert "3.1964 V (−103.6 mV)" in texts
        assert "1.98 µs to within ±1 % of final" in texts
        _assert_no_overlap(root)
        assert not any(w for w in _chart_words(spec, root) if _judgement(w))

    async def test_a_window_that_ends_unsettled_draws_no_settling(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "load_step.raw"
        _write_tran(raw, _T, {"V(out)": _LOAD_STEP})
        # The level read at the end still moves by more than 0.1 % there.
        mark = {**_STEP_MARK, "band_pct": 0.1, "window": {"end": "11.5u"}}
        data = await _plot(state_no_sim, path=str(raw), signals=["V(out)"], marks=[mark])
        assert {"key": "ld", "mark": "settling", "reason": "not_in_band_at_end"} in data[
            "marks_not_drawn"
        ]
        spec = _blob(data)
        root = _svg(spec)
        assert not _of_class(root, "line", "mark-dim")
        assert not any("to within" in t for t in _texts(root))
        assert _of_class(root, "circle", "mark-dot")
        assert _of_class(root, "rect", "mark-band")
        (row,) = spec["legend"]["rows"]
        assert row["cells"][-1] == cs.NO_VALUE


class TestMarkRefusals:
    async def test_a_mark_on_a_signal_not_drawn_is_refused(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "loop.raw"
        _write_ac(raw, {"V(loop)": _loop(1e5), "V(other)": _loop(2e5)})
        with pytest.raises(ResultError, match=re.escape("V(loop)")) as refused:
            await _plot(
                state_no_sim,
                path=str(raw),
                signals=["V(loop)"],
                marks=[{**_PM_MARK, "signal": "V(other)"}],
            )
        assert "V(other)" in str(refused.value)

    async def test_stability_on_a_transient_is_refused_as_analyze_results_refuses_it(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "load_step.raw"
        _write_tran(raw, _T, {"V(out)": _LOAD_STEP})
        mark = {**_PM_MARK, "signal": "V(out)"}
        said = await _analyze(state_no_sim, {"path": str(raw)}, mark)
        message = said["failures"][0]["message"] if "failures" in said else json.dumps(said)
        with pytest.raises(ResultError) as refused:
            await _plot(state_no_sim, path=str(raw), signals=["V(out)"], marks=[mark])
        assert message in str(refused.value)

    def test_an_unknown_metric_is_refused_with_the_two_allowed(self):
        with pytest.raises(ValidationError) as refused:
            PlotWaveformInput.model_validate(
                {"path": "x.raw", "marks": [{"key": "t", "metric": "thd", "signal": "V(out)"}]}
            )
        assert "stability" in str(refused.value) and "transient_response" in str(refused.value)


def _stage_fra(work_dir: Path, run: str, *, log: bool) -> Path:
    """The recorded frequency response analysis ``run`` (LTspice 26), its
    results file with or without the log beside it."""
    for suffix in (".fra_1.raw", ".raw", *((".log",) if log else ())):
        shutil.copyfile(
            rec.recorded("ltspice26", f"raw/{run}{suffix}"), work_dir / f"{run}{suffix}"
        )
    return work_dir / f"{run}.fra_1.raw"


def _said_of(observations: list[dict[str, Any]], code: str) -> list[tuple[str, str, str]]:
    return [(o["code"], o["kind"], o["detail"]) for o in observations if o["code"] == code]


class TestMarksRelayWhatTheRecipeSaid:
    """A mark's recipe runs as analyze_results runs it, and the chart's reply
    says what that tool says of the value beside it: each observation that
    limits or qualifies the value, once, named by code on the mark's row, and
    the value's quality codes in its value."""

    @pytest.mark.parametrize(
        ("run", "log", "code", "steps"),
        [
            # LTspice printed +90.6295° and +90.1991° for @1 (raw/fra_step.log);
            # gain_1's own margins are 180° away, so each step is flagged, in
            # words of its own.
            ("fra_step", True, "fra_margin_differs", [[0], [1]]),
            # Read alone, the results file has no printed margin to compare
            # with. It is not stepped, so its row names no step.
            ("fra", False, "fra_margin_not_checked", [[None]]),
        ],
    )
    async def test_a_stability_mark_on_fra_results_carries_the_margin_check(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        run: str,
        log: bool,
        code: str,
        steps: list[list[int | None]],
    ):
        raw = _stage_fra(work_dir, run, log=log)
        mark = {"key": "st", "metric": "stability", "signal": "gain_1"}
        analysis = await dispatched(
            state_no_sim,
            "analyze_results",
            sources=[{"path": str(raw)}],
            recipes=[mark],
            all_steps=True,
        )
        chart = await dispatched(
            state_no_sim,
            "plot_waveform",
            path=str(raw),
            signals=["gain_1"],
            marks=[mark],
            open=False,
        )
        expected = _said_of(analysis["observations"], code)
        assert len(expected) == len(steps), "the premise: analyze_results flags the steps"
        # The same observations, each once, naming the mark's row it was made of.
        assert _said_of(chart["observations"], code) == expected
        made = [o for o in chart["observations"] if o["code"] == code]
        assert [o["evidence"]["mark"] for o in made] == ["st"] * len(steps)
        assert [[row.get("step") for row in o["evidence"]["rows"]] for o in made] == steps
        assert [row["observation_codes"] for row in chart["marks"]] == [[code]] * len(
            chart["marks"]
        )
        # Said once: not again in the row's value. The number is unchanged.
        assert all("observations" not in row["value"] for row in chart["marks"])
        if log:
            assert [round(r["value"]["phase_margin_worst_deg"], 2) for r in chart["marks"]] == [
                round(90.6295 - 180, 2),
                round(90.1991 - 180, 2),
            ]

    async def test_a_step_response_mark_keeps_its_quality_codes_and_adds_no_observation(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """A ringing staircase paused flat on its last plateau enters the
        settle band at 35 ns, 5 ns before a 40 ns window ends, so the dwell gate leaves
        the settling time out with ``settling_dwell_near_window_end`` and a
        warning; the peak of 5 V is still drawn. The recipe makes no
        observation, so the chart adds none: its warning is said once as a
        ``mark_recipe_warning``, and no row names a code."""
        raw = work_dir / "stair.raw"
        t = np.linspace(0, 40e-9, 2001)
        levels = np.array([0.0, 5.0, 2.0, 4.5, 2.5, 4.2, 2.8, 4.109])
        _write_tran(raw, t, {"V(out)": levels[np.minimum((t // 5e-9).astype(int), 7)]})
        mark = {"key": "st", "metric": "transient_response", "signal": "V(out)", "mode": "step"}
        chart = await dispatched(
            state_no_sim, "plot_waveform", path=str(raw), signals=["V(out)"], marks=[mark]
        )
        (row,) = chart["marks"]
        assert row["value"]["peak_value"] == 5.0
        assert "settling_dwell_near_window_end" in row["value"]["quality"]
        (said,) = _rows(await _analyze(state_no_sim, {"path": str(raw)}, mark), "st")
        assert row["value"]["quality"] == said["value"]["quality"]
        assert "observations" not in said["value"]
        assert "observation_codes" not in row
        warned = [o for o in chart["observations"] if o["code"] == "mark_recipe_warning"]
        assert warned and all(o["detail"].startswith("st: ") for o in warned)
        assert not [o for o in chart["observations"] if "mark" in (o.get("evidence") or {})]


class TestReply:
    async def test_a_chart_without_marks_has_no_marks(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(loop)"])
        assert "marks" not in data and "marks_not_drawn" not in data
        marked = await _plot(
            state_no_sim, job_id=job, runs="all", signals=["V(loop)"], marks=[_PM_MARK]
        )
        for row in marked["marks"]:
            assert {"case_id", "run_index", "key", "metric", "value"} <= set(row)

    async def test_corner_markers_are_quiet_and_the_out_of_phase_fact_is_a_sentence(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "rhp.raw"
        _write_ac(raw, {"V(out)": (1 - _S / _w(5e3)) / (1 + _S / _w(500)) ** 2})
        data = await _plot(state_no_sim, path=str(raw), signals=["V(out)"])
        spec = _blob(data)
        assert spec["annotations"]
        assert "Out-of-phase zero or delay in the response" in spec["subtitle"]
        svg = render_plot_svg(spec)
        assert "OUT-OF-PHASE" not in svg
        root = ET.fromstring(svg)
        ink2 = cs.THEMES["light"]["ink2"]
        markers = _of_class(root, "line", "corner")
        assert markers and {m.get("stroke") for m in markers} == {ink2}
        for element in root.iter():
            for attribute in ("stroke", "fill"):
                assert element.get(attribute) not in ("#d62728", "#2ca02c")
        # Asked for margins, the corners are left out unless asked for too.
        marked = _blob(
            await _plot(
                state_no_sim,
                path=str(raw),
                signals=["V(out)"],
                marks=[{**_PM_MARK, "signal": "V(out)"}],
            )
        )
        assert "annotations" not in marked
        asked = _blob(
            await _plot(
                state_no_sim,
                path=str(raw),
                signals=["V(out)"],
                marks=[{**_PM_MARK, "signal": "V(out)"}],
                annotate=True,
            )
        )
        assert asked["annotations"]


class TestSteepEdge:
    async def test_a_decimated_edge_is_one_clean_line(
        self, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        raw = work_dir / "load_step.raw"
        _write_tran(raw, _T, {"V(out)": _LOAD_STEP})
        data = await _plot(state_no_sim, path=str(raw), signals=["V(out)"], max_points=1400)
        spec = _blob(data)
        root = _svg(spec)
        (path,) = _of_class(root, "path", "trace")
        points = _points(path.get("d", ""))
        (area,) = _of_class(root, "rect", "plot-area")
        x0 = float(area.get("x", 0))
        width = float(area.get("width", 0))

        def px(t: float) -> float:
            return x0 + (t - _T[0]) / (_T[-1] - _T[0]) * width

        # The edge itself, up to the minimum at 11 us; the recovery after it rises.
        edge = [y for x, y in points if px(10e-6) <= x <= px(11e-6)]
        assert len(edge) > 10
        # Pixel y grows downward: the falling edge never climbs back.
        assert all(b - a >= -0.5 for a, b in pairwise(edge))

        monkeypatch.setattr("ltspice_mcp.server.get_client_capabilities", _ui_caps)
        widget = _widget_spec(
            await _plot_result(state_no_sim, path=str(raw), signals=["V(out)"], max_points=1400)
        )
        assert widget is not None
        x, y = widget["panels"][0]["tables"][0]
        on_edge = [v for t, v in zip(x, y, strict=True) if 10e-6 <= t <= 11e-6]
        assert all(b <= a + 1e-12 for a, b in pairwise(on_edge))

        # The decimation itself is unchanged: each bucket's min, then its max.
        _, kept = downsample_minmax(_T, _LOAD_STEP, 1400)
        assert np.all(kept[0::2] <= kept[1::2])


class TestSameAnswerInTheApi:
    @pytest.mark.parametrize("palette", ["auto", "blue", "spectrum", "distinct"])
    async def test_the_plot_recipe_colours_as_plot_waveform_does(
        self, state_no_sim: SessionState, work_dir: Path, palette: str
    ):
        raw = work_dir / "step_digits.raw"
        shutil.copy(rec.recorded("ltspice26", "raw/step_digits.raw"), raw)
        shutil.copy(rec.recorded("ltspice26", "raw/step_digits.log"), raw.with_suffix(".log"))
        chart = await _plot(state_no_sim, path=str(raw), signals=["V(out)"], palette=palette)
        recipe = {"key": "p", "metric": "plot", "signals": ["V(out)"], "palette": palette}
        request = {"sources": [{"path": str(raw)}], "recipes": [recipe], "all_steps": True}
        tool = await handle_analyze_results(
            AnalyzeResultsInput.model_validate(request), state_no_sim
        )
        assert tool.structured_content is not None
        api = await asyncio.to_thread(SyncApi(state_no_sim).analyze_results, **request)
        for reply in (tool.structured_content, api):
            (row,) = _rows(reply, "p")
            assert row["value"]["palette"] == chart["palette"]
            page = _read(row["value"]["artifact"]["path"])
            written = _blob_of(page)
            assert _roles(written) == _roles(_blob(chart))
            assert written["title"] == "V(out) · Transient"
            assert "step_digits" not in page.split("<script")[0]


_JUDGEMENTS = ("stable", "unstable", "unconditional", "marginal", "ring")


def _judgement(word: str) -> bool:
    return any(j in word.lower() for j in _JUDGEMENTS)


def _points(d: str) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for x, y in re.findall(r"[ML]\s*(-?[\d.]+),(-?[\d.]+)", d)]


def _box(text: ET.Element) -> tuple[float, float, float, float]:
    """A text element's box, measured with the chart's own conservative widths."""
    size = float(text.get("font-size", "12"))
    width = cs.text_width("".join(text.itertext()), size)
    x = float(text.get("x", 0))
    y = float(text.get("y", 0))
    anchor = text.get("text-anchor", "start")
    left = x - width if anchor == "end" else x - width / 2 if anchor == "middle" else x
    return left, y - 0.8 * size, left + width, y + 0.25 * size


def _crosses(box: tuple[float, float, float, float], line: list[tuple[float, float]]) -> bool:
    x0, y0, x1, y1 = box
    for (ax, ay), (bx, by) in pairwise(line):
        if max(ax, bx) < x0 or min(ax, bx) > x1 or max(ay, by) < y0 or min(ay, by) > y1:
            continue
        # Sample the segment finely: a hit inside the box is a crossing.
        for k in range(21):
            px = ax + (bx - ax) * k / 20
            py = ay + (by - ay) * k / 20
            if x0 <= px <= x1 and y0 <= py <= y1:
                return True
    return False


def _assert_no_overlap(root: ET.Element) -> None:
    boxes = [
        (_box(t), "".join(t.itertext())) for t in root.iter(_SVG + "text") if "".join(t.itertext())
    ]
    for i, (a, ta) in enumerate(boxes):
        for b, tb in boxes[i + 1 :]:
            overlap = a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
            assert not overlap, (ta, tb)


def _write_tran_typed(
    path: Path, t: np.ndarray, traces: dict[str, tuple[str, np.ndarray]]
) -> None:
    """A transient results file whose traces each carry their own type
    (``voltage`` or ``current``), so each reads in its own unit."""
    from spicelib.raw.raw_write import RawWrite, Trace

    writer = RawWrite(plot_name="Transient Analysis")
    writer.add_trace(Trace("time", t, whattype="time"))
    for name, (kind, values) in traces.items():
        writer.add_trace(Trace(name, values, whattype=kind))
    writer.save(path)


class TestMarksBelongToTheirSignal:
    async def test_a_stability_mark_fills_only_the_rows_of_its_signal(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "two.raw"
        _write_ac(raw, {"V(loop)": _loop(1e5), "V(out)": _loop(4e5)})
        data = await _plot(
            state_no_sim, path=str(raw), signals=["V(loop)", "V(out)"], marks=[_PM_MARK]
        )
        cells = {row["label"]: row["cells"] for row in _blob(data)["legend"]["rows"]}
        assert cells["V(out)"] == ["", "", "", ""]
        (row,) = data["marks"]
        margin = row["value"]["phase_margin_worst_deg"]
        assert cells["V(loop)"][0] == cs.signed(f"{margin:.1f}") + "°"

    async def test_each_recipe_prints_its_values_in_its_own_signals_unit(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "load_step.raw"
        # 48.6 mA before the event, a dip to -55 mA (103.6 mA below it), 50 mA after.
        current = 0.05 - (3.3014 - _LOAD_STEP)
        _write_tran_typed(
            raw, _T, {"V(out)": ("voltage", _LOAD_STEP), "I(L1)": ("current", current)}
        )
        marks = [_STEP_MARK, {**_STEP_MARK, "key": "il", "signal": "I(L1)", "band_pct": 50}]
        data = await _plot(state_no_sim, path=str(raw), signals=["V(out)", "I(L1)"], marks=marks)
        legend = _blob(data)["legend"]
        assert legend["columns"][:2] == ["Minimum · V(out)", "Deviation · V(out)"]
        assert legend["columns"][3:5] == ["Minimum · I(L1)", "Deviation · I(L1)"]
        cells = {row["label"]: row["cells"] for row in legend["rows"]}
        assert cells["V(out)"][3:] == ["", "", ""]
        assert cells["I(L1)"][:3] == ["", "", ""]
        assert cells["I(L1)"][3] == "−55.00 mA"
        assert cells["I(L1)"][4] == "−103.6 mA"
        assert cells["V(out)"][0] == "3.196 V"


class TestMarksInTheWindowDrawn:
    async def test_a_crossover_beyond_the_frequencies_drawn_is_listed_not_drawn(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _five_loads(state_no_sim, work_dir)
        data = await _plot(
            state_no_sim,
            job_id=job,
            runs="all",
            signals=["V(loop)"],
            marks=[_PM_MARK],
            t_end="10k",
        )
        root = _svg(_blob(data))
        assert not _of_class(root, "circle", "mark-dot")
        assert not _of_class(root, "line", "mark-bar")
        rows = data["marks_not_drawn"]
        assert len(rows) == 10
        assert {(r["case_id"], r["key"], r["mark"], r["reason"]) for r in rows} == {
            (f"case-{index:04d}", "pm", element, "outside_window")
            for index in range(5)
            for element in ("crossover", "gain_margins")
        }

    async def test_a_step_mark_reads_the_window_drawn(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "load_step.raw"
        _write_tran(raw, _T, {"V(out)": _LOAD_STEP})
        # Drawn to 11.5 us, mid-recovery: the level read at the window's end is
        # not the 3.3014 V the whole run settles to.
        data = await _plot(
            state_no_sim, path=str(raw), signals=["V(out)"], marks=[_STEP_MARK], t_end="11.5u"
        )
        said = _rows(
            await _analyze(
                state_no_sim, {"path": str(raw)}, {**_STEP_MARK, "window": {"end": "11.5u"}}
            ),
            "ld",
        )
        (row,) = data["marks"]
        assert row["value"]["final_value"] == said[0]["value"]["final_value"]
        assert row["value"]["final_value"] < 3.29


class TestMarksOverCasesThatLackTheSignal:
    async def test_a_case_without_the_marked_signal_is_listed_not_refused(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        await _job(
            state_no_sim,
            work_dir,
            "exp_lacks",
            [
                (
                    {"r": "1"},
                    lambda p: _write_tran(p, _T, {"V(out)": _LOAD_STEP, "V(x)": _LOAD_STEP}),
                ),
                ({"r": "2"}, lambda p: _write_tran(p, _T, {"V(x)": _LOAD_STEP})),
            ],
        )
        data = await _plot(
            state_no_sim,
            job_id="exp_lacks",
            runs="all",
            signals=["V(out)", "V(x)"],
            marks=[_STEP_MARK],
        )
        assert [r["case_id"] for r in data["marks"]] == ["case-0000"]
        lacking = [r for r in data["marks_not_drawn"] if r["case_id"] == "case-0001"]
        assert lacking and {r["reason"] for r in lacking} == {"recipe_failed"}
        assert all("V(out)" in r["detail"] for r in lacking)


class TestStepResponseMarks:
    async def test_a_step_response_marks_its_peak_and_overshoot(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "step.raw"
        step = np.interp(_T, [0, 5e-6, 6e-6, 8e-6, 40e-6], [0.0, 0.0, 1.2, 1.0, 1.0])
        _write_tran(raw, _T, {"V(out)": step})
        mark = {"key": "st", "metric": "transient_response", "signal": "V(out)", "mode": "step"}
        data = await _plot(state_no_sim, path=str(raw), signals=["V(out)"], marks=[mark])
        (row,) = data["marks"]
        value = row["value"]
        assert value["peak_value"] == pytest.approx(1.2, rel=1e-3)
        assert "marks_not_drawn" not in data
        spec = _blob(data)
        assert spec["legend"]["columns"][:2] == ["Peak", "Overshoot"]
        (legend_row,) = spec["legend"]["rows"]
        assert legend_row["cells"][1] == f"{value['overshoot_pct']:.1f} %"
        (dot,) = _of_class(_svg(spec), "circle", "mark-dot")
        assert float(dot.get("data-x", "nan")) == value["peak_time"]
        assert float(dot.get("data-y", "nan")) == value["peak_value"]


class TestManySignals:
    async def test_ten_signals_in_one_panel_are_counted_as_signals(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raw = work_dir / "nodes.raw"
        t = np.linspace(0.0, 1e-3, 101)
        names = [f"V(n{k})" for k in range(10)]
        _write_tran(raw, t, {name: np.sin(t * 1e4) + k for k, name in enumerate(names)})
        data = await _plot(state_no_sim, path=str(raw), signals=names)
        assert _legend_labels(_blob(data)) == ["10 signals"]
