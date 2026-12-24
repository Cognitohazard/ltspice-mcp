"""Two runs in one chart: ``plot_waveform`` with two ``sources``.

Each source names cases as an ``analyze_results`` source does. The points of
the two sources are paired by what they assign (their pairing key), a pair
shares one colour, the first source is drawn dashed, thinner and faded under
the second, and what does not pair is said in the reply with its place.
These tests run real calls over results files written here (and one LTspice
recording) and read the spec the HTML file carries and the SVG drawn from it.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib import chart_style as cs
from ltspice_mcp.lib import services
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analysis import PlotWaveformInput
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from tests import _ltspice_recorded as rec
from tests.test_plot_look import (
    _LOADS,
    _PM_MARK,
    _assert_no_overlap,
    _blob,
    _box,
    _job,
    _loop,
    _of_class,
    _plot,
    _svg,
    _texts,
    _tran_cases,
    _write_ac,
    _write_tran,
)

#: The second pole each load moves the loop's to, for loads beyond the five.
_POLES = {**_LOADS, "2m": 30e3, "300m": 800e3}


async def _loads(state: SessionState, work_dir: Path, job_id: str, loads: list[str]) -> str:
    """A job of AC loop gains, one case per load (``iload``), in the order given."""
    await _job(
        state,
        work_dir,
        job_id,
        [
            ({"iload": load}, lambda p, p2=_POLES[load]: _write_ac(p, {"V(loop)": _loop(p2)}))
            for load in loads
        ],
    )
    return job_id


_FIVE = ["100m", "1m", "30m", "3m", "10m"]
_IN_ORDER = ["1m", "3m", "10m", "30m", "100m"]


def _series(spec: dict[str, Any]) -> list[dict[str, Any]]:
    return spec["panels"][0]["series"]


def _rows(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The legend's rows of points (no block headings)."""
    return [row for row in spec["legend"]["rows"] if "heading" not in row]


def _sources_of(spec: dict[str, Any], row: dict[str, Any]) -> list[int]:
    """The sources a legend row draws, from its series' roles."""
    roles = {s["index"]: s["role"] for s in _series(spec)}
    return sorted({0 if roles[i].get("first_source") else 1 for i in row["series"]})


def _chart_text(spec: dict[str, Any]) -> str:
    """Every word the chart draws: the SVG's text and the spec's own words."""
    legend = spec["legend"]
    words = [*_texts(_svg(spec)), spec["title"], *spec.get("subtitle", [])]
    words += legend.get("columns", [])
    words += [s["label"] for s in legend.get("sources", [])]
    for row in legend["rows"]:
        words += [row.get("label", ""), row.get("heading", ""), *row.get("cells", [])]
    return "\n".join(words)


async def _analyze_two(state: SessionState, sources: list[dict], recipe: dict) -> list[dict]:
    reply = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": sources,
                "recipes": [recipe],
                "include": {"fields": ["source", "case_id", "assignments", "value"]},
            }
        ),
        state,
    )
    data = reply.structured_content
    assert data is not None and "failures" not in data, data
    return data["results"][recipe["key"]]["values"]


class TestTwoJobs:
    async def test_paired_loads_share_a_colour_and_the_first_job_is_dashed_underneath(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        before = await _loads(state_no_sim, work_dir, "exp_before", _FIVE)
        after = await _loads(state_no_sim, work_dir, "exp_after", _FIVE)
        sources = [
            {"job_id": before, "label": "before"},
            {"job_id": after, "label": "after"},
        ]
        data = await _plot(state_no_sim, sources=sources, signals=["V(loop)"], marks=[_PM_MARK])
        spec = _blob(data)

        assert data["palette"] == "spectrum"
        series = _series(spec)
        assert len(series) == 10
        first = [s for s in series if s["role"].get("first_source")]
        assert len(first) == 5
        # Each load is one row, drawn by both jobs, in value order, with the
        # spectrum's steps 0, 2, 4, 6, 8; the two series of a row share one step.
        rows = _rows(spec)
        assert [row["label"] for row in rows] == [f"iload {load}" for load in _IN_ORDER]
        roles = {s["index"]: s["role"] for s in series}
        for row, step in zip(rows, [0, 2, 4, 6, 8], strict=True):
            assert _sources_of(spec, row) == [0, 1]
            assert {(roles[i]["scale"], roles[i]["step"]) for i in row["series"]} == {
                ("spectrum", step)
            }
        assert [s["label"] for s in spec["legend"]["sources"]] == ["before", "after"]

        # The SVG draws the first job dashed and faded, in each panel (the
        # magnitude, then the phase) every one of its lines before (under)
        # any line of the second.
        paths = _of_class(_svg(spec), "path", "trace")
        assert len(paths) == 2 * len(series)
        for panel in (paths[: len(series)], paths[len(series) :]):
            dashed = [p.get("stroke-dasharray") == "5 4" for p in panel]
            assert dashed == [True] * 5 + [False] * 5
            for p in panel[:5]:
                assert float(p.get("stroke-opacity", "1")) == pytest.approx(0.6)
                assert float(p.get("stroke-width", "0")) == pytest.approx(1.5)
            for p in panel[5:]:
                assert float(p.get("stroke-opacity", "1")) == pytest.approx(1.0)
                assert float(p.get("stroke-width", "0")) == pytest.approx(2.0)

        assert [(s["label"], s["job_id"], len(s["cases"])) for s in data["sources"]] == [
            ("before", before, 5),
            ("after", after, 5),
        ]
        assert "points_unpaired" not in data
        # The marks of both jobs are the values analyze_results gives over the
        # same two sources.
        expected = await _analyze_two(state_no_sim, sources, _PM_MARK)
        by_point = {(row["source"], row["case_id"]): row["value"] for row in expected}
        assert len(data["marks"]) == 10
        for row in data["marks"]:
            said = by_point[(row["source"], row["case_id"])]
            assert row["value"] == {k: v for k, v in said.items() if k != "warnings"}
        # Each source's value columns: before's, then after's.
        assert spec["legend"]["columns"] == [
            "before: Phase margin",
            "before: Crossover",
            "before: Gain margin",
            "before: Phase crossing",
            "after: Phase margin",
            "after: Crossover",
            "after: Gain margin",
            "after: Phase crossing",
        ]
        assert all(cs.NO_VALUE not in row["cells"] for row in rows)
        # The picture draws every column inside it, before's above after's.
        root = _svg(spec)
        for text in _of_class(root, "text", "legend-head") + _of_class(root, "text", "legend-cell"):
            assert _box(text)[2] <= float(root.get("width", "nan")), "".join(text.itertext())
        _assert_no_overlap(root)
        assert "two jobs: before, after" in " · ".join(spec["subtitle"])
        # Trace summaries name their source.
        assert {t["source"] for t in data["traces"]} == {"before", "after"}

    async def test_a_load_only_the_second_job_ran_is_drawn_and_named_unpaired(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        before = await _loads(state_no_sim, work_dir, "exp_b4", ["1m", "3m", "10m", "30m"])
        after = await _loads(state_no_sim, work_dir, "exp_af", _IN_ORDER)
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": before, "label": "before"}, {"job_id": after, "label": "after"}],
            signals=["V(loop)"],
            marks=[_PM_MARK],
        )
        spec = _blob(data)
        rows = {row["label"]: row for row in _rows(spec)}
        alone = rows["iload 100m"]
        assert _sources_of(spec, alone) == [1]
        # The first job's cells of the row are empty of value; the second's hold one.
        assert alone["cells"][:4] == [cs.NO_VALUE] * 4
        assert len(alone["cells"]) == 8 and cs.NO_VALUE not in alone["cells"][4:]
        assert data["points_unpaired"] == [
            {"source": "after", "case_id": "case-0004", "run_index": 4}
        ]

    async def test_sources_sweeping_different_names_list_their_points_in_two_blocks(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        before = await _tran_cases(
            state_no_sim, work_dir, "exp_i", [{"iload": v} for v in ("1m", "2m", "3m")]
        )
        after = await _tran_cases(
            state_no_sim, work_dir, "exp_r", [{"rload": v} for v in ("1k", "2k", "3k")]
        )
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": before, "label": "before"}, {"job_id": after, "label": "after"}],
            signals=["V(out)"],
        )
        spec = _blob(data)
        legend = spec["legend"]["rows"]
        headings = [i for i, row in enumerate(legend) if "heading" in row]
        assert [legend[i]["heading"] for i in headings] == ["before", "after"]
        assert headings == [0, 4]
        assert [_sources_of(spec, row) for row in legend if "heading" not in row] == [
            [0],
            [0],
            [0],
            [1],
            [1],
            [1],
        ]
        assert sorted((p["source"], p["case_id"]) for p in data["points_unpaired"]) == [
            (label, f"case-{k:04d}") for label in ("after", "before") for k in range(3)
        ]

    async def test_a_recorded_step_sweep_pairs_with_a_job_assigning_the_same_name(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        """LTspice 26 stepped r over 1k, 2k and 4k; the job assigns r=1k and
        r=2k in SPICE notation, which pair with the steps' 1000 and 2000."""
        folder = work_dir / "recorded"
        folder.mkdir()
        raw = folder / "step_ac.raw"
        shutil.copy(rec.recorded("ltspice26", "raw/step_ac.raw"), raw)
        shutil.copy(rec.recorded("ltspice26", "raw/step_ac.log"), raw.with_suffix(".log"))
        rc = 1.0 / (1.0 + 2j * np.pi * np.logspace(1, 7, 601) * 1e3 * 159.154943e-9)
        await _job(
            state_no_sim,
            work_dir,
            "exp_r",
            [
                ({"r": "1k"}, lambda p: _write_ac(p, {"V(out)": rc})),
                ({"r": "2k"}, lambda p: _write_ac(p, {"V(out)": rc / 2})),
            ],
        )
        data = await _plot(
            state_no_sim,
            sources=[
                {"path": str(raw), "label": "stepped"},
                {"job_id": "exp_r", "label": "cases"},
            ],
            signals=["V(out)"],
        )
        spec = _blob(data)
        paired = [_sources_of(spec, row) for row in _rows(spec)]
        assert paired == [[0, 1], [0, 1], [0]]
        assert data["points_unpaired"] == [{"source": "stepped", "step": 2}]

    async def test_a_signal_only_the_second_job_holds_is_drawn_for_it_and_named(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        t = np.linspace(0.0, 1e-3, 101)
        await _job(
            state_no_sim,
            work_dir,
            "exp_old",
            [({"r": "1k"}, lambda p: _write_tran(p, t, {"V(out)": np.sin(t * 1e4)}))],
        )
        await _job(
            state_no_sim,
            work_dir,
            "exp_new",
            [
                (
                    {"r": "1k"},
                    lambda p: _write_tran(p, t, {"V(out)": np.sin(t * 1e4), "V(new)": t * 1e3}),
                )
            ],
        )
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": "exp_old", "label": "old"}, {"job_id": "exp_new", "label": "new"}],
            signals=["V(out)", "V(new)"],
        )
        assert data["signals_not_in_sources"] == [{"signal": "V(new)", "source": "old"}]
        drawn = {(t["signal"], t["source"]) for t in data["traces"]}
        assert drawn == {("V(out)", "old"), ("V(out)", "new"), ("V(new)", "new")}


class TestRefusals:
    async def test_an_ac_source_beside_a_transient_one_is_refused_naming_each(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        ac = await _loads(state_no_sim, work_dir, "exp_ac", ["1m"])
        tran = await _tran_cases(state_no_sim, work_dir, "exp_tran", [{"iload": "1m"}])
        with pytest.raises(ResultError, match=r"ac: before.*transient: after.*separate"):
            await _plot(
                state_no_sim,
                sources=[{"job_id": ac, "label": "before"}, {"job_id": tran, "label": "after"}],
            )

    def test_three_sources_are_refused_with_how_to_draw_them(self):
        with pytest.raises(ValidationError, match=r"two at a time.*analyze_results.*runs"):
            PlotWaveformInput.model_validate({"sources": [{"job_id": j} for j in ("a", "b", "c")]})

    @pytest.mark.parametrize(
        "beside",
        [{"job_id": "a"}, {"path": "x.raw"}, {"run_index": 1}, {"case_id": "c"}, {"runs": "all"}],
        ids=["job_id", "path", "run_index", "case_id", "runs"],
    )
    def test_a_case_named_beside_sources_is_refused(self, beside: dict[str, Any]):
        with pytest.raises(ValidationError, match="pass the cases inside sources"):
            PlotWaveformInput.model_validate(
                {"sources": [{"job_id": "a"}, {"job_id": "b"}], **beside}
            )

    def test_in_ltspice_with_two_sources_is_refused(self):
        with pytest.raises(ValidationError, match="LTspice window shows one case"):
            PlotWaveformInput.model_validate(
                {"sources": [{"job_id": "a"}, {"job_id": "b"}], "in_ltspice": True}
            )

    async def test_two_sources_naming_the_same_cases_are_refused(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _loads(state_no_sim, work_dir, "exp_same", _IN_ORDER)
        with pytest.raises(ResultError, match=r"same cases.*case-0001"):
            await _plot(
                state_no_sim,
                sources=[
                    {"job_id": job, "runs": [0, 1], "label": "a"},
                    {"job_id": job, "runs": [1, 2], "label": "b"},
                ],
            )

    async def test_the_cell_limit_counts_both_sources_and_stops_the_second_loading(
        self, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import ltspice_mcp.tools.analysis as mod

        one = await _tran_cases(state_no_sim, work_dir, "exp_one", [{"r": "1"}])
        three = await _tran_cases(
            state_no_sim, work_dir, "exp_three", [{"r": v} for v in ("1", "2", "3")]
        )
        points = (await _plot(state_no_sim, job_id=one, signals=["V(out)"]))["points_per_series"][
            0
        ]
        # One source draws 2 rows (the axis and a series), three cases 4; together 5.
        monkeypatch.setattr(mod, "_PLOT_MAX_CELLS", int(4.5 * points))
        await _plot(state_no_sim, job_id=one, signals=["V(out)"])
        await _plot(state_no_sim, job_id=three, runs="all", signals=["V(out)"])

        loaded: list[Path] = []
        real = services.load_raw

        async def counted(source: Any, state: Any, *a: Any, **k: Any):
            loaded.append(source.raw)
            return await real(source, state, *a, **k)

        monkeypatch.setattr(services, "load_raw", counted)
        with pytest.raises(ResultError, match="cells"):
            await _plot(
                state_no_sim,
                sources=[{"job_id": one, "label": "a"}, {"job_id": three, "label": "b"}],
                signals=["V(out)"],
            )
        # The second source stops loading once the two together are over the limit.
        assert len([p for p in loaded if "exp_three" in str(p)]) < 3


class TestPalette:
    @pytest.mark.parametrize(
        ("palette", "scale", "steps"),
        [("distinct", "distinct", [0, 1, 2, 3, 4]), ("blue", "blue", [0, 2, 4, 6, 8])],
    )
    async def test_a_named_palette_colours_each_load_alike_in_both_sources(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        palette: str,
        scale: str,
        steps: list[int],
    ):
        before = await _loads(state_no_sim, work_dir, "exp_p1", _FIVE)
        after = await _loads(state_no_sim, work_dir, "exp_p2", _FIVE)
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": before, "label": "before"}, {"job_id": after, "label": "after"}],
            signals=["V(loop)"],
            palette=palette,
        )
        spec = _blob(data)
        assert data["palette"] == scale
        roles = {s["index"]: s["role"] for s in _series(spec)}
        for row, step in zip(_rows(spec), steps, strict=True):
            assert {(roles[i]["scale"], roles[i]["step"]) for i in row["series"]} == {
                (scale, step)
            }
            assert sorted(bool(roles[i].get("first_source")) for i in row["series"]) == [
                False,
                True,
            ]
        paths = _of_class(_svg(spec), "path", "trace")
        assert sum(p.get("stroke-dasharray") == "5 4" for p in paths) == len(paths) // 2

    async def test_the_union_of_six_and_five_loads_takes_seven_spectrum_steps(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        before = await _loads(
            state_no_sim, work_dir, "exp_six", ["1m", "3m", "10m", "30m", "100m", "300m"]
        )
        after = await _loads(state_no_sim, work_dir, "exp_five", ["1m", "2m", "3m", "10m", "30m"])
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": before, "label": "before"}, {"job_id": after, "label": "after"}],
            signals=["V(loop)"],
        )
        spec = _blob(data)
        assert data["palette"] == "spectrum"
        rows = _rows(spec)
        assert [row["label"] for row in rows] == [
            f"iload {v}" for v in ("1m", "2m", "3m", "10m", "30m", "100m", "300m")
        ]
        roles = {s["index"]: s["role"] for s in _series(spec)}
        assert [roles[row["series"][0]]["step"] for row in rows] == [0, 1, 3, 4, 5, 7, 8]


class TestDrawnNames:
    async def test_two_jobs_without_labels_are_drawn_as_first_and_second_run(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        a = await _loads(state_no_sim, work_dir, "exp_unnamed_a", _IN_ORDER)
        b = await _loads(state_no_sim, work_dir, "exp_unnamed_b", _IN_ORDER)
        data = await _plot(state_no_sim, sources=[{"job_id": a}, {"job_id": b}], marks=[_PM_MARK])
        spec = _blob(data)
        assert [s["label"] for s in spec["legend"]["sources"]] == ["first run", "second run"]
        assert [(s["label"], s["drawn_as"]) for s in data["sources"]] == [
            (a, "first run"),
            (b, "second run"),
        ]
        text = _chart_text(spec)
        assert a not in text and b not in text and "case-0" not in text
        assert spec["title"] in _read_title(data)

    async def test_a_file_without_a_label_is_drawn_by_its_stem_and_a_job_by_its_place(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _loads(state_no_sim, work_dir, "exp_job", ["1m"])
        folder = work_dir / "bench"
        folder.mkdir()
        raw = folder / "ldo_rev_b.raw"
        _write_ac(raw, {"V(loop)": _loop(20e3)})
        data = await _plot(state_no_sim, sources=[{"job_id": job}, {"path": str(raw)}])
        spec = _blob(data)
        assert [s["label"] for s in spec["legend"]["sources"]] == ["first run", "ldo_rev_b"]
        assert data["sources"][0]["drawn_as"] == "first run"
        # Each source says the simulator its results were read as.
        assert data["sources"][1] == {"label": "ldo_rev_b", "path": str(raw), "dialect": "ltspice"}
        assert job not in _chart_text(spec)

    async def test_two_files_of_one_stem_are_drawn_as_first_and_second_run(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raws = []
        for name, p2 in (("a", 20e3), ("b", 50e3)):
            folder = work_dir / name
            folder.mkdir()
            raw = folder / "results.raw"
            _write_ac(raw, {"V(loop)": _loop(p2)})
            raws.append(raw)
        data = await _plot(state_no_sim, sources=[{"path": str(r)} for r in raws])
        spec = _blob(data)
        assert [s["label"] for s in spec["legend"]["sources"]] == ["first run", "second run"]
        assert [(s["label"], s["drawn_as"]) for s in data["sources"]] == [
            ("results", "first run"),
            ("results-2", "second run"),
        ]


def _read_title(data: dict[str, Any]) -> str:
    html = Path(data["path"]).read_text(encoding="utf-8")
    return html[html.index("<title>") + 7 : html.index("</title>")]


class TestOneSource:
    async def test_one_source_draws_as_job_id_and_runs_do(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        job = await _loads(state_no_sim, work_dir, "exp_alone", _FIVE)
        given = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(loop)"])
        sourced = await _plot(
            state_no_sim, sources=[{"job_id": job, "label": "x"}], signals=["V(loop)"]
        )
        assert _blob(sourced) == _blob(given)
        for data in (given, sourced):
            data.pop("path")
        assert sourced == given


_MEASURE_JS = """
const { chromium } = require('playwright');
(async () => {
  const [uri, width] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: Number(width), height: 900 } });
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(uri);
  await page.waitForFunction(() => document.querySelectorAll('.u-over').length > 0);
  const found = await page.evaluate(() => {
    const xlab = document.querySelector('.xlab');
    const text = document.createRange();
    text.selectNodeContents(xlab);
    const overs = [...document.querySelectorAll('.u-over')];
    const keys = [...document.querySelectorAll('.legend .key')];
    return {
      side: document.querySelector('.chart').classList.contains('side'),
      title_right: text.getBoundingClientRect().right,
      plot_right: overs[overs.length - 1].getBoundingClientRect().right,
      sources: [...document.querySelectorAll('.legend .src')].map((e) => e.textContent),
      headings: [...document.querySelectorAll('.legend td.heading')].map((e) => e.textContent),
      dashed_keys: keys.filter((k) => k.style.background.includes('repeating-linear-gradient')).length,
      keys: keys.length,
    };
  });
  await browser.close();
  process.stdout.write(JSON.stringify({ ...found, errors }));
})();
"""


def _node_with_playwright() -> str:
    """``node`` where it can load Playwright and launch its Chromium; the test
    that measures a page's layout skips with the reason where it cannot."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed: the layout of the HTML file is measured in Chromium")
    probe = subprocess.run(
        [node, "-e", "require('playwright')"], capture_output=True, text=True, timeout=60
    )
    if probe.returncode != 0:
        pytest.skip("Playwright for node is not installed: the layout is measured in Chromium")
    return node


class TestXAxisTitle:
    """The x axis's title ends where the plot ends, whether the legend sits
    beside the plots or under them. Measured in Chromium through node's
    Playwright; skipped where that is not installed."""

    @pytest.mark.parametrize(
        ("name", "beside"),
        [("r", True), ("Rload_external_series_resistance_of_the_output_stage", False)],
        ids=["legend beside", "legend below"],
    )
    async def test_the_x_title_ends_at_the_right_end_of_the_plot(
        self, state_no_sim: SessionState, work_dir: Path, name: str, beside: bool
    ):
        """The title once ended at the right edge of uPlot's box, which holds
        a padding to the right of the plot, so it overhung the plot's end."""
        node = _node_with_playwright()
        job = await _tran_cases(
            state_no_sim, work_dir, "exp_x", [{name: v} for v in ("1k", "2k", "3k")]
        )
        data = await _plot(state_no_sim, job_id=job, runs="all", signals=["V(out)"])
        script = work_dir / "measure.js"
        script.write_text(_MEASURE_JS, encoding="utf-8")
        done = await asyncio.to_thread(
            subprocess.run,
            [node, str(script), Path(data["path"]).as_uri(), "1000"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        found = json.loads(done.stdout)
        assert found["errors"] == []
        assert found["side"] == beside
        assert found["title_right"] == pytest.approx(found["plot_right"], abs=1.0), found


class TestHtmlOfTwoSources:
    """The HTML file of a chart of two sources, rendered in Chromium."""

    async def test_it_draws_without_an_error_and_keys_each_source(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        node = _node_with_playwright()
        before = await _loads(state_no_sim, work_dir, "exp_hb", ["1m", "3m", "10m", "30m"])
        after = await _loads(state_no_sim, work_dir, "exp_ha", _IN_ORDER)
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": before, "label": "before"}, {"job_id": after, "label": "after"}],
            signals=["V(loop)"],
            marks=[_PM_MARK],
        )
        script = work_dir / "measure.js"
        script.write_text(_MEASURE_JS, encoding="utf-8")
        done = await asyncio.to_thread(
            subprocess.run,
            [node, str(script), Path(data["path"]).as_uri(), "1000"],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        found = json.loads(done.stdout)
        assert found["errors"] == []
        assert found["sources"] == ["before", "after"]
        # Each of the five rows keys both sources (the load only the second
        # ran keeps its first key's place, hidden); the header keys each once.
        assert found["keys"] == 2 + 2 * 5
        assert found["dashed_keys"] == 1 + 5


async def _gains(state: SessionState, work_dir: Path, job_id: str, n: int) -> str:
    """A job of ``n`` AC loop gains, one case per load (``iload``)."""
    await _job(
        state,
        work_dir,
        job_id,
        [
            (
                {"iload": f"{k + 1}m"},
                lambda p, k=k: _write_ac(p, {"V(loop)": _loop(2e4 + 1e3 * k)}),
            )
            for k in range(n)
        ],
    )
    return job_id


class TestEdgesOfTwoSources:
    async def test_two_files_cut_at_the_summary_limit_say_how_many_traces_there_are(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        raws = []
        for name in ("a", "b"):
            folder = work_dir / name
            folder.mkdir()
            raw = folder / f"{name}.raw"
            _write_ac(raw, {f"V(n{k})": _loop(20e3 + k) for k in range(20)})
            raws.append(raw)
        data = await _plot(state_no_sim, sources=[{"path": str(r)} for r in raws])
        assert data["traces_truncated"] == 40
        # The traces run signal by signal, so the summarized ones hold both files.
        assert {t["source"] for t in data["traces"]} == {"a", "b"}
        assert data["cases_unsummarized"] == 0

    async def test_a_file_beside_a_job_is_counted_among_summarized_cases(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        await _job(
            state_no_sim,
            work_dir,
            "exp_m",
            [
                (
                    {"r": "1k"},
                    lambda p: _write_ac(p, {f"V(n{k})": _loop(2e4 + k) for k in range(20)}),
                )
            ],
        )
        raw = work_dir / "f.raw"
        _write_ac(raw, {f"V(n{k})": _loop(2e4 + k) for k in range(20)})
        data = await _plot(state_no_sim, sources=[{"job_id": "exp_m"}, {"path": str(raw)}])
        assert data["traces_truncated"] == 40
        assert {t["source"] for t in data["traces"]} == {"exp_m", "f"}
        assert data["cases_unsummarized"] == 0

    async def test_a_file_the_window_leaves_nothing_of_is_said_not_drawn(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        t = np.linspace(0.0, 1e-3, 101)
        await _job(
            state_no_sim,
            work_dir,
            "exp_w",
            [({"r": "1k"}, lambda p: _write_tran(p, t, {"V(out)": np.sin(t * 1e4)}))],
        )
        raw = work_dir / "short.raw"
        ts = np.linspace(0.0, 1e-4, 11)
        _write_tran(raw, ts, {"V(out)": np.sin(ts * 1e4)})
        data = await _plot(
            state_no_sim,
            sources=[{"path": str(raw), "label": "old"}, {"job_id": "exp_w", "label": "new"}],
            signals=["V(out)"],
            t_start="0.5m",
        )
        assert data["series_count"] == 1
        assert data["cases_not_drawn"] == [
            {
                "source": "old",
                "code": "window_empty",
                "detail": "The [t_start, t_end] window holds no sample of its results.",
            }
        ]

    async def test_one_case_on_each_side_is_one_row_named_by_its_signal(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        await _loads(state_no_sim, work_dir, "exp_a", ["1m", "3m", "10m"])
        await _loads(state_no_sim, work_dir, "exp_b", ["1m", "30m"])
        data = await _plot(
            state_no_sim,
            sources=[
                {"job_id": "exp_a", "runs": [2], "label": "x"},
                {"job_id": "exp_b", "runs": [1], "label": "y"},
            ],
            signals=["V(loop)"],
        )
        rows = [row for row in _rows(_blob(data)) if "heading" not in row]
        assert [(row["label"], _sources_of(_blob(data), row)) for row in rows] == [
            ("V(loop)", [0, 1])
        ]
        assert "points_unpaired" not in data

    async def test_many_pairs_are_counted_once_in_the_legend(
        self, state_no_sim: SessionState, work_dir: Path
    ):
        await _gains(state_no_sim, work_dir, "exp_a", 12)
        await _gains(state_no_sim, work_dir, "exp_b", 12)
        data = await _plot(
            state_no_sim,
            sources=[{"job_id": "exp_a", "label": "a"}, {"job_id": "exp_b", "label": "b"}],
            signals=["V(loop)"],
        )
        spec = _blob(data)
        labels = [row["label"] for row in _rows(spec) if "heading" not in row]
        assert labels == ["12 cases"]
        assert "12 cases" in " ".join(spec["subtitle"])
