"""Tests for the static waveform renderer behind plot_waveform's attached image.

The renderer takes the same plot spec the interactive chart does (plain arrays
plus labels) and returns SVG markup; ``lib/raster.py`` turns that into the PNG a
vision model reads. These tests parse the markup rather than grepping it, so a
label that broke out of its element, or a coordinate that came out as ``nan``,
fails as a malformed document or a wrong count.
"""

import re
from xml.etree import ElementTree as ET

import pytest

from ltspice_mcp.lib.plot_svg import render_plot_svg

_SVG = "{http://www.w3.org/2000/svg}"


_ROLE = {"scale": "blue", "step": 4}


def _panel(table, labels, *, x_scale="linear", y=None):
    """A one-table panel: ``table`` is ``[x, y...]``, one row per label."""
    return {
        "x_scale": x_scale,
        "y": y or {"name": "V(out)", "unit": "V", "kind": None},
        "series": [{"label": label, "role": _ROLE, "index": i} for i, label in enumerate(labels)],
        "tables": [table],
    }


def _spec(*panels, title="t", x=None, **extra):
    log = bool(panels) and panels[0]["x_scale"] == "log"
    labels = [s["label"] for p in panels[:1] for s in p["series"]]
    return {
        "analysis_type": "ac" if log else "transient",
        "title": title,
        "subtitle": [],
        "x": x
        or (
            {"name": "Frequency", "unit": "Hz", "scale": "log"}
            if log
            else {"name": "Time", "unit": "s", "scale": "linear"}
        ),
        "palette": "blue",
        "legend": {"rows": [{"label": label, "role": _ROLE} for label in labels]},
        "panels": list(panels),
        **extra,
    }


def _parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def _by_class(root: ET.Element, tag: str, cls: str) -> list[ET.Element]:
    return [e for e in root.iter(_SVG + tag) if e.get("class") == cls]


def _texts(root: ET.Element) -> list[str]:
    return ["".join(t.itertext()) for t in root.iter(_SVG + "text")]


def _series_paths(root: ET.Element) -> list[ET.Element]:
    return _by_class(root, "path", "trace")


class TestRenderPlotSvg:
    def test_one_plot_area_per_panel(self):
        spec = _spec(
            _panel([[0.0, 1.0, 2.0], [0.0, 1.0, 0.5]], ["V(out)"]),
            _panel(
                [[0.0, 1.0, 2.0], [1e-3, 2e-3, 0.0]],
                ["I(C1)"],
                y={"name": "I(C1)", "unit": "A", "kind": None},
            ),
            title="rc — transient",
        )
        root = _parse(render_plot_svg(spec))
        assert len(_by_class(root, "g", "panel")) == 2
        assert len(_series_paths(root)) == 2
        texts = _texts(root)
        assert "rc — transient" in texts
        assert "V(out) (V)" in texts and "I(C1) (mA)" in texts

    def test_markup_in_labels_stays_text(self):
        evil = 'V(</text><script>alert(1)</script>)&"'
        root = _parse(render_plot_svg(_spec(_panel([[0.0, 1.0], [0.0, 1.0]], [evil]), title=evil)))
        assert not list(root.iter(_SVG + "script"))
        assert evil in _texts(root)

    def test_null_samples_break_the_line(self):
        spec = _spec(_panel([[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.0, None, 3.0, 4.0]], ["V(out)"]))
        (path,) = _series_paths(_parse(render_plot_svg(spec)))
        assert path.get("d", "").count("M") == 2

    def test_all_null_series_is_skipped(self):
        spec = _spec(_panel([[0.0, 1.0], [None, None], [1.0, 2.0]], ["gap", "V(out)"]))
        root = _parse(render_plot_svg(spec))
        assert len(_series_paths(root)) == 1

    def test_constant_series_gets_a_finite_range(self):
        svg = render_plot_svg(_spec(_panel([[0.0, 1.0, 2.0], [5.0, 5.0, 5.0]], ["V(out)"])))
        assert "nan" not in svg.lower() and "inf" not in svg.lower()
        (path,) = _series_paths(_parse(svg))
        assert path.get("d")

    def test_log_axis_is_labelled_at_decades(self):
        freqs = [10.0 * 10 ** (i / 10) for i in range(41)]  # 10 Hz .. 100 kHz
        spec = _spec(_panel([freqs, [0.0] * 41], ["V(out)"], x_scale="log"))
        texts = _texts(_parse(render_plot_svg(spec)))
        for decade in ("10", "100", "1k", "10k", "100k"):
            assert decade in texts

    def test_linear_ticks_put_the_prefix_in_the_axis_title(self):
        spec = _spec(
            _panel(
                [[0.0, 1e-3, 2e-3], [0.0, 2.5e-6, 5e-6]],
                ["I(C1)"],
                y={"name": "I(C1)", "unit": "A", "kind": None},
            )
        )
        texts = _texts(_parse(render_plot_svg(spec)))
        assert "Time (ms)" in texts and "I(C1) (µA)" in texts
        assert "1.5" in texts and "4" in texts  # x in ms, y in µA

    def test_each_table_is_drawn_against_its_own_axis(self):
        # A .step overlay: each step keeps its own time vector, so one line per
        # step, unbroken even though the axes interleave; a real null in a row
        # still breaks that row's line.
        panel = _panel([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]], ["V(out) [step 0]", "V(out) [step 1]"])
        panel["tables"].append([[0.5, 1.5, 2.5], [4.0, None, 6.0]])
        paths = _series_paths(_parse(render_plot_svg(_spec(panel))))
        assert [p.get("d", "").count("M") for p in paths] == [1, 2]

    def test_descending_axis_renders_finite_coordinates(self):
        spec = _spec(_panel([[5.0, 4.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0]], ["V(out)"]))
        svg = render_plot_svg(spec)
        (path,) = _series_paths(_parse(svg))
        numbers = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", path.get("d", ""))]
        assert numbers and all(n == n for n in numbers)

    def test_annotations_are_drawn_on_a_log_panel(self):
        freqs = [10.0 * 10 ** (i / 10) for i in range(41)]
        spec = _spec(
            _panel([freqs, [0.0] * 41], ["V(out)"], x_scale="log"),
            annotations=[{"x": 1000.0, "label": "pole ~1k", "marker": "pole"}],
        )
        root = _parse(render_plot_svg(spec))
        assert "pole ~1k" in _texts(root)
        assert len(_by_class(root, "line", "corner")) == 1

    def test_a_long_legend_lists_every_row(self):
        n = 30
        data = [[0.0, 1.0]] + [[float(i), float(i + 1)] for i in range(n)]
        spec = _spec(_panel(data, [f"step {i}" for i in range(n)]))
        root = _parse(render_plot_svg(spec))
        assert len(_series_paths(root)) == n  # every trace is drawn
        labels = ["".join(t.itertext()) for t in _by_class(root, "text", "legend-label")]
        assert labels == [f"step {i}" for i in range(n)]

    def test_empty_panel_list_is_refused(self):
        with pytest.raises(ValueError, match="panel"):
            render_plot_svg(_spec())
