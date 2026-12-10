"""The chart's look, decided in one place (``lib/chart_style.py``).

The tokens are checked against the contrast and ordering they are meant to
keep, computed here from the colour values; the tick rule is checked against
one vector file, ``fixtures/chart_ticks.json``, which also drives the widget's
own tick functions through ``node``; and the rule that gives every series its
colour is checked for each kind of chart it tells apart.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib import chart_style as cs
from ltspice_mcp.lib.chart_style import SeriesKey, series_roles
from tests._source_scan import PACKAGE

_VECTORS = json.loads(
    (Path(__file__).parent / "fixtures" / "chart_ticks.json").read_text(encoding="utf-8")
)


# ---------------------------------------------------------------------------
# Colour arithmetic, written out here from the published definitions
# (WCAG 2 relative luminance; Ottosson's OKLab), not taken from the code.
# ---------------------------------------------------------------------------


def _rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _luminance(hex_color: str) -> float:
    r, g, b = (_linear(c) for c in _rgb(hex_color))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _oklab(hex_color: str) -> tuple[float, float, float]:
    r, g, b = (_linear(c) for c in _rgb(hex_color))
    lc = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    mc = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    sc = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    lc, mc, sc = (math.copysign(abs(v) ** (1 / 3), v) for v in (lc, mc, sc))
    return (
        0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc,
        1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc,
        0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc,
    )


def _hue(hex_color: str) -> float:
    _, a, b = _oklab(hex_color)
    return math.degrees(math.atan2(b, a)) % 360


def _delta_e(x: str, y: str) -> float:
    return 100 * math.dist(_oklab(x), _oklab(y))


_FIVE = (0, 2, 4, 6, 8)


class TestTokens:
    @pytest.mark.parametrize("theme", ["light", "dark"])
    def test_text_reads_against_the_surface(self, theme: str):
        tokens = cs.THEMES[theme]
        for role in ("ink", "ink2"):
            assert _contrast(tokens[role], tokens["surface"]) >= 4.5, role

    @pytest.mark.parametrize("theme", ["light", "dark"])
    def test_every_spectrum_step_holds_three_to_one(self, theme: str):
        tokens = cs.THEMES[theme]
        for step in tokens["spectrum"]:
            assert _contrast(step, tokens["surface"]) >= 3.0, step

    @pytest.mark.parametrize("theme", ["light", "dark"])
    def test_every_blue_step_and_slot_holds_two_to_one(self, theme: str):
        tokens = cs.THEMES[theme]
        for color in (*tokens["blue"], *tokens["categorical"]):
            assert _contrast(color, tokens["surface"]) >= 2.0, color

    @pytest.mark.parametrize("theme", ["light", "dark"])
    def test_the_ordered_scales_have_nine_steps(self, theme: str):
        assert len(cs.THEMES[theme]["blue"]) == 9
        assert len(cs.THEMES[theme]["spectrum"]) == 9
        assert len(cs.THEMES[theme]["categorical"]) == 8

    @pytest.mark.parametrize("theme", ["light", "dark"])
    def test_blue_is_one_hue_ordered_by_lightness(self, theme: str):
        blue = cs.THEMES[theme]["blue"]
        lightness = [_oklab(c)[0] for c in blue]
        # Light to dark on a light ground, dark to light on a dark one.
        direction = -1 if theme == "light" else 1
        assert all(direction * (b - a) > 0 for a, b in itertools.pairwise(lightness))
        five = [lightness[i] for i in _FIVE]
        assert all(abs(b - a) >= 0.06 for a, b in itertools.pairwise(five))
        hues = [_hue(blue[i]) for i in _FIVE]
        assert max(hues) - min(hues) <= 40
        lightest = blue[0] if theme == "light" else blue[-1]
        assert _contrast(lightest, cs.THEMES[theme]["surface"]) >= 2.0

    def test_the_spectrum_runs_one_way_from_blue_to_red(self):
        spectrum = cs.THEMES["light"]["spectrum"]
        assert cs.THEMES["dark"]["spectrum"] == spectrum
        hues = [_hue(c) for c in spectrum]
        # Cold (blue, near 275°) to hot (red, past 0°): unwrap and check one way.
        unwrapped = [hues[0]]
        for h in hues[1:]:
            unwrapped.append(h if h <= unwrapped[-1] + 1 else h - 360)
        assert all(b < a for a, b in itertools.pairwise(unwrapped))
        five = [spectrum[i] for i in _FIVE]
        assert all(_delta_e(a, b) >= 13 for a, b in itertools.pairwise(five))
        assert _delta_e(spectrum[0], spectrum[8]) >= 25

    def test_font_stacks(self):
        assert cs.FONT_SVG.startswith("Segoe UI") and cs.FONT_SVG.endswith("sans-serif")
        assert cs.FONT_HTML.startswith("system-ui") and cs.FONT_HTML.endswith("sans-serif")


class TestTicks:
    @pytest.mark.parametrize("vector", _VECTORS["linear"], ids=lambda v: v["about"])
    def test_linear_labels(self, vector: dict):
        labels, prefix = cs.tick_labels(vector["ticks"], vector["unit"])
        assert labels == vector["labels"]
        assert prefix == vector["prefix"]

    def test_every_label_reads_back_as_its_tick(self):
        ticks = cs.linear_ticks(0.0, 30e-6, target=12)
        assert 2.5e-6 in [pytest.approx(t) for t in ticks]
        labels, prefix = cs.tick_labels(ticks, "s")
        assert prefix == "µ"
        assert len(set(labels)) == len(labels)
        for tick, label in zip(ticks, labels, strict=True):
            assert float(label.replace("−", "-")) * 1e-6 == pytest.approx(
                tick, rel=1e-9, abs=1e-18
            )

    @pytest.mark.parametrize("vector", _VECTORS["log"], ids=lambda v: v["about"])
    def test_log_labels(self, vector: dict):
        assert [cs.log_label(t) for t in vector["ticks"]] == vector["labels"]

    def test_log_ticks_label_decades_or_two_and_five(self):
        assert cs.log_ticks(10.0, 10e6) == [pytest.approx(v) for v in _VECTORS["log"][0]["ticks"]]
        under_two = cs.log_ticks(1e3, 30e3)
        assert 2e3 in [pytest.approx(t) for t in under_two]
        assert 5e3 in [pytest.approx(t) for t in under_two]

    def test_magnitude_and_phase_ticks_are_their_multiples(self):
        for t in cs.db_ticks(-95.0, 82.0):
            assert t % 20 == 0
        for t in cs.db_ticks(-12.0, 30.0):
            assert t % 10 == 0
        for t in cs.degree_ticks(-275.0, 3.0):
            assert t % 45 == 0
        for t in cs.degree_ticks(-170.0, -100.0):
            assert t % 15 == 0

    def test_the_widget_prints_the_same_tick_labels(self, tmp_path: Path):
        """The widget recomputes its ticks on zoom with the JS core's own tick
        functions; they read the same vectors as the static image's."""
        node = shutil.which("node")
        if node is None:
            message = "node is required in CI for the widget tick test"
            if os.environ.get("GITHUB_ACTIONS") == "true":
                pytest.fail(message)
            pytest.skip(message)
        from ltspice_mcp.lib.plot_html import TICK_JS

        script = tmp_path / "ticks.js"
        script.write_text(
            TICK_JS
            + "\nvar V = "
            + json.dumps(_VECTORS)
            + ";\nprocess.stdout.write(JSON.stringify({"
            + "linear: V.linear.map(function (v) { return tickLabels(v.ticks, v.unit); }),"
            + "log: V.log.map(function (v) { return v.ticks.map(logLabel); })}));\n",
            encoding="utf-8",
        )
        out = json.loads(
            subprocess.run([node, str(script)], capture_output=True, check=True, timeout=60).stdout
        )
        for vector, got in zip(_VECTORS["linear"], out["linear"], strict=True):
            assert got == {"labels": vector["labels"], "prefix": vector["prefix"]}, vector["about"]
        for vector, got in zip(_VECTORS["log"], out["log"], strict=True):
            assert got == vector["labels"], vector["about"]


def _points(name: str, values: list) -> list[SeriesKey]:
    return [SeriesKey("V(out)", 0, i, {name: v}) for i, v in enumerate(values)]


class TestSeriesRoles:
    def test_one_series_is_the_middle_blue(self):
        roles = series_roles([SeriesKey("V(out)", 0, 0)])
        assert roles.palette == "blue"
        assert roles.roles == [{"scale": "blue", "step": 4}]

    def test_an_ordered_sweep_takes_blue_in_value_order(self):
        roles = series_roles(_points("iload", ["100m", "1m", "30m", "3m", "10m"]))
        assert roles.palette == "blue"
        # 1m, 3m, 10m, 30m, 100m take steps 0, 2, 4, 6, 8.
        assert [r["step"] for r in roles.roles] == [8, 0, 6, 2, 4]
        assert roles.swept == "iload"

    def test_temperature_is_an_ordered_sweep(self):
        roles = series_roles(_points("temp", [-40, 27, 125]))
        assert roles.palette == "blue"
        assert [r["step"] for r in roles.roles] == [0, 4, 8]

    @pytest.mark.parametrize(
        "values",
        [["tt", "ff", "ss"], ["BSS138", "2N7002", "IRLML6344"], [1, "tt", 3], ["1m", "1m", "2m"]],
        ids=["corners", "part names", "numbers and names", "a repeated value"],
    )
    def test_points_with_no_numeric_order_take_the_spectrum(self, values: list):
        roles = series_roles(_points("p", values))
        assert roles.palette == "spectrum"
        assert [r["step"] for r in roles.roles] == [0, 4, 8]

    def test_a_grid_of_two_quantities_is_not_a_sweep(self):
        series = [
            SeriesKey("V(out)", 0, i, {"corner": c, "temp": t})
            for i, (c, t) in enumerate((c, t) for c in ("tt", "ff", "ss") for t in (27, 125))
        ]
        roles = series_roles(series)
        assert roles.palette == "distinct"
        assert [r["step"] for r in roles.roles] == [0, 1, 2, 3, 4, 5]

    def test_four_signals_in_one_panel_take_the_spectrum_by_signal(self):
        series = [SeriesKey(s, 0, 0) for s in ("V(a)", "V(b)", "V(c)", "V(d)")]
        roles = series_roles(series)
        assert roles.palette == "spectrum"
        assert [r["step"] for r in roles.roles] == [0, 3, 5, 8]

    def test_two_signals_over_three_cases_colour_by_signal(self):
        series = [
            SeriesKey(s, 0, case, {"iload": v})
            for s in ("V(a)", "V(b)")
            for case, v in enumerate(("1m", "2m", "3m"))
        ]
        roles = series_roles(series)
        assert roles.palette == "spectrum"
        assert roles.by == "signal"
        assert [r["step"] for r in roles.roles] == [0, 0, 0, 8, 8, 8]

    def test_unordered_groups_turn_categorical_from_six(self):
        five = series_roles(_points("p", ["a", "b", "c", "d", "e"]))
        assert five.palette == "spectrum"
        assert [r["step"] for r in five.roles] == [0, 2, 4, 6, 8]
        six = series_roles(_points("p", ["a", "b", "c", "d", "e", "f"]))
        assert six.palette == "distinct"
        assert [r["step"] for r in six.roles] == [0, 1, 2, 3, 4, 5]

    def test_many_series_are_one_faded_colour(self):
        sweep = series_roles(_points("r", [str(k) for k in range(1, 13)]))
        assert sweep.palette == "many"
        monte_carlo = series_roles(
            [SeriesKey("V(out)", 0, i, {"R1": 1000 + i, "C1": 1e-9 * (1 + i)}) for i in range(50)]
        )
        assert monte_carlo.palette == "many"
        assert {json.dumps(r) for r in monte_carlo.roles} == {'{"scale": "many", "step": 0}'}

    def test_auto_is_the_default(self):
        series = _points("iload", ["1m", "3m"])
        assert series_roles(series, "auto") == series_roles(series)

    @pytest.mark.parametrize(
        ("palette", "steps"),
        [("blue", [8, 0, 6, 2, 4]), ("spectrum", [8, 0, 6, 2, 4]), ("distinct", [4, 0, 3, 1, 2])],
    )
    def test_a_named_palette_follows_value_order(self, palette: str, steps: list[int]):
        roles = series_roles(_points("iload", ["100m", "1m", "30m", "3m", "10m"]), palette)
        assert roles.palette == palette
        assert [r["scale"] for r in roles.roles] == [palette] * 5
        assert [r["step"] for r in roles.roles] == steps

    def test_a_named_palette_follows_drawing_order_without_one(self):
        roles = series_roles(_points("corner", ["tt", "ff", "ss"]), "blue")
        assert [r["step"] for r in roles.roles] == [0, 4, 8]

    @pytest.mark.parametrize(
        ("palette", "groups", "size"), [("blue", 12, 9), ("spectrum", 10, 9), ("distinct", 9, 8)]
    )
    def test_a_named_palette_with_too_few_colours_is_refused(
        self, palette: str, groups: int, size: int
    ):
        with pytest.raises(ResultError) as refused:
            series_roles(_points("r", [str(k) for k in range(1, groups + 1)]), palette)
        message = str(refused.value)
        assert f'palette="{palette}" has {size} colours' in message
        assert f"{groups} series groups" in message
        assert 'palette="auto"' in message

    def test_an_unknown_palette_is_refused_with_the_four(self):
        with pytest.raises(
            ResultError, match="palette must be one of auto, blue, spectrum, distinct"
        ):
            series_roles(_points("r", ["1", "2"]), "rainbow")


class TestText:
    def test_a_long_label_wraps_only_after_a_separator(self):
        label = "; ".join(f"Rload_external_{k}=4.7k" for k in range(12))
        lines = cs.wrap(label, 13, 760)
        assert len(lines) > 1
        assert "".join(lines).replace(" ", "") == label.replace(" ", "")
        assert all(line.rstrip().endswith(";") for line in lines[:-1])
        assert all(cs.text_width(line, 13) <= 760 for line in lines)

    def test_values_are_formatted_to_their_digits(self):
        assert cs.format_value(3.1964, "V", 5) == "3.1964 V"
        assert cs.format_value(-0.1036, "V", 4) == "−103.6 mV"
        assert cs.format_value(1.98e-6, "s", 4) == "1.98 µs"
        fmt = cs.column_format([44.2e3, 271.7e3], "Hz")
        assert [fmt(v) for v in (44.2e3, 271.7e3)] == ["44.2 kHz", "271.7 kHz"]

    def test_a_column_rounding_up_to_the_next_prefix_takes_that_prefix(self):
        assert cs.column_format([999.96e3], "Hz")(999.96e3) == "1.000 MHz"

    def test_a_column_without_a_unit_ends_with_its_number(self):
        assert cs.column_format([3.1964], "")(3.1964) == "3.196"


class TestOneSourceOfColour:
    @pytest.mark.parametrize("module", ["lib/plot_html.py", "lib/plot_svg.py"])
    def test_a_renderer_keeps_no_colour_of_its_own(self, module: str):
        # Every colour comes from chart_style's tokens, so the renderings and
        # the themes cannot drift apart.
        source = (PACKAGE / module).read_text(encoding="utf-8")
        assert not re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", source)
