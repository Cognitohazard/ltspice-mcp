"""How a chart looks: the one place that decides it.

``plot_waveform`` draws one plot spec three ways: the interactive widget, the
HTML file (both from the JS core in :mod:`ltspice_mcp.lib.plot_html`) and the
static SVG behind the attached PNG (:mod:`ltspice_mcp.lib.plot_svg`). Every
colour, size and font they draw with, the rule that gives each series its
colour (:func:`series_roles`), the tick and number formats and the text-width
table are here, so the three renderings and the ``plot`` recipe of
``analyze_results`` cannot drift apart. Neither renderer keeps a colour of its
own: a series carries a *role* (a scale and a step), which each renderer maps
to the current theme's token, so the widget can change theme without a new
spec.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, Literal

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib.format import parse_spice_value, si_prefix

# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

#: The colour tokens of each theme. ``categorical`` holds the eight slots in
#: their fixed order; ``blue`` and ``spectrum`` the nine steps of each ordered
#: scale (``blue`` light to dark in the light theme and dark to light in the
#: dark one, so the last step is the most prominent line on either ground;
#: ``spectrum`` cold to hot at an even lightness, the same in both).
THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "grid_minor": "#f3f3f3",
        "axis": "#c2c2c2",
        "ref": "#8f8f8f",
        "categorical": (
            "#257de0", "#f47230", "#00b894", "#f2a600",
            "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
        ),
        "blue": (
            "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
            "#2370cd", "#1b64be", "#1757ac", "#0f4a96",
        ),
        "spectrum": (
            "#5f6cce", "#0181c7", "#068da1", "#0c9484", "#2a9b4f",
            "#7e9100", "#a9830d", "#cf7014", "#dc655f",
        ),
        "band_opacity": 0.08,
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "grid_minor": "#242424",
        "axis": "#474747",
        "ref": "#7d7d7d",
        "categorical": (
            "#338ced", "#e76624", "#00a888", "#d28e05",
            "#e24d8b", "#0aac23", "#9887ef", "#eb6263",
        ),
        "blue": (
            "#1757ac", "#1b64be", "#2370cd", "#257de0", "#338ced",
            "#519ced", "#6aabf1", "#84b9f3", "#b6d5f8",
        ),
        "spectrum": (
            "#5f6cce", "#0181c7", "#068da1", "#0c9484", "#2a9b4f",
            "#7e9100", "#a9830d", "#cf7014", "#dc655f",
        ),
        "band_opacity": 0.14,
    },
}  # fmt: skip

#: Opacity of every series of a chart drawn in one colour (``many``).
MANY_OPACITY = 0.4
#: Opacity of the series the widget does not raise while a legend row is hovered.
DIMMED_OPACITY = 0.3

#: How the first of two sources is drawn, under the second: dashed, thinner,
#: faded, with hollow dots and thinner mark bars. The second is drawn as one
#: source is (``SIZE["line"]``, solid, filled dots).
FIRST_SOURCE: dict[str, Any] = {"dash": [5, 4], "width": 1.5, "opacity": 0.6}

#: The font stacks: the browser's own sans first for the HTML and the widget;
#: for the static image Segoe UI (Windows), then faces a Linux host has.
FONT_HTML = 'system-ui, "Segoe UI", -apple-system, "Helvetica Neue", Arial, sans-serif'
FONT_SVG = "Segoe UI, Helvetica Neue, Arial, Liberation Sans, DejaVu Sans, sans-serif"

#: Sizes in px at the reference width, and the layout's fixed lengths.
SIZE: dict[str, float] = {
    "width": 800,
    "title": 17,
    "subtitle": 13,
    "axis_title": 12,
    "tick": 12,
    "legend": 13,
    "legend_head": 12,
    "mark_label": 12,
    "ref_label": 11,
    "halo": 4,
    "line": 2,
    "dot_r": 4,
    "dot_ring": 2,
    "gutter": 16,
    "tick_column": 44,
    "tick_gap": 8,
    "legend_column": 0.3,
}


#: Plot height of each panel: equal for every panel of one chart.
def panel_height(n_panels: int) -> int:
    """Plot-area height of each panel of a chart of ``n_panels``."""
    if n_panels <= 1:
        return 230
    if n_panels <= 4:
        return 190
    return 150


#: The scales a series' role names.
Scale = Literal["blue", "spectrum", "distinct", "many"]
#: The values ``palette`` takes.
Palette = Literal["auto", "blue", "spectrum", "distinct"]
PALETTES: tuple[str, ...] = ("auto", "blue", "spectrum", "distinct")


def palette_named(value: Any) -> Any:
    """``value`` when it names a palette; else a ValueError naming the four,
    for an argument's validator."""
    if value not in PALETTES:
        raise ValueError(f"palette must be one of {', '.join(PALETTES)}")
    return value


#: How many colours each named scale has.
_SCALE_SIZE: dict[str, int] = {"blue": 9, "spectrum": 9, "distinct": 8}


def role_color(role: Mapping[str, Any], theme: str = "light") -> str:
    """The colour a series' role is drawn in, in ``theme``."""
    tokens = THEMES[theme]
    scale = role["scale"]
    if scale in ("distinct", "many"):
        return tokens["categorical"][role["step"]]
    return tokens[scale][role["step"]]


def role_opacity(role: Mapping[str, Any]) -> float:
    """The stroke opacity of a series' role: faded for ``many``, and again
    for the first of two sources."""
    opacity = MANY_OPACITY if role["scale"] == "many" else 1.0
    return opacity * FIRST_SOURCE["opacity"] if role.get("first_source") else opacity


def role_width(role: Mapping[str, Any]) -> float:
    """The line width of a series' role (and of its mark bars)."""
    return FIRST_SOURCE["width"] if role.get("first_source") else SIZE["line"]


def role_dash(role: Mapping[str, Any]) -> list[int] | None:
    """The dash of a series' role: the first of two sources is dashed."""
    return FIRST_SOURCE["dash"] if role.get("first_source") else None


# ---------------------------------------------------------------------------
# Colour roles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesKey:
    """What a series is, for its colour: the signal it draws, the panel it is
    drawn in, and the point it is of (``point``: any hashable identity of the
    case and step; ``values``: everything the point assigns, its case's
    assignments and its step's values)."""

    signal: str
    panel: int
    point: Any
    values: Mapping[str, Any] = field(default_factory=dict)
    #: Which of two sources it draws (0 or 1). With two sources ``point`` is
    #: what pairs a point with its partner in the other source, so a pair is
    #: one colour group, and ``values`` the pairing key's values.
    source: int = 0


@dataclass(frozen=True)
class Roles:
    """Each series' role, the scale they were drawn from, and the colour
    groups in the order their colours run (``groups[g]`` lists the series of
    group ``g``)."""

    roles: list[dict[str, Any]]
    palette: str
    groups: list[list[int]]
    #: The one quantity whose numeric order the groups follow, when they are
    #: the points of an ordered sweep.
    swept: str | None = None
    #: What the groups are: the points drawn, or the signals of a panel.
    by: Literal["point", "signal"] = "point"


def numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value) if math.isfinite(value) else None
    try:
        number = parse_spice_value(str(value))
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def sweep_order(points: Sequence[Mapping[str, Any]]) -> tuple[str, list[int]] | None:
    """The quantity ``points`` (each point's values) are an ordered sweep of,
    and the points' indices in its value order; None when they are not one.

    They are when they differ in exactly one quantity, every value of it reads
    as a SPICE number (``1m``, ``4.7k``, ``27``) and no two are equal.
    """
    from ltspice_mcp.lib.points import assignments_that_differ

    if len(points) < 2:
        return None
    differ = assignments_that_differ(points)
    if len(differ) != 1:
        return None
    name = differ[0]
    numbers = [numeric(values.get(name)) if name in values else None for values in points]
    if any(number is None for number in numbers):
        return None
    if len(set(numbers)) != len(numbers):
        return None
    return name, sorted(range(len(points)), key=lambda i: numbers[i] or 0.0)


def _spread(n: int) -> list[int]:
    """Steps of a nine-step scale for ``n`` groups: both ends, evenly spaced."""
    if n == 1:
        return [4]
    return [round(i * 8 / (n - 1)) for i in range(n)]


def series_roles(
    series: Sequence[SeriesKey], palette: str = "auto", *, two_sources: bool = False
) -> Roles:
    """Each series' colour role, as a chart of ``series`` draws them.

    The colour groups are the signals of a panel when one panel draws several
    signals; else the points drawn, in value order when they are an ordered
    sweep (:func:`sweep_order`), else in drawing order. ``palette="auto"``
    draws one group in blue, an ordered sweep of up to nine points in the blue
    scale, up to five unordered groups in the spectrum, six to eight in the
    categorical slots, and more in one faded colour (``many``). A named
    palette colours the groups with its scale whatever the chart, and is
    refused when the chart has more groups than the scale has colours.

    With ``two_sources`` a point and its pair in the other source are one
    group (their ``point`` is equal), the ordered-sweep test runs over the
    groups of both sources, ``auto`` draws them in the spectrum (an ordered
    sweep of up to nine groups in value order, one group at step 1), and each
    role of the first source carries ``first_source``.
    """
    if palette not in PALETTES:
        raise ResultError(f"palette must be one of {', '.join(PALETTES)}")
    signals_in_panel: dict[int, set[str]] = {}
    for key in series:
        signals_in_panel.setdefault(key.panel, set()).add(key.signal)
    by_signal = any(len(names) > 1 for names in signals_in_panel.values())

    groups: list[list[int]] = []
    swept: str | None = None
    if by_signal:
        order = list(dict.fromkeys(key.signal for key in series))
        groups = [[i for i, key in enumerate(series) if key.signal == s] for s in order]
    else:
        points = list(dict.fromkeys(key.point for key in series))
        values: dict[Any, Mapping[str, Any]] = {}
        for key in series:
            values.setdefault(key.point, key.values)
        ordered = sweep_order([values[p] for p in points])
        if ordered is not None:
            swept, by_value = ordered
            points = [points[i] for i in by_value]
        groups = [[i for i, key in enumerate(series) if key.point == p] for p in points]

    n = len(groups)
    scale: str
    if palette == "auto":
        if n == 1:
            scale = "spectrum" if two_sources else "blue"
        elif swept is not None:
            scale = ("spectrum" if two_sources else "blue") if n <= 9 else "many"
        elif n <= 5:
            scale = "spectrum"
        elif n <= 8:
            scale = "distinct"
        else:
            scale = "many"
    else:
        size = _SCALE_SIZE[palette]
        if n > size:
            raise ResultError(
                f'palette="{palette}" has {size} colours and this chart has {n} series '
                'groups; draw fewer points, or use palette="auto", which draws many series '
                "in one faded colour"
            )
        scale = palette

    if scale == "many":
        steps = [0] * n
    elif scale == "distinct":
        steps = list(range(n))
    elif scale == "spectrum" and n == 1:
        steps = [1]
    else:
        steps = _spread(n)
    roles: list[dict[str, Any]] = [{} for _ in series]
    for group, step in zip(groups, steps, strict=True):
        for i in group:
            roles[i] = {"scale": scale, "step": step}
            if two_sources and series[i].source == 0:
                roles[i]["first_source"] = True
    return Roles(roles, scale, groups, swept, "signal" if by_signal else "point")


# ---------------------------------------------------------------------------
# Ticks
# ---------------------------------------------------------------------------

MINUS = "−"


def signed(text: str) -> str:
    """``text`` with its minus sign as U+2212, and no sign on a zero."""
    if text.startswith("-"):
        body = text[1:]
        return body if not any(c in "123456789" for c in body) else MINUS + body
    return text


def linear_ticks(lo: float, hi: float, target: int = 5) -> list[float]:
    """Round ticks inside ``[lo, hi]``, stepped 1, 2, 2.5 or 5 x 10^n."""
    span = hi - lo
    if not span > 0:
        return [lo]
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    step = next((m * mag for m in (1, 2, 2.5, 5, 10) if raw <= m * mag * (1 + 1e-9)), 10 * mag)
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return [0.0 if k == 0 else k * step for k in range(first, last + 1)]


def _multiple_ticks(lo: float, hi: float, base: float, factors: Sequence[int]) -> list[float]:
    span = hi - lo
    step = next((base * m for m in factors if span / (base * m) <= 8), base * factors[-1])
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return [0.0 if k == 0 else k * step for k in range(first, last + 1)]


def db_ticks(lo: float, hi: float) -> list[float]:
    """Magnitude ticks: multiples of 20 dB, or of 10 dB over a span under 60 dB."""
    base = 10.0 if hi - lo < 60 else 20.0
    return _multiple_ticks(lo, hi, base, (1, 2, 5, 10, 20, 50))


def degree_ticks(lo: float, hi: float) -> list[float]:
    """Phase ticks: multiples of 45°, or of 15° over a span under 90°."""
    base = 15.0 if hi - lo < 90 else 45.0
    return _multiple_ticks(lo, hi, base, (1, 2, 4, 8, 16, 32))


def tick_labels(ticks: Sequence[float], unit: str | None = None) -> tuple[list[str], str]:
    """Labels for linear ``ticks`` and the axis's SI prefix.

    One prefix for the whole axis, from its largest tick. With a ``unit`` the
    prefix joins it in the axis title and the labels are plain numbers; with
    none each label but zero's carries it. Every label takes the fewest decimals that
    print every tick exactly (a 2.5 step prints ``2.5``, never ``3``), so no
    two ticks print alike.
    """
    top = max((abs(t) for t in ticks), default=0.0)
    if not top:
        return ["0" for _ in ticks], ""
    scale, prefix = si_prefix(top)
    gaps = [abs(b - a) for a, b in pairwise(ticks) if b != a]
    step = min(gaps) if gaps else top
    decimals = 6
    for d in range(7):
        if all(
            abs(float(f"{t / scale:.{d}f}") * scale - t) <= 1e-9 * max(abs(t), step) for t in ticks
        ):
            decimals = d
            break
    suffix = "" if unit else prefix
    labels = [signed(f"{t / scale:.{decimals}f}") + (suffix if t else "") for t in ticks]
    return labels, prefix


def log_ticks(lo: float, hi: float) -> list[float]:
    """Decade ticks inside ``[lo, hi]``, with 2 and 5 of each decade added when
    the span holds fewer than two decades."""
    first = math.ceil(math.log10(lo) - 1e-9)
    last = math.floor(math.log10(hi) + 1e-9)
    if hi / lo >= 100 * (1 - 1e-9):
        return [10.0**k for k in range(first, last + 1)]
    return sorted(
        v
        for k in range(first - 1, last + 1)
        for m in (1.0, 2.0, 5.0)
        if lo * (1 - 1e-9) <= (v := m * 10.0**k) <= hi * (1 + 1e-9)
    )


def log_minor_ticks(lo: float, hi: float) -> list[float]:
    """The 2 to 9 of each decade inside ``[lo, hi]``: unlabelled gridlines."""
    first = math.floor(math.log10(lo))
    last = math.ceil(math.log10(hi))
    return [
        v for k in range(first, last + 1) for m in range(2, 10) if lo <= (v := m * 10.0**k) <= hi
    ]


def log_label(value: float) -> str:
    """A log axis's tick label: ``10``, ``100``, ``1k``, ``2k``, ``1M``."""
    if value == 0 or not math.isfinite(value):
        return "0" if value == 0 else ""
    scale, prefix = si_prefix(abs(value))
    return signed(f"{value / scale:g}") + prefix


def axis_title(name: str, unit: str | None, prefix: str = "") -> str:
    """An axis title: its name, then its unit with the axis's prefix."""
    return f"{name} ({prefix}{unit})" if unit else name


# ---------------------------------------------------------------------------
# Values beside marks
# ---------------------------------------------------------------------------

#: What a cell with no value shows.
NO_VALUE = "—"


def _trimmed(text: str) -> str:
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_value(value: float, unit: str, digits: int) -> str:
    """``value`` to ``digits`` significant digits with its SI prefix and unit,
    trailing zeros trimmed: ``3.1964 V``, ``−113.3 mV``, ``1.98 µs``."""
    if value == 0:
        return f"0 {unit}".rstrip()
    scale, prefix = si_prefix(abs(value))
    scaled = value / scale
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(scaled)) + 1e-12))
    return f"{signed(_trimmed(f'{scaled:.{decimals}f}'))} {prefix}{unit}".rstrip()


def column_format(values: Sequence[float], unit: str, *, decimals: int | None = None):
    """A formatter for one legend column: every number with the same prefix
    and decimals, chosen so the largest has four significant digits, or with
    ``decimals`` fixed and no prefix (a phase margin, one decimal)."""
    finite = [abs(v) for v in values if math.isfinite(v)]
    if decimals is not None or not finite:
        fixed = 1 if decimals is None else decimals
        return lambda v: signed(f"{v:.{fixed}f}") + unit
    # Rounded to four digits first, so 999.96 kHz takes the prefix of the
    # 1.000 MHz it prints as.
    top = float(f"{max(finite):.4g}")
    scale, prefix = si_prefix(top) if top else (1.0, "")
    places = max(0, 3 - math.floor(math.log10(top / scale) + 1e-12)) if top else 0
    return lambda v: f"{signed(f'{v / scale:.{places}f}')} {prefix}{unit}".rstrip()


# ---------------------------------------------------------------------------
# Text widths
# ---------------------------------------------------------------------------

# Advance widths of DejaVu Sans, the widest face the static image falls back
# to, in 1/2048 em: a width measured with it is never short of the face drawn.
_ADVANCE: dict[str, int] = dict(
    zip(
        " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`"
        "abcdefghijklmnopqrstuvwxyz{|}~",
        (
            651,
            821,
            942,
            1716,
            1303,
            1946,
            1597,
            563,
            799,
            799,
            1024,
            1716,
            651,
            739,
            651,
            690,
            1303,
            1303,
            1303,
            1303,
            1303,
            1303,
            1303,
            1303,
            1303,
            1303,
            690,
            690,
            1716,
            1716,
            1716,
            1087,
            2048,
            1401,
            1405,
            1430,
            1577,
            1294,
            1178,
            1587,
            1540,
            604,
            604,
            1343,
            1141,
            1767,
            1532,
            1612,
            1235,
            1612,
            1423,
            1300,
            1251,
            1499,
            1401,
            2025,
            1403,
            1251,
            1403,
            799,
            690,
            799,
            1716,
            1024,
            1024,
            1255,
            1300,
            1126,
            1300,
            1260,
            721,
            1300,
            1298,
            569,
            569,
            1186,
            569,
            1995,
            1298,
            1253,
            1300,
            1300,
            842,
            1067,
            803,
            1298,
            1212,
            1675,
            1212,
            1212,
            1075,
            1303,
            690,
            1303,
            1716,
        ),
        strict=True,
    )
)
_ADVANCE.update({"µ": 1320, "·": 651, "°": 1024, MINUS: 1716, "±": 1716, "—": 2048})


def text_width(text: str, size: float, *, bold: bool = False) -> float:
    """The width in px ``text`` takes at ``size`` px, measured conservatively
    (an unknown character counts as one em)."""
    em = sum(_ADVANCE.get(c, 2048) for c in text) / 2048
    return em * size * (1.1 if bold else 1.0)


def wrap(text: str, size: float, width: float) -> list[str]:
    """``text`` in lines no wider than ``width``, broken only after ``;`` or
    ``,`` (a line with no such break is kept whole)."""
    if text_width(text, size) <= width:
        return [text]
    pieces: list[str] = []
    start = 0
    for i, c in enumerate(text):
        if c in ";," and i + 1 < len(text):
            pieces.append(text[start : i + 1])
            start = i + 1
    pieces.append(text[start:])
    lines: list[str] = []
    for piece in pieces:
        if lines and text_width(lines[-1] + piece, size) <= width:
            lines[-1] += piece
        else:
            lines.append(piece.lstrip() if lines else piece)
    return lines
