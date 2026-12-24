"""Static waveform rendering: one plot spec drawn as SVG for a model to look at.

``plot_waveform``'s interactive chart (:mod:`ltspice_mcp.lib.plot_html`) is for a
person: zoom, pan and hover do nothing for a model, which reads one still
frame. This module draws that frame from the same plot spec the chart takes,
with the same title, legend, colours and marks, and returns SVG markup;
:mod:`ltspice_mcp.lib.raster` turns it into the PNG attached to the reply.

Every colour, size and font comes from :mod:`ltspice_mcp.lib.chart_style`;
every word and number shown was formatted when the spec was built, except
the tick labels, which follow the rule the widget follows on zoom. Text is
measured with a conservative width table, so no label is cut: a legend label
wider than the chart wraps, a mark label is moved until it clears every other
text, and a reference line's label is put where no trace crosses it.

It is plain string building with no plotting dependency, so the one optional
piece is the rasterizer the schematic renders already use (the ``raster``
extra). Every panel is drawn over the same x range, so a feature lines up
vertically across panels the way the chart's shared cursor lines it up.

Security: every label is XML-escaped and stripped of characters XML cannot
carry; no spec value is emitted as markup.
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from ltspice_mcp.lib import chart_style as cs

_WIDTH = 800
_SIZE = cs.SIZE
_GUTTER = _SIZE["gutter"]
_PLOT_LEFT = _GUTTER + _SIZE["tick_column"] + _SIZE["tick_gap"]
#: Space between the title block and the first panel's axis title.
_TITLE_GAP = 30
#: Space from one panel's bottom to the next panel's top (its axis title sits in it).
_PANEL_GAP = 32
_LEGEND_ROW = 22
_LEGEND_KEY = 24
#: The least width of a legend table's label column.
_MIN_LABEL = 120.0
#: The space after each value column; the last one's may lie past the edge.
_COLUMN_GAP = 24

# XML 1.0 cannot carry these at all, escaped or not.
_XML_INVALID = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")

Box = tuple[float, float, float, float]


def _esc(text: object) -> str:
    return html.escape(_XML_INVALID.sub("", str(text)), quote=True)


def _num(value: float) -> str:
    return repr(float(value))


def _box(x: float, y: float, text: str, size: float, anchor: str = "start") -> Box:
    """The box a text takes, measured as conservatively as the width table."""
    width = cs.text_width(text, size)
    left = x - width if anchor == "end" else x - width / 2 if anchor == "middle" else x
    return left, y - 0.8 * size, left + width, y + 0.25 * size


def _overlaps(a: Box, b: Box, pad: float = 1.0) -> bool:
    return a[0] - pad < b[2] and b[0] - pad < a[2] and a[1] - pad < b[3] and b[1] - pad < a[3]


def _segment_hits(box: Box, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Whether the segment ``a``-``b`` passes through ``box`` (Liang-Barsky)."""
    x0, y0, x1, y1 = box
    t0, t1 = 0.0, 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    for p, q in ((-dx, a[0] - x0), (dx, x1 - a[0]), (-dy, a[1] - y0), (dy, y1 - a[1])):
        if p == 0:
            if q < 0:
                return False
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return False
    return True


@dataclass
class _Canvas:
    """The SVG being built, the boxes of the text placed on it and the
    polylines of the traces drawn, so a movable label can be put clear of both."""

    tokens: Mapping[str, Any]
    theme: str = "light"
    parts: list[str] = field(default_factory=list)
    boxes: list[Box] = field(default_factory=list)
    lines: list[list[tuple[float, float]]] = field(default_factory=list)

    def text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float,
        anchor: str = "start",
        fill: str | None = None,
        weight: int | None = None,
        cls: str | None = None,
        halo: bool = False,
        **data: Any,
    ) -> None:
        attrs = [f'x="{x:.1f}" y="{y:.1f}" font-size="{size:g}" text-anchor="{anchor}"']
        attrs.append(f'fill="{fill or self.tokens["ink"]}"')
        if weight:
            attrs.append(f'font-weight="{weight}"')
        if cls:
            attrs.append(f'class="{cls}"')
        if halo:
            attrs.append(
                f'stroke="{self.tokens["surface"]}" stroke-width="{_SIZE["halo"]}" '
                'paint-order="stroke" stroke-linejoin="round"'
            )
        attrs += [f'data-{k.replace("_", "-")}="{_esc(v)}"' for k, v in data.items()]
        self.parts.append(f"<text {' '.join(attrs)}>{_esc(text)}</text>")
        self.boxes.append(_box(x, y, text, size, anchor))

    def clear(self, box: Box, *, of_lines: bool) -> bool:
        if any(_overlaps(box, other) for other in self.boxes):
            return False
        if of_lines:
            return not any(
                _segment_hits(box, a, b) for line in self.lines for a, b in pairwise(line)
            )
        return True

    def place(
        self,
        candidates: Sequence[tuple[float, float, str]],
        text: str,
        size: float,
        bounds: Box,
        *,
        avoid_lines: bool,
    ) -> tuple[float, float, str] | None:
        """The first candidate ``(x, y, anchor)`` whose box stays in ``bounds``
        and clears every text placed (and, with ``avoid_lines``, every trace);
        failing that, the first that clears the text alone."""
        fitting = []
        for x, y, anchor in candidates:
            box = _box(x, y, text, size, anchor)
            inside = (
                box[0] >= bounds[0] and box[2] <= bounds[2]
                and box[1] >= bounds[1] and box[3] <= bounds[3]
            )  # fmt: skip
            if inside:
                fitting.append((x, y, anchor, box))
        for x, y, anchor, box in fitting:
            if self.clear(box, of_lines=avoid_lines):
                return x, y, anchor
        if avoid_lines:
            for x, y, anchor, box in fitting:
                if self.clear(box, of_lines=False):
                    return x, y, anchor
        return None


def _finite(values: Sequence[Any], *, positive: bool = False) -> list[float]:
    out = []
    for v in values:
        if v is None:
            continue
        f = float(v)
        if math.isfinite(f) and (not positive or f > 0):
            out.append(f)
    return out


def _x_range(panels: Sequence[Mapping[str, Any]], log: bool) -> tuple[float, float]:
    xs = [v for p in panels for table in p["tables"] for v in _finite(table[0], positive=log)]
    if not xs:
        return (1.0, 10.0) if log else (0.0, 1.0)
    lo, hi = min(xs), max(xs)
    if hi > lo:
        return lo, hi
    return (lo / 2, lo * 2) if log else (lo - 1.0, lo + 1.0)


def _mark_ys(panel: Mapping[str, Any]) -> list[float]:
    ys: list[float] = []
    for mark in panel.get("marks") or ():
        for key in ("y", "y0", "y1"):
            if mark.get(key) is not None and (mark["type"] != "ref" or mark.get("axis") == "y"):
                ys.append(float(mark[key]))
    return ys


def _y_range(panel: Mapping[str, Any]) -> tuple[float, float]:
    ys = [v for table in panel["tables"] for row in table[1:] for v in _finite(row)]
    ys += _finite(_mark_ys(panel))
    if not ys:
        return 0.0, 1.0
    lo, hi = min(ys), max(ys)
    if hi == lo:
        pad = abs(lo) * 0.05 or 1.0
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.06
    return lo - pad, hi + pad


class _Axis:
    """Maps a data value to a pixel along one axis (linear or log10)."""

    def __init__(self, lo: float, hi: float, p0: float, p1: float, log: bool) -> None:
        self.log = log
        self.lo = math.log10(lo) if log else lo
        self.hi = math.log10(hi) if log else hi
        self.p0, self.p1 = p0, p1

    def __call__(self, value: float) -> float:
        v = math.log10(value) if self.log else value
        return self.p0 + (v - self.lo) / (self.hi - self.lo) * (self.p1 - self.p0)


def _trace_points(
    xs: Sequence[Any], ys: Sequence[Any], sx: _Axis, sy: _Axis
) -> list[list[tuple[float, float]]]:
    """Pixel polylines of one series; a null or non-finite sample breaks the line."""
    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for x, y in zip(xs, ys, strict=False):
        fx = float(x) if x is not None else math.nan
        fy = float(y) if y is not None else math.nan
        if not (math.isfinite(fx) and math.isfinite(fy)) or (sx.log and fx <= 0):
            if current:
                runs.append(current)
            current = []
            continue
        current.append((sx(fx), sy(fy)))
    if current:
        runs.append(current)
    return runs


def _path(runs: Sequence[Sequence[tuple[float, float]]]) -> str:
    parts: list[str] = []
    for run in runs:
        (x0, y0), rest = run[0], run[1:]
        # A one-sample run still shows: the round cap draws a dot.
        parts.append(f"M{x0:.1f},{y0:.1f}")
        parts.append(" ".join(f"L{x:.1f},{y:.1f}" for x, y in (rest or [(x0, y0)])))
    return " ".join(parts)


def _y_ticks(kind: str | None, lo: float, hi: float) -> list[float]:
    if kind == "db":
        return cs.db_ticks(lo, hi)
    if kind == "deg":
        return cs.degree_ticks(lo, hi)
    return cs.linear_ticks(lo, hi, target=4)


def _row_text(row: Mapping[str, Any]) -> str:
    """What a legend row writes: its label, or a block's heading."""
    return str(row.get("label", row.get("heading", "")))


def _key_width(legend: Mapping[str, Any]) -> float:
    """The width of a legend row's key: room for both strokes of a pair when
    the chart draws two sources."""
    return 2 * _LEGEND_KEY if legend.get("sources") else _LEGEND_KEY


def _sources_width(legend: Mapping[str, Any]) -> float:
    """The width of the header row that keys each of two sources."""
    return sum(
        _LEGEND_KEY + 6 + cs.text_width(str(source["label"]), _SIZE["legend"]) + 16
        for source in legend.get("sources") or ()
    )


def _legend_layout(legend: Mapping[str, Any], width: float) -> tuple[bool, float]:
    """Whether the legend goes in a right-hand column, and that column's width:
    only when every label fits in 30 % of the chart's width and there are no
    value columns."""
    column = width * _SIZE["legend_column"]
    if legend.get("columns"):
        return False, 0.0
    widest = max(
        (cs.text_width(_row_text(r), _SIZE["legend"]) for r in legend.get("rows") or ()),
        default=0.0,
    )
    fits = widest + _key_width(legend) + 6 <= column and _sources_width(legend) <= column
    return fits, column


def _legend_blocks(legend: Mapping[str, Any], width: float) -> list[Mapping[str, Any]]:
    """The legend as the tables drawn one below another: itself where the
    heads of its value columns fit ``width``, else its columns in the fewest
    equal runs whose heads do. A later table leaves out the rows it has no
    value for."""
    heads = list(legend.get("columns") or ())
    room = width - 2 * _GUTTER - _key_width(legend) - 6 - _MIN_LABEL + _COLUMN_GAP
    widths = [cs.text_width(head, _SIZE["legend_head"]) + _COLUMN_GAP for head in heads]
    size = len(heads)
    for tables in range(1, len(heads) + 1):
        size = math.ceil(len(heads) / tables)
        if all(sum(widths[k : k + size]) <= room for k in range(0, len(heads), size)):
            break
    if size == len(heads):
        return [legend]
    blocks: list[Mapping[str, Any]] = []
    for k in range(0, len(heads), size):
        rows = [
            {**row, "cells": row["cells"][k : k + size]} if row.get("cells") else row
            for row in legend.get("rows") or ()
        ]
        if k:
            rows = [row for row in rows if "heading" in row or any(row.get("cells") or ())]
        blocks.append({**legend, "columns": heads[k : k + size], "rows": rows})
    return blocks


def _legend_height(legend: Mapping[str, Any], width: float) -> float:
    """The height of the legend: its tables', the sources keyed once."""
    blocks = _legend_blocks(legend, width)
    height = sum(_table_height(block, width) for block in blocks)
    return height + (_LEGEND_ROW if height and legend.get("sources") else 0)


def _table_height(legend: Mapping[str, Any], width: float) -> float:
    rows = list(legend.get("rows") or ())
    if not rows:
        return 0.0
    label_width, columns = _label_width(legend, width)
    lines = sum(_row_lines(r, label_width, columns) for r in rows)
    head = _LEGEND_ROW if legend.get("columns") else 0
    return head + lines * _LEGEND_ROW


def _column_widths(legend: Mapping[str, Any]) -> list[float]:
    heads = list(legend.get("columns") or ())
    widths = []
    for k, head in enumerate(heads):
        cells = [
            str((r.get("cells") or [])[k]) for r in legend.get("rows") or () if r.get("cells")
        ]
        widths.append(
            max([cs.text_width(head, _SIZE["legend_head"])]
                + [cs.text_width(c, _SIZE["legend"]) for c in cells]) + _COLUMN_GAP
        )  # fmt: skip
    return widths


def _fit_columns(legend: Mapping[str, Any], widths: list[float], room: float) -> list[float]:
    """``widths`` with the widest columns narrowed to fit ``room`` together,
    none below its head; their cells wrap (:func:`_cell_lines`)."""
    heads = [cs.text_width(h, _SIZE["legend_head"]) + _COLUMN_GAP for h in legend.get("columns") or ()]
    cap = max(widths, default=0.0)
    while sum(widths) > room and cap > max(heads):
        cap -= 1.0
        widths = [max(head, min(w, cap)) for head, w in zip(heads, widths, strict=True)]
    return widths


def _cell_lines(row: Mapping[str, Any], columns: Sequence[float]) -> list[list[str]]:
    """The lines of each value cell of a legend row in its column's width."""
    return [
        cs.wrap(str(cell), _SIZE["legend"], w - _COLUMN_GAP)
        for cell, w in zip(row.get("cells") or (), columns, strict=False)
    ]


def _row_lines(row: Mapping[str, Any], label_width: float, columns: Sequence[float]) -> int:
    """How many lines a legend row takes: its label's, or its longest cell's."""
    label = cs.wrap(_row_text(row), _SIZE["legend"], label_width)
    return max(len(label), *(len(cell) for cell in _cell_lines(row, columns)), 1)


def _label_width(legend: Mapping[str, Any], width: float) -> tuple[float, list[float]]:
    room = width - 2 * _GUTTER - _key_width(legend) - 6
    columns = _fit_columns(legend, _column_widths(legend), room - _MIN_LABEL + _COLUMN_GAP)
    available = room - sum(columns)
    widest = max(
        (cs.text_width(_row_text(r), _SIZE["legend"]) for r in legend.get("rows") or ()),
        default=0.0,
    )
    return max(_MIN_LABEL, min(available, widest + 24)), columns


def _stroke(role: Mapping[str, Any]) -> str:
    """A line's width, opacity and dash in its role's style."""
    dash = cs.role_dash(role)
    return (
        f'stroke-opacity="{cs.role_opacity(role):g}" stroke-width="{cs.role_width(role):g}"'
        + (f' stroke-dasharray="{" ".join(str(d) for d in dash)}"' if dash else "")
    )


def _key(
    canvas: _Canvas,
    x: float,
    y: float,
    role: Mapping[str, Any],
    color: str | None = None,
) -> None:
    color = color or cs.role_color(role, canvas.theme)
    cap = "butt" if cs.role_dash(role) else "round"
    canvas.parts.append(
        f'<line class="legend-key" x1="{x:.1f}" y1="{y:.1f}" x2="{x + _LEGEND_KEY - 4:.1f}" '
        f'y2="{y:.1f}" stroke="{color}" {_stroke(role)} stroke-linecap="{cap}"/>'
    )


def _row_key(canvas: _Canvas, x: float, y: float, row: Mapping[str, Any], two: bool) -> None:
    """A legend row's key: its line, or, in a chart of two sources, a stroke
    for each source the row draws (the first's dashed and faded, then the
    second's) in the place of each."""
    if not two:
        _key(canvas, x, y, row["role"])
        return
    for source in row.get("sources") or (1,):
        role = {**row["role"], "first_source": True} if source == 0 else row["role"]
        _key(canvas, x + source * _LEGEND_KEY, y, role)


def _bar_width(mark: Mapping[str, Any]) -> float:
    """A mark bar's width: thinner for the first of two sources."""
    return cs.FIRST_SOURCE["width"] if (mark.get("role") or {}).get("first_source") else 2.0


def _sources_header(canvas: _Canvas, legend: Mapping[str, Any], x: float, y: float) -> None:
    """The header row of a chart of two sources: each source's line, in the
    secondary ink, and the name the chart draws it by."""
    tokens = canvas.tokens
    for source in legend.get("sources") or ():
        role: dict[str, Any] = {"scale": "blue", "step": 0}
        if source.get("first_source"):
            role["first_source"] = True
        _key(canvas, x, y - 4.5, role, tokens["ink2"])
        x += _LEGEND_KEY + 6
        label = str(source["label"])
        canvas.text(x, y, label, size=_SIZE["legend"], fill=tokens["ink2"], cls="legend-source")
        x += cs.text_width(label, _SIZE["legend"]) + 16


def _draw_legend(
    canvas: _Canvas, legend: Mapping[str, Any], x: float, top: float, width: float
) -> None:
    if legend.get("sources"):
        _sources_header(canvas, legend, x, top + 14)
        top += _LEGEND_ROW
    for block in _legend_blocks(legend, width):
        _draw_table(canvas, block, x, top, width)
        top += _table_height(block, width)


def _draw_table(
    canvas: _Canvas, legend: Mapping[str, Any], x: float, top: float, width: float
) -> None:
    tokens = canvas.tokens
    rows = list(legend.get("rows") or ())
    label_width, columns = _label_width(legend, width)
    heads = list(legend.get("columns") or ())
    two = bool(legend.get("sources"))
    key_width = _key_width(legend)
    y = top + 14
    if heads:
        cx = x + key_width + 6 + label_width
        for head, w in zip(heads, columns, strict=True):
            canvas.text(cx, y, head, size=_SIZE["legend_head"], fill=tokens["ink2"],
                        cls="legend-head")  # fmt: skip
            cx += w
        y += _LEGEND_ROW
    for row in rows:
        if "heading" in row:
            canvas.text(x, y, str(row["heading"]), size=_SIZE["legend"], fill=tokens["ink2"],
                        weight=500, cls="legend-heading")  # fmt: skip
            y += _LEGEND_ROW
            continue
        lines = cs.wrap(str(row["label"]), _SIZE["legend"], label_width)
        _row_key(canvas, x, y - 4.5, row, two)
        lx = x + key_width + 6
        if len(lines) == 1:
            canvas.text(lx, y, lines[0], size=_SIZE["legend"], cls="legend-label")
        else:
            spans = "".join(
                f'<tspan x="{lx:.1f}" dy="{0 if k == 0 else _LEGEND_ROW}">{_esc(line)}</tspan>'
                for k, line in enumerate(lines)
            )
            canvas.parts.append(
                f'<text x="{lx:.1f}" y="{y:.1f}" font-size="{_SIZE["legend"]}" '
                f'fill="{tokens["ink"]}" class="legend-label">{spans}</text>'
            )
            for k, line in enumerate(lines):
                canvas.boxes.append(_box(lx, y + k * _LEGEND_ROW, line, _SIZE["legend"]))
        cx = lx + label_width
        for cell, w in zip(_cell_lines(row, columns), columns, strict=False):
            for k, line in enumerate(cell):
                canvas.text(cx, y + k * _LEGEND_ROW, line, size=_SIZE["legend"], cls="legend-cell")
            cx += w
        y += _LEGEND_ROW * _row_lines(row, label_width, columns)


def render_plot_svg(spec: Mapping[str, Any], *, theme: str = "light") -> str:
    """Draw a plot spec (the one :func:`build_plot_html` takes) as an SVG document.

    The title and subtitle, then one plot area per panel, all over the same x
    range and of equal height, each with its axis title above it; x ticks and
    the x axis title under the bottom panel only; then the legend, below the
    panels (or beside them when every label is short and there are no value
    columns). Each series is drawn against its own table's x, so a .step
    overlay needs no shared axis, in its role's colour. Marks are drawn from
    the positions the spec gives, and corner markers as ticks on the top edge.
    """
    panels: list[Mapping[str, Any]] = list(spec.get("panels") or [])
    if not panels:
        raise ValueError("A plot spec needs at least one panel to draw.")
    tokens = cs.THEMES[theme]
    canvas = _Canvas(tokens, theme)
    legend: Mapping[str, Any] = spec.get("legend") or {"rows": []}
    beside, column = _legend_layout(legend, _WIDTH)
    right = _WIDTH - _GUTTER - (column if beside else 0)
    left = _PLOT_LEFT
    x_spec: Mapping[str, Any] = spec.get("x") or {}
    log_x = x_spec.get("scale", panels[0].get("x_scale")) == "log"
    x_lo, x_hi = _x_range(panels, log_x)
    sx = _Axis(x_lo, x_hi, left, right, log_x)

    # Title block.
    title = str(spec.get("title") or "")
    subtitle = [str(line) for line in spec.get("subtitle") or ()]
    y = _GUTTER + _SIZE["title"]
    head: list[tuple[float, str, float, str, int | None]] = []
    for line in cs.wrap(title, _SIZE["title"], _WIDTH - 2 * _GUTTER):
        head.append((y, line, _SIZE["title"], tokens["ink"], 600))
        y += _SIZE["title"] + 6
    for line in subtitle:
        for part in cs.wrap(line, _SIZE["subtitle"], _WIDTH - 2 * _GUTTER):
            head.append((y, part, _SIZE["subtitle"], tokens["ink2"], None))
            y += _SIZE["subtitle"] + 5
    first_top = y + _TITLE_GAP - 8

    ph = cs.panel_height(len(panels))
    tops = [first_top + i * (ph + _PANEL_GAP) for i in range(len(panels))]
    bottom = tops[-1] + ph
    x_ticks_y = bottom + _SIZE["tick_gap"] + _SIZE["tick"]
    x_title_y = x_ticks_y + 18
    legend_top = x_title_y + 14
    legend_h = 0.0 if beside else _legend_height(legend, _WIDTH)
    height = math.ceil(max(legend_top + legend_h + _GUTTER, x_title_y + _GUTTER))

    canvas.parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_WIDTH}" height="{height}" '
        f'viewBox="0 0 {_WIDTH} {height}" font-family="{cs.FONT_SVG}">'
    )
    canvas.parts.append(
        f'<rect x="0" y="0" width="{_WIDTH}" height="{height}" fill="{tokens["surface"]}"/>'
    )
    for ty, text, size, fill, weight in head:
        canvas.text(_GUTTER, ty, text, size=size, fill=fill, weight=weight,
                    cls="title" if weight else "subtitle")  # fmt: skip

    # x ticks, shared by every panel.
    if log_x:
        x_ticks = cs.log_ticks(x_lo, x_hi)
        x_labels = [cs.log_label(t) for t in x_ticks]
        x_prefix = ""
        x_minor = cs.log_minor_ticks(x_lo, x_hi)
    else:
        x_ticks = cs.linear_ticks(x_lo, x_hi, target=6)
        x_labels, x_prefix = cs.tick_labels(x_ticks, x_spec.get("unit"))
        x_minor = []
    shown = _thinned(x_ticks, x_labels, sx)

    annotations = [
        (float(ann["x"]), str(ann.get("label", "")))
        for ann in spec.get("annotations") or []
        if ann.get("x") is not None and x_lo <= float(ann["x"]) <= x_hi
    ]

    # Grids, axes and traces first, so every movable label can see the traces.
    layouts = []
    for i, panel in enumerate(panels):
        top = tops[i]
        pb = top + ph
        y_spec: Mapping[str, Any] = panel.get("y") or {}
        y_lo, y_hi = _y_range(panel)
        sy = _Axis(y_lo, y_hi, pb, top, False)
        kind = y_spec.get("kind")
        y_ticks = _y_ticks(kind, y_lo, y_hi)
        y_labels, y_prefix = cs.tick_labels(y_ticks, y_spec.get("unit"))
        layouts.append((panel, top, pb, sy, y_ticks, y_labels, y_prefix, y_spec))
        grid: list[str] = []
        for t in x_minor:
            px = sx(t)
            grid.append(
                f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{pb}" '
                f'stroke="{tokens["grid_minor"]}"/>'
            )
        for t in x_ticks:
            px = sx(t)
            grid.append(
                f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{pb}" stroke="{tokens["grid"]}"/>'
            )
        for t in y_ticks:
            py = sy(t)
            grid.append(
                f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
                f'stroke="{tokens["grid"]}"/>'
            )
        canvas.parts.append(f'<g class="panel" stroke-width="1">{"".join(grid)}</g>')
        canvas.parts.append(
            f'<rect class="plot-area" x="{left}" y="{top}" width="{right - left}" height="{ph}" '
            'fill="none" stroke="none"/>'
        )
        canvas.parts.append(
            f'<line class="baseline" x1="{left}" y1="{pb}" x2="{right}" y2="{pb}" '
            f'stroke="{tokens["axis"]}" stroke-width="1"/>'
        )
        canvas.parts.append(
            f'<clipPath id="clip{i}"><rect x="{left}" y="{top - 1}" '
            f'width="{right - left}" height="{ph + 2}"/></clipPath>'
        )
        for mark in panel.get("marks") or ():
            if mark["type"] == "band":
                _band(canvas, mark, sx, sy, top, pb, theme, i)
        roles = [s.get("role") or {"scale": "blue", "step": 4} for s in panel.get("series") or ()]
        canvas.parts.append(
            f'<g clip-path="url(#clip{i})" fill="none" stroke-width="{_SIZE["line"]}" '
            'stroke-linejoin="round" stroke-linecap="round">'
        )
        j = 0
        for table in panel["tables"]:
            for row in table[1:]:
                runs = _trace_points(table[0], row, sx, sy)
                if runs:
                    role = roles[j] if j < len(roles) else {"scale": "blue", "step": 4}
                    canvas.parts.append(
                        f'<path class="trace" stroke="{cs.role_color(role, theme)}" '
                        f'{_stroke(role)} d="{_path(runs)}"/>'
                    )
                    canvas.lines.extend(runs)
                j += 1
        canvas.parts.append("</g>")

    # Fixed text: axis titles and tick labels.
    for _panel, top, _pb, sy, y_ticks, y_labels, y_prefix, y_spec in layouts:
        name = str(y_spec.get("name") or "")
        canvas.text(_GUTTER, top - 10, cs.axis_title(name, y_spec.get("unit"), y_prefix),
                    size=_SIZE["axis_title"], fill=tokens["ink2"], weight=500,
                    cls="axis-title")  # fmt: skip
        for t, label in zip(y_ticks, y_labels, strict=True):
            canvas.text(left - _SIZE["tick_gap"], sy(t) + 4, label, size=_SIZE["tick"],
                        anchor="end", fill=tokens["ink2"], cls="tick")  # fmt: skip
    for t, label in shown:
        canvas.text(sx(t), x_ticks_y, label, size=_SIZE["tick"], anchor="middle",
                    fill=tokens["ink2"], cls="tick")  # fmt: skip
    x_name = str(x_spec.get("name") or "")
    canvas.text(right, x_title_y, cs.axis_title(x_name, x_spec.get("unit"), x_prefix),
                size=_SIZE["axis_title"], anchor="end", fill=tokens["ink2"], weight=500,
                cls="axis-title")  # fmt: skip

    if beside:
        _draw_legend(canvas, legend, right + 24, tops[0] - 14, column)
    else:
        _draw_legend(canvas, legend, _GUTTER, legend_top, _WIDTH)

    # Marks and their labels, each label put clear of the text placed so far.
    for panel, top, pb, sy, *_rest in layouts:
        kind = (panel.get("y") or {}).get("kind")
        panel_kind = "magnitude" if kind == "db" else "phase" if kind == "deg" else "values"
        area = (left, top, right, pb)
        for mark in panel.get("marks") or ():
            _mark(canvas, mark, sx, sy, area, theme, panel_kind)
    if annotations:
        _corners(canvas, annotations, sx, (left, tops[0], right, tops[0] + ph))

    canvas.parts.append("</svg>")
    return "\n".join(canvas.parts)


def _thinned(ticks: Sequence[float], labels: Sequence[str], sx: _Axis) -> list[tuple[float, str]]:
    """The x tick labels drawn: every other one dropped until none touch."""
    pairs = list(zip(ticks, labels, strict=True))
    step = 1
    while step < len(pairs):
        kept = pairs[::step]
        boxes = [_box(sx(t), 0, label, _SIZE["tick"], "middle") for t, label in kept]
        if all(a[2] + 6 <= b[0] for a, b in pairwise(boxes)):
            return kept
        step += 1
    return pairs[:1]


def _band(
    canvas: _Canvas,
    mark: Mapping[str, Any],
    sx: _Axis,
    sy: _Axis,
    top: float,
    bottom: float,
    theme: str,
    index: int,
) -> None:
    x0 = max(sx.p0, min(sx.p1, sx(float(mark["x0"]))))
    x1 = max(sx.p0, min(sx.p1, sx(float(mark["x1"]))))
    ya = max(top, min(bottom, sy(float(mark["y1"]))))
    yb = max(top, min(bottom, sy(float(mark["y0"]))))
    color = cs.role_color(mark["role"], theme)
    canvas.parts.append(
        f'<rect class="mark-band" x="{min(x0, x1):.1f}" y="{ya:.1f}" '
        f'width="{abs(x1 - x0):.1f}" height="{max(0.0, yb - ya):.1f}" fill="{color}" '
        f'fill-opacity="{cs.THEMES[theme]["band_opacity"]:g}" '
        f'data-x0="{_num(mark["x0"])}" data-x1="{_num(mark["x1"])}" '
        f'data-y0="{_num(mark["y0"])}" data-y1="{_num(mark["y1"])}"/>'
    )


def _mark(
    canvas: _Canvas,
    mark: Mapping[str, Any],
    sx: _Axis,
    sy: _Axis,
    area: Box,
    theme: str,
    panel_kind: str,
) -> None:
    tokens = canvas.tokens
    left, top, right, bottom = area
    kind = mark["type"]
    if kind == "ref":
        if mark.get("axis") == "y":
            py = sy(float(mark["y"]))
            canvas.parts.append(
                f'<line class="mark-ref" x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
                f'stroke="{tokens["ref"]}" stroke-width="1"/>'
            )
            label = str(mark.get("label") or "")
            if label:
                size = _SIZE["ref_label"]
                spots = [
                    (left + 6, py - 5, "start"), (right - 6, py - 5, "end"),
                    (left + 6, py + 13, "start"), (right - 6, py + 13, "end"),
                    (left + 6, py - 18, "start"), (right - 6, py - 18, "end"),
                    (left + 6, py + 26, "start"), (right - 6, py + 26, "end"),
                ]  # fmt: skip
                spot = canvas.place(spots, label, size, area, avoid_lines=True)
                if spot is not None:
                    canvas.text(spot[0], spot[1], label, size=size, anchor=spot[2],
                                fill=tokens["ink2"], cls="ref-label", halo=True)  # fmt: skip
        else:
            px = sx(float(mark["x"]))
            if left <= px <= right:
                canvas.parts.append(
                    f'<line class="mark-ref" x1="{px:.1f}" y1="{top}" x2="{px:.1f}" '
                    f'y2="{bottom}" stroke="{tokens["ref"]}" stroke-width="1" '
                    f'data-x="{_num(mark["x"])}"/>'
                )
        return
    if kind == "band":
        return
    color = cs.role_color(mark["role"], theme) if mark.get("role") else tokens["ink2"]
    if kind == "bar":
        px = sx(float(mark["x"]))
        canvas.parts.append(
            f'<line class="mark-bar" x1="{px:.1f}" y1="{sy(float(mark["y0"])):.1f}" '
            f'x2="{px:.1f}" y2="{sy(float(mark["y1"])):.1f}" stroke="{color}" '
            f'stroke-width="{_bar_width(mark):g}" data-x="{_num(mark["x"])}" '
            f'data-y0="{_num(mark["y0"])}" '
            f'data-y1="{_num(mark["y1"])}"/>'
        )
        return
    if kind == "dot":
        px, py = sx(float(mark["x"])), sy(float(mark["y"]))
        canvas.parts.append(
            f'<circle class="mark-dot" cx="{px:.1f}" cy="{py:.1f}" r="{_SIZE["dot_r"]}" '
            + (
                # The first of two sources: a hollow dot, ringed in its colour.
                f'fill="{tokens["surface"]}" stroke="{color}" '
                f'stroke-width="{cs.FIRST_SOURCE["width"]:g}" '
                if (mark.get("role") or {}).get("first_source")
                else f'fill="{color}" stroke="{tokens["surface"]}" '
                f'stroke-width="{_SIZE["dot_ring"]}" '
            )
            + f'data-x="{_num(mark["x"])}" data-y="{_num(mark["y"])}" '
            f'data-panel-kind="{panel_kind}"/>'
        )
        label = str(mark.get("label") or "")
        if label:
            size = _SIZE["mark_label"]
            spots = [
                (px + 10, py + 4, "start"), (px + 10, py + 18, "start"),
                (px - 10, py + 4, "end"), (px - 10, py + 18, "end"),
                (px, py + 22, "middle"), (px, py - 12, "middle"),
                (px + 10, py + 32, "start"), (px + 10, py - 12, "start"),
            ]  # fmt: skip
            spot = canvas.place(spots, label, size, area, avoid_lines=True)
            if spot is not None:
                canvas.text(spot[0], spot[1], label, size=size, anchor=spot[2],
                            cls="mark-label", halo=True)  # fmt: skip
        return
    if kind == "level":
        py = sy(float(mark["y"]))
        label = str(mark.get("label") or "")
        size = _SIZE["mark_label"]
        if mark.get("at") == "end":
            spots = [(right - 6, py - 6, "end"), (right - 6, py + 15, "end")]
        else:
            spots = [(left + 6, py - 6, "start"), (left + 6, py + 15, "start")]
        spot = canvas.place(spots, label, size, area, avoid_lines=False)
        if spot is not None:
            canvas.text(spot[0], spot[1], label, size=size, anchor=spot[2],
                        fill=tokens["ink2"], cls="mark-label", halo=True)  # fmt: skip
        return
    if kind == "dim":
        x0, x1 = sx(float(mark["x0"])), sx(float(mark["x1"]))
        py = top + 16
        canvas.parts.append(
            f'<line class="mark-dim" x1="{x0:.1f}" y1="{py:.1f}" x2="{x1:.1f}" y2="{py:.1f}" '
            f'stroke="{tokens["ink2"]}" stroke-width="1" data-x0="{_num(mark["x0"])}" '
            f'data-x1="{_num(mark["x1"])}"/>'
        )
        for px in (x0, x1):
            canvas.parts.append(
                f'<line x1="{px:.1f}" y1="{py - 4:.1f}" x2="{px:.1f}" y2="{py + 4:.1f}" '
                f'stroke="{tokens["ink2"]}" stroke-width="1"/>'
            )
        label = str(mark.get("label") or "")
        if label:
            size = _SIZE["mark_label"]
            mid = (x0 + x1) / 2
            spots = [
                (mid, py - 5, "middle"), (x1 + 8, py + 4, "start"), (x0 - 8, py + 4, "end"),
                (x0, py + 18, "start"), (x1 + 8, py + 18, "start"), (mid, py + 18, "middle"),
            ]  # fmt: skip
            spot = canvas.place(spots, label, size, area, avoid_lines=True)
            if spot is not None:
                canvas.text(spot[0], spot[1], label, size=size, anchor=spot[2],
                            cls="mark-label", halo=True)  # fmt: skip


def _corners(
    canvas: _Canvas, annotations: Sequence[tuple[float, str]], sx: _Axis, area: Box
) -> None:
    """Corner markers: a short tick on the top edge of the first panel and a
    quiet label below it, in the secondary ink."""
    tokens = canvas.tokens
    _left, top, _right, _bottom = area
    for x, label in annotations:
        px = sx(x)
        canvas.parts.append(
            f'<line class="corner" x1="{px:.1f}" y1="{top:.1f}" x2="{px:.1f}" '
            f'y2="{top + 6:.1f}" stroke="{tokens["ink2"]}" stroke-width="1"/>'
        )
        size = _SIZE["ref_label"]
        spots = [(px, top + 18 + 13 * k, "middle") for k in range(6)]
        spots += [(px + 4, top + 18 + 13 * k, "start") for k in range(6)]
        spots += [(px - 4, top + 18 + 13 * k, "end") for k in range(6)]
        spot = canvas.place(spots, label, size, area, avoid_lines=True)
        if spot is not None:
            canvas.text(spot[0], spot[1], label, size=size, anchor=spot[2],
                        fill=tokens["ink2"], cls="corner-label", halo=True)  # fmt: skip
