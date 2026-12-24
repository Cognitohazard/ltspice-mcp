"""What a chart says in words and marks: its title, subtitle, legend and the
marks drawn from recipe values.

``tools/analysis.plot_spec`` builds the spec every renderer draws; this module
gives it everything a reader sees as a word or a number, formatted once, so
the widget, the HTML file and the SVG show the same text. A mark element is
built only from a field a recipe returned (``analyze_results``' own dispatch
reads the recipes; nothing here computes a margin or a settling time), and
each element names that field.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ltspice_mcp.lib import chart_style as cs
from ltspice_mcp.lib.ac_analysis import NO_UNITY_CROSSING
from ltspice_mcp.lib.points import value_text

#: How the title names each analysis.
ANALYSIS_WORDS: dict[str, str] = {
    "transient": "Transient",
    "ac": "AC response",
    "dc": "DC sweep",
    "noise": "Noise",
    "fra": "Frequency response",
}

#: The subtitle line a chart whose response holds an out-of-phase zero or a
#: delay carries.
NMP_SENTENCE = "Out-of-phase zero or delay in the response"


def analysis_words(analysis: str) -> str:
    return ANALYSIS_WORDS.get(analysis, analysis)


def signals_text(signals: Sequence[str]) -> str:
    """The signals a title names: up to three, else how many."""
    names = list(dict.fromkeys(signals))
    return ", ".join(names) if len(names) <= 3 else f"{len(names)} signals"


def default_title(signals: Sequence[str], analysis: str) -> str:
    """``V(out) · Transient``: what a chart is called when no title is given.
    It never names a job, case, run or file."""
    return f"{signals_text(signals)} · {analysis_words(analysis)}"


@dataclass(frozen=True)
class Series:
    """One drawn trace, as the legend and the colours see it."""

    signal: str
    #: The panel group it is drawn in.
    group: int
    #: Its point: any hashable identity of its case and step.
    point: Hashable
    #: Everything its point assigns (its case's assignments, its step's values).
    values: Mapping[str, Any]
    #: What tells its point from the others drawn (``points.legend_parts``).
    parts: tuple[str, ...]
    #: What the points drawn are: cases of a job, or steps of one results file.
    noun: str = "cases"
    #: With two sources: which it draws (0 or 1), and what pairs its point
    #: with the other source's (the pair's key, else its own point).
    source: int = 0
    pair: Hashable = None


@dataclass(frozen=True)
class Reading:
    """One mark recipe's value at one point, or why it has none."""

    key: str
    metric: str
    signal: str
    point: Hashable
    value: Mapping[str, Any] | None
    #: The failure analyze_results reports for the point, when there is no value.
    failure: str | None = None
    #: What the recipe asked, for the band text (``band``, ``band_pct``, ``band_of``).
    asked: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Look:
    """Every word and colour of a chart that does not depend on its points'
    decimation."""

    title: str
    subtitle: list[str]
    palette: str
    roles: list[dict[str, Any]]
    legend: dict[str, Any]
    #: Each mark element not drawn: ``{point, key, mark, reason}``.
    not_drawn: list[dict[str, Any]]
    series: list[Series] = field(default_factory=list)
    readings: list[Reading] = field(default_factory=list)


def build_look(
    series: Sequence[Series],
    *,
    signals: Sequence[str],
    analysis: str,
    title: str | None,
    palette: str,
    readings: Sequence[Reading],
    nmp: bool,
    unit_of: Mapping[str, str | None],
    sources: Sequence[str] = (),
    sources_noun: str = "two runs",
) -> Look:
    """The look of a chart of ``series``: its title (``title``, else
    :func:`default_title`), subtitle, the colour of each series
    (``chart_style.series_roles``, which refuses a palette too small for the
    chart), and the legend, a table with a column per value when ``readings``
    carry marks.

    With two ``sources`` (the names the chart draws them by) a point and its
    pair share a colour and a legend row, the legend's header keys each
    source, each source has its own value columns (:func:`two_source_rows`),
    and the subtitle names them after ``sources_noun`` (two jobs, two files
    or two runs)."""
    two = len(sources) == 2
    roles = cs.series_roles(
        [
            cs.SeriesKey(s.signal, s.group, s.pair if two else s.point, s.values, s.source)
            for s in series
        ],
        palette,
        two_sources=two,
    )
    rows = two_source_rows(series, roles, sources) if two else legend_rows(series, roles)
    points = list(dict.fromkeys(s.pair if two else s.point for s in series))
    legend: dict[str, Any] = {"rows": rows}
    if two:
        legend["sources"] = [{"label": sources[0], "first_source": True}, {"label": sources[1]}]
    not_drawn: list[dict[str, Any]] = []
    if readings:
        by_series, heads, not_drawn = cells(readings, unit_of)
        if two:
            legend["columns"] = [f"{name}: {head}" for name in sources for head in heads]
            for row in rows:
                if "heading" not in row:
                    row["cells"] = _two_source_cells(row, series, by_series, len(heads))
        else:
            legend["columns"] = heads
            for row in rows:
                key = (series[row["series"][0]].signal, row["point"])
                row["cells"] = by_series.get(key, [""] * len(heads))
    if roles.palette == "many" and not readings:
        noun = series[0].noun if series else "cases"
        many = f"{len(points)} {noun}" if len(points) > 1 else f"{len(series)} signals"
        legend["rows"] = [
            {"label": many, "role": {"scale": "many", "step": 0},
             "series": list(range(len(series)))}
        ]  # fmt: skip
    for row in legend["rows"]:
        row.pop("point", None)
    return Look(
        title=title if title is not None else default_title(signals, analysis),
        subtitle=subtitle_lines(
            series,
            signals=signals,
            analysis=analysis,
            title_given=title is not None,
            swept=roles.swept,
            nmp=nmp,
            sources=sources,
            sources_noun=sources_noun,
        ),
        palette=roles.palette,
        roles=roles.roles,
        legend=legend,
        not_drawn=not_drawn,
        series=list(series),
        readings=list(readings),
    )


def subtitle_lines(
    series: Sequence[Series],
    *,
    signals: Sequence[str],
    analysis: str,
    title_given: bool,
    swept: str | None,
    nmp: bool,
    sources: Sequence[str] = (),
    sources_noun: str = "two runs",
) -> list[str]:
    """What is drawn, in words: the signals and the analysis when a title was
    given (the default title already says them), then what differs among the
    points drawn (a point and its pair in the other source counted once), the
    two sources by the names drawn, and the out-of-phase sentence."""
    head: list[str] = [signals_text(signals), analysis_words(analysis)] if title_given else []
    points: dict[Hashable, Series] = {}
    for s in series:
        points.setdefault(s.pair if sources else s.point, s)
    if len(points) > 1:
        noun = next(iter(points.values())).noun
        if swept is not None:
            values = [
                (cs_number(p.values.get(swept)), p.values.get(swept)) for p in points.values()
            ]
            values.sort(key=lambda pair: pair[0])
            head.append(
                f"{swept} {value_text(values[0][1])} to {value_text(values[-1][1])}, "
                f"{len(points)} {noun}"
            )
        else:
            head.append(f"{len(points)} {noun}")
    if len(sources) == 2:
        head.append(f"{sources_noun}: {sources[0]}, {sources[1]}")
    lines = [" · ".join(head)] if head else []
    if nmp:
        lines.append(NMP_SENTENCE)
    return lines


def cs_number(value: Any) -> float:
    number = cs.numeric(value)
    return number if number is not None else math.inf


def series_labels(series: Sequence[Series]) -> list[str]:
    """What names each series in the legend and the tooltip: the parts that
    tell its point apart, with its signal unless every series draws one
    signal."""
    shared = len({s.signal for s in series}) == 1
    out = []
    for s in series:
        parts = "; ".join(s.parts)
        out.append(parts if shared and parts else f"{s.signal} · {parts}" if parts else s.signal)
    return out


def legend_rows(series: Sequence[Series], roles: cs.Roles) -> list[dict[str, Any]]:
    """One row per series in the order the colours run: the series' parts,
    with its signal unless every series draws one signal."""
    labels = series_labels(series)
    rows: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    for group in roles.groups:
        for i in group:
            s = series[i]
            label = labels[i]
            if label in seen:
                seen[label]["series"].append(i)
                continue
            row = {"label": label, "role": roles.roles[i], "series": [i], "point": s.point}
            seen[label] = row
            rows.append(row)
    return rows


def two_source_rows(
    series: Sequence[Series], roles: cs.Roles, sources: Sequence[str]
) -> list[dict[str, Any]]:
    """The legend rows of a chart of two sources: one row per point and its
    pair (``Series.pair``), keyed by both strokes, in the order the colours
    run, each with the sources it draws. Where no point pairs, each source's
    points are listed in a block of their own under a heading row naming it."""
    labels = series_labels(series)
    rows: list[dict[str, Any]] = []
    seen: dict[tuple[str, Hashable], dict[str, Any]] = {}
    shared = len({s.signal for s in series}) == 1
    for group in roles.groups:
        for i in group:
            s = series[i]
            key = (s.signal if not shared else "", s.pair)
            if key in seen:
                row = seen[key]
                row["series"].append(i)
                if s.source not in row["sources"]:
                    row["sources"] = sorted([*row["sources"], s.source])
                continue
            role = {k: v for k, v in roles.roles[i].items() if k != "first_source"}
            row = {"label": labels[i], "role": role, "series": [i], "sources": [s.source]}
            seen[key] = row
            rows.append(row)
    if any(len(row["sources"]) == 2 for row in rows):
        return rows
    return [
        row
        for source, name in enumerate(sources)
        for row in [{"heading": name}, *(r for r in rows if r["sources"] == [source])]
    ]


def _two_source_cells(
    row: Mapping[str, Any],
    series: Sequence[Series],
    by_series: Mapping[tuple[str, Hashable], list[str]],
    width: int,
) -> list[str]:
    """A two-source legend row's value cells: each source's, the first's
    first. A source the row does not draw has no value where the other has a
    column of its signal (``—``), and is blank elsewhere."""
    of_source: dict[int, list[str]] = {}
    for i in row["series"]:
        s = series[i]
        of_source.setdefault(s.source, by_series.get((s.signal, s.point), [""] * width))
    present = next(iter(of_source.values()))
    absent = [cs.NO_VALUE if cell else "" for cell in present]
    return [cell for source in (0, 1) for cell in of_source.get(source, absent)]


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------


def mark_columns(
    metric: str, value: Mapping[str, Any], asked: Mapping[str, Any], unit: str | None
) -> list[str]:
    if metric == "stability":
        return ["Phase margin", "Crossover", "Gain margin", "Phase crossing"]
    band = band_text(value, asked, unit).replace(" of final", "")
    if _step_mode(asked):
        return ["Peak", "Overshoot", f"Settling ({band})"]
    return ["Minimum", "Deviation", f"Settling ({band})"]


def _step_mode(asked: Mapping[str, Any]) -> bool:
    """Whether a transient_response recipe reads a step response, whose value
    gives a peak and an overshoot in percent rather than an extreme and a
    deviation."""
    return asked.get("mode") == "step"


def band_text(value: Mapping[str, Any], asked: Mapping[str, Any], unit: str | None) -> str:
    """The band a settling time is read to: ``±1 % of final``, ``±1 % of
    deviation``, or the band in signal units when it was asked so. Read from
    the band the recipe returned (``band``, ``band_pct``, ``band_of``)."""
    if asked.get("band") is not None and value.get("band") is not None:
        return "±" + cs.format_value(float(value["band"]), unit or "", 4)
    pct = value.get("band_pct")
    if pct is None:
        return "±" + cs.format_value(float(value.get("band") or 0.0), unit or "", 4)
    of = {"deviation": "of deviation", "step": "of step"}.get(
        str(value.get("band_of")), "of final"
    )
    return f"±{pct:g} % {of}"


def _extreme(value: Mapping[str, Any]) -> tuple[str, str] | None:
    """The fields of the response's extreme: a step response's peak; a
    disturbance's minimum when the deviation is an undershoot, else its
    maximum; None when the recipe returned none."""
    if "peak_value" in value:
        if value.get("peak_value") is not None and value.get("peak_time") is not None:
            return "peak_value", "peak_time"
        return None
    if (
        value.get("deviation_time") is not None
        and value.get("deviation_time") == value.get("max_time")
        and value.get("deviation_time") != value.get("min_time")
    ):
        return "max_value", "max_time"
    if value.get("min_value") is not None and value.get("min_time") is not None:
        return "min_value", "min_time"
    return None


def _signed_deviation(value: Mapping[str, Any], extreme: str) -> float | None:
    if extreme == "peak_value":
        return None
    deviation = value.get("deviation")
    if deviation is None:
        return None
    return -float(deviation) if extreme == "min_value" else float(deviation)


def _reason(value: Mapping[str, Any] | None, failure: str | None, codes: Sequence[str]) -> str:
    if value is None:
        return "recipe_failed"
    quality = [q for q in value.get("quality") or () if q in codes]
    if quality:
        return quality[0]
    # A gain that never crosses 0 dB may have a gain margin that is not positive,
    # which is then what ``stability`` says, so the crossings decide.
    if "stability" in value and not value.get("unity_gain_crossovers"):
        return NO_UNITY_CROSSING
    return "not_returned"


def cells(
    readings: Sequence[Reading], unit_of: Mapping[str, str | None]
) -> tuple[dict[tuple[str, Hashable], list[str]], list[str], list[dict[str, Any]]]:
    """The legend cells of each series (by signal and point), the column
    heads, and each element not drawn. A recipe's columns are filled on the
    rows of its own signal and left empty on the others; every number of a
    column shares a prefix and decimals, in its signal's unit. With more than
    one recipe each head names its recipe's signal (or its key, where two
    recipes read one signal)."""
    keys = list(dict.fromkeys(r.key for r in readings))
    of_keys = {key: [r for r in readings if r.key == key] for key in keys}
    signals = [of_keys[key][0].signal for key in keys]
    tags = signals if len(set(signals)) == len(signals) else keys
    by_series: dict[tuple[str, Hashable], list[str]] = {(r.signal, r.point): [] for r in readings}
    heads: list[str] = []
    not_drawn: list[dict[str, Any]] = []
    for key, tag in zip(keys, tags, strict=True):
        of_key = of_keys[key]
        unit = unit_of.get(of_key[0].signal)
        first = next((r.value for r in of_key if r.value), {})
        named = mark_columns(of_key[0].metric, first, of_key[0].asked, unit)
        filled, missed = _key_cells(key, of_key, unit)
        not_drawn += missed
        for series_key, row in by_series.items():
            row.extend(filled.get(series_key, [""] * len(named)))
        heads += [f"{head} · {tag}" for head in named] if len(keys) > 1 else named
    return by_series, heads, not_drawn


def _key_cells(
    key: str, of_key: Sequence[Reading], unit: str | None
) -> tuple[dict[tuple[str, Hashable], list[str]], list[dict[str, Any]]]:
    """One recipe's cells at each of its readings, and its elements not drawn."""
    filled: dict[tuple[str, Hashable], list[str]] = {}
    not_drawn: list[dict[str, Any]] = []
    if of_key[0].metric == "stability":
        columns: list[list[str]] = []
        for name, field_, unit_text, most in (
            ("phase_margins", "margin_deg", "°", None),
            ("gain_margins", "margin_db", " dB", MAX_GAIN_MARGINS_LISTED),
        ):
            found = [_margins(r.value, name, field_) for r in of_key]
            listed = found if most is None else [_nearest_0_db(margins, most) for margins in found]
            more = [
                [f"+{len(every) - len(margins)} more"] if len(every) > len(margins) else []
                for every, margins in zip(found, listed, strict=True)
            ]
            # The phase crossings of one loop span decades, and a prefix they
            # shared would print the lowest as zero.
            hz = (
                cs.column_format([f for margins in listed for f, _ in margins], "Hz")
                if most is None
                else _hertz
            )
            columns.append(
                [
                    ", ".join([*(cs.signed(f"{m:.1f}") + unit_text for _, m in margins), *rest])
                    or cs.NO_VALUE
                    for margins, rest in zip(listed, more, strict=True)
                ]
            )
            columns.append(
                [
                    ", ".join([*(hz(f) for f, _ in margins), *rest]) or cs.NO_VALUE
                    for margins, rest in zip(listed, more, strict=True)
                ]
            )
        for r, texts in zip(of_key, zip(*columns, strict=True), strict=True):
            filled[(r.signal, r.point)] = list(texts)
            if not _margins(r.value, "phase_margins", "margin_deg"):
                not_drawn.append(_not_drawn(r, key, "crossover", ()))
        return filled, not_drawn
    levels: list[float] = []
    devs: list[float] = []
    settles: list[float] = []
    for r in of_key:
        v = r.value or {}
        ext = _extreme(v)
        if ext is not None:
            levels.append(float(v[ext[0]]))
            dev = _signed_deviation(v, ext[0])
            if dev is not None:
                devs.append(dev)
        if v.get("settling_time") is not None:
            settles.append(float(v["settling_time"]))
    level = cs.column_format(levels, unit or "")
    dev_fmt = cs.column_format(devs, unit or "")
    settle_fmt = cs.column_format(settles, "s")
    for r in of_key:
        v = r.value or {}
        ext = _extreme(v)
        row: list[str] = []
        if ext is None:
            row += [cs.NO_VALUE, cs.NO_VALUE]
            not_drawn.append(_not_drawn(r, key, "extreme", ()))
        else:
            row.append(level(float(v[ext[0]])))
            row.append(_second_cell(v, ext[0], dev_fmt))
        if v.get("settling_time") is None:
            row.append(cs.NO_VALUE)
            not_drawn.append(
                _not_drawn(
                    r,
                    key,
                    "settling",
                    ("not_in_band_at_end", "deviation_inside_band", "no_deviation"),
                )
            )
        else:
            row.append(settle_fmt(float(v["settling_time"])))
        filled[(r.signal, r.point)] = row
    return filled, not_drawn


def _margins(value: Mapping[str, Any] | None, name: str, margin: str) -> list[tuple[float, float]]:
    """The frequency and the margin of each entry of ``value``'s list ``name``
    (``phase_margins`` or ``gain_margins``) that gives both."""
    return [
        (float(entry["frequency_hz"]), float(entry[margin]))
        for entry in (value or {}).get(name) or ()
        if entry.get("frequency_hz") is not None and entry.get(margin) is not None
    ]


#: Most gain margins drawn on one curve, and most the legend table lists for
#: it. A phase that wavers about an odd multiple of 180 degrees passes it
#: hundreds of times, and their marks would hide the curve.
MAX_GAIN_MARGINS_DRAWN = 12
MAX_GAIN_MARGINS_LISTED = 6


def _hertz(f: float) -> str:
    return cs.format_value(f, "Hz", 4)


def _nearest_0_db(margins: Sequence[tuple[float, float]], most: int) -> list[tuple[float, float]]:
    """The ``most`` of ``margins``, each ``(frequency, dB)``, nearest to 0 dB
    on either side, in the order they are given; of two as far from it, the
    one at the lower frequency. A margin near 0 dB says how close the loop is
    to oscillation."""
    ranked = sorted(range(len(margins)), key=lambda i: (abs(margins[i][1]), margins[i][0]))
    return [margins[i] for i in sorted(ranked[:most])]


def gain_margins_in(value: Mapping[str, Any] | None, lo: float, hi: float) -> int:
    """How many gain margins of ``value`` lie in the drawn x range ``[lo, hi]``:
    :func:`stability_marks` draws the ``MAX_GAIN_MARGINS_DRAWN`` nearest
    to 0 dB."""
    return sum(lo <= f <= hi for f, _ in _margins(value, "gain_margins", "margin_db"))


def _second_cell(value: Mapping[str, Any], extreme: str, dev_fmt: Any) -> str:
    """A step response's overshoot in percent, or a disturbance's signed
    deviation."""
    if extreme == "peak_value":
        pct = value.get("overshoot_pct")
        return cs.NO_VALUE if pct is None else f"{float(pct):.1f} %"
    dev = _signed_deviation(value, extreme)
    return cs.NO_VALUE if dev is None else dev_fmt(dev)


#: The mark element a drawn mark shows, by the recipe field it is drawn from,
#: as ``marks_not_drawn`` names it.
ELEMENT_OF_FIELD = {
    "phase_margins": "crossover",
    "gain_margins": "gain_margins",
    "min_value": "extreme",
    "max_value": "extreme",
    "peak_value": "extreme",
    "settling_time": "settling",
    "event_time": "event",
    "band": "band",
}


def outside(mark: dict[str, Any], lo: float, hi: float) -> bool:
    """Whether ``mark`` lies outside the drawn x range ``[lo, hi]``; a band
    that starts inside it is cut at ``hi`` instead (in place)."""
    if mark["type"] == "band":
        if float(mark["x0"]) > hi:
            return True
        mark["x1"] = min(float(mark["x1"]), hi)
        return False
    xs = [float(mark[k]) for k in ("x", "x0", "x1") if mark.get(k) is not None]
    return any(x < lo or x > hi for x in xs)


def _not_drawn(r: Reading, key: str, mark: str, codes: Sequence[str]) -> dict[str, Any]:
    return {
        "point": r.point,
        "key": key,
        "mark": mark,
        "reason": _reason(r.value, r.failure, codes),
        **({"detail": r.failure} if r.failure else {}),
    }


def stability_marks(
    readings: Sequence[tuple[Reading, dict[str, Any]]],
    row: str,
    lo: float,
    hi: float,
    phases: Mapping[tuple[str, Any], tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[dict[str, Any]]:
    """The marks of ``stability`` readings (each with its series' role) on the
    magnitude (``row="magnitude"``) or the phase panel of their signal: the
    reference line, and for each entry of ``phase_margins`` and
    ``gain_margins`` a dot on the drawn curve and, on the panel of the
    margin's own quantity, its bar from the reference line to the dot. A gain
    margin's bar ends at the gain at its crossing, the margin's negative, so a
    negative margin's bar stands above the 0 dB line. Of the gain margins in
    the drawn x range ``[lo, hi]``, only the ``MAX_GAIN_MARGINS_DRAWN`` of a
    reading nearest to 0 dB are drawn; one outside it is returned for the caller
    to name (:func:`outside`).

    The phase drawn is unwrapped, so it may sit a whole number of turns from
    the recipe's -180° reference (a loop gain whose phase starts near +180°,
    as a stored FRA gain does). ``phases`` holds each series' drawn phase by
    ``(signal, point)``; where a reading's series is there, its marks are
    drawn ``k`` turns from that reference, ``k`` the turn that puts the dot on
    the curve drawn at its frequency (:func:`_drawn_turn`). One reference line
    is drawn per turn used."""
    if not readings:
        return []
    marks: list[dict[str, Any]] = []
    if row == "magnitude":
        marks.append({"type": "ref", "axis": "y", "y": 0.0, "label": "0 dB"})
    turns: list[int] = []
    for reading, role in readings:
        curve = (phases or {}).get((reading.signal, reading.point))
        gain_margins = _margins(reading.value, "gain_margins", "margin_db")
        inside = [margin for margin in gain_margins if lo <= margin[0] <= hi]
        drawn = _nearest_0_db(inside, MAX_GAIN_MARGINS_DRAWN)
        drawn += [margin for margin in gain_margins if not lo <= margin[0] <= hi]
        # The gain and the phase (from the recipe's reference) at each margin.
        spots = [
            ("phase_margins", f, 0.0, margin - 180.0)
            for f, margin in _margins(reading.value, "phase_margins", "margin_deg")
        ] + [
            ("gain_margins", f, -margin, -180.0)
            for f, margin in drawn
        ]
        for name, f, gain, phase in spots:
            common = {
                "role": role,
                "field": name,
                "point": reading.point,
                "signal": reading.signal,
                "key": reading.key,
            }
            if row == "magnitude":
                base, y, barred = 0.0, gain, name == "gain_margins"
            else:
                k = 0 if curve is None else _drawn_turn(curve, f, phase)
                barred = name == "phase_margins"
                # A gain margin that is not drawn asks for no reference line.
                if k not in turns and (barred or lo <= f <= hi):
                    turns.append(k)
                base, y = -180.0 + 360.0 * k, phase + 360.0 * k
            if barred:
                marks.append({"type": "bar", "x": f, "y0": base, "y1": y, **common})
            marks.append({"type": "dot", "x": f, "y": y, **common})
    if row != "magnitude":
        refs = [
            {
                "type": "ref",
                "axis": "y",
                "y": -180.0 + 360.0 * k,
                "label": _degrees(-180 + 360 * k),
            }
            for k in (turns or [0])
        ]
        marks = refs + marks
    return marks


def _degrees(value: int) -> str:
    return f"{cs.MINUS}{-value}°" if value < 0 else f"{value}°"


def _drawn_turn(curve: tuple[np.ndarray, np.ndarray], f: float, end: float) -> int:
    """The whole turns between the phase ``end``, from the recipe's
    reference, and the phase drawn at frequency ``f``, read off the drawn curve by linear
    interpolation in log frequency; 0 where the curve holds no finite phase."""
    xs, ys = (np.asarray(part, dtype=float) for part in curve)
    kept = (xs > 0) & np.isfinite(xs) & np.isfinite(ys)
    if not kept.any():
        return 0
    drawn = float(np.interp(math.log10(f), np.log10(xs[kept]), ys[kept]))
    return round((drawn - end) / 360.0)


def transient_marks(
    readings: Sequence[tuple[Reading, dict[str, Any]]],
    unit: str | None,
    x_end: float,
    *,
    labelled: bool,
) -> list[dict[str, Any]]:
    """The marks of ``transient_response`` readings on their signal's panel:
    the deviation's extreme, the band from the event to the window's end,
    the event and settling hairlines and the dimension between them. Labels
    are drawn only where ``labelled`` (one point carries the mark); else the
    legend table carries the values."""
    marks: list[dict[str, Any]] = []
    for reading, role in readings:
        v = reading.value or {}
        common = {
            "role": role,
            "point": reading.point,
            "signal": reading.signal,
            "key": reading.key,
        }
        event = v.get("event_time")
        if event is not None:
            marks.append(
                {"type": "ref", "axis": "x", "x": float(event), "field": "event_time", **common}
            )
        final = v.get("final_value")
        band = v.get("band")
        if event is not None and final is not None and band is not None:
            marks.append(
                {
                    "type": "band",
                    "x0": float(event),
                    "x1": float(x_end),
                    "y0": float(final) - float(band),
                    "y1": float(final) + float(band),
                    "field": "band",
                    **common,
                }
            )
        ext = _extreme(v)
        if ext is not None:
            y = float(v[ext[0]])
            dot = {"type": "dot", "x": float(v[ext[1]]), "y": y, "field": ext[0], **common}
            dev = _signed_deviation(v, ext[0])
            if labelled:
                text = cs.format_value(y, unit or "", 5)
                if dev is not None:
                    text += f" ({cs.format_value(dev, unit or '', 4)})"
                elif ext[0] == "peak_value" and v.get("overshoot_pct") is not None:
                    text += f" ({float(v['overshoot_pct']):.1f} % overshoot)"
                dot["label"] = text
            marks.append(dot)
        before = "initial_value" if "peak_value" in v else "level_before"
        if labelled and v.get(before) is not None:
            marks.append(
                {
                    "type": "level",
                    "y": float(v[before]),
                    "at": "start",
                    "label": cs.format_value(float(v[before]), unit or "", 5),
                    "field": before,
                    **common,
                }
            )
        if labelled and final is not None:
            marks.append(
                {
                    "type": "level",
                    "y": float(final),
                    "at": "end",
                    "label": f"final value {cs.format_value(float(final), unit or '', 5)}",
                    "field": "final_value",
                    **common,
                }
            )
        settle = v.get("settling_time")
        if event is not None and settle is not None:
            end = float(event) + float(settle)
            marks.append(
                {"type": "ref", "axis": "x", "x": end, "field": "settling_time", **common}
            )
            dim: dict[str, Any] = {
                "type": "dim",
                "x0": float(event),
                "x1": end,
                "field": "settling_time",
                **common,
            }
            if labelled:
                dim["label"] = (
                    f"{cs.format_value(float(settle), 's', 4)} to within "
                    f"{band_text(v, reading.asked, unit)}"
                )
            marks.append(dim)
    return marks
