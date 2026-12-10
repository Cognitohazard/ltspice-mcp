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

from ltspice_mcp.lib import chart_style as cs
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
) -> Look:
    """The look of a chart of ``series``: its title (``title``, else
    :func:`default_title`), subtitle, the colour of each series
    (``chart_style.series_roles``, which refuses a palette too small for the
    chart), and the legend, a table with a column per value when ``readings``
    carry marks."""
    roles = cs.series_roles(
        [cs.SeriesKey(s.signal, s.group, s.point, s.values) for s in series], palette
    )
    rows = legend_rows(series, roles)
    points = list(dict.fromkeys(s.point for s in series))
    legend: dict[str, Any] = {"rows": rows}
    not_drawn: list[dict[str, Any]] = []
    if readings:
        unit = next((unit_of.get(r.signal) for r in readings), None)
        by_point, heads, not_drawn = cells(readings, unit)
        legend["columns"] = heads
        blank = [NO_CELL for _ in heads]
        for row in rows:
            row["cells"] = by_point.get(row["point"], blank)
    elif roles.palette == "many":
        noun = series[0].noun if series else "cases"
        legend["rows"] = [
            {"label": f"{len(points)} {noun}", "role": {"scale": "many", "step": 0},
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
        ),
        palette=roles.palette,
        roles=roles.roles,
        legend=legend,
        not_drawn=not_drawn,
        series=list(series),
        readings=list(readings),
    )


NO_CELL = cs.NO_VALUE


def subtitle_lines(
    series: Sequence[Series],
    *,
    signals: Sequence[str],
    analysis: str,
    title_given: bool,
    swept: str | None,
    nmp: bool,
) -> list[str]:
    """What is drawn, in words: the signals and the analysis when a title was
    given (the default title already says them), then what differs among the
    points drawn, and the out-of-phase sentence."""
    head: list[str] = [signals_text(signals), analysis_words(analysis)] if title_given else []
    points: dict[Hashable, Series] = {}
    for s in series:
        points.setdefault(s.point, s)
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


# ---------------------------------------------------------------------------
# Marks
# ---------------------------------------------------------------------------


def mark_columns(
    metric: str, value: Mapping[str, Any], asked: Mapping[str, Any], unit: str | None
) -> list[str]:
    if metric == "stability":
        return ["Phase margin", "Crossover"]
    band = band_text(value, asked, unit).replace(" of final", "")
    return ["Minimum", "Deviation", f"Settling ({band})"]


def band_text(value: Mapping[str, Any], asked: Mapping[str, Any], unit: str | None) -> str:
    """The band a settling time is read to: ``±1 % of final``, ``±1 % of
    deviation``, or the band in signal units when it was asked so. Read from
    the band the recipe returned (``band``, ``band_pct``, ``band_of``)."""
    if asked.get("band") is not None and value.get("band") is not None:
        return "±" + cs.format_value(float(value["band"]), unit or "", 4)
    pct = value.get("band_pct")
    if pct is None:
        return "±" + cs.format_value(float(value.get("band") or 0.0), unit or "", 4)
    return f"±{pct:g} % " + ("of deviation" if value.get("band_of") == "deviation" else "of final")


def _extreme(value: Mapping[str, Any]) -> tuple[str, str] | None:
    """The fields of the deviation's extreme: the minimum when the deviation
    is an undershoot, else the maximum; None when the recipe returned none."""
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
    label = value.get("stability")
    if label in ("always_below_unity", "flat_at_unity"):
        return str(label)
    return "not_returned"


def cells(
    readings: Sequence[Reading], unit: str | None
) -> tuple[dict[Hashable, list[str]], list[str], list[dict[str, Any]]]:
    """The legend cells of each point, the column heads, and each element not
    drawn. Readings are of one recipe each; every number of a column shares a
    prefix and decimals."""
    by_point: dict[Hashable, list[str]] = {}
    heads: list[str] = []
    not_drawn: list[dict[str, Any]] = []
    keys = list(dict.fromkeys(r.key for r in readings))
    for key in keys:
        of_key = [r for r in readings if r.key == key]
        metric = of_key[0].metric
        first = next((r.value for r in of_key if r.value), {})
        heads += mark_columns(metric, first, of_key[0].asked, unit)
        if metric == "stability":
            freqs = [
                float(pm["frequency_hz"])
                for r in of_key
                if r.value
                for pm in r.value.get("phase_margins") or ()
                if pm.get("frequency_hz") is not None
            ]
            hz = cs.column_format(freqs, "Hz")
            for r in of_key:
                margins = [
                    pm
                    for pm in ((r.value or {}).get("phase_margins") or ())
                    if pm.get("frequency_hz") is not None and pm.get("margin_deg") is not None
                ]
                if margins:
                    by_point.setdefault(r.point, []).extend(
                        [
                            ", ".join(
                                cs.signed(f"{pm['margin_deg']:.1f}") + "°" for pm in margins
                            ),
                            ", ".join(hz(float(pm["frequency_hz"])) for pm in margins),
                        ]
                    )
                else:
                    by_point.setdefault(r.point, []).extend([cs.NO_VALUE, cs.NO_VALUE])
                    not_drawn.append(
                        {
                            "point": r.point,
                            "key": key,
                            "mark": "crossover",
                            "reason": _reason(r.value, r.failure, ()),
                            **({"detail": r.failure} if r.failure else {}),
                        }
                    )
        else:
            mins: list[float] = []
            devs: list[float] = []
            settles: list[float] = []
            for r in of_key:
                v = r.value or {}
                ext = _extreme(v)
                if ext is not None:
                    mins.append(float(v[ext[0]]))
                    dev = _signed_deviation(v, ext[0])
                    if dev is not None:
                        devs.append(dev)
                if v.get("settling_time") is not None:
                    settles.append(float(v["settling_time"]))
            level = cs.column_format(mins, unit or "")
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
                    dev = _signed_deviation(v, ext[0])
                    row.append(cs.NO_VALUE if dev is None else dev_fmt(dev))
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
                by_point.setdefault(r.point, []).extend(row)
    return by_point, heads, not_drawn


def _not_drawn(r: Reading, key: str, mark: str, codes: Sequence[str]) -> dict[str, Any]:
    return {
        "point": r.point,
        "key": key,
        "mark": mark,
        "reason": _reason(r.value, r.failure, codes),
        **({"detail": r.failure} if r.failure else {}),
    }


def stability_marks(
    readings: Sequence[tuple[Reading, dict[str, Any]]], row: str
) -> list[dict[str, Any]]:
    """The marks of ``stability`` readings (each with its series' role) on the
    magnitude (``row="magnitude"``) or the phase panel of their signal: the
    reference line, and for each entry of ``phase_margins`` a dot at the
    crossover, and on the phase panel the bar of its margin from -180°."""
    if not readings:
        return []
    marks: list[dict[str, Any]] = [
        {"type": "ref", "axis": "y", "y": 0.0 if row == "magnitude" else -180.0,
         "label": "0 dB" if row == "magnitude" else f"{cs.MINUS}180°"}
    ]  # fmt: skip
    for reading, role in readings:
        for pm in (reading.value or {}).get("phase_margins") or ():
            f = pm.get("frequency_hz")
            margin = pm.get("margin_deg")
            if f is None or margin is None:
                continue
            common = {
                "role": role,
                "field": "phase_margins",
                "point": reading.point,
                "signal": reading.signal,
            }
            if row == "magnitude":
                marks.append({"type": "dot", "x": float(f), "y": 0.0, **common})
            else:
                end = float(margin) - 180.0
                marks.append({"type": "bar", "x": float(f), "y0": -180.0, "y1": end, **common})
                marks.append({"type": "dot", "x": float(f), "y": end, **common})
    return marks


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
        common = {"role": role, "point": reading.point, "signal": reading.signal}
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
                dot["label"] = text
            marks.append(dot)
        if labelled and v.get("level_before") is not None:
            marks.append(
                {
                    "type": "level",
                    "y": float(v["level_before"]),
                    "at": "start",
                    "label": cs.format_value(float(v["level_before"]), unit or "", 5),
                    "field": "level_before",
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
