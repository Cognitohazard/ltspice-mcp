"""Where a placed part's pin is, on every route that answers it.

The question is the pin-place grid's (``[grid.pin-place]`` in
``inputs/cases.toml``; ``docs/TESTING.md``, "Grids"). ``read_symbol`` orders
a symbol's pins and ``compute_placed_geometry`` places them, and every reader
of a pin's place asks them: the sheet's own model, the drawing, spicelib's
editor, the components and symbol listings of ``inspect``, the pin legend of
``edit_schematic`` and the pins of a net trace. ``tests/_sheet_readings.py``
runs them.

LTspice's answer is the export of the orientation sheets: a label named for
its own coordinates (``x336y352``) sits on every point a pin could be, so the
node a card gives a pin is the point LTspice found it on. The grid indexes
every pin of those sheets. On every other recorded sheet a pin's place shows
only through the sheet-net grid (a pin in the wrong place joins the wrong
node), so there the sweep asks only that the routes agree with each other.
A route that answers otherwise fails, unless its cell declares the
difference (``differs``), which ``KNOWN_DIFFERENCES`` counts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from tests import _ltspice_recorded as rec
from tests import _sheet_readings as sr
from tests._recorded_grids import Cell, grid

GRID = grid("pin-place")

#: How many places each route gives otherwise than LTspice or the other
#: routes, per build, each declared on its cell (``differs``). A count may
#: only fall.
KNOWN_DIFFERENCES: dict[str, dict[str, int]] = {build: {} for build in rec.BUILDS}

#: The node name a coordinate label gives a point.
COORDINATE_LABEL = re.compile(r"x(-?\d+)y(-?\d+)", re.IGNORECASE)

#: A placement as a SYMBOL record writes it, and the part it places.
_SYMBOL = re.compile(
    r"^SYMBOL (\S+) -?\d+ -?\d+ ([RM]\d+)\s*\nSYMATTR InstName (\S+)", re.MULTILINE
)


def _runs() -> list[Any]:
    return [
        pytest.param(build, case_id, id=f"{build}/{case_id}")
        for build, case_id in rec.per_build(sr.sheet_cases())
    ]


def _text(path: Path) -> str:
    """A staged sheet or symbol as UTF-8 text with LF line breaks (the
    orientation sheets and their symbols are ASCII)."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _pin_order(symbol: Path) -> str:
    """Whether a symbol's PIN lines run in its SpiceOrder or against it."""
    orders = [
        int(n) for n in re.findall(r"^PINATTR SpiceOrder (\d+)", _text(symbol), re.MULTILINE)
    ]
    if orders == sorted(orders):
        return "file_order"
    assert orders == sorted(orders, reverse=True), (symbol, orders)
    return "reversed"


def declared(cell: Cell, build: str) -> list[Mapping[str, Any]]:
    return [e for e in cell.extra.get("differs", ()) if build in e.get("builds", rec.BUILDS)]


# The index -------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", sorted({cell.case for cell in GRID.cells}))
def test_a_cell_is_a_pin_at_the_point_ltspice_labelled_its_node(
    case_id: str, config: ServerConfig, work_dir: Path
):
    """Each cell is a pin of its sheet, placed as the SYMBOL record that
    places its part says, of a symbol whose PIN lines run as it says; and its
    point is the coordinate label its card gives it on each build that
    recorded the case."""
    for build in rec.BUILDS:
        if case_id not in rec.manifest(build)["cases"]:
            assert all("not_established" in cell.extra for cell in GRID.cells_of(case_id))
            continue
        assert sr.refused_by(build, case_id) is None, (case_id, build)
        staged = sr.stage(build, case_id, work_dir / build, config)
        placed = {
            ref: (symbol, rotation)
            for symbol, rotation, ref in _SYMBOL.findall(_text(staged.sheet))
        }
        nodes = sr.exported(build, case_id, staged.model).nodes
        for cell in GRID.cells_of(case_id):
            reference = cell.item.rsplit(".", 1)[0]
            symbol, rotation = placed[reference]
            at = cell.at(build)
            assert at["placement"] == rotation, cell.id
            assert at["pin_order"] == _pin_order(staged.sheet.parent / f"{symbol}.asy"), cell.id
            label = COORDINATE_LABEL.fullmatch(nodes[cell.item])
            assert label is not None, (cell.id, nodes[cell.item])
            assert [int(label[1]), int(label[2])] == cell.extra_on("pos", build), cell.id


def test_every_pin_of_an_orientation_sheet_is_a_cell():
    """The grid indexes every pin of each sheet that labels its points."""
    for case_id in sorted({cell.case for cell in GRID.cells}):
        if case_id not in rec.manifest(rec.BUILDS[0])["cases"]:
            continue
        cards = rec.export_instances(rec.BUILDS[0], case_id).values()
        labelled = sum(
            1 for card in cards for node in card.nodes if COORDINATE_LABEL.fullmatch(node)
        )
        assert len(GRID.cells_of(case_id)) == labelled, case_id


def test_a_recorded_cell_has_no_prediction_left():
    for cell in GRID.cells:
        if "not_established" in cell.extra:
            recorded = [b for b in rec.BUILDS if cell.case in rec.manifest(b)["cases"]]
            assert not recorded, f"{cell.id} is recorded on {recorded}: settle it"


def test_the_count_of_known_differences_only_falls():
    for build in rec.BUILDS:
        counts: dict[str, int] = {}
        for cell in GRID.cells:
            for entry in declared(cell, build):
                counts[entry["route"]] = counts.get(entry["route"], 0) + 1
        pinned = KNOWN_DIFFERENCES[build]
        for route in set(counts) | set(pinned):
            assert counts.get(route, 0) <= pinned.get(route, 0), (build, route, counts)
        assert counts == pinned, f"lower the pins for {build} to {counts}"


# The sweep -------------------------------------------------------------------------


@pytest.mark.parametrize(("build", "case_id"), _runs())
async def test_every_route_puts_each_pin_where_ltspice_found_it(
    build: str, case_id: str, config: ServerConfig, work_dir: Path
):
    """Every route that gives a pin's place gives the cell's point on an
    orientation sheet, and on every other sheet the point the sheet's own
    model gives, unless the cell declares the route's difference."""
    if sr.refused_by(build, case_id) is not None:
        return
    staged = sr.stage(build, case_id, work_dir, config)
    readings = await sr.read_every_route(staged, legend=case_id in sr.LEGEND_CASES)
    cells = {cell.item: cell for cell in GRID.cells_of(case_id)}
    expected = {
        pin: tuple(cell.extra_on("pos", build)) for pin, cell in cells.items()
    } or readings.places["sheet"]
    assert set(expected) == set(readings.pins), "every pin has a place to compare"
    excused = {
        (pin, entry["route"]): entry
        for pin, cell in cells.items()
        for entry in declared(cell, build)
    }
    problems = []
    for route, places in sorted(readings.places.items()):
        for pin, point in sorted(places.items()):
            entry = excused.pop((pin, route), None)
            if entry is not None:
                if tuple(entry["pos"]) != point:
                    problems.append(f"{pin} on {route}: at {point}, declared {dict(entry)}")
            elif point != expected.get(pin):
                problems.append(f"{pin} on {route}: at {point}, not {expected.get(pin)}")
    problems += [
        f"{pin} on {route}: declared {dict(e)}, not found" for (pin, route), e in excused.items()
    ]
    assert not problems, "\n".join(problems)
    for route in ("sheet", "drawing", "inspect components", "inspect symbol", "inspect net"):
        assert set(readings.places[route]) == set(readings.pins), route
