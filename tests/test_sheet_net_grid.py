"""Which pins of a sheet LTspice puts on one node, and the name of that node,
on every route that answers it.

The question is the sheet-net grid's (``[grid.sheet-net]`` in
``inputs/cases.toml``; ``docs/TESTING.md``, "Grids"). ``nets_by_ltspice``,
``open_node_by_ltspice`` and ``name_key`` decide it, and every reader of a
sheet's nets asks it: the sheet's own model, the view the drawing and the
findings read, spicelib's editor, the signature, the net trace of
``inspect``, the pin legend of ``edit_schematic`` and the layout check of
``verify_circuit``. ``tests/_sheet_readings.py`` runs them.

LTspice's answer is the ``-netlist`` export: the node each card gives each
pin. Two pins are on one node when their exported nodes are one name in any
case; a node's name counts only where the sheet gave it (``named_by_export``).
The grid indexes the pins that carry an input form. The sweep reads every pin
of every recorded sheet through every route and fails on any pin where a route
answers otherwise than the export, unless that pin is an indexed cell that
declares the difference (``differs``), which ``KNOWN_DIFFERENCES`` counts. A
declared difference that is gone fails too.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib.connectivity import name_key
from ltspice_mcp.lib.export_nets import named_by_export
from tests import _ltspice_recorded as rec
from tests import _sheet_readings as sr
from tests._recorded_grids import Cell, grid

GRID = grid("sheet-net")

#: How many differences each route has from the export, per build, each
#: declared on its cell (``differs``; an entry for ``every`` route counts
#: once). A count may only fall.
KNOWN_DIFFERENCES: dict[str, dict[str, int]] = {
    build: {"every": 12, "sheet": 1, "view": 1, "signature": 1, "inspect net": 1, "editor": 16}
    for build in rec.BUILDS
}

#: A node an export names a pin alone on: ``NC_01`` for a pin on nothing,
#: ``P001`` for one that shares its point with pins it does not touch.
ALONE_NODE = re.compile(r"NC_\d+|P\d+", re.IGNORECASE)

#: A node the export names itself where ``named_by_export`` does not say so:
#: ``P001``, the node of pins that only touch (``connectivity/pin_on_pin``).
#: ``test_named_by_export_does_not_read_a_node_of_touching_pins_as_the_exporters``
#: pins the difference.
TOUCHING_PINS_NODE = re.compile(r"P\d{3,}", re.IGNORECASE)


def named_by_ltspice(node: str) -> bool:
    """Whether the export gave ``node`` its name, which then says which pins
    share it and nothing more: ``N001``, ``NC_01``, ``P001``."""
    return named_by_export(node) or bool(TOUCHING_PINS_NODE.fullmatch(node))


#: The routes that answer which pins are one node. ``verify layout`` answers
#: only whether a pin has nothing on it.
NODE_ROUTES = tuple(route for route in sr.NET_ROUTES if route != "verify layout")


def _runs() -> list[Any]:
    return [
        pytest.param(build, case_id, id=f"{build}/{case_id}")
        for build, case_id in rec.per_build(sr.sheet_cases())
    ]


# What a route answers, against the export -----------------------------------------


@dataclass(frozen=True)
class Verdict:
    """How a route's answer for one pin differs from the export: the pins it
    puts on the pin's node and the names it gives it, or why it refused."""

    pins: frozenset[str] = frozenset()
    names: frozenset[str] = frozenset()
    refused: str | None = None
    #: What ``verify layout`` says otherwise: ``floating``, ``not floating``,
    #: or the node it says an open pin is written as.
    open: str | None = None

    def __str__(self) -> str:
        if self.refused is not None:
            return f"refused: {self.refused}"
        if self.open is not None:
            return f"says {self.open}"
        return f"pins {sorted(self.pins)}, names {sorted(self.names)}"


def exported_groups(nodes: Mapping[str, str]) -> dict[str, frozenset[str]]:
    """The pins on each pin's exported node: names equal in any case."""
    by_node: dict[str, set[str]] = {}
    for pin, node in nodes.items():
        by_node.setdefault(node.casefold(), set()).add(pin)
    return {pin: frozenset(by_node[node.casefold()]) for pin, node in nodes.items()}


def node_verdict(node: sr.Node, pin: str, exported: Mapping[str, str]) -> Verdict | None:
    """None where ``node`` is LTspice's node of ``pin``: the same pins of
    those the export gives a node, and, where the sheet names the node, that
    name among its names, else no name."""
    if node.refused is not None:
        return Verdict(refused=node.refused)
    if node.pins is None and not node.names:
        # The route does not say which pins share an unnamed node: it is right
        # where the export names the node itself.
        return None if named_by_ltspice(exported[pin]) else Verdict()
    groups = exported_groups(exported)
    on = None if node.pins is None else node.pins & set(exported)
    name = exported[pin]
    named_right = not node.names if named_by_ltspice(name) else name_key(name) in node.names
    if (on is None or on == groups[pin]) and named_right:
        return None
    return Verdict(pins=on if on is not None else frozenset(), names=node.names)


def open_verdict(says: str | None, pin: str, exported: Mapping[str, str]) -> Verdict | None:
    """None where ``verify layout`` says of ``pin`` what the export shows:
    floating exactly when the export gives it a node of its own named
    ``NC_nn`` or ``Pnnn``; an open A-device pin written as the node the export
    gives it."""
    alone = len(exported_groups(exported)[pin]) == 1 and ALONE_NODE.fullmatch(exported[pin])
    if says == "floating":
        return None if alone else Verdict(open="floating")
    if alone:
        return Verdict(open="not floating")
    if says is not None and name_key(says) != name_key(exported[pin]):
        return Verdict(open=f"written as {says}")
    return None


def found_differences(
    readings: sr.SheetReadings, exported: Mapping[str, str], excused: Iterable[str]
) -> dict[tuple[str, str], Verdict]:
    """Every (pin, route) whose answer differs from the export. A route that
    refused the sheet answers every pin with its refusal, unless the refusal
    names a symbol in ``excused``, one the recordings do not hold."""
    found: dict[tuple[str, str], Verdict] = {}
    for route in NODE_ROUTES:
        refusal = readings.refused.get(route)
        if refusal is not None and any(f"'{symbol}'" in refusal for symbol in excused):
            continue
        nodes = readings.nodes.get(route)
        if nodes is None and refusal is None:
            continue  # not run on this sheet
        for pin in exported:
            if refusal is not None:
                found[pin, route] = Verdict(refused=refusal)
            elif pin not in nodes:  # type: ignore[operator]
                found[pin, route] = Verdict(refused="the route does not list the pin")
            elif (verdict := node_verdict(nodes[pin], pin, exported)) is not None:  # type: ignore[index]
                found[pin, route] = verdict
    for pin in exported:
        if (verdict := open_verdict(readings.open.get(pin), pin, exported)) is not None:
            found[pin, "verify layout"] = verdict
    return found


# What a cell declares ---------------------------------------------------------------


def _builds(entry: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(entry.get("builds", rec.BUILDS))


def declared(cell: Cell, build: str) -> list[Mapping[str, Any]]:
    """The cell's ``differs`` entries that hold on ``build``."""
    return [entry for entry in cell.extra.get("differs", ()) if build in _builds(entry)]


def matches(entry: Mapping[str, Any], verdict: Verdict) -> bool:
    """Whether a declared difference is exactly the one found: the refusal it
    quotes, the answer ``verify`` gives, or the pins and names the route
    gives."""
    if "refused" in entry:
        return verdict.refused is not None and entry["refused"] in verdict.refused
    if "says" in entry:
        return verdict.open == entry["says"]
    return (
        verdict.refused is None
        and verdict.open is None
        and (
            verdict.pins == frozenset(entry["pins"]) and verdict.names == frozenset(entry["names"])
        )
    )


def check_declared(
    found: Mapping[tuple[str, str], Verdict], cells: Iterable[Cell], build: str, ran: set[str]
) -> list[str]:
    """What does not agree between the differences found and those the cells
    declare on ``build``. ``every`` names each route in ``ran`` that answers
    which pins are one node; the found difference must be the same on all."""
    problems = []
    expected: dict[tuple[str, str], Mapping[str, Any]] = {}
    for cell in cells:
        for entry in declared(cell, build):
            routes = (
                [r for r in NODE_ROUTES if r in ran]
                if entry["route"] == "every"
                else [entry["route"]]
            )
            for route in routes:
                expected[cell.item, route] = entry
    for key, verdict in sorted(found.items()):
        entry = expected.get(key)
        if entry is None:
            problems.append(f"{key[0]} on {key[1]}: {verdict} (not declared)")
        elif not matches(entry, verdict):
            problems.append(f"{key[0]} on {key[1]}: {verdict}, declared {dict(entry)}")
    for key, entry in sorted(expected.items()):
        if key not in found:
            problems.append(f"{key[0]} on {key[1]}: declared {dict(entry)}, not found")
    return problems


def declared_cells(case_id: str) -> list[Cell]:
    return GRID.cells_of(case_id)


def _count(cells: Iterable[Cell], build: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for cell in cells:
        for entry in declared(cell, build):
            counts[entry["route"]] = counts.get(entry["route"], 0) + 1
    return counts


# The index -------------------------------------------------------------------------


def _staged(build: str, case_id: str, directory: Path, config: ServerConfig) -> sr.Staged:
    return sr.stage(build, case_id, directory / build, config)


#: The names a sheet gives ground, which the export writes as ``0``.
GROUND_NAMES = frozenset({"ground_flag", "gnd_label", "gnd_lower", "label_and_ground"})


@pytest.mark.parametrize("case_id", sorted({cell.case for cell in GRID.cells}))
def test_a_cell_is_a_pin_of_its_sheet_on_the_node_ltspice_exported(
    case_id: str, config: ServerConfig, work_dir: Path
):
    """Each cell names a pin of its sheet (or, with ``symbol_not_recorded``, a
    part placing that symbol), the node the export gives it on each build that
    recorded the case, and refusals exactly where a build netlisted no sheet.
    Its coordinates agree with that node: ground is ``0``, a node no label
    names is one the export names itself, an A-device's open pin is ``0`` and
    a numbered letter's is ``NC_nn``."""
    for build in rec.BUILDS:
        if case_id not in rec.manifest(build)["cases"]:
            assert all("not_established" in cell.extra for cell in declared_cells(case_id))
            continue
        refusal = sr.refused_by(build, case_id)
        staged = _staged(build, case_id, work_dir, config)
        pins = set(sr.model_pins(staged.model))
        unusable = {p.reference: p.symbol_name for p in staged.model.parts if not p.usable}
        nodes = None if refusal else sr.exported(build, case_id, staged.model).nodes
        for cell in declared_cells(case_id):
            assert (build in cell.refused) == (refusal is not None), (cell.id, build, refusal)
            if "symbol_not_recorded" in cell.extra:
                assert unusable.get(cell.item) == cell.extra["symbol_not_recorded"], cell.id
                continue
            assert cell.item in pins, f"{cell.id}: no such pin on the sheet"
            if nodes is None:
                continue
            if "export_unread" in cell.extra or "export_no_card" in cell.extra:
                assert cell.item not in nodes, f"{cell.id}: the export's reader gives it a node"
                continue
            node = cell.extra_on("node", build)
            assert nodes.get(cell.item) == node, (cell.id, build, nodes.get(cell.item))
            at = cell.at(build)
            if at.get("name") in GROUND_NAMES or at.get("open_letter") == "A":
                assert node == "0", cell.id
            if at.get("name") == "none":
                assert named_by_ltspice(node), cell.id
            if at.get("open_letter") == "numbered":
                assert node.upper().startswith("NC_"), cell.id


def test_a_recorded_cell_has_no_prediction_left():
    """A cell predicted for a case no build has recorded is settled once one
    does: its node then comes from the export."""
    for cell in GRID.cells:
        if "not_established" in cell.extra:
            recorded = [b for b in rec.BUILDS if cell.case in rec.manifest(b)["cases"]]
            assert not recorded, f"{cell.id} is recorded on {recorded}: settle it"


def test_a_symbol_not_recorded_is_none_of_the_stock_symbols_the_recordings_hold():
    """A part whose build symbol the manifest does not hold has no pins on any
    route. Once a recording adds the symbol, its cell is settled: the sweep
    then reads the part's pins."""
    for cell in GRID.cells:
        symbol = cell.extra.get("symbol_not_recorded")
        if symbol is None:
            continue
        bare = symbol.replace("\\\\", "\\").rsplit("\\", 1)[-1]
        for build in rec.BUILDS:
            held = rec.manifest(build)["library"]["symbols"]
            assert symbol not in held and bare not in held, f"{cell.id}: recorded on {build}"


def test_the_count_of_known_differences_only_falls():
    for build in rec.BUILDS:
        counts = _count(GRID.cells, build)
        pinned = KNOWN_DIFFERENCES[build]
        for route in set(counts) | set(pinned):
            assert counts.get(route, 0) <= pinned.get(route, 0), (build, route, counts)
        assert counts == pinned, f"lower the pins for {build} to {counts}"


def test_named_by_export_does_not_read_a_node_of_touching_pins_as_the_exporters():
    """Pinned: ``named_by_export`` reads ``N001`` and ``NC_01`` as names the
    export gave, not ``P001``, its name for pins that only touch. When it
    does, ``TOUCHING_PINS_NODE`` comes out."""
    assert named_by_export("N001") and named_by_export("NC_01")
    assert not named_by_export("P001")


# The sweep -------------------------------------------------------------------------


@pytest.mark.parametrize(("build", "case_id"), _runs())
async def test_every_pin_is_on_the_node_ltspice_exported_on_every_route(
    build: str, case_id: str, config: ServerConfig, work_dir: Path
):
    """Every route's node of every pin of the recorded sheet is the export's,
    or is a difference its cell declares. Every pin of a part whose card the
    export holds has an exported node, or its cell says why the export's
    reader gives it none; every part with no usable symbol is a declared
    cell."""
    cells = declared_cells(case_id)
    if sr.refused_by(build, case_id) is not None:
        assert all(build in cell.refused for cell in cells), case_id
        return
    staged = sr.stage(build, case_id, work_dir, config)
    readings = await sr.read_every_route(staged, legend=case_id in sr.LEGEND_CASES)
    export = sr.exported(build, case_id, staged.model)

    not_recorded = {
        cell.item: cell.extra["symbol_not_recorded"]
        for cell in cells
        if "symbol_not_recorded" in cell.extra
    }
    unusable = {p.reference: p.symbol_name for p in staged.model.parts if not p.usable}
    assert unusable == not_recorded, "a part with no usable symbol is a declared cell"
    unread = {cell.item for cell in cells if "export_unread" in cell.extra}
    no_card = {cell.item for cell in cells if "export_no_card" in cell.extra}
    assert set(readings.pins) - set(export.nodes) == unread | no_card, (
        "a pin with no exported node"
    )
    assert export.unread == {pin.rsplit(".", 1)[0] for pin in unread}
    assert export.no_card == {pin.rsplit(".", 1)[0] for pin in no_card}

    ran = set(readings.nodes) | set(readings.refused)
    assert {"sheet", "view", "signature", "inspect net"} <= ran
    assert ("edit pin_legend" in ran) == (case_id in sr.LEGEND_CASES)
    found = found_differences(readings, export.nodes, not_recorded.values())
    problems = check_declared(found, cells, build, ran)
    assert not problems, "\n".join(problems)
