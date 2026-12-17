"""Which pins of a sheet are one node, and where each pin is, on every route
that answers either question.

Shared by the sheet grids (``test_sheet_net_grid.py``: which pins LTspice puts
on one node, and that node's name; ``test_pin_place_grid.py``: where a placed
part's pin is). Each route is the server's own code reading a staged sheet as
the tool or module that uses it reads one; nothing is substituted for it. A
tool route reads every list its reply cut to the end.

A pin is named ``REF.pin``, the name a trace takes. A route's answer for a pin
is a :class:`Node`: the pins it puts on the pin's node and the names that node
carries, as ``connectivity.name_key`` has them; or the reason it refused. A
pin with nothing on it is put where the route says LTspice writes it: with the
net of the name it is written as (``0`` for an A-device), else on a node of
its own.

Not routes: ``lib/circuit_checks.py`` and ``export_nets`` read a real export
at run time, which is the simulator's own answer, not the server's model.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.connectivity import NamedNets, name_key, name_keys, signature
from ltspice_mcp.lib.export_nets import exported_name, exported_pin_nodes
from ltspice_mcp.lib.netlist_graph import canon_ref
from ltspice_mcp.lib.nets import Nets, PinAt, qualified_pin
from ltspice_mcp.lib.schematic_ops import collect_component_geometry, sheet_nets
from ltspice_mcp.lib.schematic_scene import build_scene, sheet_view
from ltspice_mcp.lib.sheet import Sheet, read_sheet_file

# The grouping the findings read after an edit and in verify_circuit is
# ``_Index.nets``, which no public name gives: read here so that the grid sees
# the day it answers otherwise than the sheet's own nets.
from ltspice_mcp.lib.sheet_findings import _Index
from ltspice_mcp.lib.spice_lex import iter_by_kind, lex_deck
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._asc_ops import apply_ops
from tests._schematic_fixtures import open_editor
from tests.conftest import dispatched, inspect_whole, read_on

Point = tuple[int, int]

#: The routes of the sheet-net grid, in the order a reply lists them.
NET_ROUTES = (
    "sheet",
    "view",
    "editor",
    "signature",
    "inspect net",
    "edit pin_legend",
    "verify layout",
)
#: The routes of the pin-place grid.
PLACE_ROUTES = (
    "sheet",
    "drawing",
    "editor",
    "inspect components",
    "inspect symbol",
    "edit pin_legend",
    "inspect net",
)
#: The routes that read a sheet through spicelib's editor objects.
EDITOR_ROUTES = frozenset({"editor", "edit pin_legend"})

#: How many queries one ``inspect`` call of a trace carries.
TRACES_PER_CALL = 50

#: The name a route gives the node of a pin with nothing on it whose node no
#: recording establishes (``OpenNode.unknown``).
NOT_KNOWN = "<open node not known>"


#: The recorded sheets the edit record holds a pin legend call for: the sheets
#: of the behaviours whose export says which pins are one node.
LEGEND_CASES = frozenset(
    rec.cases_of("wire-connectivity")
    + rec.cases_of("net-naming")
    + rec.cases_of("export-label-on-nothing")
    + rec.cases_of("same-instance-wire")
    + rec.cases_of("pins-of-one-part-on-one-point")
)


def sheet_cases() -> list[str]:
    """Every recorded sheet LTspice was asked to netlist or run; a run that
    wrote no netlist is a sheet the build netlisted no sheet of."""
    return [
        case.case_id
        for case in rec.CASES.cases
        if case.kind in ("netlist", "run")
        and case.source.lower().endswith(".asc")
        and not rec.CASES.behaviours[case.behaviour].pending
    ]


@dataclass(frozen=True)
class Node:
    """What a route says of the node a pin is on: the pins on it (None where
    the route does not say which), and the names it carries; or why the
    route refused the pin."""

    pins: frozenset[str] | None = None
    names: frozenset[str] = frozenset()
    refused: str | None = None


@dataclass
class SheetReadings:
    """Every route's reading of one staged sheet."""

    #: The pins of the sheet's parts, as the sheet's own model reads them.
    pins: tuple[str, ...]
    #: Each route's node of each pin it answers for.
    nodes: dict[str, dict[str, Node]] = field(default_factory=dict)
    #: Each route's place of each pin it answers for.
    places: dict[str, dict[str, Point]] = field(default_factory=dict)
    #: Why a route refused the whole sheet.
    refused: dict[str, str] = field(default_factory=dict)
    #: What ``verify_circuit`` says of a pin with nothing on it: ``floating``,
    #: or the node an A-device's open pin is written as.
    open: dict[str, str] = field(default_factory=dict)
    #: The symbols the sheet places that its own model cannot use.
    unresolved: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Staged:
    """A recorded sheet staged as the build had it, and a session for it."""

    sheet: Path
    state: SessionState
    model: Sheet


def stage(build: str, case_id: str, directory: Path, config: ServerConfig) -> Staged:
    """Stage a recorded sheet in ``directory`` with the symbols the build
    resolved (``rec.stage_sheet``), and a session that finds symbols where the
    build looked: beside the sheet, and in the folder the case set as the
    symbol search path, as a user configures one. No other library is
    searched, so no stand-in symbol answers for one the build had."""
    sheet = rec.stage_sheet(build, case_id, directory)
    folders = [
        directory / value.removeprefix("<dir>\\").replace("\\", "/")
        for key, value in rec.CASES.case(case_id).ini.items()
        if key == "SymbolSearchPath"
    ]
    session = SessionState.create(
        dataclasses.replace(config, working_dir=directory, symbol_paths=folders), available={}
    )
    model, _digest = read_sheet_file(sheet, session.symbols.for_sheet(sheet))
    return Staged(sheet, session, model)


def pin_name(reference: str, pin: str) -> str:
    return qualified_pin(reference, pin)


def model_pins(model: Sheet) -> tuple[str, ...]:
    """Every pin of the sheet's parts, as its own model reads them."""
    return tuple(pin_name(part.reference, pin.name) for part in model.parts for pin in part.pins)


# What LTspice exported -----------------------------------------------------------


def refused_by(build: str, case_id: str) -> str | None:
    """Why ``build`` netlisted no sheet of ``case_id``: it wrote no netlist, or
    stopped, writing one that only says why. None where it netlisted it. A
    run's exit code is the simulation's, after its netlist was written, so
    only a netlist case's says the netlist stopped."""
    entry = rec.entry(build, case_id)
    if not rec.has(build, f"{case_id}.net"):
        return "wrote no netlist"
    if entry["exit_code"] != 0 and rec.CASES.case(case_id).kind == "netlist":
        return "stopped, writing a netlist that only says why"
    return None


@dataclass(frozen=True)
class Exported:
    """The nodes LTspice's export gives the sheet's pins."""

    #: Each pin's exported node, in SpiceOrder on its part's card.
    nodes: Mapping[str, str]
    #: The parts with pins whose card the export holds and whose nodes the
    #: export's reader does not give, by reference.
    unread: frozenset[str]
    #: The parts with pins for which the export holds no card under the name
    #: the sheet's model gives them, by reference.
    no_card: frozenset[str]


def exported(build: str, case_id: str, model: Sheet) -> Exported:
    """The node each card of the export gives each pin of a part of the sheet,
    in its symbol's SpiceOrder, read with ``exported_pin_nodes`` over the
    export's top-level cards (a block's are inside ``.subckt`` bodies)."""
    text = rec.export_text(build, case_id)
    parts = [
        (part.reference, part.element, [pin.name for pin in part.pins])
        for part in model.parts
        if part.pins
    ]
    nodes = {
        pin_name(reference, pin): node
        for (reference, pin), node in exported_pin_nodes(text, parts).items()
    }
    cards = {
        canon_ref(card.name)
        for card in iter_by_kind(lex_deck(text).cards, "instance", scope=())
        if card.name
    }
    read = {name.rsplit(".", 1)[0] for name in nodes}
    held = {
        reference
        for reference, letter, _pins in parts
        if canon_ref(exported_name(reference, letter)) in cards
    }
    unread = frozenset(held - read)
    no_card = frozenset(reference for reference, _letter, _pins in parts if reference not in held)
    return Exported(nodes, unread, no_card)


# Nodes from a model of nets --------------------------------------------------------


def nodes_of_nets(nets: Nets, key: Callable[[PinAt], str]) -> dict[str, Node]:
    """Each pin's node in ``nets``: its folded net, or, for a pin with
    nothing on it, the node LTspice writes for it (``Nets.open_node``)."""
    named = NamedNets(nets)
    group: dict[str, Any] = {}
    names: dict[Any, set[str]] = {}
    for pin in nets.pins:
        net: Any = named.of_pin(pin)
        carried = name_keys(named.texts(net))
        node = nets.open_node(pin)
        if node is not None and node.unknown is not None:
            net, carried = ("unknown", key(pin)), {NOT_KNOWN}
        elif node is not None and node.fixed is not None:
            target = named.net_named(node.fixed)
            net = target if target is not None else ("name", name_key(node.fixed))
            carried = name_keys(named.texts(target)) if target is not None else set()
            carried.add(name_key(node.fixed))
        group[key(pin)] = net
        names.setdefault(net, set()).update(carried)
    return _grouped(group, names)


def _grouped(group: Mapping[str, Any], names: Mapping[Any, Iterable[str]]) -> dict[str, Node]:
    members: dict[Any, set[str]] = {}
    for pin, net in group.items():
        members.setdefault(net, set()).add(pin)
    return {
        pin: Node(frozenset(members[net]), frozenset(names.get(net, ())))
        for pin, net in group.items()
    }


def _by_name(pins: Mapping[str, frozenset[str]]) -> dict[str, Node]:
    """Nodes from the names each pin's net carries alone: pins whose nets
    share a name are one node, as LTspice writes each name once. A pin whose
    net carries none is on a node the route does not say the pins of."""
    root: dict[str, str] = {}

    def find(name: str) -> str:
        while root.setdefault(name, name) != name:
            name = root[name]
        return name

    for keys in pins.values():
        first, *rest = sorted(keys) or [""]
        for other in rest:
            root[find(other)] = find(first)
    members: dict[str, set[str]] = {}
    carried: dict[str, set[str]] = {}
    for pin, keys in pins.items():
        if keys:
            net = find(min(keys))
            members.setdefault(net, set()).add(pin)
            carried.setdefault(net, set()).update(keys)
    return {
        pin: Node(frozenset(members[net]), frozenset(carried[net]))
        if keys and (net := find(min(keys)))
        else Node(None, frozenset())
        for pin, keys in pins.items()
    }


def _signature_nodes(model: Sheet) -> dict[str, Node]:
    drawn = signature(
        [(pin.point, (pin.reference, pin.name), pin.element) for pin in model.net_pins],
        [((x, y), text) for x, y, text in model.labels],
        [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in model.wires],
    )
    nodes = {
        pin_name(reference, pin): Node(
            frozenset(pin_name(r, p) for r, p in on_net), frozenset(names)
        )
        for on_net, names in drawn.groups
        for reference, pin in on_net
    }
    for reference, pin, _reason in drawn.uncompared:
        key = pin_name(reference, pin)
        nodes[key] = Node(frozenset({key}), frozenset({NOT_KNOWN}))
    return nodes


# Each route ------------------------------------------------------------------------


def _offline(staged: Staged, readings: SheetReadings) -> None:
    """The routes that need no tool call: the sheet's own model, the view
    the drawing and the findings read, spicelib's editor, the signature."""
    sheet, model = staged.sheet, staged.model
    resolver = staged.state.symbols.for_sheet(sheet)
    key = lambda pin: pin_name(pin.reference, pin.name)  # noqa: E731
    readings.nodes["sheet"] = nodes_of_nets(model.nets, key)
    readings.places["sheet"] = {
        pin_name(part.reference, pin.name): (pin.x, pin.y)
        for part in model.parts
        for pin in part.pins
    }
    readings.unresolved = frozenset(found.symbol for found in model.unresolved())

    scene = build_scene(sheet, resolver)
    readings.nodes["view"] = nodes_of_nets(_Index(sheet_view(scene)).nets, key)
    readings.places["drawing"] = {
        pin_name(symbol.reference, pin.name): (pin.x, pin.y)
        for symbol in scene.symbols
        for pin in symbol.pins
    }

    try:
        editor = open_editor(sheet, resolver)
    except NetlistError as exc:
        readings.refused["editor"] = str(exc)
    else:
        geometry = collect_component_geometry(editor)
        readings.nodes["editor"] = nodes_of_nets(sheet_nets(editor, geometry=geometry).nets, key)
        readings.places["editor"] = {
            pin_name(row["ref"], pin["name"]): (pin["x"], pin["y"])
            for row in geometry
            for pin in row["pins"]
        }

    readings.nodes["signature"] = _signature_nodes(model)


async def _inspected(staged: Staged, readings: SheetReadings) -> None:
    """``inspect``: a net trace from every pin, the components listing read
    to its end, and each placed symbol's pins at its part's rotation."""
    state, path = staged.state, str(staged.sheet)
    traces: dict[str, Node] = {}
    written_as: dict[str, str] = {}
    placed: dict[str, Point] = {}
    for start in range(0, len(readings.pins), TRACES_PER_CALL):
        batch = readings.pins[start : start + TRACES_PER_CALL]
        queries = [{"kind": "net", "path": path, "at": pin} for pin in batch]
        for pin, entry in zip(batch, await _whole(state, queries), strict=True):
            if not entry["ok"]:
                traces[pin] = Node(refused=entry["error"]["message"])
                continue
            data = entry["data"]
            listed = {pin_name(one["reference"], one["pin"]): one for one in data["pins"]}
            names = name_keys(data.get("labels", ()))
            own = listed.get(pin, {}).get("open_node")
            if own is not None and not own.startswith("NC_"):
                written_as[pin] = name_key(own)
                names.add(name_key(own))
            if listed.get(pin, {}).get("open_node_unknown") is not None:
                names.add(NOT_KNOWN)
            traces[pin] = Node(frozenset(listed), frozenset(names))
            placed.update({name: (one["x"], one["y"]) for name, one in listed.items()})
    readings.nodes["inspect net"] = _with_written_as(traces, written_as)
    readings.places["inspect net"] = placed

    listing = await inspect_whole(state, {"kind": "components", "path": path, "detail": "full"})
    if not listing["ok"]:
        readings.refused["inspect components"] = listing["error"]["message"]
        return
    # A reply leaves an empty list out: a sheet with no parts lists none.
    rows = listing["data"].get("components", [])
    readings.places["inspect components"] = {
        pin_name(row["reference"], pin["name"]): (pin["x"], pin["y"])
        for row in rows
        for pin in row.get("pins", ())
    }
    symbols = sorted({row["symbol"] for row in rows if "pins" in row})
    by_symbol: dict[str, dict[str, Any]] = {}
    for start in range(0, len(symbols), TRACES_PER_CALL):
        batch = symbols[start : start + TRACES_PER_CALL]
        queries = [{"kind": "symbol", "name": name, "path": path} for name in batch]
        for name, entry in zip(batch, await _whole(state, queries), strict=True):
            assert entry["ok"], (name, entry)
            by_symbol[name] = entry["data"]["pins_by_rotation"]
    readings.places["inspect symbol"] = {
        pin_name(row["reference"], pin["name"]): (
            row["position"]["x"] + pin["x"],
            row["position"]["y"] + pin["y"],
        )
        for row in rows
        if "pins" in row
        for pin in by_symbol[row["symbol"]][row["rotation"]]
    }


def _with_written_as(traces: Mapping[str, Node], written_as: Mapping[str, str]) -> dict[str, Node]:
    """The traces with each pin that has nothing on it and that LTspice
    writes as a named node (an A-device's, as ``0``) put on that node. A trace
    from such a pin lists it alone and names the node, and a trace of the
    node names it in its hint, not among its pins: each trace that names the
    node takes those pins, and such a pin keeps its own trace and takes the
    pins and names of the traces of its node. A trace keeps every pin it
    lists, and gains no pin another trace lists, so a trace that leaves out a
    pin of its net is still seen."""
    joined = dict(traces)
    for key in set(written_as.values()):
        open_pins = frozenset(pin for pin, named in written_as.items() if named == key)
        of_node = [
            pin for pin, node in traces.items() if key in node.names and pin not in open_pins
        ]
        for pin in of_node:
            joined[pin] = Node((traces[pin].pins or frozenset()) | open_pins, traces[pin].names)
        listed = frozenset().union(*(traces[pin].pins or () for pin in of_node))
        names = frozenset({key}).union(*(traces[pin].names for pin in of_node))
        for pin in open_pins:
            own = traces[pin]
            joined[pin] = Node((own.pins or frozenset()) | listed | open_pins, own.names | names)
    return joined


async def _whole(state: SessionState, queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each query's entry of one ``inspect`` call through the server's
    dispatch, every list its reply cut read on to its end (``inspect_whole``,
    for a call of many queries)."""
    entries = (await dispatched(state, "inspect", queries=queries))["results"]
    for entry in entries:
        await read_on(state, entry)
    return entries


async def _legend(staged: Staged, readings: SheetReadings) -> None:
    """The pin legend of ``edit_schematic``: the call the sheet edit record
    holds for the sheet, a dry run of no ops asking for the legend."""
    state, sheet = staged.state, staged.sheet
    try:
        data = await apply_ops(state, sheet.name, [], dry_run=True, return_views=["pin_legend"])
    except NetlistError as exc:
        readings.refused["edit pin_legend"] = str(exc)
        return
    if "views" not in data:
        readings.refused["edit pin_legend"] = str(data.get("failures") or data)
        return
    view = data["views"]["pin_legend"]
    assert "cursor" not in view and "next" not in view, "the held call's legend is whole"
    names: dict[str, frozenset[str]] = {}
    places: dict[str, Point] = {}
    for row in view["items"]:
        for pin in row["pins"]:
            key = pin_name(row["ref"], pin["name"])
            carried = name_keys(pin["net"].split("/")) if pin.get("net") else set()
            if pin.get("open_node") is not None and not pin["open_node"].startswith("NC_"):
                carried.add(name_key(pin["open_node"]))
            names[key] = frozenset(carried)
            places[key] = (pin["x"], pin["y"])
    readings.nodes["edit pin_legend"] = _by_name(names)
    readings.places["edit pin_legend"] = places


async def _verified(staged: Staged, readings: SheetReadings) -> None:
    """``verify_circuit``'s layout check: the pins it calls floating, and the
    A-device pins it says are written as a node."""
    data = await dispatched(
        staged.state, "verify_circuit", path=str(staged.sheet), checks=["layout"]
    )
    await read_on(staged.state, data)
    for found in data.get("findings", ()):
        evidence = found["evidence"]
        if found["rule_id"] == "floating_pin":
            # One pin's finding names it under ``pin``, a merged one several
            # under ``pins``; each as REF.PIN.
            pins = evidence.get("pins") or [evidence["pin"]]
            readings.open.update(dict.fromkeys(pins, "floating"))
        elif found["rule_id"] == "a_device_open_pins":
            readings.open.update(dict.fromkeys(evidence["pins"], evidence["node"]))


async def read_every_route(staged: Staged, *, legend: bool) -> SheetReadings:
    """Every route's reading of the staged sheet. ``legend`` runs the pin
    legend, which only the calls the sheet edit record holds may run."""
    readings = SheetReadings(model_pins(staged.model))
    await asyncio.to_thread(_offline, staged, readings)
    await _inspected(staged, readings)
    if legend:
        await _legend(staged, readings)
    await _verified(staged, readings)
    return readings
