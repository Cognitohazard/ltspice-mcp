"""The server's reading of a schematic, held against the netlist LTspice exported from it.

Every expectation here comes from ``tests/fixtures/ltspice_recorded``: sheets
that LTspice 26 and LTspice XVII each turned into a netlist with ``-netlist``.
The server reads the same sheet with its own editor, with the symbols LTspice
resolved, and has to agree with the export on where the pins are, what is
connected, and how a card is spelled.
"""

from __future__ import annotations

import contextlib
import dataclasses
import re
from collections.abc import Hashable, Iterator
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest
from spicelib.editor.asc_editor import AscEditor

from ltspice_mcp.errors import NetlistError, SymbolResolutionError
from ltspice_mcp.lib import symbol_library
from ltspice_mcp.lib.asc_document import parse_asc, read_window
from ltspice_mcp.lib.connectivity import NamedNets, name_keys, named_labels, signature
from ltspice_mcp.lib.deck_prep import stage_sheet
from ltspice_mcp.lib.deck_staging import scan_include_references
from ltspice_mcp.lib.encoding import read_spice_text_with_encoding
from ltspice_mcp.lib.export_nets import exported_pin_nodes
from ltspice_mcp.lib.lint_rules import UNNAMED_EXPORT_WRITER, deck_generator, export_writer
from ltspice_mcp.lib.netlist_diff import parse_directive, read_deck, structural_delta
from ltspice_mcp.lib.netlist_graph import canon_ref, compare_graphs, parse_netlist_graph
from ltspice_mcp.lib.schematic_ops import (
    _text_record_body,
    collect_component_geometry,
    element_class,
    export_parts,
    make_editor,
    sheet_nets,
    wire_segments_of,
)
from ltspice_mcp.lib.schematic_scene import build_scene, decode_text_lines, sheet_view
from ltspice_mcp.lib.sheet_findings import findings
from ltspice_mcp.lib.simulator import _in_generation
from ltspice_mcp.lib.simulator_build import is_cp1252_ltspice_build
from ltspice_mcp.lib.spice_lex_ops import value_suffix_sites
from ltspice_mcp.lib.symbol_file import read_symbol
from ltspice_mcp.lib.symbol_geometry import parse_asy_file
from ltspice_mcp.lib.symbol_library import SymbolLibrary, SymbolResolver, find_symbol
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import verify as verify_tool
from tests import _fake_netlister as fake_netlister
from tests import _ltspice_recorded as rec
from tests._asc_ops import _inspect_item as inspect_item
from tests._asc_ops import apply_ops, inspect_one, inspect_refusal, sha_of, sheet_findings
from tests._schematic_fixtures import open_editor
from tests.conftest import FIXTURES_DIR, LTSPICE_READER, FakeSim, SyncApi
from tests.ltspice_recorder import INPUTS
from tests.test_verify_circuit import _run as run_verify_circuit

ORIENTATION = rec.cases_of("symbol-orientation") + rec.cases_of("stock-symbol-orientation")
CONNECTIVITY = (
    rec.cases_of("wire-connectivity")
    + rec.cases_of("net-naming")
    + rec.cases_of("export-label-on-nothing")
)
SAME_INSTANCE = rec.cases_of("same-instance-wire")
SAME_INSTANCE_DIAGONAL = rec.cases_of("same-instance-diagonal-wire")
SHARED_POINT = rec.cases_of("pins-of-one-part-on-one-point")
SHARED_REFERENCE = rec.cases_of("shared-reference")
TRANSISTOR_PINS = rec.cases_of("transistor-pin-wires")
PLACEMENTS = ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270")

#: A node an export names itself: N001 for a wired net, P001 where pins only
#: touch, NC_01 for a pin on nothing.
UNNAMED_NODE = re.compile(r"N\d{3}|P\d{3}|NC_\d{2}")


@pytest.fixture(autouse=True)
def _symbols_resolve_from_the_sheet() -> Iterator[None]:
    """Each test resolves symbols from beside its own sheet and nowhere else.

    spicelib's symbol cache is keyed by file name for the whole process, and
    other modules warm it with the stand-in library, where ``res`` has other
    pins than the build's own. The server's side reads beside the sheet only
    (``_editor``).
    """
    editor_cache, editor_paths = dict(AscEditor.symbol_cache), AscEditor.custom_lib_paths
    AscEditor.symbol_cache = {}
    AscEditor.custom_lib_paths = []
    try:
        yield
    finally:
        AscEditor.symbol_cache = editor_cache
        AscEditor.custom_lib_paths = editor_paths


def _editor(sheet: Path) -> AscEditor:
    """spicelib's editor of ``sheet``, its pin geometry finding symbols beside the
    sheet and nowhere else, as the recorded builds did."""
    return open_editor(Path(sheet), SymbolResolver(local_dir=Path(sheet).parent))


def exported_card(build: str, case_id: str, reference: str):
    """The exported card of the sheet's ``reference``.

    LTspice puts the element letter in front of an instance name, always for a
    subcircuit symbol and otherwise when the name does not start with it, so
    the card is found under the name itself or the name behind one letter.
    """
    cards = rec.export_instances(build, case_id)
    key = canon_ref(reference)
    matches = [name for name in cards if name == key or name[1:] == key]
    assert len(matches) == 1, f"{reference}: {sorted(cards)}"
    return cards[matches[0]]


def placed_pins(sheet: Path) -> dict[str, dict[int, tuple[int, int]]]:
    """Each component's pins by SpiceOrder, as the schematic editor places them."""
    editor = _editor(sheet)
    return {
        row["ref"]: {pin["order"]: (pin["x"], pin["y"]) for pin in row["pins"]}
        for row in collect_component_geometry(editor)
    }


# --------------------------------------------------------------------------
# Where the pins are
# --------------------------------------------------------------------------


@pytest.mark.parametrize("case_id", ORIENTATION)
def test_an_orientation_sheet_labels_every_point_with_its_own_coordinates(case_id: str):
    """What makes the export a statement of position: each label's name is its
    place, so the node LTspice gives a pin says where LTspice found the pin."""
    sheet = (INPUTS / rec.CASES.case(case_id).source).read_text(encoding="utf-8")
    flags = re.findall(r"(?m)^FLAG (-?\d+) (-?\d+) (\S+)$", sheet)
    assert len(flags) > 30
    assert all(name == f"x{x}y{y}" for x, y, name in flags)
    assert re.findall(r"(?m)^SYMBOL \S+ -?\d+ -?\d+ (\S+)$", sheet) == list(PLACEMENTS)


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(ORIENTATION)))
class TestPinPositions:
    """All eight placements, for a symbol with four pins in general position
    and for three symbols from the build's own library."""

    def test_the_editor_places_each_pin_where_ltspice_found_it(
        self, build: str, case_id: str, tmp_path: Path
    ):
        pins = placed_pins(rec.stage_sheet(build, case_id, tmp_path))
        assert {reference[1:] for reference in pins} == set(PLACEMENTS)
        for reference, by_order in pins.items():
            nodes = exported_card(build, case_id, reference).nodes
            for order, (x, y) in sorted(by_order.items()):
                assert nodes[order - 1] == f"x{x}y{y}", f"{reference} pin {order}"

    def test_the_renderer_places_each_pin_where_ltspice_found_it(
        self, build: str, case_id: str, tmp_path: Path
    ):
        sheet = rec.stage_sheet(build, case_id, tmp_path)
        scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
        assert not scene.diagnostics
        assert len(scene.symbols) == len(PLACEMENTS)
        for symbol in scene.symbols:
            nodes = exported_card(build, case_id, symbol.reference).nodes
            # A placed symbol's pins are in SpiceOrder, which is node order.
            drawn = [f"x{pin.x}y{pin.y}" for pin in symbol.pins]
            assert drawn == nodes[: len(drawn)], symbol.reference


#: Stand-in symbols written to carry a stock symbol's pins exactly. The rest of
#: ``tests/fixtures/symbols`` are stand-ins with pins of their own.
MATCHES_STOCK = ("e", "g", "nmos4", "npn", "pmos4")


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_stand_in_symbols_that_claim_stock_pins_have_them(build: str):
    stock = rec.manifest(build)["library"]["symbols"]
    for path in sorted((FIXTURES_DIR / "symbols").glob("*.asy")):
        info = parse_asy_file(path)
        ours = [(pin.name, pin.order, pin.x, pin.y) for pin in info.pins]
        theirs = [
            (pin["name"], pin["order"], pin["x"], pin["y"]) for pin in stock[path.stem]["pins"]
        ]
        if path.stem in MATCHES_STOCK:
            assert ours == theirs, path.stem
            assert info.prefix == stock[path.stem]["prefix"], path.stem
        else:
            # Not a claim about LTspice: a test that needs stock geometry must
            # not take it from this file.
            assert ours != theirs, f"{path.stem} now matches stock; list it in MATCHES_STOCK"


# --------------------------------------------------------------------------
# What is connected
# --------------------------------------------------------------------------


def exported_groups(build: str, case_id: str) -> set[frozenset[str]]:
    """The pins LTspice put on each node, as ``REF.order`` sets."""
    nodes: dict[str, set[str]] = {}
    for component in parse_netlist_graph(
        rec.recorded(build, f"{case_id}.net"), reader=LTSPICE_READER
    ).components:
        for order, node in enumerate(component.nodes, start=1):
            nodes.setdefault(node, set()).add(f"{canon_ref(component.ref)}.{order}")
    return {frozenset(pins) for pins in nodes.values()}


def editor_nets(editor: AscEditor) -> tuple[NamedNets, dict[tuple[str, int], dict]]:
    """The editor's sheet's nets, with each of their pins' geometry row by its
    part's reference and its place among the part's pins."""
    geometry = collect_component_geometry(editor)
    rows = {(row["ref"], index): pin for row in geometry for index, pin in enumerate(row["pins"])}
    return sheet_nets(editor, geometry=geometry), rows


def modelled_groups(sheet: Path) -> set[frozenset[str]]:
    """The pins the editor's sheet's nets put on each node: a pin with nothing
    on it on the node LTspice writes for it (``Nets.open_node``), which for a
    name is the net carrying that name, or that name alone."""
    nets, rows = editor_nets(_editor(sheet))
    nodes: dict[Hashable, set[str]] = {}
    for pin in nets.pins:
        order = rows[pin.reference, pin.order]["order"]
        node = nets.nets.open_node(pin)
        assert node is None or node.unknown is None, (pin.reference, order, node)
        net: Hashable = nets.of_pin(pin)
        if node is not None and node.fixed is not None:
            named = nets.net_named(node.fixed)
            net = named if named is not None else ("name", nets.nets.name_key(node.fixed))
        nodes.setdefault(net, set()).add(f"{canon_ref(pin.reference)}.{order}")
    return {frozenset(pins) for pins in nodes.values()}


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(CONNECTIVITY + TRANSISTOR_PINS)))
def test_the_nets_connect_what_ltspice_connects(build: str, case_id: str, tmp_path: Path):
    """T-junctions, a point on a wire's interior, crossings, overlapping and
    diagonal wires, pins that only touch, labels of one name on two wires,
    wires at the pins of a transistor from the build's own library."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    assert modelled_groups(sheet) == exported_groups(build, case_id)


#: The node each build puts each pin of the small transistor sheets on, in the
#: order of nmos4's and pmos4's own pins: drain, gate, source, bulk. No two pins
#: of any of them share a node.
TRANSISTOR_NODES = {
    # The wire straight from the bulk to the source joins nothing: the source
    # has its label and the bulk is open.
    "nmos4_bulk_to_source_straight": ["d", "g", "s", "NC_01"],
    "pmos4_bulk_to_source_straight": ["d", "g", "s", "NC_01"],
    # Nor does one straight from the drain to the source over the bulk: a third
    # pin of the same transistor on the wire does not keep it.
    "nmos4_drain_to_source_over_bulk": ["d", "g", "NC_01", "NC_02"],
    # A wire that passes over one pin is on that pin.
    "wire_over_source_pin": ["d", "g", "w", "0"],
    "wire_over_gate_pin": ["d", "w", "s", "0"],
}

#: The pins on each net of the amplifier of ``two_stage_cascode_ota_drawn``, by
#: its circuit and not by an export of the sheet. The names are the circuit's;
#: an export numbers the nets the sheet does not label.
AMPLIFIER = "two_stage_cascode_ota_drawn"
AMPLIFIER_NETS = {
    "0": "CL.2 Mbias.3 Mbias.4 Mcasc.4 Mcasco.4 Min.4 Mino.4 Mld2.3 Mld2.4 Mtail.3 Mtail.4",
    "mir": "Mcasc.1 Mld1.1 Mld1.2 Mld1o.2",
    "o1": "Mcasco.1 Mld1o.1 Ms2.2",
    "out": "CL.1 Cc.2 Mld2.1 Ms2.1",
    "tail": "Min.3 Mino.3 Mtail.1",
    "vbn": "Iref.2 Mbias.1 Mbias.2 Mld2.2 Mtail.2",
    "vcas": "Mcasc.2 Mcasco.2",
    "vdd": "Iref.1 Mld1.3 Mld1.4 Mld1o.3 Mld1o.4 Ms2.3 Ms2.4",
    "vinn": "Min.2",
    "vinp": "Mino.2",
    "xd": "Mcasc.3 Min.1",
    "xo": "Cc.1 Mcasco.3 Mino.1",
}


@pytest.mark.parametrize("name", sorted(TRANSISTOR_NODES))
@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_wire_at_a_transistors_pins_is_exported_so(build: str, name: str):
    """A wire straight between two pins of one transistor is ignored, as one
    between the pins of a resistor is (``same_instance_wire``), and one that
    passes over a pin joins it (``pin_on_wire_interior``)."""
    case_id = f"connectivity/{name}"
    assert exported_card(build, case_id, "M1").nodes == TRANSISTOR_NODES[name]
    assert exported_groups(build, case_id) == {frozenset({f"m1.{n}"}) for n in range(1, 5)}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_an_amplifier_with_crossing_wires_is_exported_as_its_circuit(build: str):
    circuit = {frozenset(pins.lower().split()) for pins in AMPLIFIER_NETS.values()}
    assert exported_groups(build, f"connectivity/{AMPLIFIER}") == circuit


def test_every_recorded_transistor_sheet_has_its_groups_pinned():
    pinned = {f"connectivity/{name}" for name in (*TRANSISTOR_NODES, AMPLIFIER)}
    assert pinned == set(TRANSISTOR_PINS)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_pins_of_each_builds_own_cap_are_64_apart(build: str):
    """Where the amplifier's wires to its two capacitors end."""
    pins = rec.manifest(build)["library"]["symbols"]["cap"]["pins"]
    assert [(pin["order"], pin["x"], pin["y"]) for pin in pins] == [(1, 16, 0), (2, 16, 64)]


#: Recorded sheets the exporter names nets of, unlabelled ones among them.
EXPORT_NAMED = [
    *CONNECTIVITY,
    *TRANSISTOR_PINS,
    *rec.cases_of("build-benchmark-export"),
    "export/instance_names",
    "export/instance_prefix",
]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(EXPORT_NAMED)))
def test_each_pin_is_given_the_node_ltspice_exported_it_on(
    build: str, case_id: str, tmp_path: Path
):
    """An unlabelled net's name is the exporter's own (N001, NC_01), so it is
    read off the export: each part's card found by the name the exporter
    writes for it, its nodes in SpiceOrder. The pins the server puts on one
    node get one exported node, and two nodes two; a node's name is compared
    without case, as LTspice reads it."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    editor = _editor(sheet)
    geometry = collect_component_geometry(editor)
    nodes = exported_pin_nodes(rec.export_text(build, case_id), export_parts(editor, geometry))
    nets = sheet_nets(editor, geometry=geometry)
    exported: dict[int, set[str]] = {}
    unmapped = set()
    for pin in nets.pins:
        node = nodes.get((pin.reference, pin.name))
        if node is None:
            unmapped.add(pin.reference)
            continue
        exported.setdefault(nets.of_pin(pin), set()).add(node.casefold())
    # An R prefix on a four-pin block symbol writes two nodes: none is read.
    assert unmapped == ({"U1"} if case_id == "export/instance_prefix" else set())
    assert all(len(names) == 1 for names in exported.values()), exported
    names = [name for found in exported.values() for name in found]
    assert len(set(names)) == len(names)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_an_edit_compared_with_its_export_names_its_unlabelled_nets(
    build: str, state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """An edit reply gave a pin on a net no label names ``net: null``. With a
    compare, the committed sheet is exported, and each such pin also carries
    the node the export put it on."""
    from ltspice_mcp.tools import schematic_edit

    case_id = "connectivity/unlabelled_nets"
    sheet = rec.stage_sheet(build, case_id, work_dir)
    export = rec.export_text(build, case_id)

    async def recorded_export(_copy: Path, _state: SessionState) -> str:
        # The batch adds a directive, which leaves the recorded cards as they are.
        return export

    monkeypatch.setattr(schematic_edit, "_export_asc_to_netlist", recorded_export)
    data = await apply_ops(
        state_no_sim,
        sheet,
        [{"op": "add_directive", "instruction": ".op", "x": 96, "y": 400}],
        compare={"reference": export},
        return_views=["pin_legend"],
    )
    assert data["commit_state"] == "committed"
    assert data["verification"]["equivalent"] is True
    pins = {
        (row["ref"], pin["name"]): pin
        for row in data["views"]["pin_legend"]["items"]
        for pin in row["pins"]
    }
    exported = rec.export_instances(build, case_id)
    for (ref, name), pin in pins.items():
        node = exported[canon_ref(ref)].nodes[int(name) - 1]
        if "net" not in pin:
            assert pin["net_export"] == node, (ref, name)
        else:
            assert "net_export" not in pin
            assert pin.get("net") == node
    assert pins[("R2", "1")]["net_export"] == pins[("R1", "1")]["net_export"]


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_node_names_that_differ_only_in_case_are_one_node(
    build: str, state_no_sim: SessionState, work_dir: Path, tmp_path: Path
):
    """An export keeps each label's spelling (``label_case_separate_wires``
    exports ``out`` and ``OUT``), so a run is what shows the two are one node:
    V1 drives ``OUT``, R1 sits on ``out``, and the run has a single node
    voltage, 1 V, with 1 mA through R1. The server's net query joins them the
    same way in that deck and on the sheet."""
    case_id = "connectivity/node_name_case"
    raw = rec.decode(build, case_id, tmp_path / "run").raw
    names = raw.get_trace_names()
    assert [name for name in names if name.lower().startswith("v(")] == ["V(out)"]
    assert float(raw.get_wave("V(out)", 0)[0]) == pytest.approx(1.0)
    assert float(raw.get_wave("I(R1)", 0)[0]) == pytest.approx(1e-3, rel=1e-6)

    deck = work_dir / "node_name_case.cir"
    deck.write_bytes((INPUTS / rec.CASES.case(case_id).source).read_bytes())
    in_deck = await inspect_one(state_no_sim, {"kind": "net", "path": str(deck), "at": "out"})
    assert {(m["reference"], m["terminal"]) for m in in_deck["members"]} == {
        ("R1", 1),
        ("V1", 1),
    }

    sheet = rec.stage_sheet(build, "connectivity/label_case_separate_wires", work_dir)
    on_sheet = await inspect_one(
        state_no_sim, {"kind": "net", "path": str(sheet), "at": "net:out"}
    )
    assert {(p["reference"], p["pin"]) for p in on_sheet["pins"]} == {("R1", "1"), ("R2", "1")}
    assert on_sheet["labels"] == ["OUT", "out"]
    assert "is_shorted" not in on_sheet


#: ``label_case_separate_wires`` with a third resistor whose top pin carries
#: ``OUT`` on its own point and no wire: a label-only pin of the node R1's
#: ``out`` and R2's ``OUT`` name. Its bottom pin is grounded as theirs are.
_LABEL_ONLY_ON_OUT = [
    {"op": "add_component", "reference": "R3", "symbol": "res", "x": 480, "y": 144},
    {"op": "add_net_label", "net": "OUT", "pin": "R3.1"},
    {"op": "add_net_label", "net": "0", "pin": "R3.2"},
]
#: The pins of that node, and where R3's sits.
_ON_OUT = {"R1.1", "R2.1", "R3.1"}
_R3_TOP = [480, 96]
#: Each place a trace of that node starts: each pin, either name, R3's point.
_TRACES_OF_OUT: list[str | list[int]] = [*sorted(_ON_OUT), "OUT", "net:out", _R3_TOP]


def _names_shown_of_out(
    edit: dict[str, Any], read: dict[str, Any], traces: list[dict[str, Any]]
) -> dict[str, set[str | None]]:
    """The names each route gives the pins of the ``OUT`` node, by route.

    ``edit`` is the reply to the batch that adds R3, with its touched view and
    the pin legend; ``read`` an op-less read after it, with the legend and the
    preexisting view, which lists every label-only pin; ``traces`` the net
    query from each of ``_TRACES_OF_OUT``, whose labels are a net's names.
    """
    shown: dict[str, set[str | None]] = {}
    for name, reply in (("edit", edit), ("read", read)):
        views = reply["views"]
        for view in ("touched", "pin_legend"):
            for row in views.get(view, {}).get("items", []):
                for pin in row["pins"]:
                    if f"{row['ref']}.{pin['name']}" in _ON_OUT:
                        shown.setdefault(f"{name} {view}", set()).add(pin.get("net"))
        rows = {
            f"{name} wiring.label_only_pins": reply["wiring"]["label_only_pins"].get("items", []),
            f"{name} preexisting": views.get("preexisting", {}).get("items", []),
        }
        for route, items in rows.items():
            for row in items:
                if row.get("pin") in _ON_OUT:
                    shown.setdefault(route, set()).add(row.get("net"))
    for at, trace in zip(_TRACES_OF_OUT, traces, strict=True):
        shown[f"inspect net at {at}"] = {"/".join(trace["labels"])}
    return shown


#: Every route above that names a pin of the node. The edit lists R3's pins in
#: its touched view and as label-only, since it placed R3; the read lists
#: R3.1 under preexisting, since nothing in an op-less read is new.
_ROUTES_OF_OUT = {
    "edit touched",
    "edit pin_legend",
    "edit wiring.label_only_pins",
    "read pin_legend",
    "read preexisting",
    *(f"inspect net at {at}" for at in _TRACES_OF_OUT),
}


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_every_route_names_a_pins_net_by_every_spelling_of_its_labels(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """Names that differ only in case are one node, and an export keeps each
    label's spelling (``test_node_names_that_differ_only_in_case_are_one_node``),
    so the names of a pin's net are every spelling its labels carry, wherever a
    pin's net is named: the pin legend and the touched view, the label-only
    pins an edit lists and the preexisting view, and the net query from a pin,
    a name or a point. A label-only pin was named by the labels on its own
    point alone, ``OUT``, while the legend named the same pin ``OUT/out``."""
    sheet = rec.stage_sheet(build, "connectivity/label_case_separate_wires", work_dir)
    edit = await apply_ops(
        state_no_sim, sheet.name, _LABEL_ONLY_ON_OUT, return_views=["touched", "pin_legend"]
    )
    assert edit["commit_state"] == "committed", edit
    read = await apply_ops(
        state_no_sim, sheet.name, [], return_views=["pin_legend", "preexisting"]
    )
    traces = [
        await inspect_one(state_no_sim, {"kind": "net", "path": str(sheet), "at": at})
        for at in _TRACES_OF_OUT
    ]

    shown = _names_shown_of_out(edit, read, traces)
    assert set(shown) == _ROUTES_OF_OUT
    assert shown == {route: {"OUT/out"} for route in _ROUTES_OF_OUT}


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_python_api_names_a_pins_net_by_every_spelling_of_its_labels(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """The same sheet and the same routes through the Python API, whose edit
    views are the MCP reply's unpaged."""
    sheet = rec.stage_sheet(build, "connectivity/label_case_separate_wires", work_dir)
    api = SyncApi(state_no_sim)
    edit = api.edit_schematic(
        path=sheet.name,
        ops=_LABEL_ONLY_ON_OUT,
        expected_sha256=sha_of(sheet),
        return_views=["touched", "pin_legend"],
    )
    assert edit["commit_state"] == "committed", edit
    read = api.edit_schematic(
        path=sheet.name,
        ops=[],
        expected_sha256=sha_of(sheet),
        return_views=["pin_legend", "preexisting"],
    )
    queries = [{"kind": "net", "path": str(sheet), "at": at} for at in _TRACES_OF_OUT]
    items = api.inspect(queries=queries)["results"]
    assert all(item["ok"] for item in items), items

    shown = _names_shown_of_out(edit, read, [item["data"] for item in items])
    assert set(shown) == _ROUTES_OF_OUT
    assert shown == {route: {"OUT/out"} for route in _ROUTES_OF_OUT}


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_an_edit_that_changes_a_label_only_pins_net_names_lists_the_pin(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """A label-only pin is listed by the edit that changes its row, as a
    finding is, and its row names its net: removing the ``out`` label from
    R1's wire leaves R3's top pin on a net named ``OUT`` alone, though the
    batch names neither R3 nor its point. The grounded pins' net is named as
    it was, so they stay counted under preexisting."""
    sheet = rec.stage_sheet(build, "connectivity/label_case_separate_wires", work_dir)
    added = await apply_ops(state_no_sim, sheet.name, _LABEL_ONLY_ON_OUT)
    assert added["commit_state"] == "committed", added

    data = await apply_ops(
        state_no_sim, sheet.name, [{"op": "remove_net_label", "x": 96, "y": 64}]
    )

    assert data["commit_state"] == "committed", data
    listed = data["wiring"]["label_only_pins"]["items"]
    assert [(row["pin"], row["net"]) for row in listed] == [("R3.1", "OUT")]
    assert data["preexisting"]["label_only_pins"] == 3


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize(
    ("name", "r1", "r2"),
    [
        ("point_two_labels_shared_first", "b", "a"),
        ("point_two_labels_shared_last", "a", "a"),
        ("point_ground_then_label", "b", "b"),
        ("point_label_then_ground", "0", "b"),
    ],
)
def test_an_export_names_a_point_by_the_last_label_on_it(build: str, name: str, r1: str, r2: str):
    """R1 has two labels on its pin, and R2 one that spells the first or the
    last of them. The label that is not the last joins nothing: R1 is on R2's
    node only where they share the last one. The server's own reading of these
    nets differs, as the cells of the sheet-net grid declare."""
    cards = {part: exported_card(build, f"connectivity/{name}", part) for part in ("R1", "R2")}
    assert [list(card.nodes) for card in cards.values()] == [[r1, "0"], [r2, "0"]]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_sheet_with_a_symbol_the_build_does_not_find_is_not_netlisted(build: str):
    entry = rec.entry(build, "connectivity/missing_symbol")
    assert entry["written"] == [] and entry["outputs"] == {}
    # XVII says so in a box; LTspice 26 ends with a code and says nothing.
    if rec.generation(build) == "xvii":
        assert "Couldn't find symbol(s):\n   nowhere_to_be_found" in entry["dialog"]
    else:
        assert "dialog" not in entry and entry["exit_code"] not in (0, None)


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_name_on_no_net_is_refused_alike_on_a_sheet_and_on_its_export(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``same_name_labels`` labels R1's and R2's top pins ``n`` and grounds the
    others; LTspice exports ``R1 n 0`` and ``R2 n 0``. The net query reads the
    sheet and the export alike: ``n`` and every spelling of ground hold both
    parts, and a name that is neither a label of the sheet nor a node of the
    export is refused by both. On the export it was answered as a net with
    nothing on it, so a mistyped node read as an empty net."""
    case_id = "connectivity/same_name_labels"
    sheet = rec.stage_sheet(build, case_id, work_dir)
    export = work_dir / f"{sheet.stem}.net"
    export.write_bytes(rec.recorded(build, f"{case_id}.net").read_bytes())

    for path in (sheet, export):
        for at, terminal in [("n", 1), ("net:n", 1), ("0", 2), ("gnd", 2), ("net:GND", 2)]:
            data = await inspect_one(state_no_sim, {"kind": "net", "path": str(path), "at": at})
            rows = data["pins"] if path == sheet else data["members"]
            terminals = {
                (row["reference"], int(row["pin"] if path == sheet else row["terminal"]))
                for row in rows
            }
            assert terminals == {("R1", terminal), ("R2", terminal)}, (path.name, at)
        for at in ["nosuch", "net:nosuch"]:
            item = await inspect_item(state_no_sim, {"kind": "net", "path": str(path), "at": at})
            assert not item["ok"], (path.name, at, item)
            assert item["error"]["code"] == "not_found", (path.name, at)
            assert "'nosuch' not found" in item["error"]["message"], (path.name, at)
    # The export's refusal names the nodes there are.
    item = await inspect_item(state_no_sim, {"kind": "net", "path": str(export), "at": "nosuch"})
    assert "n, 0" in item["error"]["message"], item
    # A pin of a part neither holds is refused alike too.
    for path in (sheet, export):
        item = await inspect_item(state_no_sim, {"kind": "net", "path": str(path), "at": "R9.1"})
        assert not item["ok"], (path.name, item)
        assert item["error"]["code"] == "not_found", (path.name, item)
        assert "hint" not in item["error"], (path.name, item)


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(CONNECTIVITY)))
def test_a_labelled_net_is_named_by_one_of_its_labels_and_ground_wins(
    build: str, case_id: str, tmp_path: Path
):
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    nets, rows = editor_nets(_editor(sheet))
    exported = rec.export_instances(build, case_id)
    for pin in nets.pins:
        order = rows[pin.reference, pin.order]["order"]
        node = exported[canon_ref(pin.reference)].nodes[order - 1]
        net = nets.of_pin(pin)
        on_net = nets.texts(net)
        if any(text == "0" or text.lower() == "gnd" for text in on_net):
            # A GND label is ground in any case (gnd_label, gnd_label_lower_case).
            assert node == "0", f"{pin.reference}.{order}"
        elif on_net:
            # Of several labels, the lowest on the sheet names the net, and
            # of those the one furthest right; the order they were placed
            # in does not matter.
            node_labels = {label.text: label.point for label in nets.labels_on(net)}
            winner = max(node_labels, key=lambda text: node_labels[text][::-1])
            # Names that differ only in case are one node, which an export
            # spells as each pin's own label does: out and OUT on separate
            # wires export as out and OUT (label_case_separate_wires).
            assert node.lower() == winner.lower(), f"{pin.reference}.{order}"
            assert node in node_labels, f"{pin.reference}.{order}"
        else:
            # N001 for a wired net, P001 where pins only touch, NC_01 for
            # a pin on nothing: never a name the sheet gave.
            assert UNNAMED_NODE.fullmatch(node), node


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SAME_INSTANCE)))
def test_a_wire_between_two_pins_of_one_part_is_dropped_only_when_straight(
    build: str, case_id: str, tmp_path: Path
):
    """The export keeps a part's two pins on separate nodes exactly when the
    editor reports the wire between them as one LTspice discards."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    dropped = editor_nets(_editor(sheet))[0].nets.dropped
    first, second = exported_card(build, case_id, "R1").nodes
    assert bool(dropped) == (first != second)
    if dropped:
        assert [{(end.reference, end.name) for end in run.ends} for run in dropped] == [
            {("R1", "1"), ("R1", "2")}
        ]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SAME_INSTANCE)))
def test_two_names_are_said_of_one_net_exactly_where_the_export_merges_them(
    build: str, case_id: str, tmp_path: Path
):
    """LTspice gives a node one name, so of two or more names, one that no
    node of the export carries was merged into another's node. Ground is no
    name: a named net that is grounded carries one name. Each sheet labels R1's
    pins, or a point on the wire between them, and the export drops that wire
    or keeps it."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    flags = parse_asc(sheet.read_bytes()).flags
    names = name_keys(named_labels(flag.name for flag in flags))
    nodes = name_keys(
        node for card in rec.export_instances(build, case_id).values() for node in card.nodes
    )
    merged = len(names) > 1 and not names <= nodes

    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    assert bool(findings(sheet_view(scene), ["net_with_two_names"])) == merged
    edited = sheet_findings(_editor(sheet))
    assert any(one.rule == "net_with_two_names" for one in edited) == merged


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SAME_INSTANCE)))
async def test_verify_reports_a_dropped_wire_exactly_where_the_export_drops_one(
    build: str, case_id: str, config, monkeypatch: pytest.MonkeyPatch, work_dir: Path
):
    """``verify_circuit`` exporting the sheet, with the build's own export of it
    standing in for the run: a label or a ground flag on a tie keeps it."""
    staged = rec.stage_sheet(build, case_id, work_dir)

    def recorded_export(_cls, asc_path, timeout=0):
        net = Path(asc_path).with_suffix(".net")
        net.write_bytes(rec.recorded(build, f"{case_id}.net").read_bytes())
        return net

    monkeypatch.setattr(verify_tool, "_create_netlist", recorded_export)
    state = SessionState.create(config, available={"ltspice": FakeSim})
    data = await run_verify_circuit(state, path=str(staged), checks=["export"])
    assert data["export"]["ok"] is True
    dropped = [f for f in data.get("findings", []) if f["rule_id"] == "dropped_wire"]
    first, second = exported_card(build, case_id, "R1").nodes
    assert bool(dropped) == (first != second), dropped


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SAME_INSTANCE)))
def test_a_dropped_run_is_the_whole_line_between_the_pins_whatever_wires_draw_it(
    build: str, case_id: str, tmp_path: Path
):
    """A second wire on the line between R1's pins, from a pin or between them,
    is merged into the run, and LTspice drops the run whole (the
    ``same_instance_overlap`` sheets). The sheet's nets put each pin where the
    export does, and both readers of the ``dropped_wire`` rule report one run
    from pin to pin exactly when the export keeps R1's nodes apart."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    assert modelled_groups(sheet) == exported_groups(build, case_id)

    first, second = exported_card(build, case_id, "R1").nodes
    pins = placed_pins(sheet)["R1"]
    expected = [{pins[1], pins[2]}] if first != second else []
    edited = [
        set(one.points) for one in sheet_findings(_editor(sheet)) if one.rule == "dropped_wire"
    ]
    assert edited == expected
    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    checked = [set(one.points) for one in findings(sheet_view(scene), ["dropped_wire"])]
    assert checked == expected


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SAME_INSTANCE_DIAGONAL)))
def test_a_diagonal_wire_between_two_pins_of_one_part_follows_the_rules_of_a_straight_one(
    build: str, case_id: str, tmp_path: Path
):
    """Dropped whether it is one wire, two that meet on its line or the middle
    of one that passes both pins, and kept where another wire leaves it; and the
    end of a diagonal wire keeps a straight run. Both readers of the
    ``dropped_wire`` rule report exactly the parts whose pins the export keeps
    apart."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    assert modelled_groups(sheet) == exported_groups(build, case_id)
    pins = placed_pins(sheet)
    apart = {}
    for reference in pins:
        first, second = exported_card(build, case_id, reference).nodes
        if first != second:
            apart[reference] = {pins[reference][1], pins[reference][2]}
    assert set(apart) == {"R1", "R2", "R3"} < set(pins)

    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    for found in (sheet_findings(_editor(sheet)), findings(sheet_view(scene), ["dropped_wire"])):
        dropped = [set(one.points) for one in found if one.rule == "dropped_wire"]
        assert sorted(map(sorted, dropped)) == sorted(map(sorted, apart.values()))


OVERLAPS = [case for case in SAME_INSTANCE if "/same_instance_overlap_" in case]


@pytest.mark.parametrize("base", ["same_instance_wire", "same_instance_bare"])
@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(OVERLAPS)))
async def test_wire_pins_refuses_a_route_that_merges_into_a_run_ltspice_drops(
    build: str, case_id: str, base: str, state_no_sim: SessionState, work_dir: Path
):
    """Each ``same_instance_overlap`` sheet is ``same_instance_wire`` with a
    second wire on R1's line, and ``same_instance_bare`` is that sheet without
    its labels. Routed onto either, the second wire is refused as a
    same-instance wire exactly when the export drops the run the two make,
    though the route alone runs from no pin to the other. Its end inside the
    dropped run joins nothing there, so it joins neither label's net to the
    other: the refusal is no net-label conflict."""
    lines = (INPUTS / f"{case_id}.asc").read_text().splitlines()
    wire = [line for line in lines if line.startswith("WIRE ")][-1]
    base_lines = (INPUTS / f"connectivity/{base}.asc").read_text().splitlines()
    extra = set(lines) - set(base_lines)
    assert set(base_lines) <= set(lines)
    assert {line for line in extra if not line.startswith("FLAG ")} == {wire}
    x1, y1, x2, y2 = (int(n) for n in wire.split()[1:])
    staged = rec.stage_sheet(build, f"connectivity/{base}", work_dir)
    data = await apply_ops(
        state_no_sim,
        staged.name,
        [{"op": "wire_pins", "from_pin": {"x": x1, "y": y1}, "to_pin": {"x": x2, "y": y2}}],
    )
    first, second = exported_card(build, case_id, "R1").nodes
    refused = data["commit_state"] == "not_committed"
    assert refused == (first != second), data
    if refused:
        assert "same-instance wire" in data["failures"][0]["error"]


@pytest.mark.parametrize("labelled", [True, False], ids=["labelled", "bare"])
@pytest.mark.parametrize("routed", [0, 1], ids=["to_second_pin", "to_first_pin"])
@pytest.mark.parametrize("build", rec.BUILDS)
async def test_wire_pins_refuses_a_route_that_extends_a_stub_into_a_run_ltspice_drops(
    build: str, routed: int, labelled: bool, state_no_sim: SessionState, work_dir: Path
):
    """``same_instance_inline_vertex`` is two wires meeting end to end on the
    line between R1's pins, and the export drops the run they make. Without
    one of them the other is a stub from a pin; routing the missing wire from
    the stub's end to its pin draws that sheet again. The stub merges into the
    dropped run with the route, so the route's end on it joins neither
    label's net: the refusal is that the wire is dropped, not that two named
    nets would short. Without the labels the answer is the same."""
    case_id = "connectivity/same_instance_inline_vertex"
    staged = rec.stage_sheet(build, case_id, work_dir)
    lines = staged.read_bytes().split(b"\n")
    wires = [line for line in lines if line.startswith(b"WIRE ")]
    assert len(wires) == 2
    wire = wires[routed]
    kept = [line for line in lines if line != wire and (labelled or not line.startswith(b"FLAG "))]
    staged.write_bytes(b"\n".join(kept))

    def ends(line: bytes) -> tuple[tuple[int, int], tuple[int, int]]:
        x1, y1, x2, y2 = (int(n) for n in line.split()[1:])
        return (x1, y1), (x2, y2)

    (stub_end,) = set(ends(wire)) & set(ends(wires[1 - routed]))
    pin_end = next(point for point in ends(wire) if point != stub_end)
    pin = next(f"R1.{order}" for order, at in placed_pins(staged)["R1"].items() if at == pin_end)
    data = await apply_ops(
        state_no_sim,
        staged.name,
        [{"op": "wire_pins", "from_pin": {"x": stub_end[0], "y": stub_end[1]}, "to_pin": pin}],
    )
    first, second = exported_card(build, case_id, "R1").nodes
    assert first != second
    assert data["commit_state"] == "not_committed", data
    assert "same-instance wire" in data["failures"][0]["error"], data["failures"]


def netlisted_groups(sheet: Path) -> set[frozenset[str]]:
    """The pins on each net of the sheet's signature, as ``REF.order`` sets."""
    editor = _editor(sheet)
    pins = [
        ((pin["x"], pin["y"]), (canon_ref(row["ref"]), str(pin["order"])), element)
        for row in collect_component_geometry(editor)
        for element in [element_class(editor, row["ref"])]
        for pin in row["pins"]
    ]
    labels = [((int(lbl.coord.X), int(lbl.coord.Y)), lbl.text) for lbl in editor.labels]
    wires = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in wire_segments_of(editor)]
    drawn = signature(pins, labels, wires)
    assert drawn.uncompared == frozenset(), drawn.uncompared
    return {
        frozenset(f"{ref}.{order}" for ref, order in on_net) for on_net, _names in drawn.groups
    }


@pytest.mark.parametrize(
    ("build", "case_id"),
    list(rec.per_build(CONNECTIVITY + SAME_INSTANCE + SHARED_POINT + TRANSISTOR_PINS)),
)
def test_the_signature_is_the_circuit_ltspice_netlists(build: str, case_id: str, tmp_path: Path):
    """Every joining rule at once, with the two a partition cannot hold: the
    wire between two pins of one part that the export drops, and the pins of
    one part that share a point."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    assert netlisted_groups(sheet) == exported_groups(build, case_id)


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SHARED_REFERENCE)))
def test_neither_build_netlists_a_sheet_on_which_two_parts_share_a_reference(
    build: str, case_id: str
):
    """Spelled the same (``R1``, ``R1``) or in another case (``R1``, ``r1``):
    references are compared without case. XVII puts up a message box naming
    the second part's spelling and leaves the netlist empty; LTspice 26 exits
    as if it had succeeded, having written nothing."""
    entry = rec.entry(build, case_id)
    if rec.generation(build) == "xvii":
        second = "r1" if case_id.endswith("_case") else "R1"
        assert entry["stopped"]
        assert entry["dialog"].startswith(
            f'LTspice XVII\nNetlist error: Duplicated Instance Name, "{second}" in '
        )
        assert entry["outputs"][f"{case_id}.net"]["bytes"] == 0
    else:
        assert (entry["exit_code"], entry["stopped"]) == (0, False)
        assert (entry["outputs"], entry["written"]) == ({}, [])
        assert "dialog" not in entry


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(SHARED_REFERENCE)))
async def test_verify_reports_a_reference_two_parts_share(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """Without LTspice too: what the export would refuse is read off the sheet."""
    staged = rec.stage_sheet(build, case_id, work_dir)
    data = await run_verify_circuit(state_no_sim, path=str(staged), checks=["quality"])
    (found,) = [f for f in data.get("findings", []) if f["rule_id"] == "shared_reference"]
    assert found["severity"] == "error"
    assert found["evidence"]["coords"] == [[96, 96], [400, 96]]


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_an_edit_refuses_a_sheet_whose_parts_share_a_name_and_keeps_both(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """The schematic editor keeps one part per name, so saving any edit of the
    sheet would delete the other."""
    from ltspice_mcp.errors import NetlistError

    staged = rec.stage_sheet(build, "connectivity/shared_reference", work_dir)
    before = staged.read_bytes()
    with pytest.raises(
        NetlistError, match=r"parts share a reference \('R1' at \(96,96\), \(400,96\)\)"
    ):
        await apply_ops(
            state_no_sim, staged.name, [{"op": "add_net_label", "net": "x", "x": 700, "y": 400}]
        )
    assert staged.read_bytes() == before


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_rename_ends_a_reference_two_parts_share_in_another_case(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """The editor opens ``R1`` and ``r1`` as two parts, so the sheet can be fixed here."""
    staged = rec.stage_sheet(build, "connectivity/shared_reference_case", work_dir)
    rename = {"op": "set_component_attribute", "reference": "r1", "attribute": "InstName"}
    data = await apply_ops(state_no_sim, staged.name, [{**rename, "value": "R2"}])
    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    names = [line for line in staged.read_text().splitlines() if "InstName" in line]
    assert names == ["SYMATTR InstName R1", "SYMATTR InstName R2"]
    checked = await run_verify_circuit(state_no_sim, path=str(staged), checks=["quality"])
    assert not [f for f in checked.get("findings", []) if f["rule_id"] == "shared_reference"]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_parts_pins_on_one_point_are_joined_only_by_what_else_is_there(build: str):
    """What the recording says, read off the export itself."""
    nodes = {
        name: card.nodes
        for name, card in rec.export_instances(
            build, "connectivity/pins_of_one_part_on_one_point"
        ).items()
    }
    # Alone: each pin on a node of its own.
    assert nodes["r1"][0] != nodes["r1"][1]
    # A wire ending there, or a label there: both pins on it.
    assert nodes["r4"] == ["w", "w"]
    assert nodes["r5"] == ["f", "f"]
    # Another part's pin there joins the pin highest in SpiceOrder, whichever
    # order the symbol lists its pins in, and leaves the other alone.
    for stacked, other in (("r2", "r3"), ("r6", "r7")):
        assert nodes[stacked][1] == nodes[other][0]
        assert nodes[stacked][0] not in (nodes[stacked][1], *nodes[other])
    # So do two other parts' pins.
    assert nodes["r8"][1] == nodes["r9"][0] == nodes["r10"][1]
    assert nodes["r8"][0] != nodes["r8"][1]


@pytest.mark.parametrize(
    ("build", "case_id"), list(rec.per_build([*SAME_INSTANCE, *SHARED_POINT]))
)
async def test_a_net_trace_from_a_pin_lists_the_pins_ltspice_put_on_its_node(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """A wire straight between two pins of one part joins nothing, and of one
    part's pins on a point with nothing else there only the last in SpiceOrder
    joins: the trace from each pin follows the export, not the drawing."""
    sheet = rec.stage_sheet(build, case_id, work_dir)
    spec_of = {
        f"{canon_ref(row['ref'])}.{pin['order']}": f"{row['ref']}.{pin['name']}"
        for row in collect_component_geometry(_editor(sheet))
        for pin in row["pins"]
    }
    exported_as = {spec: member for member, spec in spec_of.items()}
    for group in exported_groups(build, case_id):
        for member in sorted(group):
            query = {"kind": "net", "path": str(sheet), "at": spec_of[member]}
            traced = (await inspect_one(state_no_sim, query))["pins"]
            assert {exported_as[f"{p['reference']}.{p['pin']}"] for p in traced} == group, member


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_trace_from_inside_a_dropped_wire_is_refused_and_from_its_pin_follows_the_pin(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """``same_instance_wire`` labels both of R1's pins and exports ``R1 a b``:
    the wire between them joins nothing, inside it or at its ends."""
    sheet = rec.stage_sheet(build, "connectivity/same_instance_wire", work_dir)
    (x1, y1), (x2, y2) = placed_pins(sheet)["R1"][1], placed_pins(sheet)["R1"][2]
    inside = {"kind": "net", "path": str(sheet), "at": [(x1 + x2) // 2, (y1 + y2) // 2]}
    refused = await inspect_refusal(state_no_sim, inside)
    assert "LTspice drops that wire from the netlist" in refused
    at_pin = await inspect_one(state_no_sim, {"kind": "net", "path": str(sheet), "at": [x1, y1]})
    assert [(p["x"], p["y"]) for p in at_pin["pins"]] == [(x1, y1)]
    assert "is_shorted" not in at_pin


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_a_trace_from_a_point_holding_a_parts_pins_on_two_nets_is_refused(
    build: str, state_no_sim: SessionState, work_dir: Path
):
    """R1's two pins are alone on their point, R2's share theirs with R3.1."""
    sheet = rec.stage_sheet(build, "connectivity/pins_of_one_part_on_one_point", work_dir)
    placed = placed_pins(sheet)
    alone = await inspect_refusal(
        state_no_sim, {"kind": "net", "path": str(sheet), "at": list(placed["R1"][1])}
    )
    assert "holds R1.1, R1.2, which LTspice puts on 2 separate nets" in alone
    shared = await inspect_refusal(
        state_no_sim, {"kind": "net", "path": str(sheet), "at": list(placed["R2"][1])}
    )
    assert "R2.1" in shared and "R2.2" in shared and "R3.1" in shared


@pytest.mark.parametrize(
    ("case_id", "unconnected"),
    [
        # Parts with two pins on one point.
        ("connectivity/pins_of_one_part_on_one_point", ["r1.1", "r1.2", "r2.1", "r6.1", "r8.1"]),
        # R1's only wire runs straight between its pins, and is dropped.
        ("connectivity/same_instance_bare", ["r1.1", "r1.2"]),
    ],
)
@pytest.mark.parametrize("build", rec.BUILDS)
def test_both_tools_call_floating_the_pins_ltspice_left_on_nothing(
    build: str, case_id: str, unconnected: list[str], tmp_path: Path
):
    """A pin is floating exactly when the export gives it a node no other pin is on."""
    cards = rec.export_instances(build, case_id)
    on_node: dict[str, list[str]] = {}
    for name, card in cards.items():
        for order, node in enumerate(card.nodes, start=1):
            on_node.setdefault(node, []).append(f"{name}.{order}")
    alone = sorted(pins[0] for node, pins in on_node.items() if len(pins) == 1 and node != "0")
    assert alone == unconnected

    sheet = rec.stage_sheet(build, case_id, tmp_path)
    editor = _editor(sheet)
    # Both sheets' symbols name each pin by its SpiceOrder.
    from_the_editor = sorted(
        found.facts["pin"].lower()
        for found in sheet_findings(editor)
        if found.rule == "floating_pin"
    )
    assert from_the_editor == alone

    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    from_the_checker = sorted(
        found.facts["pin"].lower() for found in findings(sheet_view(scene), ["floating_pin"])
    )
    assert from_the_checker == alone


#: Every recorded sheet whose export says which pins are one node.
NET_CASES = CONNECTIVITY + SAME_INSTANCE + SHARED_POINT


def _pin_names(sheet: Path) -> dict[tuple[str, str], str]:
    """Each pin, by its part's reference and its name, as ``REF.order`` names it."""
    return {
        (row["ref"], pin["name"]): f"{canon_ref(row['ref'])}.{pin['order']}"
        for row in collect_component_geometry(_editor(sheet))
        for pin in row["pins"]
    }


def _exported_node(build: str, case_id: str, pin: str) -> str:
    """The node the export puts ``pin`` (``REF.order``) on."""
    reference, order = pin.rsplit(".", 1)
    return exported_card(build, case_id, reference).nodes[int(order) - 1]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(NET_CASES + TRANSISTOR_PINS)))
async def test_inspect_traces_from_each_pin_the_net_ltspice_exports_it_on(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """A wire straight between two pins of one part joins nothing, and of one
    part's pins on a point with nothing else there only the last in SpiceOrder
    touches another part's: the trace says what the netlist does."""
    sheet = rec.stage_sheet(build, case_id, work_dir)
    names = _pin_names(sheet)
    traced: set[frozenset[str]] = set()
    for reference, name in names:
        query = {"kind": "net", "path": str(sheet), "at": f"{reference}.{name}"}
        data = await inspect_one(state_no_sim, query)
        traced.add(frozenset(names[pin["reference"], pin["pin"]] for pin in data["pins"]))
    assert traced == exported_groups(build, case_id)


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(NET_CASES)))
async def test_the_pin_legend_names_each_net_as_ltspice_exports_it(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """The pins the legend gives one name are the pins of one exported node,
    and a pin it gives no name is on a node the export names itself."""
    sheet = rec.stage_sheet(build, case_id, work_dir)
    names = _pin_names(sheet)
    data = await apply_ops(state_no_sim, sheet.name, [], dry_run=True, return_views=["pin_legend"])
    by_name: dict[str, set[str]] = {}
    for row in data["views"]["pin_legend"]["items"]:
        for pin in row["pins"]:
            ours = names[row["ref"], pin["name"]]
            if pin.get("net") is None:
                assert UNNAMED_NODE.fullmatch(_exported_node(build, case_id, ours)), ours
            else:
                by_name.setdefault(pin.get("net"), set()).add(ours)
    exported = exported_groups(build, case_id)
    assert [group for group in by_name.values() if frozenset(group) not in exported] == []


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(NET_CASES + TRANSISTOR_PINS)))
def test_both_tools_call_floating_exactly_the_pins_ltspice_exports_unconnected(
    build: str, case_id: str, tmp_path: Path
):
    """An export names a node of nothing but one pin NC_01, or P001 when the
    pin shares its point with others it does not touch; a node of one pin and
    a wire is N001, and one of a pin and a label takes the label's name."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    names = _pin_names(sheet)
    on_node: dict[str, list[str]] = {}
    for pin in names.values():
        on_node.setdefault(_exported_node(build, case_id, pin), []).append(pin)
    unconnected = sorted(
        pins[0]
        for node, pins in on_node.items()
        if len(pins) == 1 and re.fullmatch(r"NC_\d{2}|P\d{3}", node)
    )
    by_pin = {f"{reference}.{name}": ours for (reference, name), ours in names.items()}
    editor = _editor(sheet)
    from_the_editor = sorted(
        by_pin[found.facts["pin"]]
        for found in sheet_findings(editor)
        if found.rule == "floating_pin"
    )
    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    from_the_checker = sorted(
        by_pin[found.facts["pin"]] for found in findings(sheet_view(scene), ["floating_pin"])
    )
    assert from_the_editor == from_the_checker == unconnected


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(NET_CASES + TRANSISTOR_PINS)))
def test_a_net_is_said_to_carry_two_names_only_where_ltspice_exports_one_node(
    build: str, case_id: str, tmp_path: Path
):
    """Read where a label sits on a pin: the pins under the labels a finding
    names are on one exported node, and the labels on the pins of one exported
    node, if they are of two names or more, are named by a finding."""
    from ltspice_mcp.lib.connectivity import name_key

    sheet = rec.stage_sheet(build, case_id, tmp_path)
    editor = _editor(sheet)
    pins_at: dict[tuple[int, int], list[str]] = {}
    for row in collect_component_geometry(editor):
        for pin in row["pins"]:
            pins_at.setdefault((pin["x"], pin["y"]), []).append(
                f"{canon_ref(row['ref'])}.{pin['order']}"
            )
    on_node: dict[str, set[str]] = {}
    for x, y, text in ((int(f.coord.X), int(f.coord.Y), f.text) for f in editor.labels):
        for pin in pins_at.get((x, y), ()):
            if not (text == "0" or text.lower() == "gnd"):
                on_node.setdefault(_exported_node(build, case_id, pin), set()).add(name_key(text))
    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    for found in (
        [f for f in sheet_findings(editor) if f.rule == "net_with_two_names"],
        findings(sheet_view(scene), ["net_with_two_names"]),
    ):
        said = [{name_key(name) for name in finding.facts["names"]} for finding in found]
        for finding in found:
            under = {pin for point in finding.points for pin in pins_at.get(point, ())}
            assert len({_exported_node(build, case_id, pin) for pin in under}) <= 1, finding
        for keys in on_node.values():
            assert len(keys) < 2 or any(keys <= named for named in said), (keys, said)


#: Each recorded search, and whether LTspice 26 and LTspice XVII found the
#: symbol. Beside the sheet the two differ, in opposite ways.
BESIDE_THE_SHEET = {
    # the sheet says ``part``; the symbol is in ``lib`` beside the sheet
    "search/in_subfolder": {"current": False, "xvii": False},
    # the sheet says ``lib\\part``; the symbol is in ``lib`` beside the sheet
    "search/named_subfolder": {"current": True, "xvii": False},
    # the sheet says ``lib\\part``; the symbol is right beside the sheet
    "search_flat/named_folder_absent": {"current": False, "xvii": True},
}
#: The stock ``battery``, which both builds keep in ``Misc``.
IN_THE_LIBRARY = {
    "search/library_folder_bare": {"current": True, "xvii": True},  # ``battery``
    "search/library_folder_named": {"current": True, "xvii": True},  # ``Misc\\battery``
    "search/library_folder_wrong": {"current": True, "xvii": True},  # ``Wrong\\battery``
}
SEARCHES = BESIDE_THE_SHEET | IN_THE_LIBRARY


def _found_by(build: str, case_id: str) -> bool:
    """Whether the build exported the sheet, which it does only with every symbol found."""
    return bool(rec.entry(build, case_id)["outputs"])


def _staged_search(
    case_id: str, directory: Path, library: Path | None = None
) -> tuple[Path, str, list[Path]]:
    """The case's sheet with its symbol where the recording had it; the name the
    sheet uses; and, for a library case, a library that keeps ``battery`` in
    ``Misc`` as both builds' do, at ``library`` (``directory/library`` unless
    given)."""
    sheet = rec.stage_sheet(rec.BUILDS[0], case_id, directory / "sheet")
    name = parse_asc(sheet.read_bytes()).symbols[0].symbol
    libraries: list[Path] = []
    if case_id in IN_THE_LIBRARY:
        library = directory / "library" if library is None else library
        (library / "Misc").mkdir(parents=True)
        (library / "Misc" / "battery.asy").write_text(
            "Version 4\nSYMATTR Prefix V\nPIN 0 16 NONE 0\nPINATTR PinName +\n"
            "PINATTR SpiceOrder 1\nPIN 0 96 NONE 0\nPINATTR PinName -\nPINATTR SpiceOrder 2\n",
            encoding="utf-8",
        )
        libraries.append(library)
    return sheet, name, libraries


def test_every_recorded_search_is_listed():
    recorded = {
        case_id
        for behaviour in (
            "symbol-beside-sheet",
            "symbol-named-with-a-folder-it-is-not-in",
            "symbol-in-library-folder",
        )
        for case_id in rec.cases_of(behaviour)
    }
    assert recorded == set(SEARCHES)


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(list(SEARCHES))))
def test_each_build_finds_a_symbol_where_the_table_says(build: str, case_id: str):
    assert _found_by(build, case_id) == SEARCHES[case_id][rec.generation(build)]
    if not _found_by(build, case_id) and rec.generation(build) == "xvii":
        # XVII says which; LTspice 26 only ends with an error.
        assert "Couldn't find symbol(s)" in rec.entry(build, case_id)["dialog"]


@pytest.mark.parametrize("case_id", list(SEARCHES))
class TestTheServerFindsASymbolWhereEitherBuildDoes:
    """A part whose symbol is not found has no pins, so a connection to it goes
    unseen. The search therefore finds what either build would, and nothing
    that neither would."""

    def test_the_rule(self, case_id: str, tmp_path: Path):
        sheet, name, libraries = _staged_search(case_id, tmp_path)
        either = any(_found_by(build, case_id) for build in rec.BUILDS)
        assert (find_symbol(name, sheet.parent, libraries) is not None) == either

    def test_the_sessions_library(self, case_id: str, tmp_path: Path):
        """What every reader of a sheet's symbols asks: the edit's pin geometry,
        the check, the inspection and the drawing."""
        sheet, name, libraries = _staged_search(case_id, tmp_path)
        either = any(_found_by(build, case_id) for build in rec.BUILDS)
        found = SymbolLibrary(libraries).for_sheet(sheet).load(name)
        assert (found is not None) == either
        if found is not None:
            assert len(found.file.pins) == 2

    def test_the_renderer(self, case_id: str, tmp_path: Path):
        sheet, name, libraries = _staged_search(case_id, tmp_path)
        resolver = SymbolResolver(local_dir=sheet.parent, stock_paths=libraries)
        either = any(_found_by(build, case_id) for build in rec.BUILDS)
        assert (resolver.resolve(name) is not None) == either
        assert resolver.resolve(name) == find_symbol(name, sheet.parent, libraries)

    @pytest.mark.parametrize("cache", ["empty", "warmed elsewhere"])
    def test_the_editor(self, case_id: str, cache: str, tmp_path: Path):
        """The schematic editor opens the sheet exactly when the session finds its
        symbol. spicelib's own search, which walked every folder under the
        sheet's and kept a folder the name gave, and its cache of each name's
        file for the whole process (docs/spicelib_bugs.md, Bug 17), decide
        nothing: a cache warmed by a sheet in another folder is passed over."""
        sheet, name, libraries = _staged_search(case_id, tmp_path)
        if cache != "empty":
            elsewhere = tmp_path / "elsewhere"
            elsewhere.mkdir()
            for stem in ("part", "battery"):
                copy = elsewhere / f"{stem}.asy"
                copy.write_bytes((INPUTS / "search" / "lib" / "part.asy").read_bytes())
                for folder in ("", "lib/", "Misc/", "Wrong/"):
                    AscEditor.symbol_cache[f"{folder}{stem}.asy"] = str(copy)
        found = find_symbol(name, sheet.parent, libraries) is not None
        try:
            make_editor(sheet, SymbolLibrary(libraries).for_sheet(sheet))
        except SymbolResolutionError:
            opened = False
        else:
            opened = True
        assert opened == found

    @pytest.mark.parametrize("sheets_folder", ["not a library", "a library spelled another way"])
    async def test_the_listing(self, case_id: str, sheets_folder: str, config, work_dir: Path):
        """Every name ``inspect(kind="symbols")`` lists for the sheet resolves,
        so ``inspect(kind="symbol")`` and ``add_component`` take it, and a bare
        name it does not list does not resolve. The sheet's own folder is
        searched as the sheet's however a library names it too."""
        sheet, name, libraries = _staged_search(case_id, work_dir)
        if sheets_folder != "not a library":
            (work_dir / "other").mkdir()
            libraries.append(work_dir / "other" / ".." / sheet.parent.name)
        state = SessionState.create(
            dataclasses.replace(config, symbol_paths=libraries), available={}
        )
        listed = (await inspect_one(state, {"kind": "symbols", "path": str(sheet)}))["symbols"]
        resolver = state.symbols.for_sheet(sheet)
        assert [one for one in listed if resolver.load(one) is None] == []
        bare = name.replace("\\", "/").rsplit("/", 1)[-1]
        assert (bare in listed) == (resolver.resolve(bare) is not None)
        either = any(_found_by(build, case_id) for build in rec.BUILDS)
        assert (resolver.resolve(name) is not None) == either

    @pytest.mark.parametrize("cwd", ["empty", "holding the symbol"])
    async def test_every_tool(
        self,
        case_id: str,
        cwd: str,
        config,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """``edit_schematic`` opens the sheet, ``inspect(kind="symbol")`` reads
        the symbol, and ``verify_circuit`` finds it, exactly where either build
        finds it, wherever the server runs. spicelib's own search also walked the
        server's working directory. The library is kept below the sheet's folder,
        where a lookup beside the sheet does not look, so that the edit's record
        reads no symbol from outside it."""
        from ltspice_mcp.errors import SymbolResolutionError

        sheet, name, libraries = _staged_search(case_id, work_dir, work_dir / "sheet" / "library")
        elsewhere = work_dir / "elsewhere"
        elsewhere.mkdir()
        if cwd != "empty":
            part = (INPUTS / "search" / "lib" / "part.asy").read_bytes()
            for spelled in ("part", "lib/part", "battery", "Misc/battery", "Wrong/battery"):
                (elsewhere / spelled).parent.mkdir(parents=True, exist_ok=True)
                (elsewhere / f"{spelled}.asy").write_bytes(part)
        monkeypatch.chdir(elsewhere)
        state = SessionState.create(
            dataclasses.replace(config, symbol_paths=libraries), available={}
        )
        either = any(_found_by(build, case_id) for build in rec.BUILDS)

        edit = [{"op": "add_directive", "instruction": ".op", "x": 96, "y": 400}]
        relative = sheet.relative_to(work_dir).as_posix()
        if either:
            data = await apply_ops(state, relative, edit)
            assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
        else:
            with pytest.raises(
                SymbolResolutionError, match="was not found: searched beside the sheet in "
            ):
                await apply_ops(state, relative, edit)
        query = {"kind": "symbol", "name": name, "path": str(sheet)}
        if either:
            assert len((await inspect_one(state, query))["pins_by_rotation"]["R0"]) == 2
        else:
            assert "did not resolve" in await inspect_refusal(state, query)
        checked = await run_verify_circuit(state, path=str(sheet), checks=["symbols"])
        assert checked["rules_run"]["unresolved_symbol"] == (0 if either else 1), checked


#: ``connectivity/bus_label``: the pins both builds put on one node, because a
#: wire labelled as a bus (``D[0:3]``) is on the node of the bus's first member
#: and so is a wire labelled ``D[0]``. The server reads no bus: a label is a
#: name like any other, so it has the two pins on two nets.
JOINED_BY_A_BUS_LABEL_IN_LTSPICE_ONLY = frozenset({"r1.1", "r2.1"})


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_bus_label_is_its_first_member_to_ltspice_and_a_name_to_the_server(
    build: str, tmp_path: Path
):
    """R1 is on the wire labelled ``D[0:3]``, R2 on one labelled ``D[0]`` and
    R3 on one labelled ``D[1]``. Both builds export R1 and R2 on ``D[0]``; the
    editor's sheet's nets keep them apart and know R1's net by the label as it
    is written."""
    case_id = "connectivity/bus_label"
    cards = rec.export_instances(build, case_id)
    assert [cards[name].nodes for name in ("r1", "r2", "r3")] == [
        ["D[0]", "0"],
        ["D[0]", "0"],
        ["D[1]", "0"],
    ]
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    exported, modelled = exported_groups(build, case_id), modelled_groups(sheet)
    joined = JOINED_BY_A_BUS_LABEL_IN_LTSPICE_ONLY
    assert joined in exported
    apart = {frozenset({pin}) for pin in joined}
    assert apart <= modelled
    # That one node is all the two disagree on.
    assert exported - {joined} == modelled - apart

    nets = sheet_nets(_editor(sheet))
    (r1,) = [pin for pin in nets.pins if pin.reference == "R1" and pin.order == 0]
    assert nets.texts(nets.of_pin(r1)) == {"D[0:3]"}


# --------------------------------------------------------------------------
# What a sheet holds besides its circuit
# --------------------------------------------------------------------------

#: Sheets both builds export and the schematic editor refuses to open, each
#: with the line the refusal is for, its number, and what the refusal says of
#: it. spicelib's reader has no branch for either line
#: (``docs/spicelib_bugs.md``, Bug 26), so the editing tools and ``inspect``
#: cannot read a sheet LTspice reads.
EXPORTED_BY_LTSPICE_AND_REFUSED_BY_THE_EDITOR = {
    "bus_tap": ("BUSTAP 256 96 256 112", 11, "is a BUSTAP record ('BUSTAP 256 96 256 112')"),
    "blank_line": ("", 5, "is empty"),
}


def exported_bodies(build: str, case_id: str) -> list[str]:
    """The lines of a recorded export that are not comments."""
    return [
        card.body
        for card in rec.export_cards(build, case_id)
        if card.kind not in {"comment", "blank"}
    ]


@pytest.mark.parametrize("build", rec.BUILDS)
class TestSheetRecords:
    """A data label (``DATAFLAG``), a bus tap (``BUSTAP``), an empty line and a
    keyword no build knows: what each build's export makes of a sheet holding
    one, and what the editor and the drawing make of the same sheet."""

    def test_neither_build_exports_a_sheet_holding_a_keyword_it_does_not_know(self, build: str):
        """What makes an export a statement that the build reads a record.
        LTspice 26 exits as if it had succeeded, having written nothing; XVII
        puts up a message box that quotes the line."""
        entry = rec.entry(build, "export/unknown_record")
        assert (entry["outputs"], entry["written"]) == ({}, [])
        if rec.generation(build) == "xvii":
            assert entry["stopped"]
            assert entry["dialog"] == (
                "LTspice XVII\nAborting:\n\n  Unknown schematic syntax:\n\n  NOSUCHRECORD 96 96"
            )
        else:
            assert (entry["exit_code"], entry["stopped"]) == (0, False)
            assert "dialog" not in entry

    @pytest.mark.parametrize("sheet", ["data_flags", "bus_tap", "blank_line"])
    def test_both_builds_export_a_data_label_a_bus_tap_and_an_empty_line(
        self, build: str, sheet: str
    ):
        entry = rec.entry(build, f"export/{sheet}")
        assert (entry["exit_code"], entry["stopped"]) == (0, False)
        assert "dialog" not in entry
        assert entry["written"] == [".net"]

    def test_a_data_label_puts_nothing_in_the_netlist(self, build: str):
        """The sheet's two data labels are on the wire between R1 and the port
        ``OUT``. The export is the resistor and nothing else."""
        assert exported_bodies(build, "export/data_flags") == ["R1 OUT 0 1k", ".backanno", ".end"]
        export = rec.export_text(build, "export/data_flags")
        assert "DATAFLAG" not in export
        assert "$*2" not in export

    def test_an_empty_line_changes_nothing_in_the_netlist(self, build: str):
        assert exported_bodies(build, "export/blank_line") == ["R1 a 0 1k", ".backanno", ".end"]

    def test_a_bus_tap_joins_no_nets(self, build: str):
        """R1 is on the bus (the wire labelled ``D[0:3]``), R2 on a tapped wire
        labelled ``D0`` and R3 on a tapped wire with no label. Each is on a
        node of its own: a tap connects nothing, and a wire it leads to is on
        the bus only by a label that names a member of it, which ``D0`` does
        not (``connectivity/bus_label`` has one that does)."""
        cards = rec.export_instances(build, "export/bus_tap")
        assert [cards[name].nodes for name in ("r1", "r2", "r3")] == [
            ["D[0]", "0"],
            ["D0", "0"],
            ["N001", "0"],
        ]

    async def test_an_edit_keeps_the_data_labels_where_the_sheet_has_them(
        self, build: str, state_no_sim, work_dir: Path
    ):
        """Both builds read the sheet's data labels (it exports, where a sheet
        with an unknown keyword does not), so an edit must hand them back. The
        sheet lists them after its net labels and ahead of its first symbol;
        the committed sheet is the same one but for the value that was set."""
        assert rec.has(build, "export/data_flags.net")
        sheet = rec.stage_sheet(build, "export/data_flags", work_dir)
        before = sheet.read_text(encoding="utf-8").splitlines()
        labels = [line for line in before if line.startswith("DATAFLAG")]
        assert labels == ['DATAFLAG 192 96 ""', 'DATAFLAG 240 96 "$*2"']
        data = await apply_ops(
            state_no_sim,
            sheet.name,
            [{"op": "set_component_value", "reference": "R1", "value": "2k"}],
        )
        assert data["commit_state"] == "committed"
        assert data["sha256"] == sha_of(sheet)
        assert sheet.read_text(encoding="utf-8").splitlines() == [
            "SYMATTR Value 2k" if line == "SYMATTR Value 1k" else line for line in before
        ]

    @pytest.mark.parametrize("sheet", sorted(EXPORTED_BY_LTSPICE_AND_REFUSED_BY_THE_EDITOR))
    def test_the_editor_refuses_a_sheet_both_builds_export_and_names_the_line(
        self, build: str, sheet: str, work_dir: Path
    ):
        from ltspice_mcp.errors import NetlistError

        assert rec.has(build, f"export/{sheet}.net")
        line, number, what = EXPORTED_BY_LTSPICE_AND_REFUSED_BY_THE_EDITOR[sheet]
        staged = rec.stage_sheet(build, f"export/{sheet}", work_dir)
        assert staged.read_text(encoding="utf-8").splitlines()[number - 1] == line
        with pytest.raises(NetlistError) as caught:
            make_editor(staged)
        message = str(caught.value)
        assert f"{sheet}.asc: line {number} {what}, which the schematic editor does not" in message

    def test_the_editor_refuses_the_keyword_neither_build_knows(self, build: str, work_dir: Path):
        """Here the editor and both builds agree: the sheet is not read."""
        from ltspice_mcp.errors import NetlistError

        assert not rec.has(build, "export/unknown_record.net")
        staged = rec.stage_sheet(build, "export/unknown_record", work_dir)
        with pytest.raises(NetlistError) as caught:
            make_editor(staged)
        assert "line 5 is a NOSUCHRECORD record ('NOSUCHRECORD 96 96')" in str(caught.value)

    async def test_verify_reports_the_bus_taps_its_drawing_reads_past(
        self, build: str, state_no_sim, work_dir: Path
    ):
        assert rec.has(build, "export/bus_tap.net")
        staged = rec.stage_sheet(build, "export/bus_tap", work_dir)
        data = await run_verify_circuit(state_no_sim, path=str(staged), checks=["quality"])
        (note,) = [o for o in data.get("observations", []) if "BUSTAP" in o]
        assert note.startswith(
            "2 BUSTAP records, the first at line 11, which the drawing does not"
        )

    def test_a_tapped_wire_ends_on_nothing_in_the_drawing_as_it_does_in_the_netlist(
        self, build: str, work_dir: Path
    ):
        """Both builds leave a tapped wire off the bus's node (R3 is on
        ``N001``), so the drawing, which reads past a tap, misses no
        connection: each tapped wire's end at its tap is a wire end on nothing
        there too, and those two are the only loose ends on the sheet."""
        assert rec.export_instances(build, "export/bus_tap")["r3"].nodes[0] == "N001"
        sheet = rec.stage_sheet(build, "export/bus_tap", work_dir)
        scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
        found = findings(sheet_view(scene), ["dangling_wire_end", "floating_pin"])
        loose = [one.points[0] for one in found if one.rule == "dangling_wire_end"]
        assert sorted(loose) == [(256, 112), (400, 112)]
        assert [one for one in found if one.rule == "floating_pin"] == []

    @pytest.mark.parametrize("sheet", ["data_flags", "blank_line"])
    async def test_verify_says_nothing_of_a_line_that_puts_nothing_in_the_netlist(
        self, build: str, sheet: str, state_no_sim, work_dir: Path
    ):
        """A data label, a port's direction and an empty line have nothing for
        a check built on the drawing to miss: the export is the circuit without
        them."""
        assert rec.has(build, f"export/{sheet}.net")
        staged = rec.stage_sheet(build, f"export/{sheet}", work_dir)
        data = await run_verify_circuit(state_no_sim, path=str(staged), checks=["quality"])
        assert [o for o in data.get("observations", []) if "does not read" in o] == []

    async def test_verify_only_observes_a_keyword_that_stops_both_builds(
        self, build: str, state_no_sim, work_dir: Path
    ):
        """Neither build exports this sheet. The drawing reads past the line
        as it reads past a bus tap and reports it the same way, as an
        observation: it does not know which keywords a build knows."""
        assert not rec.has(build, "export/unknown_record.net")
        staged = rec.stage_sheet(build, "export/unknown_record", work_dir)
        data = await run_verify_circuit(state_no_sim, path=str(staged), checks=["quality"])
        (note,) = [o for o in data.get("observations", []) if "NOSUCHRECORD" in o]
        assert note.startswith("line 5: a NOSUCHRECORD record, which the drawing does not read")
        assert [f for f in data.get("findings", []) if f["severity"] == "error"] == []


# --------------------------------------------------------------------------
# How the export is spelled
# --------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
class TestExportBoilerplate:
    """The lines LTspice adds to every export say nothing about the circuit,
    and the structural diff reads past each of them."""

    def test_the_added_lines_are_not_directives_of_the_circuit(self, build: str):
        directives = [
            parse_directive(card)
            for card in rec.export_cards(build, "export/boilerplate")
            if card.kind in {"model", "directive"}
        ]
        kept = [d for d in directives if d is not None]
        # .backanno and the four standard.* libraries are gone; what is left
        # is the parameterless default model of each device class.
        assert all(d.default_model for d in kept)
        assert {d.model for d in kept} == {"d", "npn", "pnp", "njf", "pjf", "nmos", "pmos"}

    def test_a_hand_written_deck_of_the_same_parts_shows_no_difference(self, build: str):
        cards = [
            card.body
            for card in rec.export_cards(build, "export/boilerplate")
            if card.kind == "instance"
        ]
        by_hand = "* the same parts\n" + "\n".join(cards) + "\n.end\n"
        delta = structural_delta(
            read_deck(by_hand), read_deck(rec.recorded(build, "export/boilerplate.net"))
        )
        assert not any(delta.values()), delta

    def test_the_library_lines_point_into_this_generations_library(self, build: str):
        """XVII keeps its library under Documents\\LTspiceXVII, every later
        build under AppData\\Local\\LTspice: the split the server makes when it
        decides which library directories belong to a run."""
        generation = rec.generation(build)
        libraries = [
            card.body.split(None, 1)[1]
            for card in rec.export_cards(build, "export/boilerplate")
            if card.body.startswith(".lib ")
        ]
        assert sorted(PureWindowsPath(path).name for path in libraries) == [
            "standard.bjt",
            "standard.dio",
            "standard.jft",
            "standard.mos",
        ]
        for path in libraries:
            assert _in_generation(Path(path), generation)
            assert not _in_generation(Path(path), "current" if generation == "xvii" else "xvii")
        root = rec.manifest(build)["library"]["root"]
        expected = (
            "~/Documents/LTspiceXVII/lib"
            if generation == "xvii"
            else "~/AppData/Local/LTspice/lib"
        )
        assert root == expected

    def test_the_header_names_the_build_only_from_ltspice_24_on(self, build: str):
        generator = deck_generator(rec.export_text(build, "export/boilerplate"))
        if rec.generation(build) == "xvii":
            # XVII writes the sheet's path and nothing else above the cards.
            assert generator is None
        else:
            assert generator == rec.manifest(build)["reported_build"]

    def test_every_export_shows_which_generation_wrote_it(self, build: str):
        """XVII names no generator, so its exports are told by their first line,
        the sheet's path, standing alone."""
        exports = sorted(rec.recorded(build, "export/boilerplate.net").parent.glob("*.net"))
        assert len(exports) > 10
        expected = (
            UNNAMED_EXPORT_WRITER
            if rec.generation(build) == "xvii"
            else rec.manifest(build)["reported_build"]
        )
        for path in exports:
            assert export_writer(read_spice_text_with_encoding(path)[0]) == expected, path.name
        # verify_circuit takes the export's writer for the reader of its micro signs.
        assert is_cp1252_ltspice_build(expected) == (rec.generation(build) == "xvii")

    def test_a_bipolar_transistor_is_exported_with_a_grounded_substrate(self, build: str):
        cards = rec.export_instances(build, "export/boilerplate")
        for reference in ("q1", "q2"):
            assert len(cards[reference].nodes) == 4
            assert cards[reference].nodes[3] == "0"


MICRO = "µ"


@pytest.mark.parametrize("build", rec.BUILDS)
class TestExportEncoding:
    """The bytes of an export, for one resistor valued ``1µ`` on a sheet stored
    in each encoding."""

    def value(self, build: str, sheet: str) -> str:
        return rec.export_instances(build, f"export/{sheet}")["r1"].value or ""

    def test_the_export_is_utf8_from_ltspice_24_on_and_cp1252_before(self, build: str):
        path = rec.recorded(build, "export/micro_cp1252.net")
        text, encoding = read_spice_text_with_encoding(path)
        data = path.read_bytes()
        if rec.generation(build) == "xvii":
            assert encoding == "cp1252"
            assert b"1\xb5\r\n" in data
            assert b"\n" not in data.replace(b"\r\n", b"")
        else:
            assert encoding == "utf-8"
            assert b"1\xc2\xb5\n" in data
            assert b"\r" not in data
        assert f"R1 a 0 1{MICRO}" in text

    @pytest.mark.parametrize("sheet", ["micro_cp1252", "micro_cp1252_v41", "micro_utf16le"])
    def test_a_sheet_in_cp1252_or_utf16_exports_a_micro_sign(self, build: str, sheet: str):
        assert self.value(build, sheet) == f"1{MICRO}"

    @pytest.mark.parametrize("sheet", ["micro_utf8_bom", "micro_utf16le_bom"])
    def test_a_sheet_with_a_byte_order_mark_is_not_exported(self, build: str, sheet: str):
        """Neither build takes a byte order mark for part of the file. LTspice
        26 exits as if it had succeeded, with no netlist; XVII puts up a
        message box and waits, which is why an export is run under a bound."""
        entry = rec.entry(build, f"export/{sheet}")
        assert entry["outputs"] == {}
        if rec.generation(build) == "xvii":
            assert entry["stopped"]
            assert entry["dialog"].startswith(
                "LTspice XVII\nAborting:\n\n  Unknown schematic syntax:"
            )
            assert entry["dialog"].endswith("Version 4")
        else:
            assert (entry["exit_code"], entry["stopped"]) == (0, False)

    @pytest.mark.parametrize(
        "sheet",
        ["micro_utf8_bom", "micro_utf16le_bom", "micro_cp1252", "micro_utf8", "micro_utf16le"],
    )
    async def test_verify_reports_a_byte_order_mark_exactly_where_the_build_exports_nothing(
        self, build: str, sheet: str, state_no_sim, work_dir: Path
    ):
        """The drawing reads past a mark; LTspice does not. The quality check
        reports the mark on the sheets the build refused and on no other, with
        no LTspice in the session."""
        from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit

        refused = rec.entry(build, f"export/{sheet}")["outputs"] == {}
        staged = rec.stage_sheet(build, f"export/{sheet}", work_dir)
        result = await handle_verify_circuit(
            VerifyCircuitInput.model_validate({"path": str(staged), "checks": ["quality"]}),
            state_no_sim,
        )
        data = result.structured_content
        assert data is not None
        findings = [f for f in data.get("findings", []) if f["rule_id"] == "byte_order_mark"]
        assert [(f["severity"], f["at"]) for f in findings] == (
            [("error", {"file": data["path"], "line": 1})] if refused else []
        )

    def test_the_editor_names_the_utf8_byte_order_mark_it_cannot_read(
        self, build: str, work_dir: Path
    ):
        """spicelib's own reader refuses this sheet too, but blames a missing
        Version line, which the sheet has."""
        from ltspice_mcp.errors import NetlistError

        assert rec.entry(build, "export/micro_utf8_bom")["outputs"] == {}
        staged = rec.stage_sheet(build, "export/micro_utf8_bom", work_dir)
        with pytest.raises(NetlistError, match="UTF-8 byte order mark") as caught:
            make_editor(staged)
        assert "neither LTspice 26 nor LTspice XVII" in str(caught.value)

    async def test_an_edit_writes_a_utf16_sheet_without_the_mark_neither_build_reads(
        self, build: str, state_no_sim, work_dir: Path
    ):
        """Both builds export a UTF-16 LE sheet with no byte order mark and
        neither exports one with a mark, so an edit writes UTF-16 LE without it."""
        import codecs

        from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic
        from tests._asc_ops import sha_of

        assert self.value(build, "micro_utf16le") == f"1{MICRO}"
        assert rec.entry(build, "export/micro_utf16le_bom")["outputs"] == {}
        sheet = rec.stage_sheet(build, "export/micro_utf16le_bom", work_dir)
        assert sheet.read_bytes().startswith(codecs.BOM_UTF16_LE)
        result = await handle_edit_schematic(
            EditSchematicInput.model_validate(
                {
                    "path": str(sheet),
                    "expected_sha256": sha_of(sheet),
                    "ops": [
                        {"op": "set_component_value", "reference": "R1", "value": f"2{MICRO}"}
                    ],
                }
            ),
            state_no_sim,
        )
        data = result.structured_content
        assert data is not None and data["commit_state"] == "committed"
        written = sheet.read_bytes()
        assert not written.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        text = written.decode("utf-16-le")
        assert text.startswith("Version 4\n")
        assert f"SYMATTR Value 2{MICRO}\n" in text
        assert data["sha256"] == sha_of(sheet)

    async def test_an_edit_adds_no_mark_to_a_utf16_sheet_that_had_none(
        self, build: str, state_no_sim, work_dir: Path
    ):
        """Both builds export a UTF-16 LE sheet with no byte order mark and
        neither exports one with a mark, so an edit of a sheet stored without
        one must not add it."""
        import codecs

        from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic
        from tests._asc_ops import sha_of

        assert self.value(build, "micro_utf16le") == f"1{MICRO}"
        assert rec.entry(build, "export/micro_utf16le_bom")["outputs"] == {}
        sheet = rec.stage_sheet(build, "export/micro_utf16le", work_dir)
        assert sheet.read_bytes().startswith("Version 4".encode("utf-16-le"))
        result = await handle_edit_schematic(
            EditSchematicInput.model_validate(
                {
                    "path": str(sheet),
                    "expected_sha256": sha_of(sheet),
                    "ops": [
                        {"op": "set_component_value", "reference": "R1", "value": f"2{MICRO}"}
                    ],
                }
            ),
            state_no_sim,
        )
        data = result.structured_content
        assert data is not None and data["commit_state"] == "committed"
        written = sheet.read_bytes()
        assert not written.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
        text = written.decode("utf-16-le")
        assert text.startswith("Version 4\n")
        assert f"SYMATTR Value 2{MICRO}\n" in text
        assert data["sha256"] == sha_of(sheet)

    def test_ltspice_26_reads_a_utf8_sheet_as_cp1252(self, build: str):
        """Neither build reads a sheet as UTF-8. LTspice 26 decodes it as cp1252
        and writes what it saw in UTF-8, so a UTF-8 micro sign comes out as the
        two characters the value-suffix scan calls a mis-decoded micro sign."""
        if rec.generation(build) == "xvii":
            pytest.skip("XVII copies the sheet's bytes into the export unread")
        for sheet in ("micro_utf8", "micro_utf8_v41", "greek_mu_utf8"):
            sites = value_suffix_sites(rec.export_cards(build, f"export/{sheet}"))
            assert [site.misdecoded_micro for site in sites] == [True], sheet
        assert self.value(build, "micro_utf8") == "1Âµ"

    def test_ltspice_xvii_passes_a_utf8_sheets_bytes_through(self, build: str):
        if rec.generation(build) != "xvii":
            pytest.skip("LTspice 26 re-encodes what it read")
        data = rec.recorded(build, "export/micro_utf8.net").read_bytes()
        assert b"R1 a 0 1\xc2\xb5\r\n" in data

    @pytest.mark.parametrize("sheet", ["micro_cp1252", "micro_utf8"])
    async def test_verify_warns_of_a_micro_sign_the_exporting_build_misreads(
        self, build: str, sheet: str, state_no_sim, work_dir: Path
    ):
        """XVII copies a UTF-8 sheet's bytes into its export and decodes the
        export as cp1252, so the micro sign there runs as 1. verify_circuit
        warns of it from the export alone, with no XVII in the session; the
        cp1252 export, and anything LTspice 26 wrote, stay an observation."""
        from ltspice_mcp.tools.verify import VerifyCircuitInput, handle_verify_circuit

        deck = work_dir / f"{sheet}.net"
        deck.write_bytes(rec.recorded(build, f"export/{sheet}.net").read_bytes())
        result = await handle_verify_circuit(
            VerifyCircuitInput.model_validate({"path": str(deck), "checks": ["syntax"]}),
            state_no_sim,
        )
        data = result.structured_content
        assert data is not None
        findings = [
            f for f in data.get("findings", []) if f["rule_id"] == "value_suffix_micro_sign"
        ]
        if rec.generation(build) != "xvii":
            # LTspice 26 re-encodes what it read as cp1252: one micro sign
            # stays one, and a UTF-8 one becomes the two mis-decoded characters.
            assert [f["severity"] for f in findings] == (
                ["observation"] if sheet == "micro_cp1252" else []
            )
        elif sheet == "micro_utf8":
            (finding,) = findings
            assert finding["severity"] == "warning"
            assert finding["evidence"]["reader"] == UNNAMED_EXPORT_WRITER
        else:
            assert [f["severity"] for f in findings] == ["observation"]

    def test_an_export_spells_a_values_u_as_a_micro_sign(self, build: str):
        """Both builds write a part's value 100u as 100µ in the netlist they
        export, whatever the sheet spells, so verify_circuit's export check
        reports those micro signs only to a reader that misreads them: an
        LTspice XVII reading LTspice 26's UTF-8 export, and not XVII's own
        cp1252 one."""
        from ltspice_mcp.tools.verify import _exported_value_suffix_findings

        sheet = (INPUTS / "benchmark/nmos_mirror_drawn.asc").read_text(encoding="utf-8")
        assert "SYMATTR Value 100u\n" in sheet
        sites = value_suffix_sites(rec.export_cards(build, "benchmark/nmos_mirror_drawn"))
        assert [(site.token, site.micro) for site in sites] == [(f"100{MICRO}", True)]
        net = rec.recorded(build, "benchmark/nmos_mirror_drawn.net")
        assert _exported_value_suffix_findings(net, cp1252_reader=None) == []

        xvii = "C:\\Program Files\\LTC\\LTspiceXVII\\XVIIx64.exe"
        misread = _exported_value_suffix_findings(net, cp1252_reader=xvii)
        if rec.generation(build) == "xvii":
            assert misread == []
        else:
            assert [(f["severity"], f["evidence"]["reader"]) for f in misread] == [
                ("warning", xvii)
            ]

    def test_a_comment_keeps_its_line_breaks_as_text_and_a_directive_splits(self, build: str):
        """A sheet holds a line break in a TEXT as the two characters ``\\n``.
        Exported, a comment of two lines stays one line with them kept, and a
        directive of two lines becomes two cards: LTspice writes the literal
        ``\\n``, not the server."""
        sheet = (INPUTS / "export/multiline_text.asc").read_text(encoding="utf-8")
        assert "TEXT 0 300 Left 2 ;first line\\nsecond line\n" in sheet
        exported = rec.export_text(build, "export/multiline_text").splitlines()
        assert "* first line\\nsecond line" in exported
        assert exported.index(".param second=2") == exported.index(".param first=1") + 1

    def test_the_setting_that_asks_for_u_writes_u(self, build: str):
        assert self.value(build, "micro_cp1252_as_u") == "1u"

    async def test_an_edit_writes_a_micro_sign_the_way_both_builds_read_a_sheet(
        self, build: str, state_no_sim, work_dir: Path
    ):
        """A micro sign stored as the one cp1252 byte is exported as a micro
        sign by both builds; stored as UTF-8 it is not, by either. So an edit
        that puts the first non-ASCII character into a sheet writes cp1252."""
        import hashlib
        import shutil

        from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic

        assert self.value(build, "micro_cp1252") == f"1{MICRO}"
        assert b"1\xc2\xb5" in (INPUTS / "export/micro_utf8.asc").read_bytes()
        assert self.value(build, "micro_utf8") != f"1{MICRO}" or rec.generation(build) == "xvii"

        sheet = work_dir / "directives.asc"
        shutil.copyfile(INPUTS / "export/directives.asc", sheet)
        shutil.copyfile(INPUTS / "export/res.asy", work_dir / "res.asy")
        assert sheet.read_bytes().isascii()
        result = await handle_edit_schematic(
            EditSchematicInput.model_validate(
                {
                    "path": str(sheet),
                    "expected_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(),
                    "ops": [
                        {"op": "set_component_value", "reference": "R1", "value": f"2{MICRO}"}
                    ],
                }
            ),
            state_no_sim,
        )
        data = result.structured_content
        assert data is not None
        assert data["outcome"] == "complete", data
        written = sheet.read_bytes()
        assert b"SYMATTR Value 2\xb5\n" in written
        assert b"\xc2\xb5" not in written
        # The token the reply hands back is the digest of those bytes.
        assert data["sha256"] == hashlib.sha256(written).hexdigest()


@pytest.mark.parametrize("build", rec.BUILDS)
class TestExportedNames:
    """How an instance is named on its card."""

    #: ``export/instance_names``'s instances as the sheet names them, the way
    #: a netlist written by hand would.
    WRITTEN = (
        "* the sheet's instances as named\n"
        "R1 NC_01 NC_02 1k\nRLoad NC_03 NC_04 2k\nr3 NC_05 NC_06 3k\n"
        "XU1 NC_07 NC_08 NC_09 NC_10 cell4\n"
        "X2 NC_11 NC_12 NC_13 NC_14 cell4\n"
        "x3 NC_15 NC_16 NC_17 NC_18 cell4\n.end\n"
    )

    @pytest.mark.parametrize("sheet", ["instance_names", "block_symbol"])
    def test_every_spelling_of_a_name_is_one_reference_to_the_comparison(
        self, build: str, sheet: str
    ):
        """LTspice 26 writes ``X§U1`` where XVII writes ``XU1``; both builds
        write ``R§Load``. The netlist comparison reads each as one name."""
        cards = rec.export_instances(build, f"export/{sheet}")
        resistors = ["r1", "r3", "rload"] if sheet == "instance_names" else []
        assert sorted(cards) == [*resistors, "xu1", "xx2", "xx3"]

    @pytest.mark.parametrize("sheet", ["instance_names", "block_symbol"])
    def test_a_subcircuit_symbol_always_gets_its_letter_and_a_resistor_only_when_it_lacks_it(
        self, build: str, sheet: str
    ):
        """A resistor named ``Load`` becomes ``R§Load`` and one named ``r3``
        stays ``r3``. A subcircuit symbol gets an ``X`` in front whatever it is
        called, ``X2`` included, on a library-style symbol and on a block
        symbol alike. LTspice 26 puts the marker after that ``X``; XVII does
        not."""
        references = [
            card.name
            for card in rec.export_cards(build, f"export/{sheet}")
            if card.kind == "instance"
        ]
        if sheet == "instance_names":
            assert references[:3] == ["R1", "R§Load", "r3"]
            references = references[3:]
        if rec.generation(build) == "xvii":
            assert references == ["XU1", "XX2", "Xx3"]
        else:
            assert references == ["X§U1", "X§X2", "X§x3"]

    def test_a_run_reads_a_current_by_the_name_on_the_sheet(self, build: str, tmp_path: Path):
        """The card is ``R§Load`` on both builds, but the run's raw names its
        current ``I(Load)``, as the sheet names the part. ``Load`` is 2k, so its
        current is half of R1's and the two cannot be mistaken."""
        references = [
            card.name
            for card in rec.export_cards(build, "export/load_name_op")
            if card.kind == "instance"
        ]
        assert references == ["V1", "R1", "R§Load"]
        currents = {
            name: value
            for name, value in rec.operating_point(build, "export/load_name_op", tmp_path).items()
            if name.startswith("i(")
        }
        assert currents == pytest.approx({"i(v1)": -1.5e-3, "i(r1)": 1e-3, "i(load)": 0.5e-3})

    def test_an_instance_named_as_written_matches_its_export(self, build: str):
        """A netlist naming the sheet's instances as the sheet does (``X2``,
        ``x3``, ``RLoad``) is the export's circuit: the ``X`` LTspice puts in
        front of a subcircuit instance pairs as a rename, not as one removed
        part and one added."""
        export = rec.export_text(build, "export/instance_names")
        result = compare_graphs(self.WRITTEN, export, reader=LTSPICE_READER)
        assert (result.added, result.removed) == ([], [])
        # Each is reported as its deck writes it, LTspice 26's marker included.
        marker = "X" if rec.generation(build) == "xvii" else "X§"
        assert [(r.reference_ref, r.candidate_ref) for r in result.renamed] == [
            ("X2", f"{marker}X2"),
            ("x3", f"{marker}x3"),
        ]
        assert result.equivalent

    def test_an_instance_named_as_written_is_a_rename_to_the_structural_diff(self, build: str):
        """The structural diff pairs the same names the equivalence mode does,
        lists them as renamed, and counts no difference for them."""
        from ltspice_mcp.tools.verify import compare_structural

        comparison, _, failure, warnings = compare_structural(
            self.WRITTEN, rec.export_text(build, "export/instance_names")
        )
        assert (failure, warnings) == (None, [])
        assert comparison is not None
        assert (comparison["components_added"], comparison["components_removed"]) == ([], [])
        marker = "X" if rec.generation(build) == "xvii" else "X§"
        assert comparison["components_renamed"] == [
            {"before": "X2", "after": f"{marker}X2"},
            {"before": "x3", "after": f"{marker}x3"},
        ]
        assert comparison["components_changed"] == []
        assert comparison["equivalent"] is True

    def test_a_block_symbol_with_no_sheet_of_its_own_opens_as_ltspice_reads_it(
        self, build: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """LTspice netlists the block as a call to a subcircuit of the symbol's
        name, whatever defines it. spicelib's loader wants the block's own sheet
        and stops when there is none (``docs/spicelib_bugs.md``, Bug 22); the
        server's opens the sheet with each instance's subcircuit unresolved."""
        assert rec.entry(build, "export/block_symbol")["exit_code"] == 0
        sheet = rec.stage_sheet(build, "export/block_symbol", tmp_path)
        # spicelib's own editor still refuses it: drop the workaround once it opens.
        with pytest.raises(FileNotFoundError, match=r"probe4\.asc not found"):
            AscEditor(str(sheet))
        searched: list[Path] = []
        find_block_sheet = symbol_library.find_block_sheet

        def search(symbol: Path, sheet_folder: Path | None) -> Path | None:
            searched.append(symbol)
            return find_block_sheet(symbol, sheet_folder)

        monkeypatch.setattr(symbol_library, "find_block_sheet", search)
        editor = _editor(sheet)
        assert sorted(editor.get_components()) == ["U1", "X2", "x3"]
        # Its symbol gives Prefix X, for which LTspice reads no sheet.
        assert searched == []
        # A block that gives none is looked for beside its symbol and beside
        # the sheet (block-sheet-search), once for the three parts placing it.
        symbol = sheet.parent / "probe4.asy"
        symbol.write_text(
            "".join(line for line in symbol.read_text().splitlines(True) if "Prefix" not in line)
        )
        _editor(sheet)
        assert searched == [symbol]

    async def test_a_sheet_with_a_block_symbol_of_no_sheet_can_be_edited(
        self, build: str, state_no_sim, work_dir: Path
    ):
        sheet = rec.stage_sheet(build, "export/block_symbol", work_dir)
        data = await apply_ops(
            state_no_sim,
            sheet,
            [
                {"op": "move_component", "reference": "U1", "x": 96, "y": 640},
                {"op": "add_directive", "instruction": ".op", "x": 96, "y": 800},
            ],
        )
        assert data["outcome"] == "complete", data
        written = sheet.read_text(encoding="utf-8")
        assert "SYMBOL probe4 96 640 R0" in written
        assert written.count("SYMBOL probe4 ") == 3
        assert "!.op" in written

    def test_an_instances_own_prefix_gives_its_element_letter(self, build: str):
        """A part's own Prefix replaces its symbol's on the card: an X turns a
        resistor or a MOSFET into a subcircuit call, a C turns a resistor into a
        capacitor and an R a block symbol into a resistor of its first two
        pins. A lower-case x is X, and where the line stands among the part's
        attributes does not matter. The name is written as for a symbol of that
        prefix."""
        references = [
            card.name
            for card in rec.export_cards(build, "export/instance_prefix")
            if card.kind == "instance"
        ]
        x = "X" if rec.generation(build) == "xvii" else "X§"
        assert references == [
            "R1",
            f"{x}R2",
            f"{x}Load",
            f"{x}X4",
            f"{x}R5",
            "C§R6",
            f"{x}R7",
            f"{x}M1",
            "R§U1",
        ]
        (u1,) = [c for c in rec.export_cards(build, "export/instance_prefix") if c.name == "R§U1"]
        assert u1.body.split()[1:] == ["NC_19", "NC_20", "5k"]

    @pytest.mark.parametrize("sheet", ["instance_names", "instance_prefix"])
    def test_the_editor_names_each_parts_element_class(
        self, build: str, sheet: str, tmp_path: Path
    ):
        sheet_path = rec.stage_sheet(build, f"export/{sheet}", tmp_path)
        editor = _editor(sheet_path)
        cards = rec.export_instances(build, f"export/{sheet}")
        for reference in editor.get_components():
            letter = element_class(editor, reference)
            matches = [
                name
                for name in cards
                if name in (reference.casefold(), letter.casefold() + reference.casefold())
            ]
            assert len(matches) == 1, reference
            assert matches[0][0] == letter.casefold()


@pytest.mark.parametrize("build", rec.BUILDS)
class TestExportedAttributes:
    """Where a symbol's attributes land on its card, read back through the
    instance view the validators and the structural diff use."""

    def cards(self, build: str):
        return rec.export_instances(build, "export/attributes")

    def test_subcircuit_parameters_follow_the_subcircuit_name(self, build: str):
        cards = self.cards(build)
        assert (cards["xx1"].model, cards["xx1"].params) == ("sub1", {"gain": "2"})
        # Value, Value2, SpiceLine, SpiceLine2, in that order.
        assert (cards["xx2"].model, cards["xx2"].params) == (
            "sub2",
            {"extra": "1", "a": "1", "b": "2"},
        )

    def test_a_params_marker_is_exported_as_written_and_read_as_a_marker(self, build: str):
        card = self.cards(build)["xx4"]
        assert (card.model, card.params) == ("sub4", {"r": "2k"})
        assert "sub4 params: r=2k" in rec.export_text(build, "export/attributes")

    def test_a_trailing_number_is_a_device_area_not_a_model(self, build: str):
        cards = self.cards(build)
        assert (cards["q1"].model, cards["q1"].value) == ("2N2222", "2")
        assert (cards["q2"].model, cards["q2"].params) == ("2N2222", {"area": "2"})
        assert (cards["d1"].model, cards["d1"].value) == ("1N4148", "3")

    def test_instance_parameters_follow_the_model_or_value(self, build: str):
        cards = self.cards(build)
        assert (cards["m1"].model, cards["m1"].params) == ("NMOS", {"l": "1u", "w": "10u"})
        assert (cards["r1"].value, cards["r1"].params) == ("1k", {"tol": "1", "pwr": "0.1"})

    def test_a_parts_parameter_attributes_are_the_parameters_on_its_line(self, build: str):
        """``sheet.PARAMETER_ATTRIBUTES``, read off the sheet in their order, give
        every ``key=value`` LTspice wrote on the part's line, and in that order:
        what the sheet's ``duplicate_parameter`` rule counts copies across."""
        from ltspice_mcp.lib.sheet import read_sheet_text
        from ltspice_mcp.lib.spice_lex import key_value_tokens

        sheet_path = INPUTS / "export" / "attributes.asc"
        sheet = read_sheet_text(
            read_spice_text_with_encoding(sheet_path)[0],
            SymbolResolver(local_dir=sheet_path.parent),
        )
        cards = self.cards(build)
        for part in sheet.parts:
            given = [
                (tok.key, tok.value)
                for _attribute, text in part.parameters
                for tok in key_value_tokens(text)
            ]
            line = next(
                cards[name]
                for name in (canon_ref(part.reference), "x" + canon_ref(part.reference))
                if name in cards
            )
            assert given == line.param_pairs(), part.reference


@pytest.mark.parametrize("build", rec.BUILDS)
def test_sheet_directives_reach_the_netlist_as_the_cards_staging_reads(build: str):
    """Directive text is exported verbatim, a two-line directive as two cards
    and a sheet comment as a comment."""
    cards = rec.export_cards(build, "export/directives")
    assert exported_bodies(build, "export/directives") == [
        "R1 a 0 {rval}",
        ".include models.lib",
        ".lib mylib.lib",
        ".lib corners.lib tt",
        ".param rval=1k",
        ".tran 1m",
        ".model sw1 SW(Ron=1)",
        ".options reltol=1e-4",
        ".meas tran vmax MAX V(a)",
        ".backanno",
        ".end",
    ]
    assert "* a comment on the sheet" in rec.export_text(build, "export/directives")
    references = scan_include_references(
        cards, rec.recorded(build, "export/directives.net"), family="ltspice"
    )
    # LTspice reads the rest of a .lib line as one path (deck/lib_section).
    assert [(ref.raw_path, ref.section) for ref in references] == [
        ("models.lib", None),
        ("mylib.lib", None),
        ("corners.lib tt", None),
    ]


# ---------------------------------------------------------------------------
# A hierarchical block: its symbol and its own sheet beside the top sheet
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_block_symbol_is_a_hierarchy_only_without_a_prefix(build: str):
    """Both builds export the block whose symbol carries no attribute from the
    sheet of its name beside it, as a .subckt, and run it. The same block with
    SYMATTR Prefix X is a call to the subcircuit its Value names, here none:
    no .subckt is exported and the run stops on the undefined call."""
    plain = rec.export_text(build, "export/hier_plain_top")
    assert ".subckt hier_plain IN OUT" in plain and ".ends hier_plain" in plain
    assert rec.export_instances(build, "export/hier_plain_top")["xx1"].model == "hier_plain"
    assert ".subckt" not in rec.export_text(build, "export/hier_top")
    assert ".subckt hier_plain" in rec.export_text(build, "export/hier_plain_top_run")


def test_a_runs_staged_copy_carries_the_blocks_own_sheet(tmp_path: Path):
    """A run exports a copy of the sheet staged in the store, so the copy
    needs the block's sheet beside its symbol, as LTspice reads it above. A
    sheet with no symbol of its name is no block's and is left, and the top
    sheet's own copy is the one given, even beside a symbol of its name."""
    project = tmp_path / "project"
    project.mkdir()
    for name in ("hier_plain_top.asc", "hier_plain.asc", "hier_plain.asy", "hier_amp.asc"):
        (project / name).write_bytes((INPUTS / "export" / name).read_bytes())
    (project / "hier_plain_top.asy").write_bytes((INPUTS / "export/hier_plain.asy").read_bytes())

    staged, note = stage_sheet(project / "hier_plain_top.asc", tmp_path / "staged", b"edited")

    assert note is None
    assert sorted(path.name for path in staged.parent.iterdir()) == [
        "hier_plain.asc",
        "hier_plain.asy",
        "hier_plain_top.asc",
        "hier_plain_top.asy",
    ]
    assert staged.read_bytes() == b"edited"


@pytest.mark.parametrize(
    ("case_id", "inside"),
    [("export/hier_plain_top", ["R1", "R2"]), ("export/hier_top", None)],
)
def test_the_editor_opens_a_blocks_sheet_where_ltspice_reads_it(
    case_id: str, inside: list[str] | None, tmp_path: Path
):
    """The block whose symbol gives no Prefix is read from its own sheet, and
    the one whose symbol gives Prefix X is not, though its sheet is beside it,
    as both builds export them."""
    editor = _editor(rec.stage_sheet("ltspice26", case_id, tmp_path))
    block = editor.get_subcircuit("X1")
    assert (None if block is None else sorted(block.get_components())) == inside


#: A sheet that cannot be opened, for want of a symbol no library holds: read
#: as a block's own sheet, it would make the sheet placing the block refuse.
_UNOPENABLE_SHEET = (
    "Version 4\nSHEET 1 880 680\nSYMBOL not_in_any_library 0 0 R0\nSYMATTR InstName X9\n"
)


@pytest.mark.parametrize("own_sheet", ["beside its symbol", "gone"])
@pytest.mark.parametrize("cwd", ["empty", "holding a sheet of the block's name"])
async def test_a_blocks_sheet_is_found_alike_whatever_the_working_directory(
    own_sheet: str,
    cwd: str,
    state_no_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """The block is read from its own sheet beside its symbol, as both builds
    export it, and with none there it is left unresolved (Bug 22), whatever
    folder the server runs in. spicelib's own search walked the server's
    working directory for a missing sheet, so there a sheet of the block's
    name was read as the block's, and one that could not be opened refused
    the sheet placing it. ``inspect`` and ``verify_circuit`` read the sheet
    placing the block alike."""
    sheet = rec.stage_sheet("ltspice26", "export/hier_plain_top", work_dir / "sheet")
    if own_sheet == "gone":
        (sheet.parent / "hier_plain.asc").unlink()
    elsewhere = work_dir / "elsewhere"
    elsewhere.mkdir()
    if cwd != "empty":
        (elsewhere / "hier_plain.asc").write_text(_UNOPENABLE_SHEET, encoding="utf-8")
        (elsewhere / "blocks").mkdir()
        (elsewhere / "blocks" / "hier_plain.asc").write_text(_UNOPENABLE_SHEET, encoding="utf-8")
    monkeypatch.chdir(elsewhere)

    block = _editor(sheet).get_subcircuit("X1")
    inside = ["R1", "R2"] if own_sheet == "beside its symbol" else None
    assert (None if block is None else sorted(block.get_components())) == inside
    data = await apply_ops(
        state_no_sim,
        sheet.relative_to(work_dir).as_posix(),
        [{"op": "add_directive", "instruction": ".op", "x": 96, "y": 800}],
    )
    assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
    components = await inspect_one(state_no_sim, {"kind": "components", "path": str(sheet)})
    assert "X1" in {row["reference"] for row in components["components"]}
    checked = await run_verify_circuit(state_no_sim, path=str(sheet), checks=["symbols"])
    assert checked["rules_run"]["unresolved_symbol"] == 0, checked


# ---------------------------------------------------------------------------
# Where a block's own sheet is found when it is not beside its symbol
# ---------------------------------------------------------------------------

#: The sheet each build took as blk's in each case, by its place beside the
#: sheet exported, or None where both builds' exports failed for want of one.
#: The symbol search path is the case's lib folder. In the nested cases blk is
#: placed by outer's own sheet, which is in lib.
BLOCK_SHEETS = {
    "blocks/sheet_beside_placer": "blk.asc",
    "blocks/sheet_beside_symbol_in_search_path": "lib/blk.asc",
    "blocks/sheet_beside_placer_and_symbol": "lib/blk.asc",
    "blocks/sheet_in_search_path": None,
    "blocks/sheet_under_search_path": None,
    "blocks/no_sheet": None,
    "blocks/nested_sheet_beside_its_placer": None,
    "blocks/nested_sheet_beside_its_symbol": "blk.asc",
    "blocks/nested_sheet_beside_both": "blk.asc",
}
#: R1's value in each copy of the block's sheet, which says which one a build read.
BLOCK_SHEET_R1 = {"blk.asc": "3k", "lib/blk.asc": "1k", "lib/sub/blk.asc": "2k"}
#: A symbol in a folder under the symbol search path: neither build finds it,
#: and the server, which also reads a configured folder as a copy of a build's
#: library, searched through every folder of one, does.
FOUND_UNDER_A_CONFIGURED_FOLDER_BY_THE_SERVER_ONLY = "blocks/symbol_under_search_path"


def test_every_block_sheet_case_is_listed():
    assert sorted([*BLOCK_SHEETS, FOUND_UNDER_A_CONFIGURED_FOLDER_BY_THE_SERVER_ONLY]) == sorted(
        rec.cases_of("block-sheet-search")
    )


def _blk(editor: AscEditor, case_id: str) -> AscEditor | None:
    """blk as the editor reads it: placed on the sheet, or on outer's sheet."""
    block = editor.get_subcircuit("X1")
    if block is not None and case_id.startswith("blocks/nested_"):
        block = block.get_subcircuit("X1")
    return block


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(sorted(BLOCK_SHEETS))))
def test_each_build_takes_the_block_sheet_the_table_says(build: str, case_id: str):
    """Beside the block's symbol, else beside the sheet exported; a sheet
    anywhere else in the search path, under it, or beside a block's sheet
    that places the block, is not found. LTspice 26 then writes no netlist,
    and XVII one that says so."""
    taken = BLOCK_SHEETS[case_id]
    entry = rec.entry(build, case_id)
    if taken is None:
        assert entry["exit_code"] != 0
        if rec.has(build, f"{case_id}.net"):
            assert "Couldn't find schematic for symbol: blk" in rec.export_text(build, case_id)
        return
    assert entry["exit_code"] == 0
    assert f"R1 IN OUT {BLOCK_SHEET_R1[taken]}" in rec.export_text(build, case_id).splitlines()


@pytest.mark.parametrize("case_id", sorted(BLOCK_SHEETS))
def test_the_server_reads_the_block_sheet_ltspice_takes(case_id: str, tmp_path: Path):
    """The session's library with the case's lib folder configured, as the
    builds had it in their symbol search path, finds the sheet both builds
    took, and the editor reads blk from it; where neither found one, blk is
    left unresolved. A block's sheet in lib finds the resistor and blk's
    symbol beside the sheet exported, as both builds found blk's."""
    sheet = rec.stage_sheet(rec.BUILDS[0], case_id, tmp_path)
    resolver = SymbolLibrary([sheet.parent / "lib"]).for_sheet(sheet)
    taken = BLOCK_SHEETS[case_id]
    expected = None if taken is None else sheet.parent / taken
    if case_id.startswith("blocks/nested_"):
        outer = resolver.for_sheet(sheet.parent / "lib" / "outer.asc")
        assert resolver.block_sheet("outer") == sheet.parent / "lib" / "outer.asc"
        assert outer.block_sheet("blk") == expected
    else:
        assert resolver.block_sheet("blk") == expected
    editor = make_editor(sheet, resolver)
    assert isinstance(editor, AscEditor)
    block = _blk(editor, case_id)
    if taken is None:
        assert block is None
    else:
        assert block is not None
        assert block.get_component_value("R1") == BLOCK_SHEET_R1[taken]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_symbol_under_a_configured_folder_is_found_by_the_server_only(
    build: str, tmp_path: Path
):
    """Neither build finds a symbol in a folder under its symbol search path:
    LTspice 26 exports nothing and XVII stops on a box naming the symbol. The
    server reads a configured folder as it reads a build's own library, where
    both builds find a bare name in any folder (``symbol-in-library-folder``),
    because a configured folder may hold a copy of one."""
    case_id = FOUND_UNDER_A_CONFIGURED_FOLDER_BY_THE_SERVER_ONLY
    entry = rec.entry(build, case_id)
    assert not entry["outputs"]
    if rec.generation(build) == "xvii":
        assert "Couldn't find symbol(s):\n   blk" in entry["dialog"]
    else:
        assert entry["exit_code"] != 0
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    resolver = SymbolLibrary([sheet.parent / "lib"]).for_sheet(sheet)
    assert resolver.resolve("blk") == sheet.parent / "lib" / "sub" / "blk.asy"


def test_a_staged_copy_carries_a_block_sheet_beside_the_sheet_exported(tmp_path: Path):
    """A run exports a copy of the sheet staged away from its folder, so the
    block's sheet LTspice reads beside the sheet exported, its symbol in a
    library, goes with the copy (``blocks/sheet_beside_placer``)."""
    sheet = rec.stage_sheet(rec.BUILDS[0], "blocks/sheet_beside_placer", tmp_path / "project")
    staged, note = stage_sheet(sheet, tmp_path / "staged")
    assert note is None
    assert (staged.parent / "blk.asc").read_bytes() == (sheet.parent / "blk.asc").read_bytes()


def test_staging_copies_a_sheet_named_for_any_part_where_the_editor_reads_one_only_for_a_block(
    tmp_path: Path,
):
    """Staging reads no symbol, so beside the sheet exported it copies a sheet
    named for every part the sheets place, which costs only a copy where the
    part is no block. The editor reads a sheet for a block alone: ``res`` is a
    cell, so ``res.asc`` beside the sheet is no sheet of its."""
    sheet = rec.stage_sheet(rec.BUILDS[0], "blocks/sheet_beside_placer", tmp_path / "project")
    (sheet.parent / "res.asc").write_bytes((sheet.parent / "blk.asc").read_bytes())
    staged, _note = stage_sheet(sheet, tmp_path / "staged")
    assert (staged.parent / "res.asc").is_file()
    resolver = SymbolLibrary([sheet.parent / "lib"]).for_sheet(sheet)
    editor = make_editor(sheet, resolver)
    assert isinstance(editor, AscEditor)
    assert editor.get_component_value("R3") == "10k"
    assert "_SUBCKT" not in editor.get_component("R3").attributes


# ---------------------------------------------------------------------------
# A backslash in a TEXT record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_text_is_exported_as_the_server_reads_and_writes_it(build: str):
    """Both builds export a directive in the lines ``decode_text_lines``
    reads from its record, ``\\\\`` one backslash and ``\\n`` a line break even
    inside ``C:\\new``, and a comment on one line, escaped again as the server
    writes a record: its line breaks as ``\\n`` and its backslashes doubled."""
    exported = rec.export_text(build, "export/text_backslash").splitlines()
    texts = parse_asc((INPUTS / "export/text_backslash.asc").read_bytes()).texts
    assert len(texts) == 8
    for text in texts:
        lines = decode_text_lines(text.body)
        if text.is_directive:
            at = exported.index(lines[0])
            assert exported[at : at + len(lines)] == lines, text.body
        else:
            assert f"* {_text_record_body(chr(10).join(lines))}" in exported, text.body


async def test_an_edit_writes_a_text_that_reads_as_it_was_given(
    state_no_sim: SessionState, work_dir: Path
):
    """A Windows path in a directive and in a comment, written by
    ``edit_schematic``, holds its backslashes doubled, so both builds read it
    as one line with the path whole. Named as it reads, it is replaced, and
    its reply's ``was`` and ``now`` are the texts as they read."""
    sheet = rec.stage_sheet(rec.BUILDS[0], "export/text_backslash", work_dir / "sheet")
    relative = sheet.relative_to(work_dir).as_posix()
    directive = ".param p5=5 ; C:\\new\\temp"
    comment = "C:\\new\\models\\nmos.lib"
    data = await apply_ops(
        state_no_sim,
        relative,
        [
            {"op": "add_directive", "instruction": directive, "x": 0, "y": 640},
            {"op": "add_directive", "kind": "comment", "instruction": comment, "x": 0, "y": 680},
        ],
    )
    assert data["commit_state"] == "committed", data
    written = {(t.x, t.y): t for t in parse_asc(sheet.read_bytes()).texts}
    assert written[(0, 640)].body == ".param p5=5 ; C:\\\\new\\\\temp"
    assert decode_text_lines(written[(0, 640)].body) == [directive]
    assert decode_text_lines(written[(0, 680)].body) == [comment]
    replaced = await apply_ops(
        state_no_sim,
        relative,
        [{"op": "replace_directive", "instruction": directive, "text": ".param p5=6"}],
    )
    assert replaced["commit_state"] == "committed", replaced
    (result,) = replaced["results"]
    assert (result["text"]["was"], result["text"]["now"]) == (directive, ".param p5=6")
    removed = await apply_ops(
        state_no_sim, relative, [{"op": "remove_directive", "instruction": comment}]
    )
    assert removed["commit_state"] == "committed", removed


async def test_an_edit_refuses_a_step_with_nothing_to_step(
    state_no_sim: SessionState, work_dir: Path
):
    """Both builds stop on ``.step param r`` with no values
    (``deck/step_param_bare``), so the editor does not write one, as it does
    not write any directive the checks before a run refuse."""
    sheet = rec.stage_sheet(rec.BUILDS[0], "export/text_backslash", work_dir / "sheet")
    before = sheet.read_bytes()
    data = await apply_ops(
        state_no_sim,
        sheet.relative_to(work_dir).as_posix(),
        [{"op": "add_directive", "instruction": ".step param r", "x": 0, "y": 640}],
    )
    assert data.get("commit_state") != "committed", data
    assert "LTspice refuses a .step of the parameter r with no values" in str(data)
    assert sheet.read_bytes() == before


# ---------------------------------------------------------------------------
# A part's Value holding spaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_value_is_exported_with_its_words_one_space_apart(build: str, tmp_path: Path):
    """Both builds write a Value's words onto the card one space apart: two
    spaces become one, and a space before the value goes. The server reads
    the value's words as they are, and the stand-in exporter the suite uses
    writes the same card tail as LTspice did."""
    values = {
        symbol.reference: symbol.attr("Value")
        for symbol in parse_asc((INPUTS / "export/value_spaces.asc").read_bytes()).symbols
    }
    assert values["R2"] == "1k  tc=0.002"
    assert values["R3"] == "2k"

    def tails(text: str) -> dict[str, str]:
        return {
            line.split()[0]: line.split(None, 3)[3]
            for line in text.splitlines()
            if line[:1] in ("R", "V")
        }

    exported = tails(rec.export_text(build, "export/value_spaces"))
    faked = tails(
        fake_netlister.netlist_text(rec.stage_sheet(build, "export/value_spaces", tmp_path))
    )
    for reference, value in values.items():
        assert value is not None
        assert exported[reference] == " ".join(value.split()), reference
        assert faked[reference] == exported[reference], reference


async def test_an_edit_of_a_sources_value_keeps_its_own_parameters_on_a_sheet(
    state_no_sim: SessionState, work_dir: Path
):
    """A source's Value is exported word for word, so V2's ``1 Rser=1`` is
    its value and its series resistance, which both builds read after any form
    of value (``deck/source_parameters``). An edit of the value keeps Rser
    where it is, one that gives Rser sets it there, and a PWL's scale keyword
    stays in the value it belongs to."""
    sheet = rec.stage_sheet(rec.BUILDS[0], "export/value_spaces", work_dir / "sheet")
    # Two parts the recorded sheet lacks: a current source that is a load, and
    # a voltage source with no Value and its series resistance in SpiceLine.
    sheet.write_text(
        sheet.read_text(encoding="utf-8")
        + "SYMBOL current 896 160 R0\nSYMATTR InstName I1\nSYMATTR Value 1m load\n"
        + "SYMBOL voltage 1056 160 R0\nSYMATTR InstName V3\nSYMATTR SpiceLine Rser=5\n",
        encoding="utf-8",
        newline="\n",
    )
    relative = sheet.relative_to(work_dir).as_posix()

    async def after(reference: str, value: str) -> tuple[str | None, str | None]:
        data = await apply_ops(
            state_no_sim,
            relative,
            [{"op": "set_component_value", "reference": reference, "value": value}],
        )
        assert data["commit_state"] == "committed", data
        (part,) = [s for s in parse_asc(sheet.read_bytes()).symbols if s.reference == reference]
        return part.attr("Value"), part.attr("SpiceLine")

    assert await after("V2", "2") == ("2 Rser=1", None)
    assert await after("V2", "3 Rser=2 AC 4") == ("3 Rser=2 AC 4", None)
    assert await after("V2", "5") == ("5 Rser=2 AC 4", None)
    assert await after("V1", "PWL TIME_SCALE_FACTOR=2 (0 1 1 1)") == (
        "PWL TIME_SCALE_FACTOR=2 (0 1 1 1)",
        None,
    )
    assert await after("I1", "2m") == ("2m load", None)
    # A part with no value and a parameter elsewhere: no empty Value is written,
    # and the parameter is set where the part gives it.
    assert await after("V3", "Rser=9") == (None, "Rser=9")
    assert await after("V3", "7") == ("7", "Rser=9")


async def test_an_edit_refuses_a_value_for_a_source_that_plays_a_file_on_a_sheet(
    state_no_sim: SessionState, work_dir: Path
):
    sheet = rec.stage_sheet(rec.BUILDS[0], "export/value_spaces", work_dir / "sheet")
    text = sheet.read_text(encoding="utf-8").replace(
        "SYMATTR Value 1 Rser=1", 'SYMATTR Value wavefile="level.wav"'
    )
    sheet.write_text(text, encoding="utf-8", newline="\n")
    before = sheet.read_bytes()
    data = await apply_ops(
        state_no_sim,
        sheet.relative_to(work_dir).as_posix(),
        [{"op": "set_component_value", "reference": "V2", "value": "5"}],
    )
    assert data.get("commit_state") != "committed", data
    assert "plays a .wav file" in str(data), data
    assert sheet.read_bytes() == before


# ---------------------------------------------------------------------------
# A WINDOW line short of its justification or size
# ---------------------------------------------------------------------------

SHORT_WINDOWS = {
    "export/window_no_size": "WINDOW 0 48 -16 Left",
    "export/window_no_justification": "WINDOW 0 48 -16",
    "export/window_short_symbol": "WINDOW 0 32 -32 Left",
}


class TestShortWindowLines:
    """Both builds export each sheet: a WINDOW line short of its justification
    or size is read past, on a sheet and in a symbol (``draw/window_short``
    shows where each build then draws the text)."""

    def test_every_case_is_listed(self):
        assert sorted(SHORT_WINDOWS) == sorted(rec.cases_of("window-short", kind="netlist"))

    @pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(sorted(SHORT_WINDOWS))))
    def test_each_build_exports_the_sheet(self, build: str, case_id: str):
        assert rec.entry(build, case_id)["exit_code"] == 0
        cards = rec.export_instances(build, case_id).values()
        assert [(card.ref, card.nodes, card.value) for card in cards] == [
            ("R1", ["NC_01", "NC_02"], "1k")
        ]

    @pytest.mark.parametrize("case_id", sorted(SHORT_WINDOWS))
    async def test_the_sheets_reading_reports_nothing_unread(
        self, case_id: str, state_no_sim: SessionState, work_dir: Path
    ):
        """The line holds nothing LTspice reads, so none of the readers that
        report a line left unread says so: the drawing, the listing and a
        net's trace (``Sheet.unread_notes``)."""
        sheet = rec.stage_sheet(rec.BUILDS[0], case_id, work_dir / "sheet")
        scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
        assert not [note for note in scene.diagnostics if "WINDOW" in note]
        listed = await inspect_one(state_no_sim, {"kind": "components", "path": str(sheet)})
        assert [row["reference"] for row in listed["components"]] == ["R1"]
        assert not [note for note in listed.get("warnings", []) if "WINDOW" in note]
        traced = await inspect_one(state_no_sim, {"kind": "net", "path": str(sheet), "at": "R1.1"})
        assert [pin["reference"] for pin in traced["pins"]] == ["R1"]
        assert not [note for note in traced.get("warnings", []) if "WINDOW" in note]

    @pytest.mark.parametrize("case_id", sorted(SHORT_WINDOWS))
    def test_the_editor_names_the_line_it_cannot_read(self, case_id: str, tmp_path: Path):
        """spicelib's readers stop on the line (``docs/spicelib_bugs.md``, Bug
        41), so the editor refuses the sheet, naming the line and the fix."""
        sheet = rec.stage_sheet(rec.BUILDS[0], case_id, tmp_path)
        with pytest.raises(NetlistError) as refused:
            make_editor(sheet, SymbolResolver(local_dir=sheet.parent))
        message = str(refused.value)
        assert repr(SHORT_WINDOWS[case_id]) in message
        assert "LTspice reads past such a line" in message
        # The line it offers instead reads whole, and is the short one completed.
        offered = re.search(r"such as '([^']*)'", message)
        assert offered is not None, message
        assert offered[1].startswith(SHORT_WINDOWS[case_id] + " ")
        assert read_window(offered[1]) is not None, offered[1]
        if case_id == "export/window_short_symbol":
            assert "window_short.asy, a file it loads: line 6 " in message
        else:
            assert ": line 4 " in message

    def test_a_symbols_short_window_lines_are_no_windows(self):
        symbol = read_symbol((INPUTS / "export/window_short.asy").read_text(encoding="utf-8"))
        assert symbol.windows == ()


# ---------------------------------------------------------------------------
# Z, O, U, T and W parts on a sheet
# ---------------------------------------------------------------------------

#: The parts of export/elements, each with its letter and its pins in SpiceOrder.
ELEMENT_PARTS = [
    ("Z1", "Z", ("D", "G", "S")),
    ("O1", "O", ("I1", "R1", "I2", "R2")),
    ("U1", "U", ("A", "B", "C")),
    ("T1", "T", ("I1", "R1", "I2", "R2")),
    ("W1", "W", ("P", "N")),
]


@pytest.mark.parametrize("build", rec.BUILDS)
def test_each_element_is_exported_with_a_node_for_each_pin_and_read_so(build: str):
    """Both builds write each part's pins as its nodes and then its Value: a
    T line's parameters and a W switch's controlling source and model. The
    server reads every node back, and each part's pins onto them."""
    cards = {
        reference: exported_card(build, "export/elements", reference)
        for reference, _letter, _pins in ELEMENT_PARTS
    }
    read = {reference: (card.nodes, card.model) for reference, card in cards.items()}
    assert read == {
        "Z1": (["NC_01", "NC_02", "NC_03"], "nmf"),
        "O1": (["NC_04", "NC_05", "NC_06", "NC_07"], "lossy"),
        "U1": (["NC_08", "NC_09", "NC_10"], "rcline"),
        "T1": (["NC_11", "NC_12", "NC_13", "NC_14"], None),
        "W1": (["NC_15", "NC_16"], "sw"),
    }
    assert cards["W1"].control == "Vsense"
    pins = exported_pin_nodes(rec.export_text(build, "export/elements"), ELEMENT_PARTS)
    assert len(pins) == sum(len(part_pins) for _ref, _letter, part_pins in ELEMENT_PARTS)


# ---------------------------------------------------------------------------
# Questions the code answered without a recording
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_text_line_spaced_irregularly_is_read(build: str):
    """``TEXT  32 176<tab>Left  2 !.tran 1m``: both builds export the
    ``.tran``, and the server's sheet reader reads the line's directive as
    they do. The schematic editor refuses the sheet, since spicelib's editor
    skips the line and a save would delete it (docs/spicelib_bugs.md, Bug 36),
    so a sheet both builds run cannot be edited here."""
    assert exported_bodies(build, "export/text_irregular_spacing")[1:3] == [
        ".tran 1m",
        ".param p=1",
    ]
    texts = parse_asc((INPUTS / "export/text_irregular_spacing.asc").read_bytes()).texts
    assert [(t.kind, t.body) for t in texts] == [("!", ".tran 1m"), ("!", ".param p=1")]
    with pytest.raises(NetlistError, match="is a TEXT record the schematic editor skips"):
        make_editor(INPUTS / "export/text_irregular_spacing.asc")


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_value_with_an_inner_space_and_a_spiceline_are_exported_as_written(
    build: str, tmp_path: Path
):
    """``Value 1 k`` is exported ``1 k``, and ``Value 1k`` with ``SpiceLine
    tol=5`` as ``1k tol=5``; the suite's stand-in exporter writes the same."""
    exported = {
        line.split()[0]: line.split(None, 3)[3]
        for line in rec.export_text(build, "export/value_inner_space").splitlines()
        if line.startswith("R")
    }
    assert exported == {"R1": "1 k", "R2": "1k tol=5"}
    faked = fake_netlister.netlist_text(
        rec.stage_sheet(build, "export/value_inner_space", tmp_path)
    )
    for reference, tail in exported.items():
        assert f"{reference} " in faked and faked.split(f"{reference} ", 1)[1].split("\n")[0]
        assert faked.split(f"{reference} ", 1)[1].split("\n")[0].endswith(tail), reference


#: A block's own sheet holds a .param, a .model and a .options. Both builds put
#: the .param and the .model inside the block's .subckt and leave the .options
#: out of the export altogether.
OPTIONS_ON_A_BLOCK_SHEET_DROPPED_BY_LTSPICE = ".options gmin=1e-13"


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_block_sheets_directives_go_inside_its_subcircuit(build: str):
    case_id = "export/hier_directives_top"
    cards = rec.export_cards(build, case_id)
    bodies = exported_bodies(build, case_id)
    start = bodies.index(".subckt hier_directives IN OUT")
    end = bodies.index(".ends hier_directives")
    assert bodies[start + 1 : end] == [
        "R1 IN OUT {rb}",
        "R2 OUT 0 1k",
        ".param rb=2k",
        ".model DX D(Is=1f)",
    ]
    assert OPTIONS_ON_A_BLOCK_SHEET_DROPPED_BY_LTSPICE.split("=")[0] not in "\n".join(bodies)
    scoped = {
        card.body: card.scope for card in cards if card.body.startswith((".param", ".model"))
    }
    assert set(scoped.values()) == {("hier_directives",)}, scoped


#: The A-device pins LTspice writes as node 0: pins 3, 4, 6, 8 have nothing
#: on them; pin 5 is on a ground flag.
A_DEVICE_PINS_LTSPICE_WRITES_AS_NODE_0 = frozenset({"a1.3", "a1.4", "a1.5", "a1.6", "a1.8"})


@pytest.mark.parametrize("build", rec.BUILDS)
def test_an_a_device_pin_on_nothing_is_exported_as_ground(build: str, tmp_path: Path):
    case_id = "export/adevice_open_pin"
    assert exported_bodies(build, case_id)[0] == "A1 a b 0 0 0 0 y 0 AND"
    exported = exported_groups(build, case_id)
    assert A_DEVICE_PINS_LTSPICE_WRITES_AS_NODE_0 in exported
    assert modelled_groups(rec.stage_sheet(build, case_id, tmp_path)) == exported


#: The recorded sheets with an A-device pin that nothing is on whose symbols
#: are all beside the sheet. ``tests/test_a_device_open_pins.py`` covers the
#: rest: the stock AND gate
#: (``test_the_stock_and_gate_groups_as_ltspice_exported_it``), the other
#: letters (``test_every_other_letter_groups_its_open_pins_as_ltspice_exported_them``
#: below, over the parts whose symbols were recorded) and the
#: block, whose pins are compared with its subcircuit body
#: (``test_the_open_pins_of_an_a_device_inside_a_block_are_the_subcircuits``).
A_DEVICE_OPEN = [
    case_id
    for case_id in rec.cases_of("a-device-open-pin") + rec.cases_of("a-device-open-pin-forms")
    if case_id
    not in {
        "export/adevice_open_pin_stock_and",
        "export/adevice_block_top",
        "export/open_pin_letters",
        "export/open_pin_controlled",
    }
]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(A_DEVICE_OPEN)))
def test_a_pin_with_nothing_on_it_is_on_the_node_ltspice_writes_for_it(
    build: str, case_id: str, tmp_path: Path
):
    """The partition and the signature both put each open pin on the node the
    export writes for it: node 0 for an A-device, a node of its own for any
    other part."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    exported = exported_groups(build, case_id)
    assert netlisted_groups(sheet) == exported
    assert modelled_groups(sheet) == exported


@pytest.mark.parametrize("case_id", ["export/open_pin_letters", "export/open_pin_controlled"])
@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_other_letter_groups_its_open_pins_as_ltspice_exported_them(
    build: str, case_id: str, tmp_path: Path
):
    """Each open pin of a D, Q, M, J, V, I, L, B, S, E, F, G or H is a node of
    its own in the export and in the signature. Q1's card and M1's each have a
    fourth node that their symbols draw no pin for, Q1's substrate on node 0
    and M1's body on a node of its own, so the comparison reads the three pins
    each draws and those two nodes alone are left out.

    The recordings hold no pins for the stock ``sw``, ``f`` and ``h``, so the
    staged copy leaves those parts out and the comparison reads the rest."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    blocks = re.split(r"(?m)^(?=SYMBOL )", sheet.read_text(encoding="utf-8"))
    kept = [
        block
        for block in blocks
        if not block.startswith("SYMBOL ") or (tmp_path / f"{block.split()[1]}.asy").exists()
    ]
    sheet.write_text("".join(kept), encoding="utf-8", newline="\n")
    unresolved = {"s1"} if case_id.endswith("letters") else {"f1", "h1"}
    assert len(blocks) - len(kept) == len(unresolved)
    drawn = netlisted_groups(sheet)
    exported = {
        group
        for group in exported_groups(build, case_id)
        if not {pin.split(".")[0] for pin in group} & unresolved
    }
    pins = set().union(*drawn)
    resolved = set(rec.export_instances(build, case_id)) - unresolved
    assert {pin.split(".")[0] for pin in pins} == resolved
    assert drawn == {group & pins for group in exported} - {frozenset()}
    left_out = {pin for group in exported for pin in group} - pins
    assert left_out == ({"q1.4", "m1.4"} if case_id.endswith("letters") else set())
    assert modelled_groups(sheet) == drawn


@pytest.mark.parametrize(
    ("case_id", "open_pins"),
    [
        ("export/adevice_open_pin", {"A1": ("A1.3", "A1.4", "A1.6", "A1.8")}),
        ("export/adevice_open_pin_three", {"A1": ("A1.2", "A1.3")}),
        ("export/adevice_open_pin_loose_wire", {"A1": ("A1.2", "A1.4", "A1.5", "A1.6", "A1.8")}),
        (
            "export/adevice_two_open",
            {
                "A1": ("A1.3", "A1.4", "A1.5", "A1.6", "A1.8"),
                "A2": ("A2.3", "A2.4", "A2.5", "A2.6", "A2.8"),
            },
        ),
        (
            "export/adevice_prefix_by_attribute",
            {"A1": ("A1.A", "A1.B"), "A2": ("A2.a", "A2.b", "A2.c", "A2.d")},
        ),
        ("export/adevice_prefix_lower_case", {"a1": ("a1.a", "a1.b", "a1.c", "a1.d")}),
        (
            "export/adevice_stacked_pins",
            {
                "A1": tuple(f"A1.{n}" for n in "12345678"),
                "A2": tuple(f"A2.{n}" for n in "12345678"),
            },
        ),
    ],
)
@pytest.mark.parametrize("build", rec.BUILDS)
def test_both_tools_name_the_a_device_pins_ltspice_writes_as_node_0(
    build: str, case_id: str, open_pins: dict[str, tuple[str, ...]], tmp_path: Path
):
    """Each A-device with open pins gets one finding that names them in
    SpiceOrder, and none of them is called floating: the export writes each
    as node 0, the node of a pin on ground."""
    exported = rec.export_instances(build, case_id)
    for reference, names in open_pins.items():
        card = exported_card(build, case_id, reference)
        assert card.nodes.count("0") >= len(names), (reference, card.nodes)
    assert set(exported) == {canon_ref(reference) for reference in open_pins}

    sheet = rec.stage_sheet(build, case_id, tmp_path)
    from_the_editor = sheet_findings(_editor(sheet))
    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    from_the_checker = findings(sheet_view(scene), ["floating_pin", "a_device_open_pins"])
    for found in (from_the_editor, from_the_checker):
        assert [one for one in found if one.rule == "floating_pin"] == []
        assert {
            one.refs[0]: one.facts["pins"] for one in found if one.rule == "a_device_open_pins"
        } == open_pins
        assert {one.facts["node"] for one in found if one.rule == "a_device_open_pins"} == {"0"}


#: Every recorded sheet on which a floating_pin or an a_device_open_pins
#: finding is given, on both builds.
OPEN_PIN_CASES = [
    "connectivity/pins_of_one_part_on_one_point",
    "connectivity/same_instance_bare",
    "connectivity/unconnected_pins",
    "connectivity/zero_length_wire",
    "draw/attribute_defaults",
    "draw/attribute_windows",
    "draw/part_text",
    "draw/part_text_font_40",
    "draw/suite_res_orientations",
    "draw/symbol_text",
    "draw/value2",
    "draw/value2_at_origin",
    "draw/window_short",
    "draw/windows_hidden_moved",
    "export/adevice_open_pin",
    "export/adevice_open_pin_loose_wire",
    "export/adevice_open_pin_three",
    "export/adevice_prefix_by_attribute",
    "export/adevice_prefix_lower_case",
    "export/adevice_stacked_pins",
    "export/adevice_two_open",
    "export/attributes",
    "export/block_symbol",
    "export/boilerplate",
    "export/elements",
    "export/instance_names",
    "export/instance_prefix",
    "export/open_pin_controlled",
    "export/open_pin_letters",
    "export/text_irregular_spacing",
    "export/value_inner_space",
    "export/value_spaces",
    "export/window_no_justification",
    "export/window_no_size",
    "export/window_short_symbol",
    "run_checks/ldo_open",
]


@pytest.mark.parametrize(("build", "case_id"), list(rec.per_build(OPEN_PIN_CASES)))
def test_a_finding_on_every_recorded_sheet_names_each_pin_as_part_dot_pin(
    build: str, case_id: str, tmp_path: Path
):
    """Every ``floating_pin`` and ``a_device_open_pins`` finding of the
    checker, and of the editor where it opens the sheet, names each pin as
    ``REF.PIN``, one per place, and each is a pin of a part the finding names
    at one of its places: a finding of one part spells a pin as a finding
    gathered beside a part with no usable symbol does."""
    sheet = rec.stage_sheet(build, case_id, tmp_path)
    view = sheet_view(build_scene(sheet, SymbolResolver(local_dir=sheet.parent)))
    at = {
        f"{part.name}.{name}" if name else part.name: (x, y)
        for part in view.parts
        for name, x, y in part.pins
    }
    by_tool = [findings(view)]
    # The editor refuses a sheet it cannot save unchanged, or with a part
    # whose symbol is not usable.
    with contextlib.suppress(NetlistError):
        by_tool.append(sheet_findings(_editor(sheet)))
    for found in by_tool:
        named = [one for one in found if one.rule in ("floating_pin", "a_device_open_pins")]
        assert named, case_id
        for one in named:
            spelled = (one.facts["pin"],) if "pin" in one.facts else one.facts["pins"]
            assert len(spelled) == len(one.points), one
            for pin, point in zip(spelled, one.points, strict=True):
                assert at.get(pin) == point, (pin, one)
                assert any(pin == ref or pin.startswith(f"{ref}.") for ref in one.refs), (pin, one)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_a_label_on_nothing_is_left_out_of_the_netlist_and_the_finding_says_so(
    build: str, tmp_path: Path
):
    """``export/label_on_nothing``: a label named loose on no wire and no pin.
    Both builds export the sheet as they export it without the label
    (``export/label_on_nothing_absent``), with no node loose; both readers of
    the sheet's findings say so."""
    case_id = "export/label_on_nothing"
    with_label = [card.body for card in rec.export_cards(build, case_id)]
    without = [card.body for card in rec.export_cards(build, f"{case_id}_absent")]
    assert with_label == without
    assert not any("loose" in body.lower() for body in with_label)

    sheet = rec.stage_sheet(build, case_id, tmp_path)
    scene = build_scene(sheet, SymbolResolver(local_dir=sheet.parent))
    said = {
        "edit": [f.detail for f in sheet_findings(_editor(sheet)) if f.rule == "dangling_label"],
        "verify": [f.detail for f in findings(sheet_view(scene), ["dangling_label"])],
    }
    for sentences in said.values():
        (sentence,) = sentences
        assert "'loose'" in sentence
        assert sentence.endswith("which LTspice leaves out of the netlist")


@pytest.mark.parametrize("build", rec.BUILDS)
@pytest.mark.parametrize("case_id", ["export/load_name_op", "export/instance_prefix"])
async def test_a_prefix_lists_the_parts_whose_exported_card_has_that_letter(
    build: str, case_id: str, state_no_sim: SessionState, work_dir: Path
):
    """``inspect``'s ``prefix`` on a sheet lists the same parts per element
    letter as the export LTspice wrote of it: ``Load`` on a resistor is an R
    (``R§Load``), a resistor with its own Prefix X is an X (``X§R2``) and a
    block with its own Prefix R is an R (``R§U1``)."""
    sheet = rec.stage_sheet(build, case_id, work_dir)
    exported = list(rec.export_instances(build, case_id))
    for letter in sorted({name[0] for name in exported}):
        data = await inspect_one(
            state_no_sim, {"kind": "components", "path": str(sheet), "prefix": letter}
        )
        listed = [row["reference"].casefold() for row in data.get("components", [])]
        assert "letter_unknown" not in data
        cards = sorted(
            name
            for reference in listed
            for name in exported
            if name[0] == letter and name in (reference, letter + reference)
        )
        assert cards == sorted(name for name in exported if name[0] == letter), letter
        assert len(listed) == len(cards), letter
