"""Which nets inside two subcircuit instances are one net.

``XA`` and ``X§A`` in one deck are two instances (``deck/section_sign_utf8``
records LTspice reading ``R§Load`` as its own part), so the nets inside each
are their own: flattening names an instance's inner nets by its reference as
written, folded (``netlist_graph.part_key``), the key pairing reads too. A deck
that has only ``X§A`` still pairs with one that has only ``XA``, by the name
without the sign, and its inner nets match.

The wiring verdict goes through every path that gives it: the graph
comparison for both readers, ``verify_circuit``'s equivalence mode (the
handler and the Python API) and ``edit_schematic``'s reference stage in that
mode. The ``structural_diff`` paths (``verify_circuit``'s mode, the export's
``diff_vs_prior`` and the reference stage in that mode) do not compare wiring
where parts do not pair, and say so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.device_names import naming_for
from ltspice_mcp.lib.hierarchy import SemanticProfile, load_hierarchy
from ltspice_mcp.lib.instance_targeting import select
from ltspice_mcp.lib.netlist_graph import (
    FlatNetlist,
    compare_graphs,
    flatten_graph,
    parse_netlist_graph,
)
from ltspice_mcp.lib.result_observations import subcircuit_nodes_not_saved
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import schematic_edit as se
from ltspice_mcp.tools import verify as vc
from tests._asc_ops import DIVIDER_OPS
from tests.conftest import LTSPICE_READER, SyncApi
from tests.test_edit_schematic import _build_blank
from tests.test_structural_diff_scopes import _exporter_writing
from tests.test_verify_circuit import _RES_ASC, _run, _with_ltspice, _write

_NGSPICE_READER = SemanticProfile.of(Producer("ngspice", None, None), "kiltpsa")
READERS = [
    pytest.param(LTSPICE_READER, id="ltspice"),
    pytest.param(_NGSPICE_READER, id="ngspice"),
]

_BLK = ".subckt BLK a b\nR1 a mid 1k\nR2 mid b 1k\n.ends BLK\n"

#: Two instances of one divider, the second named with LTspice's ``§``.
P = f"* two blocks\nV1 in 0 1\nXA in o1 BLK\nX§A in o2 BLK\nRL1 o1 0 1k\nRL2 o2 0 1k\n{_BLK}.op\n.end\n"

#: ``P`` drawn flat: each divider's middle net its own.
Q = (
    "* two blocks, flat\nV1 in 0 1\nR1 in m1 1k\nR2 m1 o1 1k\nR3 in m2 1k\nR4 m2 o2 1k\n"
    "RL1 o1 0 1k\nRL2 o2 0 1k\n.op\n.end\n"
)

#: ``Q`` with the two middle nets joined: another circuit.
Q2 = Q.replace("m1", "m").replace("m2", "m")

#: Inside ``XA`` and ``X§A``, the instances ``XB`` and ``X§B``.
NESTED = (
    "* nested blocks\nV1 in 0 1\nXA in o1 OUT\nX§A in o2 OUT\nRL1 o1 0 1k\nRL2 o2 0 1k\n"
    ".subckt OUT a b\nXB a m BLK\nX§B m b BLK\n.ends OUT\n"
    f"{_BLK}.op\n.end\n"
)


def _flat(text: str, reader: SemanticProfile) -> FlatNetlist:
    return flatten_graph(parse_netlist_graph(text, reader=reader))


def _nodes(flat: FlatNetlist) -> dict[str, tuple[str, ...]]:
    """Each leaf's nets, by its path as written."""
    return {c.written: c.nodes for c in flat.components}


# ---------------------------------------------------------------------------
# A: the flattening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reader", READERS)
def test_two_instances_a_section_sign_tells_apart_have_their_own_inner_nets(
    reader: SemanticProfile,
):
    nodes = _nodes(_flat(P, reader))
    # Each divider's middle net joins its own two resistors only.
    assert nodes["XA.R1"][1] == nodes["XA.R2"][0]
    assert nodes["X§A.R1"][1] == nodes["X§A.R2"][0]
    assert nodes["XA.R1"][1] != nodes["X§A.R1"][1]
    # The ports stay the caller's nets.
    assert nodes["XA.R1"][0] == nodes["X§A.R1"][0] == "in"
    assert (nodes["XA.R2"][1], nodes["X§A.R2"][1]) == ("o1", "o2")


# ---------------------------------------------------------------------------
# C: nested instances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reader", READERS)
def test_nested_instances_a_section_sign_tells_apart_have_their_own_inner_nets(
    reader: SemanticProfile,
):
    nodes = _nodes(_flat(NESTED, reader))
    outer = ("XA", "X§A")
    inner = ("XB", "X§B")
    middles = {f"{o}.{i}": nodes[f"{o}.{i}.R1"][1] for o in outer for i in inner}
    for path, mid in middles.items():
        assert nodes[f"{path}.R2"][0] == mid
    # Four dividers, four middle nets.
    assert len(set(middles.values())) == 4
    # And each outer instance's ``m``, between its two dividers, is its own.
    joins = {o: nodes[f"{o}.XB.R2"][1] for o in outer}
    assert joins == {o: nodes[f"{o}.X§B.R1"][0] for o in outer}
    assert joins["XA"] != joins["X§A"]
    assert not set(joins.values()) & set(middles.values())


# ---------------------------------------------------------------------------
# B: the wiring verdict, through every path that gives it
# ---------------------------------------------------------------------------

#: The flat deck, and whether ``P`` is wired as it is.
FLAT = [pytest.param(Q, True, id="separate_nets"), pytest.param(Q2, False, id="joined_nets")]


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize(("flat", "same_wiring"), FLAT)
def test_graph_comparison_wiring(flat: str, same_wiring: bool, reader: SemanticProfile):
    comparison = compare_graphs(P, flat, reader=reader)
    assert comparison.structurally_equivalent is same_wiring
    # The flat parts have other names, so the circuits are never one.
    assert comparison.equivalent is False


@pytest.mark.parametrize(("flat", "same_wiring"), FLAT)
async def test_equivalence_mode_wiring(
    state_no_sim: SessionState, work_dir: Path, flat: str, same_wiring: bool
):
    ref = _write(work_dir, "ref.cir", P)
    deck = _write(work_dir, "cand.cir", flat)
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["structurally_equivalent"] is same_wiring
    assert comparison["equivalent"] is False


@pytest.mark.parametrize(("flat", "same_wiring"), FLAT)
def test_python_api_equivalence_wiring(
    state_no_sim: SessionState, work_dir: Path, flat: str, same_wiring: bool
):
    ref = _write(work_dir, "ref.cir", P)
    deck = _write(work_dir, "cand.cir", flat)
    data = SyncApi(state_no_sim).verify_circuit(
        path=str(deck), compare={"reference": str(ref), "mode": "equivalence"}
    )
    assert data["comparison"]["structurally_equivalent"] is same_wiring


async def _reference_stage(asc_state, monkeypatch, flat: str, mode: str) -> dict[str, Any]:
    async def export(_copy, _state):
        return flat

    monkeypatch.setattr(se, "_export_asc_to_netlist", export)
    data = await _build_blank(
        asc_state, "blocks", DIVIDER_OPS, dry_run=True, compare={"reference": P, "mode": mode}
    )
    return data["verification"]


@pytest.mark.parametrize(("flat", "same_wiring"), FLAT)
async def test_edit_schematic_reference_stage_wiring(
    asc_state, monkeypatch, flat: str, same_wiring: bool
):
    verification = await _reference_stage(asc_state, monkeypatch, flat, "equivalence")
    assert verification["structurally_equivalent"] is same_wiring
    assert verification["equivalent"] is False


def _says_wiring_not_compared(delta: dict[str, Any]) -> None:
    """The delta names the two instances apart, and no wiring verdict."""
    assert delta["components_removed"][:2] == ["XA", "X§A"]
    assert "connections_changed" not in delta


@pytest.mark.parametrize("flat", [Q, Q2], ids=["separate_nets", "joined_nets"])
async def test_structural_diff_paths_say_wiring_is_not_compared(
    state_no_sim: SessionState,
    config,
    work_dir: Path,
    asc_symbols,
    asc_state,
    monkeypatch,
    flat: str,
):
    """Where no part pairs, a structural diff gives no wiring verdict: it
    names the parts each side has, the two instances apart, and claims no
    equivalence, on ``verify_circuit``, on the export's ``diff_vs_prior`` and
    on the reference stage."""
    ref = _write(work_dir, "ref.cir", P)
    deck = _write(work_dir, "cand.cir", flat)
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert data["comparison"]["equivalent"] is False
    _says_wiring_not_compared(data["comparison"])

    monkeypatch.setattr(vc, "_create_netlist", _exporter_writing([flat]))
    state = _with_ltspice(config)
    asc = _write(work_dir, "s.asc", _RES_ASC)
    _write(work_dir, "s.net", P)
    export = await _run(state, path=str(asc), checks=["export"], export_to="sidecar")
    _says_wiring_not_compared(export["export"]["diff_vs_prior"])

    verification = await _reference_stage(asc_state, monkeypatch, flat, "structural_diff")
    assert verification["equivalent"] is False
    _says_wiring_not_compared(verification["comparison"])


@pytest.mark.parametrize("flat", [Q, Q2], ids=["separate_nets", "joined_nets"])
def test_python_api_structural_diff_says_wiring_is_not_compared(
    state_no_sim: SessionState, work_dir: Path, flat: str
):
    ref = _write(work_dir, "ref.cir", P)
    deck = _write(work_dir, "cand.cir", flat)
    data = SyncApi(state_no_sim).verify_circuit(
        path=str(deck), compare={"reference": str(ref), "mode": "structural_diff"}
    )
    _says_wiring_not_compared(data["comparison"])


# ---------------------------------------------------------------------------
# D: an export against its copy without the sign
# ---------------------------------------------------------------------------

_ONE = "* one block\nV1 in 0 1\n{ref} in o BLK\nRL o 0 1k\n" + _BLK + ".op\n.end\n"


@pytest.mark.parametrize("reader", READERS)
def test_an_instance_with_the_sign_pairs_with_its_copy_without_it(reader: SemanticProfile):
    exported, copy = _ONE.format(ref="X§A"), _ONE.format(ref="XA")
    comparison = compare_graphs(exported, copy, reader=reader)
    assert comparison.equivalent, comparison
    assert comparison.structurally_equivalent
    assert not comparison.renamed
    assert not comparison.node_partition_mismatches


@pytest.mark.parametrize("reader", READERS)
@pytest.mark.parametrize("anchor", ["XA/mid", "X§A/mid"])
def test_an_anchor_inside_the_instance_names_the_paired_net_on_each_side(
    reader: SemanticProfile, anchor: str
):
    """An anchor on a net inside the instance names, on each side, the net of
    the instance it pairs with, whichever spelling it is written in."""
    exported, copy = _ONE.format(ref="X§A"), _ONE.format(ref="XA")
    comparison = compare_graphs(exported, copy, reader=reader, anchors=[anchor])
    assert not comparison.anchor_violations
    assert comparison.equivalent
    # And an anchor that names the net moved on one side is still caught.
    moved = copy.replace("R2 mid b 1k", "R2 a b 1k").replace("R1 a mid 1k", "R1 a b 1k")
    comparison = compare_graphs(exported, moved, reader=reader, anchors=[anchor])
    assert comparison.anchor_violations


@pytest.mark.parametrize("reader", READERS)
def test_an_anchor_inside_one_of_the_two_instances_names_that_one(reader: SemanticProfile):
    """In ``P`` against itself, ``XA/mid`` and ``X§A/mid`` are two nets, each
    on its corresponding position."""
    comparison = compare_graphs(P, P, reader=reader, anchors=["XA/mid", "X§A/mid"])
    assert not comparison.anchor_violations
    assert comparison.equivalent


async def test_an_instance_with_the_sign_pairs_with_its_copy_on_verify(
    state_no_sim: SessionState, work_dir: Path
):
    ref = _write(work_dir, "ref.cir", _ONE.format(ref="X§A"))
    deck = _write(work_dir, "cand.cir", _ONE.format(ref="XA"))
    comparison = (await _run(state_no_sim, path=str(deck), reference=str(ref)))["comparison"]
    assert comparison["equivalent"] is True
    data = await _run(
        state_no_sim, path=str(deck), reference=str(ref), compare_mode="structural_diff"
    )
    assert data["comparison"]["equivalent"] is True
    anchored = await _run(state_no_sim, path=str(deck), reference=str(ref), anchors=["XA/mid"])
    assert anchored["comparison"]["equivalent"] is True


# ---------------------------------------------------------------------------
# E: the other readers of an instance path
# ---------------------------------------------------------------------------


def test_the_runtime_hierarchy_keeps_the_two_instances_apart(tmp_path: Path):
    deck = _write(tmp_path, "blocks.cir", P)
    hierarchy = load_hierarchy(str(deck), [tmp_path], LTSPICE_READER)
    rows = {row.instance: row for row in hierarchy.instances}
    assert {("XA", "R1"), ("X§A", "R1")} <= rows.keys()
    a, b = rows[("XA", "R1")], rows[("X§A", "R1")]
    assert a.nodes[1].scope != b.nodes[1].scope
    # A target names one of them, never both.
    assert select(hierarchy, ("XA", "R1")) is a
    assert select(hierarchy, ("X§A", "R1")) is b


def test_the_unsaved_inner_nodes_observation_counts_the_two_instances():
    observation = subcircuit_nodes_not_saved(
        _flat(P, LTSPICE_READER),
        [("V(in)", None), ("V(o1)", None)],
        naming_for(Producer("ltspice", None, None)),
        saves=0,
        save_refused=False,
        circuit="blocks.cir",
    )
    assert observation is not None
    evidence = observation.get("evidence", {})
    assert evidence.get("instances") == 2
    assert evidence.get("inner_nets") == 2
