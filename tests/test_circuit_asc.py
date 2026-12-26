"""Integration tests for .asc schematic editing using fixture symbols.

The ops, the route planner, the symbol-geometry layer and the post-op validation
pass are the live implementation behind ``edit_schematic``; the tests drive them
through the tool (``tests/_asc_ops.py``), reading each op's facts off the
runner's entries, and then read the sheet back off disk, so a claim about geometry is checked against what was actually written.
"""

import json
import os
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.connectivity import build_on_wire_predicate, point_on_segment
from ltspice_mcp.lib.netlist_graph import parse_netlist_graph
from ltspice_mcp.lib.schematic_ops import OpWirePins, blank_sheet
from ltspice_mcp.lib.symbol_library import SymbolLibrary
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.inspect_tools import TraceNetInput, _QueryError, handle_trace_net
from tests._asc_ops import (
    add_component,
    add_net_label,
    apply_one,
    apply_ops,
    batch_view,
    blank_sheet_file,
    build_sheet,
    components_of,
    editor_text,
    inspect_one,
    inspect_refusal,
    load_editor,
    run_ops,
    sheet_findings,
    structured_warnings,
    wire_pins,
)
from tests._schematic_fixtures import open_editor, write_file
from tests.conftest import FIXTURES_DIR, LTSPICE_READER
from tests.test_verify_circuit import _run as run_verify_circuit


def _sheet(name: str) -> Path:
    """A sheet path relative to the session's working directory.

    The op helpers take a real path; the tests name sheets the way a caller
    does, so this resolves the name against the fixture working dir.
    """
    return _WORK_DIR / name


_WORK_DIR = Path()


@pytest.fixture(autouse=True)
def _bind_work_dir(work_dir: Path):
    """Let ``_sheet`` resolve bare sheet names for the duration of a test."""
    global _WORK_DIR
    previous = _WORK_DIR
    _WORK_DIR = work_dir
    yield
    _WORK_DIR = previous


def _sheet_facts(state: SessionState, name: str) -> dict:
    """Components, wires and labels as written to the sheet on disk.

    Reads the .asc itself rather than any in-memory model, so an assertion about
    what an op produced is an assertion about the file a simulator would open.
    """
    path = _sheet(name) if not Path(name).is_absolute() else Path(name)
    components: list[dict] = []
    wires: list[dict] = []
    labels: list[dict] = []
    directives: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "WIRE" and len(parts) >= 5:
            wires.append(
                {
                    "x1": int(parts[1]),
                    "y1": int(parts[2]),
                    "x2": int(parts[3]),
                    "y2": int(parts[4]),
                }
            )
        elif parts[0] == "FLAG" and len(parts) >= 4:
            labels.append({"x": int(parts[1]), "y": int(parts[2]), "text": parts[3]})
        elif parts[0] == "TEXT" and "!" in line:
            # "TEXT <x> <y> <align> <size> !<directive>"
            directives.append(line.split("!", 1)[1])
        elif parts[0] == "SYMATTR" and len(parts) >= 3 and parts[1] == "InstName":
            components.append({"reference": parts[2]})
    return {
        "components": components,
        "wires": wires,
        "labels": labels,
        "directives": directives,
        "wire_count": len(wires),
    }


def _copy_file(src: Path, dst: Path) -> None:
    """Sync byte-copy — keeps blocking pathlib I/O out of async test bodies."""
    dst.write_bytes(src.read_bytes())


def _read_bytes(p: Path) -> bytes:
    """Sync file read (keeps blocking pathlib I/O out of async test bodies)."""
    return p.read_bytes()


def _directive_anchors(content: bytes) -> list[tuple[int, int]]:
    """(x,y) anchor of every directive (``!``) TEXT record in an .asc."""
    out: list[tuple[int, int]] = []
    for line in content.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "TEXT" and "!" in line:
            out.append((int(parts[1]), int(parts[2])))
    return out


@pytest.mark.asyncio
class TestEditDirectiveCommentKind:
    async def test_add_comment_via_edit_directive(self, asc_state: SessionState, asc_file: Path):
        """Free-text annotations now go through ``edit_directive`` with
        ``kind='comment'`` instead of the old ``add_text`` tool."""
        result = await apply_one(
            asc_state,
            asc_file,
            {
                "op": "add_directive",
                "instruction": "Test note",
                "kind": "comment",
                "x": 100,
                "y": 200,
            },
        )
        assert result["instruction"] == "Test note"

    async def test_add_directive_honors_placement(self, asc_state: SessionState, asc_file: Path):
        """x/y/size on the .asc DIRECTIVE branch must place the directive at
        the given coordinates — previously only the comment branch read
        them, and spicelib's add_instruction silently picked its own spot
        and font size."""
        result = await apply_one(
            asc_state,
            asc_file,
            {"op": "add_directive", "instruction": ".tran 5m", "x": 320, "y": 240, "size": 3},
        )
        assert result["op"] == "add_directive"
        content = _read_bytes(asc_file)
        # LTspice TEXT record: "TEXT <x> <y> <align> <size> !<directive>"
        assert b"!.tran 5m" in content
        line = next(ln for ln in content.splitlines() if b"!.tran 5m" in ln)
        assert b"320 240" in line
        assert b" 3 " in line

    async def test_multiline_directive_escaped_to_one_text_record(
        self, asc_state: SessionState, asc_file: Path
    ):
        """Raw newlines in directive text must be stored as LTspice's literal
        \\n escapes — a real newline splits the TEXT record and corrupts the
        .asc (surfacing later as an unrelated 'Primitive not supported')."""
        result = await apply_one(
            asc_state,
            asc_file,
            {
                "op": "add_directive",
                "instruction": ".options reltol=1e-4\n.ic V(out)=0",
                "x": 600,
                "y": 600,
            },
        )
        assert result["op"] == "add_directive"
        content = _read_bytes(asc_file)
        line = next(ln for ln in content.splitlines() if b"!.options reltol=1e-4" in ln)
        assert b"!.options reltol=1e-4\\n.ic V(out)=0" in line
        # The file still parses cleanly.
        from spicelib import AscEditor

        AscEditor(str(asc_file))

    async def test_stacked_directives_auto_shift(self, asc_state: SessionState, asc_file: Path):
        # Two add_directive ops without coordinates both default to (16,16);
        # the auto-declutter must nudge the second down so no two directives
        # share an anchor (which would render them on top of each other).
        result = await batch_view(
            asc_state,
            asc_file,
            [
                {"op": "add_directive", "instruction": ".tran 5m"},  # type: ignore[list-item]
                {"op": "add_directive", "instruction": ".ac dec 100 1 1meg"},  # type: ignore[list-item]
            ],
            stop_on_error=True,
        )
        assert result["saved"] is True, result
        anchors = _directive_anchors(_read_bytes(asc_file))
        assert len(anchors) >= 2
        assert len(anchors) == len(set(anchors))  # every directive anchor distinct

    async def test_standalone_directives_no_coords_do_not_stack(
        self, asc_state: SessionState, asc_file: Path
    ):
        # The standalone edit_directive path (no coordinates) routes through
        # spicelib's placement, which staggers each directive below the last;
        # repeated adds must not land on the same anchor. (.tran and .four
        # coexist — .four is not an analysis directive that .tran replaces.)
        for instr in (".tran 5m", ".four 1k V(out)"):
            await apply_one(asc_state, asc_file, {"op": "add_directive", "instruction": instr})
        anchors = _directive_anchors(_read_bytes(asc_file))
        assert len(anchors) >= 2
        assert len(anchors) == len(set(anchors))  # no two directives share an anchor

    async def test_stacked_directives_detected(self, asc_state: SessionState, work_dir: Path):
        # A hand-authored .asc with two directives at the same anchor (bypasses
        # the auto-shift) must surface a stacked_directive advisory.
        from ltspice_mcp.lib.schematic_ops import get_asc_editor

        stacked = work_dir / "stacked.asc"
        stacked.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "TEXT 16 16 Left 2 !.tran 5m\n"
            "TEXT 16 16 Left 2 !.ac dec 100 1 1meg\n"
        )
        warns = structured_warnings(get_asc_editor(stacked, asc_state))
        stacked_w = [w for w in warns if w["kind"] == "stacked_directive"]
        assert len(stacked_w) == 1
        assert stacked_w[0]["count"] == 2
        assert (stacked_w[0]["x"], stacked_w[0]["y"]) == (16, 16)

    async def test_remove_spans_directive_and_comment(
        self, asc_state: SessionState, asc_file: Path
    ):
        """``remove`` should hit comments too — previously you could
        ``add_text`` a stray ``;.foo`` line and ``edit_directive remove``
        couldn't touch it."""
        await apply_one(
            asc_state,
            asc_file,
            {"op": "add_directive", "instruction": "zap me", "kind": "comment"},
        )
        await apply_one(
            asc_state, asc_file, {"op": "remove_directive", "instruction": "regex:zap me"}
        )
        # Comment should be gone — re-removing yields no error since the
        # underlying spicelib calls are tolerant of misses. ASC files may
        # contain Latin-1 µ characters, so read raw bytes and replace.
        text = asc_file.read_bytes().decode("utf-8", errors="replace")  # noqa: ASYNC240
        assert "zap me" not in text


def test_waypoints_description_states_the_straight_run_rule():
    # There is no router; test_diagonal_rejected pins the refusal itself.
    text = OpWirePins.model_fields["waypoints"].description or ""
    assert "share an x or a y" in text


@pytest.mark.asyncio
class TestARouteThatJoinsNamedNets:
    """A route that would make one node of two nets that each carry a name is
    refused, however its ends are given and wherever on the route it happens."""

    async def _two_named_parts(self, state: SessionState, name: str) -> Path:
        sheet = blank_sheet_file(state, name)
        await add_component(state, sheet, "R1", "res", 100, 300)
        await add_component(state, sheet, "R2", "res", 300, 300)
        await add_component(state, sheet, "R3", "res", 100, 100)
        await add_net_label(state, sheet, "VDD", pin="R1.1")
        await add_net_label(state, sheet, "VSS", pin="R2.1")
        return sheet

    async def test_between_two_pins(self, asc_state: SessionState):
        sheet = await self._two_named_parts(asc_state, "named-pins")
        with pytest.raises(NetlistError, match="Net-label conflict"):
            await wire_pins(asc_state, sheet, "R1.1", "R2.1")

    async def test_from_a_net_given_by_name(self, asc_state: SessionState):
        """``net:VDD`` is the same end as the pin its label is on."""
        sheet = await self._two_named_parts(asc_state, "named-by-name")
        with pytest.raises(NetlistError, match="Net-label conflict") as refusal:
            await wire_pins(asc_state, sheet, "net:VDD", "R2.1")
        assert "net:VDD is on net ['VDD'] and R2.1 is on net ['VSS']" in str(refusal.value)
        with pytest.raises(NetlistError, match="Net-label conflict"):
            await wire_pins(asc_state, sheet, "R2.1", "net:VDD")

    async def test_a_net_given_by_name_still_reaches_a_net_with_no_name(
        self, asc_state: SessionState
    ):
        sheet = await self._two_named_parts(asc_state, "named-to-plain")
        drawn = await wire_pins(asc_state, sheet, "net:VDD", "R3.2")
        assert drawn["wire_count"] == 1

    async def test_across_a_wire_at_the_point_its_label_is_on(self, asc_state: SessionState):
        """LTspice joins two wires that cross where a label sits (the
        ``label_at_crossing`` recording), so this is no plain crossing: the
        route would take on the name of the wire it crosses."""
        sheet = blank_sheet_file(asc_state, "label-at-crossing")
        await add_component(asc_state, sheet, "R1", "res", 100, 300)
        await add_component(asc_state, sheet, "R2", "res", 500, 300)
        await add_component(asc_state, sheet, "R3", "res", 300, 100)
        await add_component(asc_state, sheet, "R4", "res", 300, 500)
        await wire_pins(asc_state, sheet, "R1.1", "R2.1")
        await add_net_label(asc_state, sheet, "SIG", x=300, y=252)

        with pytest.raises(NetlistError, match="Route touches the net label 'SIG'") as refusal:
            await wire_pins(asc_state, sheet, "R3.2", "R4.1")
        said = str(refusal.value)
        assert "at (300,252), on net 'SIG'" in said
        assert "plain crossing" not in said

    async def test_across_a_wire_where_nothing_is_stays_a_plain_crossing(
        self, asc_state: SessionState
    ):
        sheet = blank_sheet_file(asc_state, "plain-crossing")
        await add_component(asc_state, sheet, "R1", "res", 100, 300)
        await add_component(asc_state, sheet, "R2", "res", 500, 300)
        await add_component(asc_state, sheet, "R3", "res", 300, 100)
        await add_component(asc_state, sheet, "R4", "res", 300, 500)
        await wire_pins(asc_state, sheet, "R1.1", "R2.1")
        await add_net_label(asc_state, sheet, "SIG", x=200, y=252)

        drawn = await wire_pins(asc_state, sheet, "R3.2", "R4.1")
        # The route says nothing of the crossing; the sheet does, once.
        assert "warnings" not in drawn
        assert [f.points for f in _found(asc_state, sheet, "unjoined_crossing")] == [((300, 252),)]


@pytest.mark.asyncio
class TestAPinPlacedOnACrossing:
    """A pin on a point where two wires cross joins them, as a label there does
    (the ``pin_at_crossing`` recording). It is the one way placing or moving a
    part makes one net of two."""

    def _crossing(self, state: SessionState, name: str, *labels: str) -> Path:
        """A wire across and a wire down that cross at (200,100) and are not
        joined, each carrying the label given for it, if any."""
        sheet = blank_sheet_file(state, name)
        across, down = (*labels, "", "")[:2]
        text = "WIRE 0 100 400 100\nWIRE 200 0 200 200\n"
        text += f"FLAG 0 100 {across}\n" if across else ""
        text += f"FLAG 200 0 {down}\n" if down else ""
        sheet.write_bytes(sheet.read_bytes() + text.encode("ascii"))
        return sheet

    async def test_placing_one_there_between_two_named_nets_is_refused(
        self, asc_state: SessionState
    ):
        sheet = self._crossing(asc_state, "cross-place", "VDD", "VSS")
        before = sheet.read_bytes()
        with pytest.raises(NetlistError, match="Refused to place R1") as refusal:
            await add_component(asc_state, sheet, "R1", "res", 200, 148)
        said = str(refusal.value)
        assert "R1.1 would land at (200,100)" in said
        assert "['VDD']" in said and "['VSS']" in said
        assert sheet.read_bytes() == before
        assert "R1" not in load_editor(asc_state, sheet).components

    async def test_moving_one_there_is_refused_and_the_part_stays_where_it_was(
        self, asc_state: SessionState
    ):
        sheet = self._crossing(asc_state, "cross-move", "VDD", "VSS")
        await add_component(asc_state, sheet, "R1", "res", 600, 300)
        with pytest.raises(NetlistError, match="Refused to move R1"):
            await apply_one(
                asc_state, sheet, {"op": "move_component", "reference": "R1", "x": 200, "y": 148}
            )
        position, _rotation = load_editor(asc_state, sheet).get_component_position("R1")
        assert (int(position.X), int(position.Y)) == (600, 300)

    async def test_where_one_of_the_two_has_no_name_it_is_placed_and_said(
        self, asc_state: SessionState
    ):
        sheet = self._crossing(asc_state, "cross-plain", "VDD")
        placed = await add_component(asc_state, sheet, "R1", "res", 200, 148)
        assert "warnings" not in placed
        (found,) = _found(asc_state, sheet, "joined_at_crossing")
        assert (found.refs, found.points) == (("R1",), ((200, 100),))
        # And it is so: the two wires are one net now.
        from ltspice_mcp.lib.schematic_ops import sheet_nets

        nets = sheet_nets(load_editor(asc_state, sheet))
        (net,) = nets.at((200, 0))
        assert nets.at((400, 100)) == {net}
        assert nets.texts(net) == frozenset({"VDD"})

    async def test_a_pin_on_one_wire_is_an_ordinary_connection(self, asc_state: SessionState):
        sheet = self._crossing(asc_state, "cross-none", "VDD", "VSS")
        placed = await add_component(asc_state, sheet, "R1", "res", 100, 148)
        assert not [w for w in placed.get("warnings", []) if "cross" in w]

    async def test_a_part_already_on_a_crossing_may_be_moved_in_place(
        self, asc_state: SessionState
    ):
        """What its pin joined before the move is not the move's doing."""
        sheet = self._crossing(asc_state, "cross-stay")
        await add_component(asc_state, sheet, "R1", "res", 200, 148)
        moved = await apply_one(
            asc_state,
            sheet,
            {"op": "move_component", "reference": "R1", "x": 200, "y": 148, "rotation": "R0"},
        )
        assert not [w for w in moved.get("warnings", []) if "cross" in w]


@pytest.mark.asyncio
class TestALabelPlacedOnACrossing:
    """A label on a point where two wires cross joins them (the
    ``label_at_crossing`` recording), ground like any other. Between two named
    nets that is a short and is refused; otherwise the label is placed and the
    join said, as a pin put there is."""

    _crossing = TestAPinPlacedOnACrossing._crossing  # pyright: ignore[reportPrivateUsage]

    @pytest.mark.parametrize("ground", ["0", "GND"])
    async def test_ground_there_between_two_named_nets_is_refused(
        self, asc_state: SessionState, ground: str
    ):
        """``GND`` in any case is ground too (the ``gnd_label`` recordings)."""
        sheet = self._crossing(asc_state, f"ground-cross-{ground}", "VDD", "VSS")
        before = sheet.read_bytes()
        with pytest.raises(NetlistError, match=r"Refused to add ground at \(200,100\)") as refusal:
            await add_net_label(asc_state, sheet, ground, x=200, y=100)
        said = str(refusal.value)
        assert "['VDD']" in said and "['VSS']" in said
        assert "shorting those nets together and to ground" in said
        assert sheet.read_bytes() == before

    async def test_ground_on_one_named_wire_is_placed_whatever_else_is_grounded(
        self, asc_state: SessionState
    ):
        """A named net may be grounded, and a second one after it: each was
        asked for, and nets that each carry a ground are one node for that."""
        sheet = self._crossing(asc_state, "ground-each", "VDD", "VSS")
        first = await add_net_label(asc_state, sheet, "0", x=400, y=100)
        second = await add_net_label(asc_state, sheet, "0", x=200, y=200)
        assert "warnings" not in first and "warnings" not in second

    @pytest.mark.parametrize("net", ["0", "OUT"])
    async def test_where_at_most_one_of_the_two_has_a_name_it_is_placed_and_said(
        self, asc_state: SessionState, net: str
    ):
        sheet = self._crossing(asc_state, f"label-cross-{net}")
        placed = await add_net_label(asc_state, sheet, net, x=200, y=100)
        assert "warnings" not in placed
        (found,) = _found(asc_state, sheet, "joined_at_crossing")
        assert found.points == ((200, 100),)
        assert found.detail.startswith(f"label '{net}' at (200,100) sits where 2 wires cross")
        # And it is so: the two wires are one net now.
        from ltspice_mcp.lib.schematic_ops import sheet_nets

        nets = sheet_nets(load_editor(asc_state, sheet))
        (joined,) = nets.at((200, 0))
        assert nets.at((400, 100)) == {joined}
        assert nets.texts(joined) == frozenset({net})

    async def test_a_second_name_and_the_join_are_both_said(self, asc_state: SessionState):
        sheet = self._crossing(asc_state, "label-cross-second", "VDD")
        placed = await add_net_label(asc_state, sheet, "OUT", x=200, y=100)
        assert "warnings" not in placed
        assert [f.facts["names"] for f in _found(asc_state, sheet, "net_with_two_names")] == [
            ("OUT", "VDD")
        ]
        assert [f.points for f in _found(asc_state, sheet, "joined_at_crossing")] == [
            ((200, 100),)
        ]

    async def test_a_label_on_one_wire_or_where_one_net_crosses_itself_says_nothing_of_it(
        self, asc_state: SessionState
    ):
        sheet = self._crossing(asc_state, "label-cross-none")
        assert "warnings" not in await add_net_label(asc_state, sheet, "A", x=100, y=100)
        # The two wires are tied at their ends, so the crossing is of one net.
        looped = self._crossing(asc_state, "label-cross-loop")
        looped.write_bytes(looped.read_bytes() + b"WIRE 400 100 400 200\nWIRE 400 200 200 200\n")
        assert "warnings" not in await add_net_label(asc_state, looped, "A", x=200, y=100)


@pytest.mark.asyncio
class TestAWireGroundedOnItsOwn:
    """VDD is grounded, and the wire down is grounded on its own, with no
    name. Joining that wire to VSS grounds VSS, as a ground flag on VSS would:
    a net may be grounded whatever else is, so no edit that does it is a short,
    as a move that does it never was."""

    _crossing = TestAPinPlacedOnACrossing._crossing  # pyright: ignore[reportPrivateUsage]

    async def _sheet(self, state: SessionState, name: str) -> Path:
        sheet = self._crossing(state, name, "VSS")
        await add_net_label(state, sheet, "0", x=200, y=200)
        await add_net_label(state, sheet, "VDD", x=600, y=600)
        await add_net_label(state, sheet, "0", x=600, y=600)
        return sheet

    async def test_a_name_put_on_it_is_placed(self, asc_state: SessionState):
        sheet = await self._sheet(asc_state, "grounded-name")
        await add_net_label(asc_state, sheet, "VSS", x=200, y=50)

    async def test_a_label_where_it_crosses_vss_is_placed(self, asc_state: SessionState):
        sheet = await self._sheet(asc_state, "grounded-cross")
        await add_net_label(asc_state, sheet, "fresh", x=200, y=100)

    async def test_a_pin_where_it_crosses_vss_is_placed(self, asc_state: SessionState):
        sheet = await self._sheet(asc_state, "grounded-pin")
        await add_component(asc_state, sheet, "R1", "res", 200, 148)

    async def test_a_route_from_it_to_vss_is_drawn(self, asc_state: SessionState):
        sheet = await self._sheet(asc_state, "grounded-route")
        await wire_pins(
            asc_state, sheet, {"x": 200, "y": 200}, {"x": 400, "y": 100}, [{"x": 400, "y": 200}]
        )


async def test_a_part_moved_onto_one_wire_by_both_pins_is_judged_as_ltspice_netlists_it(
    asc_state: SessionState, work_dir: Path
):
    """R1 moved with R1.1 on the end of the wire labelled b and R1.2 where it
    crosses the wire labelled a. The piece of b's wire between R1's pins runs
    straight between two pins of one part, so LTspice drops it: R1 sits between
    b and a, and nothing is shorted."""
    sheet = work_dir / "every_kind.asc"
    _copy_file(FIXTURES_DIR / "crossings" / "every_kind.asc", sheet)
    await apply_one(
        asc_state, sheet, {"op": "move_component", "reference": "R1", "x": 96, "y": 48}
    )
    one = await inspect_one(asc_state, {"kind": "net", "path": str(sheet), "at": "R1.1"})
    two = await inspect_one(asc_state, {"kind": "net", "path": str(sheet), "at": "R1.2"})
    assert (one["labels"], two["labels"]) == (["b"], ["a"])


@pytest.mark.asyncio
class TestWirePins:
    async def test_diagonal_rejected(self, asc_state: SessionState, asc_file: Path):
        # First add a unique net label, then try a diagonal route to it from a
        # net with no name: from a named one the two names would be the refusal.
        await add_net_label(asc_state, asc_file, "X", x=100, y=200)
        with pytest.raises(NetlistError, match="not orthogonal"):
            await wire_pins(asc_state, asc_file, "V1.+", "net:X", waypoints=[])

    async def test_multiple_ground_labels_error(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="Multiple '0'") as exc_info:
            await wire_pins(asc_state, asc_file, "net:filtered", "net:0")
        # The guidance names one of the grounds by its point, which is the
        # endpoint that reaches it, not a canned example.
        msg = str(exc_info.value)
        assert "Give the one you mean by its point, e.g. {'x': " in msg
        assert "M3.S" not in msg

    async def test_multiple_label_error_names_actual_net(
        self, asc_state: SessionState, asc_file: Path
    ):
        # Two same-name labels on a non-ground net: the ambiguity guidance
        # must name that net dynamically.
        await add_net_label(asc_state, asc_file, "SIG", x=100, y=200)
        await add_net_label(asc_state, asc_file, "SIG", x=300, y=200)
        with pytest.raises(NetlistError, match="Multiple 'SIG'") as exc_info:
            await wire_pins(asc_state, asc_file, "net:filtered", "net:SIG")
        assert "at: (100,200), (300,200)" in str(exc_info.value)
        assert "{'x': 100, 'y': 200}" in str(exc_info.value)

    async def test_invalid_pin_format(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="Invalid pin reference"):
            await wire_pins(asc_state, asc_file, "badformat", "net:0")

    async def test_unknown_component(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="not found"):
            await wire_pins(asc_state, asc_file, "ZZZ.A", "net:0")

    async def test_missing_net_label(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="Net label"):
            await wire_pins(asc_state, asc_file, "net:nonexistent", "net:0")

    async def test_pin_unknown(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="not found"):
            await wire_pins(asc_state, asc_file, "R1.ZZ", "net:0")

    async def test_same_instance_tie_refused(self, asc_state: SessionState, work_dir: Path):
        # A direct wire between two pins of ONE component is dropped by LTspice
        # at netlist time (verified against LTspice 26 -netlist: both pins stay
        # on separate NC nodes), so we must refuse rather than report a tie that
        # won't exist electrically. Fixture res pins: 1=(200,152), 2=(200,248).
        asc = work_dir / "self_tie.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")
        await add_component(asc_state, _sheet("self_tie.asc"), "R1", "res", 200, 200)
        with pytest.raises(NetlistError, match="same-instance wire") as exc_info:
            await wire_pins(asc_state, _sheet("self_tie.asc"), "R1.1", "R1.2")
        msg = str(exc_info.value)
        # Names the actual instance/pins and both remedies (waypoint / net label).
        assert "R1.1" in msg and "R1.2" in msg
        assert "waypoint" in msg and "net label" in msg
        # Nothing was written — the refusal happens before any save.
        assert _wire_segments(asc) == []

    async def test_same_instance_tie_allowed_through_waypoint(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The documented remedy must actually work: bending the tie through a
        # waypoint means no single segment joins the two pins directly, so
        # LTspice keeps it. This is the escape hatch the refusal points at.
        asc = work_dir / "self_tie_wp.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")
        await add_component(asc_state, _sheet("self_tie_wp.asc"), "R1", "res", 200, 200)
        result = await wire_pins(
            asc_state,
            _sheet("self_tie_wp.asc"),
            "R1.1",
            "R1.2",
            waypoints=[{"x": 300, "y": 152}, {"x": 300, "y": 248}],
        )
        assert result["wire_count"] == 3
        # No segment directly joins the two pins, so none is dropped by LTspice.
        assert len(_wire_segments(asc)) == 3

    async def test_same_instance_collinear_waypoint_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A waypoint that stays COLLINEAR with the two pins does NOT rescue the
        # tie: LTspice merges the in-line segments back into one straight wire
        # and drops it (verified against LTspice 26). Detection collinear-merges
        # the route, so this must still be refused. Fixture res pins are on
        # x=200; (200,200) is their in-line midpoint.
        asc = work_dir / "self_tie_collinear.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")
        await add_component(asc_state, _sheet("self_tie_collinear.asc"), "R1", "res", 200, 200)
        with pytest.raises(NetlistError, match="same-instance wire") as exc_info:
            await wire_pins(
                asc_state,
                _sheet("self_tie_collinear.asc"),
                "R1.1",
                "R1.2",
                waypoints=[{"x": 200, "y": 200}],
            )
        assert "out of line" in str(exc_info.value).lower()
        assert _wire_segments(asc) == []

    async def test_cross_instance_wire_not_refused(self, asc_state: SessionState, work_dir: Path):
        # Guard against over-refusal: a wire between pins of TWO DIFFERENT
        # instances is a normal net LTspice keeps, and must still be allowed.
        asc = work_dir / "cross.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")
        await add_component(asc_state, _sheet("cross.asc"), "R1", "res", 200, 200)
        await add_component(asc_state, _sheet("cross.asc"), "R2", "res", 200, 400)
        result = await wire_pins(asc_state, _sheet("cross.asc"), "R1.2", "R2.1")
        assert result["wire_count"] == 1

    async def test_route_over_own_pin_interior_refused_as_same_instance(
        self, asc_state: SessionState, work_dir: Path
    ):
        # Routing R1.1 to a DIFFERENT instance (R2.1) via a waypoint that takes the
        # first segment straight down through R1.2 puts R1's own second pin on that
        # segment's interior. LTspice splits the wire at that pin, so the R1.1->R1.2
        # sub-run is a dropped same-instance tie. The whole-route endpoints are
        # cross-instance (R1.1/R2.1), so only the interior-pin cut exposes the tie —
        # and because same-instance is checked before pin-collision, the refusal
        # names it as a same-instance wire, not a "passes through" collision.
        asc = work_dir / "route_over_own_pin.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")
        await add_component(asc_state, _sheet("route_over_own_pin.asc"), "R1", "res", 200, 200)
        await add_component(asc_state, _sheet("route_over_own_pin.asc"), "R2", "res", 400, 400)
        # R1.1=(200,152), R1.2=(200,248), R2.1=(400,352). Route:
        # (200,152)->(200,352)->(400,352); the first leg passes over R1.2.
        with pytest.raises(NetlistError, match="same-instance wire") as exc_info:
            await wire_pins(
                asc_state,
                _sheet("route_over_own_pin.asc"),
                "R1.1",
                "R2.1",
                waypoints=[{"x": 200, "y": 352}],
            )
        msg = str(exc_info.value)
        assert "R1.1" in msg and "R1.2" in msg
        assert _wire_segments(asc) == []

    async def test_edit_schematic_refuses_a_same_instance_wire(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The refusal reaches the tool's envelope, and the sheet is not written.
        await build_sheet(
            asc_state,
            "self_tie_ops",
            [{"op": "add_component", "reference": "R1", "symbol": "res", "x": 200, "y": 200}],
        )
        before = _read_bytes(work_dir / "self_tie_ops.asc")
        data = await apply_ops(
            asc_state,
            "self_tie_ops.asc",
            [{"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R1.2"}],
        )
        assert data["commit_state"] == "not_committed"
        assert "same-instance wire" in data["failures"][0]["error"]
        assert _read_bytes(work_dir / "self_tie_ops.asc") == before


def _wire_segments(asc_path: Path) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Parse WIRE records from an .asc on disk (sync read, keeps blocking
    pathlib I/O out of async test bodies)."""
    text = asc_path.read_bytes().decode("utf-8", errors="replace")
    segments: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for line in text.splitlines():
        if line.startswith("WIRE"):
            _, x1, y1, x2, y2 = line.split()
            segments.append(((int(x1), int(y1)), (int(x2), int(y2))))
    return segments


def _has_segment(
    segments: list[tuple[tuple[int, int], tuple[int, int]]],
    a: tuple[int, int],
    b: tuple[int, int],
) -> bool:
    """True if a wire segment with endpoints a and b exists in either order."""
    return (a, b) in segments or (b, a) in segments


def _flag_records(asc_path: Path) -> list[tuple[tuple[int, int], str]]:
    """Parse FLAG (net-label / ground) records from an .asc as ((x, y), net)."""
    text = asc_path.read_bytes().decode("utf-8", errors="replace")
    flags: list[tuple[tuple[int, int], str]] = []
    for line in text.splitlines():
        if line.startswith("FLAG"):
            _, x, y, net = line.split(maxsplit=3)
            flags.append(((int(x), int(y)), net))
    return flags


def _block_asy(description: str, *pins: tuple[str, int, int, int]) -> str:
    """A CELL subcircuit symbol with a body and the given (name, SpiceOrder, x, y) pins."""
    lines = [
        "Version 4",
        "SymbolType CELL",
        "RECTANGLE Normal -16 -32 16 32",
        "SYMATTR Prefix X",
        f"SYMATTR Description {description}",
    ]
    for name, order, x, y in pins:
        lines += [f"PIN {x} {y} NONE 0", f"PINATTR PinName {name}", f"PINATTR SpiceOrder {order}"]
    return "\n".join(lines) + "\n"


# A block whose pins are lettered, so its SpiceOrder is the only number a pin
# has; and one whose digit-named pins run opposite to their SpiceOrder, the
# case where matching a name first changes the answer.
_LETTERED_BLOCK_ASY = _block_asy("Lettered pins", ("A", 1, 0, -48), ("B", 2, 0, 48))
_SWAPPED_DIGITS_ASY = _block_asy("Pin 1 is SpiceOrder 2", ("2", 1, 0, -48), ("1", 2, 0, 48))


@pytest.fixture
def ordinal_symbols(
    asc_state: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolated_spicelib_symbol_cache: None,
) -> Path:
    """Put the two symbols above in the session's library, beside the fixture library."""
    from spicelib import AscEditor

    sym_dir = work_dir / "ordinal_syms"
    write_file(sym_dir / "lettered_block.asy", _LETTERED_BLOCK_ASY)
    write_file(sym_dir / "swapped_digits.asy", _SWAPPED_DIGITS_ASY)
    library = asc_state.symbols
    asc_state.symbols = SymbolLibrary([*library.configured, sym_dir], library.build_roots)
    monkeypatch.setattr(AscEditor, "custom_lib_paths", [*AscEditor.custom_lib_paths, str(sym_dir)])
    return sym_dir


class TestPinsBySpiceOrder:
    """'REF.<n>' reaches the pin whose SpiceOrder is n when no pin is named n.

    Every surface that takes a pin goes through one resolver, so the net query
    and each edit op that takes a pin are driven here.
    """

    async def test_net_query_finds_a_lettered_pin_by_its_spice_order(
        self, asc_state: SessionState, ordinal_symbols: Path
    ):
        sheet = blank_sheet_file(asc_state, "ordinal_net")
        placed = await add_component(asc_state, sheet, "LX1", "lettered_block", 128, 128)
        await add_net_label(asc_state, sheet, "top", pin="LX1.A")
        pin_a = next(p for p in placed["pins"] if p["name"] == "A")

        data = await inspect_one(asc_state, {"kind": "net", "path": str(sheet), "at": "LX1.1"})

        assert data["start"] == {"x": pin_a["x"], "y": pin_a["y"]}
        assert data["labels"] == ["top"]

    async def test_every_edit_op_that_takes_a_pin_takes_its_spice_order(
        self, asc_state: SessionState, ordinal_symbols: Path
    ):
        sheet = blank_sheet_file(asc_state, "ordinal_ops")
        build = await batch_view(
            asc_state,
            sheet,
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "add_component",
                    "reference": "LX1",
                    "symbol": "lettered_block",
                    "x": 128,
                    "y": 128,
                },
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 128, "y": 320},
                {"op": "wire_pins", "from_pin": "LX1.2", "to_pin": "R1.1"},
                {"op": "add_net_label", "net": "top", "pin": "LX1.1"},
            ],
        )
        assert build["saved"] is True, build["abort_reason"]
        lx1 = {p["name"]: (p["x"], p["y"]) for p in build["results"][0]["pins"]}
        r1 = {p["name"]: (p["x"], p["y"]) for p in build["results"][1]["pins"]}
        assert _has_segment(_wire_segments(sheet), lx1["B"], r1["1"])
        assert _flag_records(sheet) == [(lx1["A"], "top")]

        removal = await batch_view(
            asc_state,
            sheet,
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {"op": "remove_net_label", "pin": "LX1.1"},
                {"op": "remove_wire", "pin": "LX1.2"},
            ],
        )
        assert removal["saved"] is True, removal["abort_reason"]
        assert _flag_records(sheet) == []
        assert _wire_segments(sheet) == []

    async def test_a_pin_named_with_a_digit_wins_over_the_spice_order(
        self, asc_state: SessionState, ordinal_symbols: Path
    ):
        sheet = blank_sheet_file(asc_state, "ordinal_names")
        placed = await add_component(asc_state, sheet, "XS1", "swapped_digits", 128, 128)
        named_one = next(p for p in placed["pins"] if p["name"] == "1")
        assert named_one["order"] == 2  # the premise: name and SpiceOrder disagree

        await add_net_label(asc_state, sheet, "one", pin="XS1.1")

        assert _flag_records(sheet) == [((named_one["x"], named_one["y"]), "one")]

    async def test_an_unknown_pin_lists_each_name_with_its_spice_order(
        self, asc_state: SessionState, ordinal_symbols: Path
    ):
        sheet = blank_sheet_file(asc_state, "ordinal_unknown")
        await add_component(asc_state, sheet, "LX1", "lettered_block", 128, 128)

        with pytest.raises(NetlistError) as exc_info:
            await wire_pins(asc_state, sheet, "LX1.3", "LX1.A")

        assert "Pin '3' not found on LX1" in str(exc_info.value)
        assert "Available: A (1), B (2)" in str(exc_info.value)


def _sheet_beside_symbol(folder: Path, asy: str) -> Path:
    """``folder/top.asc`` holding X1, a ``localblk`` placed at (128, 128), with
    ``localblk.asy`` saved beside it rather than in any library."""
    write_file(folder / "localblk.asy", asy)
    return write_file(
        folder / "top.asc",
        "Version 4\nSHEET 1 880 680\nSYMBOL localblk 128 128 R0\nSYMATTR InstName X1\n",
    )


async def _x1_pins(state: SessionState, sheet: Path) -> dict[str, tuple[int, int]]:
    """X1's placed pins as ``inspect(kind="components", detail="full")`` reports them."""
    data = await components_of(state, sheet)
    (x1,) = data["components"]
    return {p["name"]: (p["x"], p["y"]) for p in x1.get("pins", [])}


@pytest.mark.usefixtures("isolated_spicelib_symbol_cache")
class TestSheetLocalSymbols:
    """A symbol saved beside the .asc, where LTspice looks first, gives the pin
    geometry every pin-taking surface uses, and never another sheet's."""

    async def test_net_query_resolves_a_pin_of_a_sheet_local_symbol(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _sheet_beside_symbol(work_dir / "proj", _LETTERED_BLOCK_ASY)

        data = await inspect_one(asc_state, {"kind": "net", "path": str(sheet), "at": "X1.B"})

        assert data["start"] == {"x": 128, "y": 176}

    async def test_components_full_carries_the_pins_of_a_sheet_local_symbol(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _sheet_beside_symbol(work_dir / "proj", _LETTERED_BLOCK_ASY)

        assert await _x1_pins(asc_state, sheet) == {"A": (128, 80), "B": (128, 176)}

    async def test_edit_ops_place_and_wire_a_sheet_local_symbol(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _sheet_beside_symbol(work_dir / "proj", _LETTERED_BLOCK_ASY)

        result = await batch_view(
            asc_state,
            sheet,
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "add_component",
                    "reference": "X2",
                    "symbol": "localblk",
                    "x": 384,
                    "y": 128,
                },
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 128, "y": 320},
                {"op": "wire_pins", "from_pin": "X1.B", "to_pin": "R1.1"},
            ],
        )

        assert result["saved"] is True, result["abort_reason"]
        x2 = {p["name"]: (p["x"], p["y"]) for p in result["results"][0]["pins"]}
        assert x2 == {"A": (384, 80), "B": (384, 176)}
        assert _has_segment(_wire_segments(sheet), (128, 176), (128, 272))

    async def test_a_blank_build_finds_symbols_beside_its_target(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A blank build parses its editor from a template in a temporary
        # folder; the symbols that count are the ones beside the target.
        from tests._asc_ops import build_sheet

        _sheet_beside_symbol(work_dir / "proj", _LETTERED_BLOCK_ASY)

        envelope = await build_sheet(
            asc_state,
            "proj/fresh",
            [
                {
                    "op": "add_component",
                    "reference": "X9",
                    "symbol": "localblk",
                    "x": 128,
                    "y": 128,
                },
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 128, "y": 320},
                {"op": "wire_pins", "from_pin": "X9.B", "to_pin": "R1.1"},
            ],
        )

        assert envelope["outcome"] == "complete", envelope
        fresh = work_dir / "proj" / "fresh.asc"
        assert _has_segment(_wire_segments(fresh), (128, 176), (128, 272))

    async def test_same_named_symbols_beside_two_sheets_keep_their_own_pins(
        self, asc_state: SessionState, work_dir: Path
    ):
        upright = _sheet_beside_symbol(work_dir / "a", _LETTERED_BLOCK_ASY)
        sideways = _sheet_beside_symbol(
            work_dir / "b", _block_asy("Sideways", ("A", 1, -64, 0), ("B", 2, 64, 0))
        )

        assert await _x1_pins(asc_state, upright) == {"A": (128, 80), "B": (128, 176)}
        assert await _x1_pins(asc_state, sideways) == {"A": (64, 128), "B": (192, 128)}
        assert await _x1_pins(asc_state, upright) == {"A": (128, 80), "B": (128, 176)}

    async def test_one_edit_looks_each_symbol_up_once(
        self, asc_state: SessionState, monkeypatch: pytest.MonkeyPatch
    ):
        # Every geometry pass of every op, and the sheet checks after them, ask
        # for each part's symbol, and a lookup searches folders on disk, on the
        # event loop. One request searches for each distinct symbol once,
        # however many parts use it.
        from ltspice_mcp.lib import symbol_library
        from ltspice_mcp.tools import schematic_edit
        from tests import sheet_edit_record
        from tests._asc_ops import build_sheet

        lookups: Counter[str] = Counter()
        real_find = symbol_library.find_symbol

        def counting_find(symbol: str, sheet_folder: Path | None, libraries: Sequence[Path]):
            lookups[symbol] += 1
            return real_find(symbol, sheet_folder, libraries)

        monkeypatch.setattr(symbol_library, "find_symbol", counting_find)
        # The suite's edit recorder looks the call's symbols up too, to key the
        # call; set it aside so only the edit's own lookups count.
        monkeypatch.setattr(
            schematic_edit,
            "_evaluate_edit_schematic",
            sheet_edit_record._evaluate,  # pyright: ignore[reportPrivateUsage]
        )
        ops = [
            {"op": "add_component", "reference": f"R{i}", "symbol": "res", "x": 128 * i, "y": 128}
            for i in range(1, 13)
        ]
        ops.append({"op": "add_component", "reference": "C1", "symbol": "cap", "x": 128, "y": 400})
        ops.append({"op": "wire_pins", "from_pin": "R1.2", "to_pin": "C1.1"})
        ops += [{"op": "add_net_label", "net": f"n{i}", "pin": f"R{i}.1"} for i in range(1, 13)]

        envelope = await build_sheet(asc_state, "many_parts", ops)

        assert envelope["outcome"] == "complete", envelope
        assert lookups == {"res": 1, "cap": 1}

    async def test_an_edited_sheet_local_symbol_is_read_again(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _sheet_beside_symbol(work_dir / "proj", _LETTERED_BLOCK_ASY)
        assert await _x1_pins(asc_state, sheet) == {"A": (128, 80), "B": (128, 176)}

        write_file(
            sheet.parent / "localblk.asy",
            _block_asy("Longer lead", ("A", 1, 0, -48), ("B", 2, 0, 112)),
        )

        assert await _x1_pins(asc_state, sheet) == {"A": (128, 80), "B": (128, 240)}


# Absolute pin positions expected for the fixture nmos symbol (pin offsets
# D=(0,-96), G=(-48,0), S=(0,96)) placed at (400, 200), hand-computed from the
# LTspice orientation transforms (y axis points down; R90 maps (x, y) to
# (-y, x); M<deg> rotates by <deg> first and then negates x, so M90 maps (x, y)
# to (y, x)). The G pin sits off the symbol's vertical axis, so each mirror
# produces a pin map distinct from its rotation counterpart — a sign error in
# any transform entry changes at least one pin. These are still our own
# arithmetic; TestMirroredQuarterTurnsMatchLTspice below checks the mirrored
# quarter turns against a sheet LTspice itself wired.
NMOS_PIN_POSITIONS: dict[str, dict[str, tuple[int, int]]] = {
    "R0": {"D": (400, 104), "G": (352, 200), "S": (400, 296)},
    "R90": {"D": (496, 200), "G": (400, 152), "S": (304, 200)},
    "R180": {"D": (400, 296), "G": (448, 200), "S": (400, 104)},
    "R270": {"D": (304, 200), "G": (400, 248), "S": (496, 200)},
    "M0": {"D": (400, 104), "G": (448, 200), "S": (400, 296)},
    "M90": {"D": (304, 200), "G": (400, 152), "S": (496, 200)},
    "M180": {"D": (400, 296), "G": (352, 200), "S": (400, 104)},
    "M270": {"D": (496, 200), "G": (400, 248), "S": (304, 200)},
}


@pytest.mark.asyncio
class TestOrientationPlacementAndRouting:
    """add_component(rotation=...) -> cached editor -> resolve_pin -> wire_pins
    must agree on absolute pin coordinates for every rotation AND mirror.
    Wire endpoints on disk are checked against hand-computed positions, so a
    sign error in any orientation transform fails here — not just an
    inconsistency between add_component and wire_pins."""

    @pytest.mark.parametrize("rotation", sorted(NMOS_PIN_POSITIONS))
    async def test_pin_map_and_wire_endpoint(
        self, asc_state: SessionState, work_dir: Path, rotation: str
    ):
        asc = work_dir / "orient.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")

        added = await add_component(
            asc_state, _sheet("orient.asc"), "M1", "nmos", 400, 200, rotation=rotation
        )
        reported = {p["name"]: (p["x"], p["y"]) for p in added["pins"]}
        assert reported == NMOS_PIN_POSITIONS[rotation]

        # Fixed second component, far enough from M1 that no route below can
        # collide with its pins. Fixture res pins: 1=(0,-48) -> R9.1=(700,452).
        await add_component(asc_state, _sheet("orient.asc"), "R9", "res", 700, 500)

        # wire_pins re-resolves M1.G from the cached editor's stored placement,
        # so the wire endpoint proves the rotation survived the round trip.
        gx, gy = NMOS_PIN_POSITIONS[rotation]["G"]
        connected = await wire_pins(
            asc_state, _sheet("orient.asc"), "M1.G", "R9.1", waypoints=[{"x": gx, "y": 452}]
        )
        assert connected["from_pin"] == "M1.G"
        assert connected["to_pin"] == "R9.1"

        # Re-read the file from disk: the persisted wire must start at the
        # hand-computed absolute G coordinate and land on R9.1. This is the
        # load-bearing check — it proves the rotation survived placement, the
        # cached editor, and the route planner's own pin resolution.
        segments = _wire_segments(asc)
        assert _has_segment(segments, (gx, gy), (gx, 452)), segments
        assert _has_segment(segments, (gx, 452), (700, 452)), segments


# The pin positions a mirrored quarter-turn placement really has, taken from
# LTspice rather than from our own transform math. On a sheet LTspice saved, a
# stock nmos4 (pins D=(48,0), G=(0,80), S=(48,96), B=(48,48)) placed at M90 had
# its wires end at these offsets from the placement origin: D (0,48), G (80,0),
# S (96,48), B (48,48). M1 is that device at M90. M2 is the same device at
# M270, which is M90 turned a further 180 degrees. Both composition orders
# (mirror then rotate, rotate then mirror) agree on that relationship, so the
# M90 evidence pins M270 as well.
_MIRRORED_QUARTER_TURN_SHEET = FIXTURES_DIR / "nmos4_mirrored_quarter_turns.asc"
_MIRRORED_QUARTER_TURN_PINS: dict[str, dict[str, tuple[int, int]]] = {
    "M1": {"D": (144, 112), "G": (224, 64), "S": (240, 112), "B": (192, 112)},
    "M2": {"D": (528, 64), "G": (448, 112), "S": (432, 64), "B": (480, 64)},
}


@pytest.mark.asyncio
class TestMirroredQuarterTurnsMatchLTspice:
    """M90 and M270 pins land where LTspice draws them.

    With the mirror applied in the wrong order M90 and M270 swap: every pin of a
    sheet LTspice wired correctly then reads as floating, every wire end at
    those pins as dangling, and a sheet the server builds at either orientation
    is miswired once LTspice opens it.
    """

    @pytest.fixture
    def sheet(self, work_dir: Path) -> Path:
        dest = work_dir / _MIRRORED_QUARTER_TURN_SHEET.name
        _copy_file(_MIRRORED_QUARTER_TURN_SHEET, dest)
        return dest

    async def test_resolved_pins_are_the_wire_ends_ltspice_drew(
        self, asc_state: SessionState, sheet: Path
    ):
        data = await components_of(asc_state, sheet)
        resolved = {
            row["reference"]: {p["name"]: (p["x"], p["y"]) for p in row["pins"]}
            for row in data["components"]
        }
        assert resolved == _MIRRORED_QUARTER_TURN_PINS

        wire_ends = {end for segment in _wire_segments(sheet) for end in segment}
        for pins in resolved.values():
            assert set(pins.values()) <= wire_ends

    async def test_verify_circuit_finds_nothing_floating_or_dangling(
        self, asc_state: SessionState, sheet: Path
    ):
        """Nothing floats or dangles. The layout scan finds only each part's
        NMOS, the value its symbol gives, drawn across a wire, and M1's drawn
        across the label SRC, which both builds centre below its corner, as
        both draw them (``draw/suite_nmos4_mirrored``)."""
        data = await run_verify_circuit(
            asc_state, path=str(sheet), checks=["symbols", "layout"], render=False
        )
        assert data["checks_run"] == ["symbols", "layout"]
        assert [(f["rule_id"], f["subject"]) for f in data["findings"]] == [
            ("attribute_text_overlap", "M1"),
            ("attribute_text_overlap", "M1"),
            ("attribute_text_overlap", "M2"),
        ]
        assert data["findings"][1]["evidence"]["detail"] == (
            "M1's text 'NMOS' at (216,120) is drawn across the text 'SRC' at (240,144)"
        )

    async def test_post_op_warnings_find_no_floating_pin(
        self, asc_state: SessionState, sheet: Path
    ):
        """As above: only the two values drawn across a wire, and M1's across SRC."""
        rows = structured_warnings(load_editor(asc_state, sheet))
        assert [(row["kind"], row["ref"]) for row in rows] == [
            ("attribute_text_overlap", "M1"),
            ("attribute_text_overlap", "M1"),
            ("attribute_text_overlap", "M2"),
        ]


# Canonical device archetypes the schematic-build path MUST handle, beyond the
# passive R/C/V that dominated every battery. (symbol, ordered pin names from the
# fixture .asy.) Covers two-terminal active, three-terminal active, and the
# four-terminal controlled sources — the >2-pin classes a converter/synth that
# only understood 2-terminal devices silently dropped.
BUILD_ARCHETYPES: list[tuple[str, tuple[str, ...]]] = [
    ("diode", ("A", "K")),  # two-terminal active
    ("nmos", ("D", "G", "S")),  # three-terminal active
    ("e", ("+", "-", "P", "N")),  # controlled source (VCVS)
    ("g", ("+", "-", "NC+", "NC-")),  # controlled source (VCCS)
]


@pytest.mark.asyncio
class TestArchetypeBuildCoverage:
    """The build battery's anti-passive-bias guard. A build or synth tool that
    silently skips a device class is an absence-class bug — it has no failing
    code path, so happy-path stress tests on passive circuits never surface it
    (the netlist->asc converter skipped every active device yet passed every
    stress pass). Each non-passive archetype is placed and wired through the real
    build path here, so an unusable-for-a-class regression fails on the next run
    instead of after it ships.
    """

    @pytest.mark.parametrize(("symbol", "pin_names"), BUILD_ARCHETYPES)
    async def test_archetype_places_with_all_terminals_and_wires(
        self, asc_state: SessionState, work_dir: Path, symbol: str, pin_names: tuple[str, ...]
    ):
        asc = work_dir / f"arch_{symbol}.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")

        added = await add_component(asc_state, asc, "X1", symbol, 400, 300)
        pins = {p["name"]: (p["x"], p["y"]) for p in added["pins"]}
        # The symbol-geometry layer must report every terminal of the class. This
        # extends the nmos-only orientation coverage to the 2-terminal active and
        # 4-terminal controlled-source classes, so a PIN-parser regression that
        # truncated the terminal list for one of them fails here.
        assert set(pins) == set(pin_names), pins

        # Wire the LAST terminal (a non-positional name — N / NC- — on the
        # 4-terminal sources, which the positional-pin nmos orientation test
        # never reaches) to a passive load. This is the load-bearing part: the
        # terminal must resolve by NAME through wire_pins's pin lookup and the wire
        # must persist to disk at the geometry coordinate — not merely be
        # reported in memory. The load sits collinear and outward from the pin
        # (left if the pin is on the body's left half, else right), so the single
        # straight segment leaves the body without crossing another terminal
        # (every pin of these symbols has a unique y).
        name = pin_names[-1]
        px, py = pins[name]
        out_x = px + (300 if px >= 400 else -300)
        await add_component(
            asc_state, asc, "RL", "res", out_x, py + 48
        )  # res pin 1 = (0,-48) offset -> (out_x, py), collinear with X1.{name}
        await wire_pins(asc_state, asc, f"X1.{name}", "RL.1")
        # Re-read from disk: the named terminal resolved and the wire persisted.
        assert _has_segment(_wire_segments(asc), (px, py), (out_x, py)), (name, asc.read_text())


@pytest.mark.asyncio
class TestWirePinsPersistsWires:
    """wire_pins's success path must actually write WIRE records to disk —
    the rejection-path tests above only prove it validates."""

    async def test_wire_written_and_persisted(self, asc_state: SessionState, work_dir: Path):
        asc = work_dir / "wire_persist.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\n")
        await add_component(asc_state, _sheet("wire_persist.asc"), "R1", "res", 200, 200)
        await add_component(asc_state, _sheet("wire_persist.asc"), "R2", "res", 200, 400)
        before = _wire_segments(asc)
        assert before == []  # add_component places no wires

        result = await wire_pins(asc_state, _sheet("wire_persist.asc"), "R1.2", "R2.1")
        assert (result["from_pin"], result["to_pin"]) == ("R1.2", "R2.1")
        assert result["wire_count"] == 1

        # Fixture res pins: 1=(0,-48), 2=(0,48) -> R1.2=(200,248), R2.1=(200,352).
        after = _wire_segments(asc)
        assert len(after) == len(before) + result["wire_count"]
        assert _has_segment(after, (200, 248), (200, 352)), after


@pytest.mark.asyncio
class TestAscValueExcludesValue2:
    """Regression: read_circuit / list_components on .asc used to concatenate
    Value+Value2 into the displayed value AND duplicate Value2 under
    attributes. Read Value alone; let Value2 stay only in attributes."""

    async def test_list_components_excludes_value2(
        self, asc_state: SessionState, work_dir: Path
    ) -> None:

        blank_sheet_file(asc_state, "value2")
        await add_component(
            asc_state,
            _sheet("value2.asc"),
            "M1",
            "nmos",
            200,
            200,
            value="NMOS_VTH04",
            attributes={"Value2": "tag1", "SpiceLine": "W=10u L=0.5u"},
        )

        result = await components_of(asc_state, _sheet("value2.asc"))
        comps = result["components"]  # type: ignore[index]
        m1 = next(c for c in comps if c["reference"] == "M1")
        # Value field is the Value SYMATTR alone, not "NMOS_VTH04 tag1".
        assert m1["value"] == "NMOS_VTH04"
        # Value2 still appears under attributes.
        assert m1["attributes"]["Value2"] == "tag1"

    async def test_single_ref_lookup_excludes_value2(
        self, asc_state: SessionState, work_dir: Path
    ) -> None:

        blank_sheet_file(asc_state, "value2_single")
        await add_component(
            asc_state,
            _sheet("value2_single.asc"),
            "M1",
            "nmos",
            200,
            200,
            value="NMOS_VTH04",
            attributes={"Value2": "tag1"},
        )

        data = await components_of(asc_state, _sheet("value2_single.asc"))
        m1 = next(c for c in data["components"] if c["reference"] == "M1")
        # Value field is the Value SYMATTR alone, not "NMOS_VTH04 tag1".
        assert m1["value"] == "NMOS_VTH04"


@pytest.mark.asyncio
class TestEmptyAttributeHandling:
    """LTspice's format has no empty-SYMATTR-value representation (a 2-token
    line bricks the file on the next parse). CREATION paths (add_component)
    reject an empty value up front; set_component_attribute treats an empty
    value as CLEAR (removes the SYMATTR line), except InstName."""

    async def test_empty_attribute_raises(self, asc_state: SessionState, asc_file: Path):
        original = asc_file.read_bytes()  # noqa: ASYNC240
        with pytest.raises(NetlistError, match="empty value"):
            await add_component(
                asc_state, asc_file, "M_bad", "res", 600, 600, attributes={"SpiceModel": ""}
            )
        assert asc_file.read_bytes() == original  # noqa: ASYNC240

    @pytest.mark.parametrize("bad_value", ["", "   "])
    async def test_add_component_empty_value_rejected(
        self, asc_state: SessionState, asc_file: Path, bad_value: str
    ):
        # The `value` param writes SYMATTR Value directly; an empty/whitespace
        # value corrupts the .asc the same way an empty attribute does.
        original = asc_file.read_bytes()  # noqa: ASYNC240
        with pytest.raises(NetlistError, match="empty value"):
            await add_component(asc_state, asc_file, "RX", "res", 600, 600, value=bad_value)
        assert asc_file.read_bytes() == original  # noqa: ASYNC240

    async def test_add_component_unknown_attribute_rejected(
        self, asc_state: SessionState, asc_file: Path
    ):
        # A typo'd attribute name (Val for Value) would silently no-op at export;
        # add_component now refuses it the same way set_component_attribute does.
        original = asc_file.read_bytes()  # noqa: ASYNC240
        with pytest.raises(NetlistError, match="Unknown attribute"):
            await add_component(
                asc_state, asc_file, "RX", "res", 600, 600, attributes={"Val": "10k"}
            )
        assert asc_file.read_bytes() == original  # noqa: ASYNC240

    async def test_edit_schematic_refuses_an_empty_value_without_writing(
        self, asc_state: SessionState, asc_file: Path
    ):
        original = asc_file.read_bytes()  # noqa: ASYNC240
        op = {"op": "add_component", "reference": "RX", "symbol": "res", "x": 600, "y": 600}
        data = await apply_ops(asc_state, asc_file.name, [{**op, "value": ""}])
        assert data["commit_state"] == "not_committed"
        assert data["error"]["code"] == "op_failed"
        assert "empty value" in data["failures"][0]["error"]
        assert asc_file.read_bytes() == original  # noqa: ASYNC240

    async def test_set_component_attribute_empty_value_clears(
        self, asc_state: SessionState, asc_file: Path
    ):
        # An empty value means CLEAR: the SYMATTR line is removed (LTspice's
        # format has no empty-value representation — writing a 2-token
        # "SYMATTR Value " line bricks the file on the next parse). The .asc
        # must stay readable afterwards.
        from spicelib import AscEditor

        op = {"op": "set_component_attribute", "reference": "R1", "attribute": "Value"}
        data = await apply_ops(asc_state, asc_file.name, [{**op, "value": ""}])
        assert data["commit_state"] == "committed"
        lines = asc_file.read_text(encoding="utf-8", errors="replace").splitlines()  # noqa: ASYNC240
        assert [ln for ln in lines if ln.startswith("SYMATTR") and len(ln.split()) < 3] == []
        r1 = AscEditor(str(asc_file)).get_component("R1")
        assert "Value" not in r1.attributes
        assert r1.reference == "R1"

    async def test_instname_cannot_be_cleared(self, asc_state: SessionState, asc_file: Path):
        original = asc_file.read_bytes()  # noqa: ASYNC240
        op = {"op": "set_component_attribute", "reference": "R1", "attribute": "InstName"}
        data = await apply_ops(asc_state, asc_file.name, [{**op, "value": ""}])
        assert data["commit_state"] == "not_committed"
        assert "InstName" in data["failures"][0]["error"]
        assert asc_file.read_bytes() == original  # noqa: ASYNC240


@pytest.mark.asyncio
class TestSetComponentValueBehavioralSource:
    """Regression: on a .asc B-source, a value like 'V=V(in)*2' used to be
    split as a KEY=VALUE parameter and written to SpiceLine while the old
    expression stayed in Value — the netlisted B-line carried both
    expressions ("No such node") behind a success message."""

    async def test_bsource_expression_replaces_value_slot(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = work_dir / "bsrc.asc"
        asc.write_text(
            "Version 4\n"
            "SHEET 1 880 680\n"
            "SYMBOL bv 100 100 R0\n"
            "SYMATTR InstName B1\n"
            "SYMATTR Value V=1\n"
        )
        result = await apply_one(
            asc_state, asc, {"op": "set_component_value", "reference": "B1", "value": "V=V(in)*2"}
        )
        assert result["reference"] == "B1"
        content = asc.read_text()
        assert "SYMATTR Value V=V(in)*2" in content
        assert "SpiceLine" not in content
        assert "Value V=1\n" not in content


_SCHMITT_ASY = (
    "Version 4\n"
    "SymbolType CELL\n"
    "RECTANGLE Normal -32 -32 32 32\n"
    "SYMATTR Prefix A\n"
    "SYMATTR SpiceModel SCHMITT\n"
    "PIN -32 0 NONE 0\n"
    "PINATTR PinName IN\n"
    "PINATTR SpiceOrder 1\n"
    "PIN 32 0 NONE 0\n"
    "PINATTR PinName OUT\n"
    "PINATTR SpiceOrder 6\n"
)


def _schmitt_symbol(work_dir: Path) -> None:
    """A Schmitt-trigger-like A-device symbol beside the sheets in ``work_dir``."""
    (work_dir / "schmitt_like.asy").write_text(_SCHMITT_ASY, encoding="utf-8", newline="\n")


def _attributes(asc: Path, ref: str) -> dict[str, str]:
    from spicelib import AscEditor

    return dict(AscEditor(str(asc)).get_component(ref).attributes)


class TestSetComponentValueParameterSlots:
    """A ``KEY=VALUE`` in a new value is set where the part already gives that
    key. spicelib looked only in SpiceLine and SpiceLine2, so a Schmitt
    trigger's thresholds in Value got a second copy in SpiceLine, and its
    exported line named each threshold twice; and adding a key rebuilt
    SpiceLine from spicelib's own parse of it."""

    @pytest.mark.parametrize(
        ("symbol", "attributes", "value", "expected"),
        [
            pytest.param(
                "schmitt_like",
                {"Value": "Vt=2 Vh=0.5 Vhigh=5"},
                "vt=4.15 Vh=0.2",
                {"Value": "Vt=4.15 Vh=0.2 Vhigh=5"},
                id="a_threshold_in_value_is_replaced_there",
            ),
            pytest.param(
                "nmos4",
                {"Value": "NMOS1", "Value2": "l=1u w=20u"},
                "NMOS2 W=10u",
                {"Value": "NMOS2", "Value2": "l=1u w=10u"},
                id="a_mosfet_width_in_value2_is_replaced_there",
            ),
            pytest.param(
                "nmos4",
                {"Value": "NMOS1", "Value2": "l=1u"},
                "NMOS1 w=10u",
                {"Value": "NMOS1", "Value2": "l=1u", "SpiceLine": "w=10u"},
                id="a_key_the_part_does_not_give_goes_to_spiceline",
            ),
            pytest.param(
                "nmos4",
                {"Value": "NMOS1", "SpiceLine": "m=2 ad=1e3"},
                "NMOS1 w=10u",
                {"Value": "NMOS1", "SpiceLine": "m=2 ad=1e3 w=10u"},
                id="a_new_key_leaves_the_rest_of_spiceline_as_written",
            ),
        ],
    )
    async def test_set_where_the_part_gives_it(
        self,
        asc_state: SessionState,
        work_dir: Path,
        symbol: str,
        attributes: dict[str, str],
        value: str,
        expected: dict[str, str],
    ):
        _schmitt_symbol(work_dir)
        ref = "A1" if symbol == "schmitt_like" else "M1"
        asc = _write_sheet(
            work_dir / "slots.asc",
            f"SYMBOL {symbol} 100 100 R0",
            f"SYMATTR InstName {ref}",
            *(f"SYMATTR {name} {text}" for name, text in attributes.items()),
        )

        await apply_one(
            asc_state, asc, {"op": "set_component_value", "reference": ref, "value": value}
        )

        assert _attributes(asc, ref) == expected

    async def test_an_edit_of_a_part_giving_a_key_twice_sets_both_and_says_so(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The copies are set alike, and the reply names the part as one that
        gives the key twice: the sheet's finding, since the edit named it."""
        _schmitt_symbol(work_dir)
        asc = _write_sheet(
            work_dir / "twice.asc",
            "SYMBOL schmitt_like 100 100 R0",
            "SYMATTR InstName A1",
            "SYMATTR Value Vt=2 Vh=0.5",
            "SYMATTR SpiceLine Vt=3",
        )

        data = await apply_ops(
            asc_state,
            "twice.asc",
            [{"op": "set_component_value", "reference": "A1", "value": "Vt=4.15"}],
        )

        assert data["commit_state"] == "committed", data
        assert _attributes(asc, "A1") == {"Value": "Vt=4.15 Vh=0.5", "SpiceLine": "Vt=4.15"}
        assert any(
            "A1 gives vt 2 times: Vt=4.15 in Value; Vt=4.15 in SpiceLine." in warning
            for warning in data["warnings"]
        ), data["warnings"]


@pytest.mark.asyncio
class TestSetComponentValueMultiTokenValues:
    """A space in a value was refused unless it sat inside braces, quotes,
    parentheses or a ``head KEY=VALUE`` list, so a source's ``AC 1`` and a
    BJT's area factor were refused although ``add_component`` writes them and
    they cannot reach a node slot. Only a class whose value is one token
    (R/C/L, a subcircuit) keeps the refusal; the class is the symbol's prefix."""

    def _sheet(self, work_dir: Path, symbol: str, ref: str, value: str) -> Path:
        return _write_sheet(
            work_dir / f"{ref.lower()}_{symbol}.asc",
            f"SYMBOL {symbol} 100 100 R0",
            f"SYMATTR InstName {ref}",
            f"SYMATTR Value {value}",
        )

    async def _set(self, state: SessionState, asc: Path, ref: str, value: str) -> str:
        from spicelib import AscEditor

        await apply_one(
            state, asc, {"op": "set_component_value", "reference": ref, "value": value}
        )
        return str(AscEditor(str(asc)).get_component_value(ref))

    @pytest.mark.parametrize("value", ["AC 1", "DC 5 AC 1", "1 AC 1 90"])
    async def test_source_spec_accepted(self, asc_state: SessionState, work_dir: Path, value: str):
        asc = self._sheet(work_dir, "voltage", "V1", "1")
        assert await self._set(asc_state, asc, "V1", value) == value

    async def test_current_source_spec_accepted(self, asc_state: SessionState, work_dir: Path):
        asc = self._sheet(work_dir, "current", "I1", "1m")
        assert await self._set(asc_state, asc, "I1", "DC 1m AC 1") == "DC 1m AC 1"

    async def test_waveform_with_series_resistance_keeps_its_parentheses(
        self, asc_state: SessionState, work_dir: Path
    ):
        from spicelib import AscEditor

        asc = self._sheet(work_dir, "voltage", "V1", "1")
        value = await self._set(asc_state, asc, "V1", "PULSE(0 1 0 1n 1n 5n 10n) Rser=1")
        assert value == "PULSE(0 1 0 1n 1n 5n 10n)"
        attrs = AscEditor(str(asc)).get_component("V1").attributes
        assert "Rser=1" in attrs["SpiceLine"]

    @pytest.mark.parametrize("value", ["NPN 8", "2N3904 2", "2N3904 2 off", "NPN {area}"])
    async def test_bjt_area_and_off_accepted(
        self, asc_state: SessionState, work_dir: Path, value: str
    ):
        asc = self._sheet(work_dir, "npn", "Q1", "NPN")
        assert await self._set(asc_state, asc, "Q1", value) == value

    async def test_mosfet_off_accepted_but_not_an_area(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = self._sheet(work_dir, "nmos4", "M1", "NMOS")
        assert await self._set(asc_state, asc, "M1", "NMOS off") == "NMOS off"
        with pytest.raises(NetlistError, match="whitespace"):
            await self._set(asc_state, asc, "M1", "NMOS 2")

    async def test_diode_area_accepted(self, asc_state: SessionState, work_dir: Path):
        asc = self._sheet(work_dir, "diode", "D1", "1N4148")
        assert await self._set(asc_state, asc, "D1", "1N4148 2") == "1N4148 2"

    async def test_spaced_behavioural_expression_accepted(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = self._sheet(work_dir, "bv", "B1", "V=1")
        value = "V=V(a) + V(b)"
        assert await self._set(asc_state, asc, "B1", value) == value
        assert "SpiceLine" not in asc.read_text()

    @pytest.mark.parametrize("value", ["1 k", "10k 2", "AC 1"])
    async def test_resistor_still_refuses_whitespace(
        self, asc_state: SessionState, work_dir: Path, value: str
    ):
        asc = self._sheet(work_dir, "res", "R1", "1k")
        before = asc.read_bytes()
        with pytest.raises(NetlistError, match="whitespace"):
            await self._set(asc_state, asc, "R1", value)
        assert asc.read_bytes() == before

    async def test_class_comes_from_the_symbol_not_the_name(
        self, asc_state: SessionState, work_dir: Path
    ):
        # LTspice netlists a res symbol named "Vload" as resistor "RVload", so a
        # source spec on it would put "AC" in the value slot and "1" past it.
        asc = self._sheet(work_dir, "res", "Vload", "1k")
        with pytest.raises(NetlistError, match="R-class"):
            await self._set(asc_state, asc, "Vload", "AC 1")


class TestSetComponentValueSplitsAsTheLexerDoes:
    """A value's ``KEY=VALUE`` parameters are told from its head by the lexer,
    for the check of the value and for the write alike. The check split the
    value on whitespace, so a braced parameter with a space in it was refused,
    with advice to put it in braces, although the write reads it as one
    parameter."""

    @pytest.mark.parametrize(
        ("symbol", "ref", "value"),
        [
            ("cap", "C1", "1u Rser={0.1 * k}"),
            ("res", "R1", "1k tc={a * b}"),
            ("res", "R1", "{R0} tc = 0.001"),
            ("ind", "L1", "10u Rser = 0.1"),
            ("res", "R1", "1k tc=0.001"),
            ("nmos4", "M1", "NMOS1 W={2 * w} L=1u"),
        ],
    )
    async def test_the_head_is_the_value_and_each_parameter_goes_to_spiceline(
        self, asc_state: SessionState, work_dir: Path, symbol: str, ref: str, value: str
    ):
        from ltspice_mcp.lib.spice_lex import TokenKind, tokenize_body

        tokens = tokenize_body(value)
        head = " ".join(tok.text for tok in tokens if tok.kind != TokenKind.KEY_VALUE)
        params = " ".join(f"{t.key}={t.value}" for t in tokens if t.kind == TokenKind.KEY_VALUE)
        asc = _write_sheet(
            work_dir / "split.asc",
            f"SYMBOL {symbol} 100 100 R0",
            f"SYMATTR InstName {ref}",
            "SYMATTR Value 1",
        )

        await apply_one(
            asc_state, asc, {"op": "set_component_value", "reference": ref, "value": value}
        )

        assert _attributes(asc, ref) == {"Value": head, "SpiceLine": params}

    @pytest.mark.parametrize("value", ["1 k tc=0.001", "tc=0.001 1k", "1k tc={a * b} 2"])
    async def test_more_than_one_token_besides_the_parameters_is_still_refused(
        self, asc_state: SessionState, work_dir: Path, value: str
    ):
        asc = _write_sheet(work_dir / "split.asc", "SYMBOL res 100 100 R0", "SYMATTR InstName R1")
        before = asc.read_bytes()
        with pytest.raises(NetlistError, match="whitespace"):
            await apply_one(
                asc_state, asc, {"op": "set_component_value", "reference": "R1", "value": value}
            )
        assert asc.read_bytes() == before


@pytest.mark.asyncio
class TestSetComponentValueCreatesMissingValue:
    """Regression: set_component_value on a component added without a Value slot
    used to fail 'Component(s) not found' (the component existed). It must create
    the Value line — symmetric with add_component(value=)."""

    async def test_standalone_set_value_creates_missing_value_line(
        self, asc_state: SessionState, asc_file: Path
    ):
        from spicelib import AscEditor

        await add_component(asc_state, asc_file, "R9", "res", 400, 400)
        result = await apply_one(
            asc_state, asc_file, {"op": "set_component_value", "reference": "R9", "value": "22k"}
        )
        assert result["reference"] == "R9"
        assert str(AscEditor(str(asc_file)).get_component_value("R9")) == "22k"

    async def test_set_value_after_a_valueless_add_in_one_edit(
        self, asc_state: SessionState, asc_file: Path
    ):
        from spicelib import AscEditor

        data = await apply_ops(
            asc_state,
            asc_file.name,
            [
                {"op": "add_component", "reference": "R8", "symbol": "res", "x": 500, "y": 400},
                {"op": "set_component_value", "reference": "R8", "value": "33k"},
            ],
        )
        assert data["commit_state"] == "committed"
        assert str(AscEditor(str(asc_file)).get_component_value("R8")) == "33k"


@pytest.mark.asyncio
class TestSetAttributeAllowlist:
    """set_component_attribute rejects unknown attribute names."""

    async def test_rejects_typo(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="Unknown attribute"):
            await apply_one(
                asc_state,
                asc_file,
                {
                    "op": "set_component_attribute",
                    "reference": "R1",
                    "attribute": "NotARealAttr",
                    "value": "x",
                },
            )

    async def test_suggests_canonical_for_case_typo(self, asc_state: SessionState, asc_file: Path):
        with pytest.raises(NetlistError, match="Did you mean 'SpiceLine'"):
            await apply_one(
                asc_state,
                asc_file,
                {
                    "op": "set_component_attribute",
                    "reference": "R1",
                    "attribute": "spiceline",
                    "value": "x",
                },
            )

    async def test_accepts_spiceline(self, asc_state: SessionState, asc_file: Path):
        # The canonical name still works, and the value reaches the sheet.
        from spicelib import AscEditor

        await apply_one(
            asc_state,
            asc_file,
            {
                "op": "set_component_attribute",
                "reference": "R1",
                "attribute": "SpiceLine",
                "value": "tc=10ppm",
            },
        )
        r1 = AscEditor(str(asc_file)).get_component("R1")
        assert r1.attributes["SpiceLine"] == "tc=10ppm"


@pytest.mark.asyncio
class TestInstancePrefix:
    """A part's own Prefix sets the element letter it netlists as, on both
    builds (recorded: ``export/instance_prefix``), so it is an attribute the
    ops accept rather than refuse as a symbol property."""

    async def test_a_prefix_is_written_upper_case_and_names_the_element(
        self, asc_state: SessionState, asc_file: Path
    ):
        from ltspice_mcp.lib.schematic_ops import element_class

        result = await apply_one(
            asc_state,
            asc_file,
            {
                "op": "set_component_attribute",
                "reference": "R1",
                "attribute": "Prefix",
                "value": "x",
            },
        )
        assert result["changed"] == {"Prefix": {"was": None, "now": "X"}}
        assert b"SYMATTR Prefix X" in asc_file.read_bytes()  # noqa: ASYNC240
        editor = open_editor(asc_file, asc_state.symbols.for_sheet(asc_file))
        assert editor.get_component("R1").attributes["Prefix"] == "X"
        assert element_class(editor, "R1") == "X"

    async def test_clearing_a_prefix_gives_the_part_its_symbols_letter_back(
        self, asc_state: SessionState, asc_file: Path
    ):
        from ltspice_mcp.lib.schematic_ops import element_class

        op = {"op": "set_component_attribute", "reference": "R1", "attribute": "Prefix"}
        await apply_one(asc_state, asc_file, {**op, "value": "C"})
        await apply_one(asc_state, asc_file, {**op, "value": ""})
        editor = open_editor(asc_file, asc_state.symbols.for_sheet(asc_file))
        assert "Prefix" not in editor.get_component("R1").attributes
        assert element_class(editor, "R1") == "R"

    async def test_a_prefix_that_is_no_element_letter_is_refused(
        self, asc_state: SessionState, asc_file: Path
    ):
        original = asc_file.read_bytes()  # noqa: ASYNC240
        with pytest.raises(NetlistError, match="element letter"):
            await apply_one(
                asc_state,
                asc_file,
                {
                    "op": "set_component_attribute",
                    "reference": "R1",
                    "attribute": "Prefix",
                    "value": "1",
                },
            )
        assert asc_file.read_bytes() == original  # noqa: ASYNC240

    async def test_a_part_placed_with_a_prefix_netlists_as_that_element(
        self, asc_state: SessionState, asc_file: Path
    ):
        from ltspice_mcp.lib.schematic_ops import element_class

        await add_component(
            asc_state,
            asc_file,
            "R9",
            "res",
            600,
            600,
            value="mysub",
            attributes={"Prefix": "X"},
        )
        editor = open_editor(asc_file, asc_state.symbols.for_sheet(asc_file))
        assert element_class(editor, "R9") == "X"

    @pytest.mark.parametrize(("prefix", "warned"), [(None, False), ("X", True)])
    async def test_the_level_label_check_reads_the_parts_element_letter(
        self, asc_state: SessionState, asc_file: Path, prefix: str | None, warned: bool
    ):
        """A resistor named X9 netlists as R§X9, no subcircuit, so a Value of
        Level.2 is a resistor's value; with its own Prefix X it is a
        subcircuit call, and the sheet says the complexity label is no value."""
        attributes = {"Prefix": prefix} if prefix else None
        await add_component(asc_state, asc_file, "X9", "res", 600, 600, attributes=attributes)
        await apply_one(
            asc_state,
            asc_file,
            {"op": "set_component_value", "reference": "X9", "value": "Level.2"},
        )
        data = await run_verify_circuit(
            asc_state, path=str(asc_file), checks=["quality"], render=False
        )
        said = [f for f in data.get("findings", []) if f["rule_id"] == "subcircuit_value_slot"]
        assert bool(said) is warned


class TestReferences:
    """LTspice compares references without case, and neither build netlists a
    sheet that repeats one (recorded: ``connectivity/shared_reference`` and
    ``connectivity/shared_reference_case``)."""

    async def test_no_part_is_added_under_another_parts_reference_in_any_case(
        self, asc_state: SessionState, asc_file: Path
    ):
        before = asc_file.read_bytes()  # noqa: ASYNC240
        add = {"op": "add_component", "reference": "r1", "symbol": "res", "x": 800, "y": 800}
        with pytest.raises(
            NetlistError,
            match=r"Component 'R1' already exists in Draft1\.asc\. LTspice compares "
            r"references without case, so 'r1' names it too\.",
        ):
            await apply_one(asc_state, asc_file, add)
        assert asc_file.read_bytes() == before  # noqa: ASYNC240

    async def test_setting_a_parts_name_renames_it(self, asc_state: SessionState, asc_file: Path):
        rename = {"op": "set_component_attribute", "reference": "R1", "attribute": "InstName"}
        result = await apply_one(asc_state, asc_file, {**rename, "value": "R9"})
        assert result["changed"] == {"InstName": {"was": "R1", "now": "R9"}}
        text = asc_file.read_bytes().decode("latin-1")  # noqa: ASYNC240
        assert [line for line in text.splitlines() if "InstName" in line] == [
            "SYMATTR InstName C1",
            "SYMATTR InstName R9",
            "SYMATTR InstName V1",
        ]

    async def test_no_part_is_renamed_to_another_parts_reference_in_any_case(
        self, asc_state: SessionState, asc_file: Path
    ):
        before = asc_file.read_bytes()  # noqa: ASYNC240
        rename = {"op": "set_component_attribute", "reference": "R1", "attribute": "InstName"}
        with pytest.raises(
            NetlistError,
            match=r"Refused to rename R1 to c1: 'C1' already names a part\. LTspice "
            r"compares references without case, so 'c1' names it too\.",
        ):
            await apply_one(asc_state, asc_file, {**rename, "value": "c1"})
        assert asc_file.read_bytes() == before  # noqa: ASYNC240


@pytest.mark.asyncio
class TestNetConflictInWirePins:
    """wire_pins detects shorts between two named nets."""

    async def test_refuses_named_net_short(self, asc_state: SessionState):
        # Build a clean schematic with two resistors on disjoint named nets,
        # then try to wire them together.

        blank_sheet_file(asc_state, "net_conflict_test")
        await add_component(asc_state, _sheet("net_conflict_test.asc"), "R1", "res", 100, 100)
        await add_component(asc_state, _sheet("net_conflict_test.asc"), "R2", "res", 300, 100)
        # The test fixture's stripped 'res' symbol uses numeric pin names.
        await add_net_label(asc_state, _sheet("net_conflict_test.asc"), "LEFT", pin="R1.1")
        await add_net_label(asc_state, _sheet("net_conflict_test.asc"), "RIGHT", pin="R2.1")
        with pytest.raises(NetlistError, match="Net-label conflict"):
            await wire_pins(asc_state, _sheet("net_conflict_test.asc"), "R1.1", "R2.1")

    async def test_the_named_remedy_is_one_add_net_label_accepts(self, asc_state: SessionState):
        # The refusal used to send the caller to add_net_label "to merge them
        # deliberately", which refuses the same merge. The remedy it names now
        # is one the label op carries out.
        blank_sheet_file(asc_state, "net_remedy")
        sheet = _sheet("net_remedy.asc")
        await add_component(asc_state, sheet, "R1", "res", 100, 100)
        await add_component(asc_state, sheet, "R2", "res", 300, 100)
        left = await add_net_label(asc_state, sheet, "LEFT", pin="R1.1")
        await add_net_label(asc_state, sheet, "RIGHT", pin="R2.1")
        with pytest.raises(NetlistError) as exc_info:
            await wire_pins(asc_state, sheet, "R1.1", "R2.1")
        assert "add_net_label op to merge" not in str(exc_info.value)
        assert "remove_net_label" in str(exc_info.value)
        with pytest.raises(NetlistError, match="shorting them together"):
            await add_net_label(asc_state, sheet, "RIGHT", pin="R1.1")
        await apply_one(
            asc_state, sheet, {"op": "remove_net_label", "x": left["x"], "y": left["y"]}
        )
        await add_net_label(asc_state, sheet, "RIGHT", pin="R1.1")
        assert await _net_pins(asc_state, sheet, "R1.1") == {"R1.1", "R2.1"}


@pytest.mark.asyncio
class TestAddNetLabelJoins:
    """add_net_label refused any second name on a labelled network, even one
    that names nothing else and so shorts nothing. It now refuses only a label
    that joins two named nets."""

    async def test_a_second_name_for_a_net_is_accepted_and_the_sheet_says_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "alias.asc", *_RAIL)
        await add_net_label(asc_state, asc, "rail", x=96, y=196)
        await add_net_label(asc_state, asc, "vdd_alias", x=288, y=196)
        (found,) = _found(asc_state, asc, "net_with_two_names")
        assert found.facts == {"names": ("rail", "vdd_alias")}
        assert await _net_pins(asc_state, asc, "R1.1") == {"R1.1", "R2.1"}

    @pytest.mark.parametrize(("there", "added"), [("other", "other"), ("OUT", "out")])
    async def test_a_name_another_net_carries_is_refused(
        self, asc_state: SessionState, work_dir: Path, there: str, added: str
    ):
        """In any case: names that differ only in case are one name (the
        ``node-name-case`` recording)."""
        asc = _write_sheet(work_dir / f"merge_{added}.asc", *_RAIL, _res("R3", 400, 100))
        await add_net_label(asc_state, asc, "rail", x=96, y=196)
        await add_net_label(asc_state, asc, there, pin="R3.1")
        before = asc.read_bytes()
        with pytest.raises(NetlistError, match="shorting them together") as exc_info:
            await add_net_label(asc_state, asc, added, x=288, y=196)
        assert f"['{there}']" in str(exc_info.value) and "['rail']" in str(exc_info.value)
        assert asc.read_bytes() == before

    async def test_a_label_at_a_crossing_of_two_named_nets_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A label at a crossing joins both wires (t_junctions/label_at_crossing),
        # so a new name there shorts the two named nets even though neither
        # carried it.
        asc = _write_sheet(
            work_dir / "cross_label.asc",
            "WIRE 0 96 192 96",
            "WIRE 96 0 96 192",
            "FLAG 0 96 h_net",
            "FLAG 96 0 v_net",
        )
        with pytest.raises(NetlistError, match="shorting them together"):
            await add_net_label(asc_state, asc, "joined", x=96, y=96)


@pytest.mark.asyncio
class TestNamesThatDifferOnlyInCase:
    """LTspice makes one node of two names that differ only in case (the
    ``node-name-case`` and ``net-naming`` recordings), so ``OUT`` and ``out``
    are one name to every check that compares names, as two ``OUT`` labels
    are."""

    async def test_a_label_in_another_case_is_no_second_name(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "case_alias.asc", *_RAIL)
        await add_net_label(asc_state, asc, "VOUT", x=96, y=196)
        assert "warnings" not in await add_net_label(asc_state, asc, "vout", x=288, y=196)
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": "R1.1"})
        # Not shorted, so the reply leaves out the false flag.
        assert (data["labels"], "is_shorted" in data) == (["VOUT", "vout"], False)

    async def test_a_net_name_finds_its_label_in_another_case(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "case_find.asc", _res("R1", 96, 244), _res("R2", 288, 244))
        await add_net_label(asc_state, asc, "OUT", pin="R1.1")
        await wire_pins(asc_state, asc, "net:out", "R2.1")
        assert _wire_segments(asc) == [((96, 196), (288, 196))]
        assert await _net_pins(asc_state, asc, "net:out") == {"R1.1", "R2.1"}

    async def test_a_route_between_nets_named_in_two_cases_is_drawn(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "case_route.asc", _res("R1", 96, 244), _res("R2", 288, 244))
        await add_net_label(asc_state, asc, "VOUT", pin="R1.1")
        await add_net_label(asc_state, asc, "Vout", pin="R2.1")
        assert (await wire_pins(asc_state, asc, "R1.1", "R2.1"))["wire_count"] == 1
        assert _wire_segments(asc) == [((96, 196), (288, 196))]


@pytest.mark.asyncio
class TestAGroundLabelInAnyCase:
    """LTspice exports a ``GND`` label, in any case, as node 0 (the
    ``gnd_label`` and ``gnd_label_lower_case`` recordings), so it is ground
    wherever ``0`` is: one net with every other ground, and no name that a
    named net it grounds would be shorted to."""

    async def test_the_net_of_a_gnd_label_is_the_ground_net(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "gnd_trace.asc",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
            _res("R3", 480, 244),
            "WIRE 480 196 560 196",
            "FLAG 96 292 GND",
            "FLAG 288 292 0",
            "FLAG 480 196 a",
            "FLAG 560 196 gnd",
        )
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": "net:GND"})
        assert {f"{p['reference']}.{p['pin']}" for p in data["pins"]} == {"R1.2", "R2.2", "R3.1"}
        assert (data["labels"], "is_shorted" in data) == (["0", "GND", "a", "gnd"], False)

    async def test_ground_by_name_on_a_named_net_is_no_second_name(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "gnd_named.asc", *_RAIL)
        await add_net_label(asc_state, asc, "rail", x=96, y=196)
        assert "warnings" not in await add_net_label(asc_state, asc, "GND", x=288, y=196)

    async def test_a_route_from_a_named_net_to_a_gnd_label_grounds_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "gnd_route.asc", _res("R1", 96, 244), _res("R2", 288, 244))
        await add_net_label(asc_state, asc, "a", pin="R1.1")
        await add_net_label(asc_state, asc, "Gnd", pin="R2.1")
        assert (await wire_pins(asc_state, asc, "R1.1", "R2.1"))["wire_count"] == 1


@pytest.mark.asyncio
class TestATieBetweenOnePartsPinsWithSomethingOnIt:
    """LTspice keeps a straight wire between two pins of one part when a label
    or a ground flag is on it, on its interior or at a vertex in line (the
    ``same-instance-wire`` recordings), and drops it when a label is only at a
    pin. R1's pins are at (200,152) and (200,248)."""

    async def test_a_label_on_the_wire_keeps_it(self, asc_state: SessionState, work_dir: Path):
        asc = _write_sheet(
            work_dir / "tie_label.asc",
            _res("R1", 200, 200),
            "WIRE 200 152 200 248",
            "FLAG 200 200 m",
        )
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": "R1.1"})
        assert {f"{p['reference']}.{p['pin']}" for p in data["pins"]} == {"R1.1", "R1.2"}
        assert "warnings" not in data
        kinds = {row["kind"] for row in structured_warnings(load_editor(asc_state, asc))}
        assert "dropped_wire" not in kinds

    async def test_a_label_at_a_pin_does_not(self, asc_state: SessionState, work_dir: Path):
        asc = _write_sheet(
            work_dir / "tie_pin_label.asc",
            _res("R1", 200, 200),
            "WIRE 200 152 200 248",
            "FLAG 200 152 m",
        )
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": "R1.1"})
        assert any("LTspice drops that wire" in warning for warning in data["warnings"])
        kinds = {row["kind"] for row in structured_warnings(load_editor(asc_state, asc))}
        assert "dropped_wire" in kinds

    async def test_a_route_past_a_ground_flag_of_its_own_net_is_drawn(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "tie_ground.asc", _res("R1", 200, 200), "FLAG 200 152 0", "FLAG 200 200 0"
        )
        drawn = await wire_pins(asc_state, asc, "R1.1", "R1.2")
        assert drawn["wire_count"] == 1
        assert await _net_pins(asc_state, asc, "R1.2") == {"R1.1", "R1.2"}


@pytest.mark.asyncio
class TestRemoveComponentNoFalseOrphans:
    """A wire left on a removed pin is said to hang only when no other
    component still owns that pin."""

    async def test_other_component_pin_not_flagged(self, asc_state: SessionState):
        # R3 sits exactly on R1, so after R3 goes the R1.2-R2.1 wire still ends
        # on a pin (R1.2 at (200,248)). Once R1 goes too, nothing owns that end.
        await build_sheet(
            asc_state,
            "orphans",
            [
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 200, "y": 200},
                {"op": "add_component", "reference": "R2", "symbol": "res", "x": 200, "y": 400},
                {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.1"},
                {"op": "add_component", "reference": "R3", "symbol": "res", "x": 200, "y": 200},
            ],
        )
        remove = {"op": "remove_component"}
        loose = "Wire end at (200,248) meets no pin, net label, or other wire"
        shared = await apply_ops(asc_state, "orphans.asc", [{**remove, "reference": "R3"}])
        assert shared["commit_state"] == "committed"
        assert loose not in shared["warnings"]

        alone = await apply_ops(asc_state, "orphans.asc", [{**remove, "reference": "R1"}])
        assert alone["commit_state"] == "committed"
        assert loose in alone["warnings"]


@pytest.mark.asyncio
class TestAddComponentOpEntry:
    """The op runner's own entry for add_component: the placed pins and the
    bounding box. That it lies over another part is the finished sheet's to say."""

    async def test_add_component_result_includes_placed_geometry(self, asc_state: SessionState):
        blank_sheet_file(asc_state, "batch_geometry")
        view = await batch_view(
            asc_state,
            _sheet("batch_geometry.asc"),
            [
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 100, "y": 100},
                {"op": "add_component", "reference": "R2", "symbol": "res", "x": 100, "y": 100},
            ],
        )
        added = view["results"][1]
        # Fixture res pins sit 48 above and below the origin; the box spans
        # the 32-wide body and both pin leads.
        assert [(p["x"], p["y"]) for p in added["pins"]] == [(100, 52), (100, 148)]
        assert added["bounding_box"] == {"x": 84, "y": 52, "width": 32, "height": 96}
        assert "warnings" not in added
        assert [
            row["message"]
            for row in view["validation_warnings"]
            if row["kind"] == "symbol_overlap"
        ] == ["R1 and R2: bounding boxes share a 32x96 region at (84,52)"]


@pytest.mark.asyncio
class TestRemoveWireAndNetLabelOps:
    """The remove_wire / remove_net_label / remove_directive ops."""

    async def test_remove_wire_by_endpoints_and_label_by_pin_and_xy(
        self, asc_state: SessionState, work_dir: Path
    ):

        blank_sheet_file(asc_state, "rm_ops")
        # Build R1 + C1, wire R1.2 → C1.1, label R1.1 by pin, and place a
        # second label at an explicit coordinate.
        build = await batch_view(
            asc_state,
            _sheet("rm_ops.asc"),
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "add_component",
                    "reference": "R1",
                    "symbol": "res",
                    "x": 128,
                    "y": 128,
                },
                {
                    "op": "add_component",
                    "reference": "C1",
                    "symbol": "cap",
                    "x": 128,
                    "y": 320,
                },
                {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "C1.1"},
                {"op": "add_net_label", "net": "in", "pin": "R1.1"},
                {"op": "add_net_label", "net": "spare", "x": 512, "y": 512},
            ],
            stop_on_error=True,
        )
        assert build["saved"] is True

        # read_circuit must expose wire segments for discovery/removal.
        rsc = _sheet_facts(asc_state, "rm_ops.asc")
        assert rsc["wires"], "read_circuit should list wire segments"
        wire = rsc["wires"][0]
        # Label coordinates for the by-pin removal target.
        in_label = next(lbl for lbl in rsc["labels"] if lbl["text"] == "in")

        data = await batch_view(
            asc_state,
            _sheet("rm_ops.asc"),
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "remove_wire",
                    "x1": wire["x1"],
                    "y1": wire["y1"],
                    "x2": wire["x2"],
                    "y2": wire["y2"],
                },
                {"op": "remove_net_label", "pin": "R1.1"},
                {"op": "remove_net_label", "x": 512, "y": 512},
            ],
            stop_on_error=True,
        )
        assert data["saved"] is True
        assert data["failed_count"] == 0
        # Each op reports what it removed.
        by_op = {r["op"]: r for r in data["results"]}
        assert by_op["remove_wire"]["removed"] == 1
        # The by-pin removal must land on the "in" label coordinate.
        assert by_op["remove_net_label"]["ok"] is True

        rsc2 = _sheet_facts(asc_state, "rm_ops.asc")
        assert rsc2["wire_count"] == 0
        assert not rsc2["wires"]
        remaining = {lbl["text"] for lbl in rsc2["labels"]}
        assert "in" not in remaining
        assert "spare" not in remaining
        # Sanity: the removed label coordinate is gone.
        assert not any(
            lbl["x"] == in_label["x"] and lbl["y"] == in_label["y"] for lbl in rsc2["labels"]
        )

    async def _wired_pair(self, asc_state: SessionState, name: str) -> dict:
        """R1.2 wired to C1.1 — one connection, drawn once."""

        blank_sheet_file(asc_state, name)
        await batch_view(
            asc_state,
            _sheet(f"{name}.asc"),
            [  # type: ignore[arg-type]
                {
                    "op": "add_component",
                    "reference": "R1",
                    "symbol": "res",
                    "x": 128,
                    "y": 128,
                },
                {
                    "op": "add_component",
                    "reference": "C1",
                    "symbol": "cap",
                    "x": 128,
                    "y": 320,
                },
                {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "C1.1"},
            ],
            stop_on_error=True,
        )
        read = _sheet_facts(asc_state, f"{name}.asc")
        return read["wires"][0]

    async def test_removing_a_duplicated_connection_is_refused_by_the_pin_it_would_float(
        self, asc_state: SessionState, work_dir: Path
    ):
        """ "Delete the duplicate" and "delete the connection" are the same
        request when a segment is drawn twice, and one measured session lost a
        cap to it. Refuse, and name the pin that would be left hanging."""
        wire = await self._wired_pair(asc_state, "dup_load_bearing")
        path = work_dir / "dup_load_bearing.asc"
        path.write_text(
            path.read_text() + f"WIRE {wire['x1']} {wire['y1']} {wire['x2']} {wire['y2']}\n"
        )

        data = await batch_view(
            asc_state,
            _sheet("dup_load_bearing.asc"),
            [
                {  # type: ignore[list-item]
                    "op": "remove_wire",
                    "x1": wire["x1"],
                    "y1": wire["y1"],
                    "x2": wire["x2"],
                    "y2": wire["y2"],
                }
            ],
            stop_on_error=True,
        )
        assert data["saved"] is False
        error = data["results"][0]["error"]
        assert "2 copies" in error
        assert "split the net" in error
        assert "R1.2" in error or "C1.1" in error

        after = _sheet_facts(asc_state, "dup_load_bearing.asc")
        assert after["wire_count"] == 2, "the refusal must leave the sheet alone"

    async def test_removing_a_duplicated_bridge_between_wired_stubs_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The cut that hurts can leave every pin still touching a wire: two
        stubs, each attached to its pin, joined only by a duplicated bridge.
        A floating-pin scan blesses that removal; the sheet's nets must not."""
        wire = await self._wired_pair(asc_state, "dup_bridge")
        x = int(wire["x1"])
        lo, hi = sorted((int(wire["y1"]), int(wire["y2"])))
        m1, m2 = lo + 32, lo + 64
        path = work_dir / "dup_bridge.asc"
        original_line = f"WIRE {wire['x1']} {wire['y1']} {wire['x2']} {wire['y2']}"
        rebuilt = path.read_text().replace(
            original_line,
            f"WIRE {x} {lo} {x} {m1}\n"
            f"WIRE {x} {m1} {x} {m2}\n"
            f"WIRE {x} {m1} {x} {m2}\n"
            f"WIRE {x} {m2} {x} {hi}",
        )
        assert rebuilt != path.read_text(), "helper wire line not found to rewrite"
        path.write_text(rebuilt)

        data = await batch_view(
            asc_state,
            _sheet("dup_bridge.asc"),
            [
                {"op": "remove_wire", "x1": x, "y1": m1, "x2": x, "y2": m2}  # type: ignore[list-item]
            ],
            stop_on_error=True,
        )
        assert data["saved"] is False
        error = data["results"][0]["error"]
        assert "split the net" in error
        assert "R1.2" in error or "C1.1" in error

        after = _sheet_facts(asc_state, "dup_bridge.asc")
        assert after["wire_count"] == 4, "the refusal must leave the sheet alone"

    async def test_removing_a_redundant_duplicated_segment_takes_every_copy(
        self, asc_state: SessionState, work_dir: Path
    ):
        """Nothing floats when the segment carried nothing, so both copies go."""
        await self._wired_pair(asc_state, "dup_redundant")
        path = work_dir / "dup_redundant.asc"
        path.write_text(path.read_text() + "WIRE 900 900 964 900\nWIRE 964 900 900 900\n")

        data = await batch_view(
            asc_state,
            _sheet("dup_redundant.asc"),
            [
                {"op": "remove_wire", "x1": 900, "y1": 900, "x2": 964, "y2": 900}  # type: ignore[list-item]
            ],
            stop_on_error=True,
        )
        assert data["saved"] is True
        assert data["results"][0]["removed"] == 2

    async def test_the_wire_then_duplicate_then_remove_sequence_keeps_the_pin_connected(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The measured sequence, end to end: route, route again, then act on
        what the response says. The repeat reports the segments as already
        present instead of warning about a duplicate, so there is nothing to
        clean up and the connection survives."""
        wire = await self._wired_pair(asc_state, "dup_sequence")

        data = await batch_view(
            asc_state,
            _sheet("dup_sequence.asc"),
            [{"op": "wire_pins", "from_pin": "R1.2", "to_pin": "C1.1"}],
            stop_on_error=True,
        )
        assert data["results"][0]["wire_count"] == 0
        assert data["results"][0]["already_present"]
        kinds = {w["kind"] for w in data.get("validation_warnings", [])}
        assert "duplicate_wire" not in kinds

        after = _sheet_facts(asc_state, "dup_sequence.asc")
        assert after["wire_count"] == 1
        assert after["wires"][0] == wire

    async def test_remove_wire_no_match_raises(self, asc_state: SessionState, work_dir: Path):

        blank_sheet_file(asc_state, "rm_nomatch")
        # stop_on_error default True: a no-match remove aborts the transaction.
        data = await batch_view(
            asc_state,
            _sheet("rm_nomatch.asc"),
            [{"op": "remove_wire", "x1": 0, "y1": 0, "x2": 16, "y2": 0}],
            stop_on_error=True,
        )
        assert data["saved"] is False
        assert data["failed_count"] == 1
        assert data["results"][0]["error"] == (
            "No wire to remove: no wire has an end at (0,0) or (16,0). To see the wires of "
            'a net with their ends, call inspect(queries=[{"kind": "net", "path": <sheet>, '
            '"at": [<x>, <y>]}]) on a point of it.'
        )

    async def test_remove_net_label_no_match_raises(self, asc_state: SessionState, work_dir: Path):

        blank_sheet_file(asc_state, "rm_lbl_nomatch")
        data = await batch_view(
            asc_state,
            _sheet("rm_lbl_nomatch.asc"),
            [{"op": "remove_net_label", "x": 999, "y": 999}],
            stop_on_error=True,
        )
        assert data["saved"] is False
        assert data["failed_count"] == 1
        assert data["results"][0]["error"] == (
            "No net label at (999,999), and nothing else is there. To see the labels of a "
            'net with their points, call inspect(queries=[{"kind": "net", "path": <sheet>, '
            '"at": [<x>, <y>]}]) on a point of it.'
        )

    async def test_remove_directive_round_trip(self, asc_state: SessionState, work_dir: Path):

        blank_sheet_file(asc_state, "rm_dir")
        # add_directive then remove_directive is the inverse pair the closure
        # test requires — exercise it end to end so the op actually edits.
        add = await batch_view(
            asc_state,
            _sheet("rm_dir.asc"),
            [{"op": "add_directive", "instruction": ".tran 1m"}],
            stop_on_error=True,
        )
        assert add["saved"] is True
        read = _sheet_facts(asc_state, "rm_dir.asc")
        assert any(".tran 1m" in d for d in read["directives"])

        data = await batch_view(
            asc_state,
            _sheet("rm_dir.asc"),
            [{"op": "remove_directive", "instruction": ".tran 1m"}],
            stop_on_error=True,
        )
        assert data["saved"] is True
        assert data["failed_count"] == 0
        assert data["results"][0]["removed_texts"] == [
            {"kind": "directive", "text": ".tran 1m", "x": 16, "y": 16}
        ]

        read2 = _sheet_facts(asc_state, "rm_dir.asc")
        assert not any(".tran 1m" in d for d in read2["directives"])

    @pytest.mark.parametrize("kind", ["directive", "comment"])
    @pytest.mark.parametrize("newline", ["\n", "\r\n", "\\n"])
    async def test_remove_directive_matches_the_text_it_was_added_with(
        self, asc_state: SessionState, work_dir: Path, kind: str, newline: str
    ):
        # A TEXT record holds a line break as a "\n" escape, so the text a
        # caller added on two lines is removed by that same text, with either
        # line ending, or by the escape the file holds.
        blank_sheet_file(asc_state, "rm_multi")
        text = ".param a=1\n.param b=2" if kind == "directive" else "first line\nsecond line"
        await batch_view(
            asc_state,
            _sheet("rm_multi.asc"),
            [{"op": "add_directive", "instruction": text, "kind": kind}],
            stop_on_error=True,
        )
        assert text.replace("\n", "\\n") in _sheet("rm_multi.asc").read_text(encoding="utf-8")

        data = await batch_view(
            asc_state,
            _sheet("rm_multi.asc"),
            [{"op": "remove_directive", "instruction": text.replace("\n", newline)}],
            stop_on_error=True,
        )
        assert data["failed_count"] == 0, data["results"]
        assert data["saved"] is True
        assert "TEXT" not in _sheet("rm_multi.asc").read_text(encoding="utf-8")

    async def test_remove_directive_no_match_raises(self, asc_state: SessionState, work_dir: Path):

        blank_sheet_file(asc_state, "rm_dir_nomatch")
        data = await batch_view(
            asc_state,
            _sheet("rm_dir_nomatch.asc"),
            [{"op": "remove_directive", "instruction": ".tran 999"}],
            stop_on_error=True,
        )
        assert data["saved"] is False
        assert data["failed_count"] == 1
        assert "No directive or comment" in data["results"][0]["error"]

    async def test_remove_directive_is_exact_not_substring(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The inverse must match the full directive text, not a substring:
        # removing ".tran 1" must NOT delete ".tran 10m" (spicelib's matcher
        # would, silently corrupting the simulation setup).

        blank_sheet_file(asc_state, "rm_substr")
        await batch_view(
            asc_state,
            _sheet("rm_substr.asc"),
            [{"op": "add_directive", "instruction": ".tran 10m"}],
            stop_on_error=True,
        )
        data = await batch_view(
            asc_state,
            _sheet("rm_substr.asc"),
            [{"op": "remove_directive", "instruction": ".tran 1"}],
            stop_on_error=True,
        )
        # ".tran 1" is a substring of ".tran 10m" but not an exact match: refuse.
        assert data["saved"] is False
        assert data["failed_count"] == 1
        assert "No directive or comment" in data["results"][0]["error"]
        read = _sheet_facts(asc_state, "rm_substr.asc")
        assert any(".tran 10m" in d for d in read["directives"])

    async def test_remove_directive_removes_every_copy_and_names_each(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A text names every record it matches, as move selects them, and the
        # reply lists each record it took.

        blank_sheet_file(asc_state, "rm_dup")
        await batch_view(
            asc_state,
            _sheet("rm_dup.asc"),
            [  # type: ignore[arg-type]
                {"op": "add_directive", "instruction": ".tran 1m"},
                {"op": "add_directive", "instruction": ".tran 1m"},
            ],
            stop_on_error=True,
        )
        res = await batch_view(
            asc_state,
            _sheet("rm_dup.asc"),
            [{"op": "remove_directive", "instruction": ".tran 1m"}],
            stop_on_error=True,
        )
        assert res["saved"] is True
        assert res["results"][0]["removed_texts"] == [
            {"kind": "directive", "text": ".tran 1m", "x": 16, "y": 16},
            {"kind": "directive", "text": ".tran 1m", "x": 16, "y": 32},
        ]
        read = _sheet_facts(asc_state, "rm_dup.asc")
        assert ".tran 1m" not in read["directives"]


#: A sheet's texts, each at a height of its own: two copies of one directive,
#: the directive in capitals, and two comments.
_TEXTS = (
    "TEXT 16 16 Left 2 !.tran 1m",
    "TEXT 16 48 Left 2 !.TRAN 1m",
    "TEXT 16 80 Left 2 ;see TRAN note",
    "TEXT 16 112 Left 2 !.tran 1m",
    "TEXT 16 144 Left 2 ;note",
)


@pytest.mark.parametrize(
    ("instruction", "heights"),
    [
        # A pattern is searched for anywhere in the text, in the case it is given.
        ("regex:tran", [16, 112]),
        ("regex:TRAN", [48, 80]),
        (r"regex:\.TRAN", [48]),
        (r"regex:(?i)\.tran", [16, 48, 112]),
        ("regex:^note", [144]),
        # A literal is the whole text, space around either ignored.
        (".tran 1m", [16, 112]),
        (" .tran 1m ", [16, 112]),
        ("note", [144]),
        (".TRAN 1M", []),
    ],
)
async def test_remove_directive_removes_the_texts_move_selects(
    asc_state: SessionState, work_dir: Path, instruction: str, heights: list[int]
):
    """One rule says which directives and comments a text names, for both ops
    and for both kinds of text. Each op is applied to a sheet of its own."""
    remove = {"op": "remove_directive", "instruction": instruction}
    move = {"op": "move", "dx": 1000, "dy": 0, "texts": [instruction]}
    removing = _write_sheet(work_dir / "texts.asc", *_TEXTS)
    moving = _write_sheet(work_dir / "texts_moved.asc", *_TEXTS)
    if not heights:
        for sheet, op in ((removing, remove), (moving, move)):
            with pytest.raises(NetlistError, match="No directive or comment matched"):
                await apply_one(asc_state, sheet, op)
        return

    removed = (await apply_one(asc_state, removing, remove))["removed_texts"]
    assert isinstance(removed, list)
    await apply_one(asc_state, moving, move)
    moved = [
        int(text.coord.Y) for text in open_editor(moving).directives if int(text.coord.X) == 1016
    ]
    assert [text["y"] for text in removed] == moved == heights


class TestReplaceDirective:
    """replace_directive changes one text and keeps its record: place, size,
    justification and kind."""

    @pytest.fixture(autouse=True)
    def _state(self, asc_state: SessionState) -> None:
        self.state = asc_state

    async def _apply(self, sheet: Path, instruction: str, text: str, **at: Any) -> dict:
        """Apply the op to the sheet through edit_schematic; a refusal raises,
        and nothing is written."""
        op = {"op": "replace_directive", "instruction": instruction, "text": text, **at}
        return await apply_one(self.state, sheet, op)

    async def _refused(self, sheet: Path, instruction: str, text: str, **at: Any) -> str:
        """The refusal's message, after checking the editor holds the texts it
        held: a refused op changes nothing, so a dry run's later ops see none."""
        before = [
            (text.text, text.coord.X, text.coord.Y) for text in open_editor(sheet).directives
        ]
        op = {"op": "replace_directive", "instruction": instruction, "text": text, **at}
        entries, _, editor = await run_ops(self.state, sheet, [op], stop_on_error=False)
        assert [(text.text, text.coord.X, text.coord.Y) for text in editor.directives] == before
        (entry,) = entries
        assert entry["ok"] is False
        return str(entry["error"])

    async def test_the_text_changes_and_its_record_stays(self, work_dir: Path):
        sheet = _write_sheet(
            work_dir / "replace.asc",
            "TEXT 32 48 VRight 3 !.tran 1m",
            "TEXT 32 96 Left 2 ;keep me",
        )
        result = await self._apply(sheet, r"regex:^\.tran", ".tran 2m")
        assert result["text"] == {
            "kind": "directive",
            "x": 32,
            "y": 48,
            "was": ".tran 1m",
            "now": ".tran 2m",
        }
        lines = sheet.read_text(encoding="utf-8").splitlines()
        assert "TEXT 32 48 VRight 3 !.tran 2m" in lines
        assert "TEXT 32 96 Left 2 ;keep me" in lines

    async def test_a_comment_stays_a_comment_and_line_breaks_read_as_breaks(self, work_dir: Path):
        sheet = _write_sheet(work_dir / "note.asc", "TEXT 16 16 Left 2 ;old\\nnote")
        result = await self._apply(sheet, "old\nnote", "new\nnote")
        assert result["text"]["kind"] == "comment"
        assert (result["text"]["was"], result["text"]["now"]) == ("old\nnote", "new\nnote")
        assert "TEXT 16 16 Left 2 ;new\\nnote" in sheet.read_text(encoding="utf-8")

    async def test_a_name_for_two_texts_is_refused_with_the_place_of_each(self, work_dir: Path):
        sheet = _write_sheet(work_dir / "two.asc", *_TEXTS)
        message = await self._refused(sheet, ".tran 1m", ".tran 2m")
        assert message.endswith(
            "names 2: '.tran 1m' at (16, 16); '.tran 1m' at (16, 112). "
            "Give the x and y of the one to change."
        )

    async def test_x_and_y_pick_one_of_two_identical_texts(self, work_dir: Path):
        sheet = _write_sheet(work_dir / "pick.asc", *_TEXTS)
        result = await self._apply(sheet, ".tran 1m", ".tran 2m", x=16, y=112)
        assert (result["text"]["x"], result["text"]["y"]) == (16, 112)
        lines = sheet.read_text(encoding="utf-8").splitlines()
        assert "TEXT 16 16 Left 2 !.tran 1m" in lines
        assert "TEXT 16 112 Left 2 !.tran 2m" in lines

    async def test_the_result_undoes_it_where_the_new_text_is_not_unique(self, work_dir: Path):
        """Applied again with its result's x and y, now as instruction and was
        as text, the op puts the sheet back, even when the new text is the same
        as another one."""
        sheet = _write_sheet(
            work_dir / "undo.asc", "TEXT 16 16 Left 2 !.tran 1m", "TEXT 16 48 Left 2 !.tran 2m"
        )
        # Lines, not bytes: the editor's save writes the platform's line ending.
        before = sheet.read_text(encoding="utf-8").splitlines()
        done = (await self._apply(sheet, ".tran 1m", ".tran 2m"))["text"]
        assert sheet.read_text(encoding="utf-8").splitlines() != before
        await self._apply(sheet, done["now"], done["was"], x=done["x"], y=done["y"])
        assert sheet.read_text(encoding="utf-8").splitlines() == before

    async def test_x_and_y_where_no_named_text_is_are_refused_with_where_they_are(
        self, work_dir: Path
    ):
        sheet = _write_sheet(work_dir / "where.asc", *_TEXTS)
        message = await self._refused(sheet, ".tran 1m", ".tran 2m", x=16, y=48)
        assert message == (
            "None of the texts '.tran 1m' names is anchored at (16, 48); they are "
            "'.tran 1m' at (16, 16); '.tran 1m' at (16, 112)."
        )

    async def test_x_without_y_is_refused(self, work_dir: Path):
        sheet = _write_sheet(work_dir / "half.asc", *_TEXTS)
        assert "x and y together" in await self._refused(sheet, ".tran 1m", ".tran 2m", x=16)

    async def test_a_long_list_of_matches_says_how_many_it_leaves_out(self, work_dir: Path):
        lines = [f"TEXT 16 {16 + 32 * i} Left 2 ;note" for i in range(12)]
        sheet = _write_sheet(work_dir / "many.asc", *lines)
        message = await self._refused(sheet, "note", "memo")
        assert "names 12: " in message
        assert "'note' at (16, 304); and 2 more. Give the x and y" in message

    async def test_a_name_for_no_text_is_refused_as_remove_directive_refuses_it(
        self, work_dir: Path
    ):
        sheet = _write_sheet(work_dir / "none.asc", *_TEXTS)
        message = await self._refused(sheet, ".ac", ".ac dec 10 1 1meg")
        assert message.startswith("No directive or comment matched '.ac'")

    async def test_a_directive_the_check_refuses_is_not_written(self, work_dir: Path):
        sheet = _write_sheet(
            work_dir / "meas.asc", "TEXT 16 16 Left 2 !.meas tran vmax MAX V(out)"
        )
        message = await self._refused(sheet, "regex:vmax", ".meas tran k MAX V(out)")
        assert message.startswith("Refusing directive '.meas tran k MAX V(out)'")
        assert "constants" in message

    async def test_a_measurement_with_a_parenthesis_left_open_is_not_written(self, work_dir: Path):
        # LTspice 26 refused the recorded one and ran nothing (log/meas_bad_syntax).
        sheet = _write_sheet(
            work_dir / "open.asc", "TEXT 16 16 Left 2 !.meas tran vmax MAX V(out)"
        )
        with pytest.raises(NetlistError, match=r"Refusing directive.*Add the \) that closes"):
            await self._apply(sheet, "regex:vmax", ".meas tran vmax MAX V(out")
        assert "!.meas tran vmax MAX V(out)" in sheet.read_text(encoding="utf-8")


async def test_removed_texts_read_line_breaks_as_breaks(asc_state: SessionState, work_dir: Path):
    """A TEXT record holds a line break as a ``\\n`` escape; removed_texts gives
    the text as it reads, with the break."""
    sheet = _write_sheet(work_dir / "multi.asc", "TEXT 16 16 Left 2 !.param a=1\\n.param b=2")
    op = {"op": "remove_directive", "instruction": r"regex:a=1"}
    (removed,) = (await apply_one(asc_state, sheet, op))["removed_texts"]
    assert removed["text"] == ".param a=1\n.param b=2"


async def test_a_text_reads_alike_in_the_ops_and_the_drawing(
    asc_state: SessionState, work_dir: Path
):
    """A Windows path in a TEXT record holds each backslash escaped, ``\\\\``, so
    the ``\\n`` inside ``\\\\new_models`` is no line break. remove_directive's
    removed_texts and replace_directive's was read it as the drawing and the
    sheet findings do (``decode_text_lines``), one line."""
    from ltspice_mcp.lib.schematic_scene import decode_text_lines

    record = ".include C:\\\\new_models\\\\x.lib"
    (drawn,) = decode_text_lines(record)
    sheet = _write_sheet(work_dir / "path.asc", f"TEXT 16 16 Left 2 !{record}")
    removing = _write_sheet(work_dir / "path_removed.asc", f"TEXT 16 16 Left 2 !{record}")
    replace = {"op": "replace_directive", "instruction": "regex:include", "text": ".include y.lib"}
    was = (await apply_one(asc_state, sheet, replace))["text"]["was"]
    remove = {"op": "remove_directive", "instruction": "regex:include"}
    (removed,) = (await apply_one(asc_state, removing, remove))["removed_texts"]
    assert was == removed["text"] == drawn == ".include C:\\new_models\\x.lib"


@pytest.mark.asyncio
class TestAddNetLabelOpValidation:
    """The add_net_label op is the public path now that the standalone tool is
    unregistered, so it must enforce the same rules: refuse a label that would
    short two different named nets, and surface duplicate-name / floating-
    placement warnings."""

    async def test_short_refused_via_batch(self, asc_state: SessionState):

        blank_sheet_file(asc_state, "lbl_short")
        # A label named after another net, placed on a net that already has a
        # name, merges the two at netlist time; it must be refused, not silently
        # saved. A name no other net carries only gives R1.1's net a second name.
        res = await batch_view(
            asc_state,
            _sheet("lbl_short.asc"),
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "add_component",
                    "reference": "R1",
                    "symbol": "res",
                    "x": 128,
                    "y": 128,
                },
                {
                    "op": "add_component",
                    "reference": "R2",
                    "symbol": "res",
                    "x": 400,
                    "y": 128,
                },
                {"op": "add_net_label", "net": "a", "pin": "R1.1"},
                {"op": "add_net_label", "net": "b", "pin": "R2.1"},
                {"op": "add_net_label", "net": "b", "pin": "R1.1"},
                {"op": "add_net_label", "net": "c", "pin": "R1.1"},
            ],
            stop_on_error=False,
        )
        results = {r["index"]: r for r in res["results"]}
        assert results[2]["ok"] is True  # net "a" placed
        assert results[3]["ok"] is True  # net "b" placed on R2
        assert results[4]["ok"] is False  # "b" on R1's net "a" would short — refused
        assert "short" in results[4]["error"].lower()
        assert results[5]["ok"] is True  # "c" names nothing else — a second name
        # Both labels are on the pin, where LTspice keeps the last.
        assert any(w["kind"] == "labels_on_one_point" for w in res["validation_warnings"])

    async def test_a_label_on_nothing_is_the_sheets_to_say(self, asc_state: SessionState):
        """The op places it and says nothing: it may be wired later in the batch."""
        blank_sheet_file(asc_state, "lbl_float")
        res = await batch_view(
            asc_state,
            _sheet("lbl_float.asc"),
            [{"op": "add_net_label", "net": "x", "x": 500, "y": 500}],
            stop_on_error=True,
        )
        op = res["results"][0]
        assert op["ok"] is True
        assert "warnings" not in op
        assert [row["message"] for row in res["validation_warnings"]] == [
            "Dangling label 'x' at (500,500), which LTspice leaves out of the netlist"
        ]

    async def test_duplicate_label_warning_via_batch(self, asc_state: SessionState):

        blank_sheet_file(asc_state, "lbl_dup")
        # Same name on two distinct (unwired) pins: not a short (the netlist merges
        # same-name labels into one net) — the only cost is that a later wire_pins
        # can't disambiguate, which the warning states without a scare.
        res = await batch_view(
            asc_state,
            _sheet("lbl_dup.asc"),
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "add_component",
                    "reference": "R1",
                    "symbol": "res",
                    "x": 128,
                    "y": 128,
                },
                {"op": "add_net_label", "net": "n1", "pin": "R1.1"},
                {"op": "add_net_label", "net": "n1", "pin": "R1.2"},
            ],
            stop_on_error=True,
        )
        op2 = res["results"][2]
        assert op2["ok"] is True
        # A second label of one name is how distant pins are tied; the
        # netlist merges them, so nothing is said of it.
        assert "warnings" not in op2


@pytest.mark.asyncio
class TestMoveRemoveOpWarnings:
    """What a move or a removal leaves on the sheet (a part over another, a
    wire on nothing) is the finished sheet's to say, never the op's."""

    async def _build_pair(self, asc_state: SessionState, name: str):

        blank_sheet_file(asc_state, name)
        # R1 above R2, wired R1.2 -> R2.1. Fixture res pins: 1=(x,y-48), 2=(x,y+48).
        return await batch_view(
            asc_state,
            _sheet(f"{name}.asc"),
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {
                    "op": "add_component",
                    "reference": "R1",
                    "symbol": "res",
                    "x": 200,
                    "y": 200,
                },
                {
                    "op": "add_component",
                    "reference": "R2",
                    "symbol": "res",
                    "x": 200,
                    "y": 400,
                },
                {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.1"},
            ],
            stop_on_error=True,
        )

    async def test_a_part_moved_onto_another_is_the_sheets_to_say(self, asc_state: SessionState):
        await self._build_pair(asc_state, "mv_overlap")
        res = await batch_view(
            asc_state,
            _sheet("mv_overlap.asc"),
            [{"op": "move_component", "reference": "R2", "x": 200, "y": 200}],
            stop_on_error=True,
        )
        op = res["results"][0]
        assert op["ok"] is True
        assert not [w for w in op.get("warnings", []) if "verlap" in w]
        assert [
            row["refs"] for row in res["validation_warnings"] if row["kind"] == "symbol_overlap"
        ] == [["R1", "R2"]]

    async def test_move_orphan_warning_via_op(self, asc_state: SessionState):
        await self._build_pair(asc_state, "mv_orphan")
        res = await batch_view(
            asc_state,
            _sheet("mv_orphan.asc"),
            [{"op": "move_component", "reference": "R1", "x": 600, "y": 200}],
            stop_on_error=True,
        )
        assert "warnings" not in res["results"][0]
        assert _loose_wire_ends(res) == [(200, 248)]

    async def test_remove_orphan_warning_then_cleanup_via_op(self, asc_state: SessionState):
        await self._build_pair(asc_state, "rm_orphan")
        # Remove without cleanup: the wire left on R1's former pin is a finding.
        res = await batch_view(
            asc_state,
            _sheet("rm_orphan.asc"),
            [{"op": "remove_component", "reference": "R1"}],
            stop_on_error=True,
        )
        assert "warnings" not in res["results"][0]
        assert _loose_wire_ends(res) == [(200, 248)]

    async def test_remove_cleanup_reports_deleted_via_op(self, asc_state: SessionState):
        await self._build_pair(asc_state, "rm_clean")
        res = await batch_view(
            asc_state,
            _sheet("rm_clean.asc"),
            [  # type: ignore[arg-type]  # pydantic validates dicts
                {"op": "remove_component", "reference": "R1", "cleanup_wires": True},  # type: ignore[arg-type]
            ],
            stop_on_error=True,
        )
        op = res["results"][0]
        assert op["removed_wires"] == [{"from": {"x": 200, "y": 248}, "to": {"x": 200, "y": 352}}]
        assert "warnings" not in op
        assert _loose_wire_ends(res) == []


def _loose_wire_ends(view: dict) -> list[tuple[int, int]]:
    """Where the finished sheet has a wire end on nothing."""
    return [
        (row["x"], row["y"])
        for row in view.get("validation_warnings", [])
        if row["kind"] == "dangling_wire_end"
    ]


class TestMidSegmentLabelDetected:
    """A label sitting mid-segment on a wire used to be invisible to
    ``wire_pins``'s endpoint-only label compare. The trace is segment-aware:
    a point anywhere along a wire, not only at an endpoint, joins its net.
    """

    def test_point_on_segment_horizontal(self) -> None:
        # Mid-x point on a horizontal wire.
        assert point_on_segment((150, 100), (100, 100), (200, 100))
        # Same y but outside x-range.
        assert not point_on_segment((300, 100), (100, 100), (200, 100))
        # Different y.
        assert not point_on_segment((150, 101), (100, 100), (200, 100))

    def test_point_on_segment_vertical(self) -> None:
        assert point_on_segment((100, 150), (100, 100), (100, 200))
        assert not point_on_segment((100, 250), (100, 100), (100, 200))
        assert not point_on_segment((101, 150), (100, 100), (100, 200))

    def test_named_labels_strips_ground(self) -> None:
        from ltspice_mcp.lib.connectivity import named_labels

        assert named_labels(frozenset({"OUTP", "0"})) == {"OUTP"}
        assert named_labels(frozenset({"0"})) == set()
        assert named_labels(frozenset()) == set()


# Sheets exported with LTspice 26.1.1 ``-netlist``, the fixture ``res.asy`` beside
# them so the export and these tests place every pin at the same coordinate.
# Each pins one way a wire, pin or label can touch a wire; the export's node
# names say which ones LTspice connects.
_T_JUNCTIONS = FIXTURES_DIR / "t_junctions"
_T_JUNCTION_CASES = sorted(p.stem for p in _T_JUNCTIONS.glob("*.asc"))


def _exported_nets(stem: str) -> list[set[str]]:
    """The pins LTspice put on each node, as ``REF.PIN`` sets.

    The fixture resistor's pin names equal its SpiceOrder, so the n-th node on
    an element card is pin ``n``.
    """
    nodes: dict[str, set[str]] = {}
    for comp in parse_netlist_graph(
        _T_JUNCTIONS / f"{stem}.net", reader=LTSPICE_READER
    ).components:
        for order, node in enumerate(comp.nodes, start=1):
            nodes.setdefault(node, set()).add(f"{comp.ref}.{order}")
    return list(nodes.values())


def _copy_t_junction_sheet(stem: str, work_dir: Path) -> Path:
    dest = work_dir / f"{stem}.asc"
    _copy_file(_T_JUNCTIONS / f"{stem}.asc", dest)
    return dest


async def _net_pins(state: SessionState, asc: Path, at: str | list[int]) -> set[str]:
    """``REF.PIN`` for every pin on the net at ``at``, read through inspect."""
    data = await inspect_one(state, {"kind": "net", "path": str(asc), "at": at})
    return {f"{p['reference']}.{p['pin']}" for p in data["pins"]}


@pytest.mark.asyncio
class TestTJunctionGroundTruth:
    """What connects where one wire, pin or label touches another wire, as
    LTspice's own netlister decides it."""

    @pytest.mark.parametrize("stem", _T_JUNCTION_CASES)
    async def test_net_trace_matches_the_ltspice_export(
        self, asc_state: SessionState, work_dir: Path, stem: str
    ):
        asc = _copy_t_junction_sheet(stem, work_dir)
        for exported in _exported_nets(stem):
            for pin in sorted(exported):
                assert await _net_pins(asc_state, asc, pin) == exported, f"{stem}: net at {pin}"

    @pytest.mark.parametrize("stem", [s for s in _T_JUNCTION_CASES if s.startswith("label_on_")])
    async def test_a_label_on_a_wire_interior_is_not_called_floating(
        self, asc_state: SessionState, work_dir: Path, stem: str
    ):
        # The export names the net after this label, so the op placing it must
        # not say LTspice will ignore it.
        asc = _copy_t_junction_sheet(stem, work_dir)
        (((x, y), name),) = [flag for flag in _flag_records(asc) if flag[1] != "0"]
        await apply_one(asc_state, asc, {"op": "remove_net_label", "x": x, "y": y})
        placed = await batch_view(
            asc_state, asc, [{"op": "add_net_label", "net": name, "x": x, "y": y}]
        )
        assert "warnings" not in placed["results"][0]
        assert "dangling_label" not in [
            row["kind"] for row in placed.get("validation_warnings", [])
        ]
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": "R1.1"})
        assert data["labels"] == [name]

    async def test_a_label_touching_nothing_is_still_called_floating(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _copy_t_junction_sheet("label_on_wire_interior", work_dir)
        placed = await batch_view(
            asc_state, asc, [{"op": "add_net_label", "net": "stray", "x": 192, "y": 112}]
        )
        assert [
            row["message"]
            for row in placed["validation_warnings"]
            if row["kind"] == "dangling_label"
        ] == ["Dangling label 'stray' at (192,112), which LTspice leaves out of the netlist"]

    @pytest.mark.parametrize(
        ("stem", "at", "wire", "exported_pin"),
        [
            # Left of the label, on the one wire that carries it.
            ("label_on_wire_interior", [144, 96], [96, 96, 288, 96], "R1.1"),
            # Where the stem lands on the rail, on the rail's interior.
            ("wire_end_on_wire_interior", [240, 96], [96, 96, 288, 96], "R3.1"),
            # On the vertical wire of a crossing, off the crossing itself.
            ("crossing_wires", [192, 64], [192, 48, 192, 176], "R3.1"),
        ],
    )
    async def test_a_point_on_a_wire_interior_traces_that_wire(
        self,
        asc_state: SessionState,
        work_dir: Path,
        stem: str,
        at: list[int],
        wire: list[int],
        exported_pin: str,
    ):
        asc = _copy_t_junction_sheet(stem, work_dir)
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": at})
        (exported,) = [net for net in _exported_nets(stem) if exported_pin in net]
        assert {f"{p['reference']}.{p['pin']}" for p in data["pins"]} == exported
        assert data["start"] == {"x": at[0], "y": at[1]}
        assert data["snapped_to_wire"] == {
            "from": {"x": wire[0], "y": wire[1]},
            "to": {"x": wire[2], "y": wire[3]},
        }

    async def test_a_point_on_a_wire_end_does_not_report_a_snap(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _copy_t_junction_sheet("crossing_wires", work_dir)
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": [192, 48]})
        assert "snapped_to_wire" not in data
        assert data["labels"] == ["b"]

    async def test_a_crossing_of_two_nets_is_refused_rather_than_guessed(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The export keeps the two crossing wires on separate nets (a and b), so
        # the crossing point belongs to neither alone.
        asc = _copy_t_junction_sheet("crossing_wires", work_dir)
        query = {"kind": "net", "path": str(asc), "at": [192, 96]}
        message = await inspect_refusal(asc_state, query)
        assert "cross" in message
        assert "(96,96)->(288,96)" in message and "(192,48)->(192,176)" in message

    async def test_a_label_at_a_crossing_joins_both_wires_so_the_point_traces(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _copy_t_junction_sheet("label_at_crossing", work_dir)
        data = await inspect_one(asc_state, {"kind": "net", "path": str(asc), "at": [192, 96]})
        assert "snapped_to_wire" not in data
        assert await _net_pins(asc_state, asc, [192, 96]) == {"R1.1", "R2.1", "R3.1"}


def _found(state: SessionState, sheet: Path, rule: str) -> list:
    """What the sheet rule ``rule`` finds of ``sheet`` as an edit leaves it."""
    return [found for found in sheet_findings(load_editor(state, sheet)) if found.rule == rule]


def _write_sheet(path: Path, *lines: str) -> Path:
    """A blank sheet plus ``lines``, written byte-exact on every platform."""
    text = blank_sheet() + "".join(f"{line}\n" for line in lines)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _flat(segment: dict[str, dict[str, int]]) -> list[int]:
    """A reply's segment as ``x1, y1, x2, y2``."""
    return [segment[end][axis] for end in ("from", "to") for axis in ("x", "y")]


def _res(ref: str, x: int, y: int) -> str:
    """A fixture resistor at (x, y): pin 1 at (x, y-48), pin 2 at (x, y+48)."""
    return f"SYMBOL res {x} {y} R0\nSYMATTR InstName {ref}\nSYMATTR Value 1k"


# A rail R1.1-R2.1 along y=196, with a stub hanging off its interior at x=192
# whose lower end (192,260) touches nothing else.
_RAIL = ("WIRE 96 196 288 196", "WIRE 192 196 192 260", _res("R1", 96, 244), _res("R2", 288, 244))


@pytest.mark.asyncio
class TestWirePinsTJunction:
    """wire_pins ends on an existing wire's interior as a T-junction, and never
    joins other wiring without saying so."""

    async def test_a_coordinate_endpoint_on_a_wire_builds_the_t_ltspice_exported(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The fixture sheet without its stem is the "before"; routing R3.1 onto
        # the rail's interior must give back exactly the fixture's wires, the
        # shape the LTspice export puts R1, R2 and R3 on one node for.
        fixture = _T_JUNCTIONS / "wire_end_on_wire_interior.asc"
        lines = fixture.read_text(encoding="utf-8").splitlines()
        before = [line for line in lines if line != "WIRE 192 176 192 96"]
        asc = work_dir / "t_build.asc"
        asc.write_text("\n".join(before) + "\n", encoding="utf-8", newline="\n")

        result = await wire_pins(asc_state, asc, "R3.1", {"x": 192, "y": 96})

        assert result["to_pin"] == "(192,96)"
        assert result["wire_count"] == 1
        assert result["junctions"] == [
            {
                "x": 192,
                "y": 96,
                "via": "tee",
                "wire": {"from": {"x": 96, "y": 96}, "to": {"x": 288, "y": 96}},
            }
        ]

        def unordered(segments):
            return {tuple(sorted(seg)) for seg in segments}

        assert unordered(_wire_segments(asc)) == unordered(_wire_segments(fixture))
        (exported,) = [net for net in _exported_nets("wire_end_on_wire_interior") if "R3.1" in net]
        assert await _net_pins(asc_state, asc, "R3.1") == exported

    async def test_removing_the_stem_undoes_the_t(self, asc_state: SessionState, work_dir: Path):
        asc = _write_sheet(work_dir / "t_undo.asc", *_RAIL, _res("R3", 240, 100))
        before = _wire_segments(asc)
        await wire_pins(asc_state, asc, "R3.2", {"x": 240, "y": 196})
        assert await _net_pins(asc_state, asc, "R3.2") == {"R1.1", "R2.1", "R3.2"}
        await apply_one(
            asc_state, asc, {"op": "remove_wire", "x1": 240, "y1": 148, "x2": 240, "y2": 196}
        )
        assert _wire_segments(asc) == before

    async def test_a_coordinate_endpoint_touching_nothing_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "t_nothing.asc", *_RAIL, _res("R3", 240, 326))
        with pytest.raises(NetlistError, match="touches no wire, component pin or net label"):
            await wire_pins(asc_state, asc, "R3.1", {"x": 240, "y": 230})

    async def test_a_label_on_a_free_point_is_an_endpoint(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A label placed on nothing, then a wire from a pin to it: how a stub
        # ends in a label. The label's point was refused as touching nothing.
        asc = _write_sheet(work_dir / "t_label_end.asc", _res("R1", 96, 244), "FLAG 240 196 vfb")
        result = await wire_pins(asc_state, asc, "R1.1", {"x": 240, "y": 196})
        assert result["wire_count"] == 1
        assert await _net_pins(asc_state, asc, "net:vfb") == {"R1.1"}

    async def test_one_of_two_labels_of_a_name_is_reached_by_its_point(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "t_label_dup.asc",
            _res("R1", 96, 244),
            _res("R2", 400, 244),
            "FLAG 96 196 vfb",
            "FLAG 240 196 vfb",
        )
        # net:vfb names two labels, so it says how to name one.
        with pytest.raises(NetlistError, match="Give the one you mean by its point"):
            await wire_pins(asc_state, asc, "R2.1", "net:vfb")
        await wire_pins(asc_state, asc, "R2.1", {"x": 240, "y": 196})
        assert await _net_pins(asc_state, asc, "R2.1") == {"R1.1", "R2.1"}

    async def test_a_ground_is_reached_by_its_point(self, asc_state: SessionState, work_dir: Path):
        asc = _write_sheet(
            work_dir / "t_ground.asc",
            _res("R1", 96, 244),
            _res("R2", 400, 244),
            "FLAG 96 292 0",
            "FLAG 400 340 0",
        )
        await wire_pins(asc_state, asc, "R2.2", {"x": 400, "y": 340})
        assert await _net_pins(asc_state, asc, "R2.2") == {"R1.2", "R2.2"}

    async def test_a_label_point_on_another_named_net_is_still_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "t_label_short.asc", _res("R1", 96, 244), "FLAG 96 196 a", "FLAG 240 196 b"
        )
        with pytest.raises(NetlistError, match="would short"):
            await wire_pins(asc_state, asc, "R1.1", {"x": 240, "y": 196})

    async def test_a_label_then_a_wire_to_it_in_one_batch_leaves_nothing_loose(
        self, asc_state: SessionState, work_dir: Path
    ):
        _write_sheet(work_dir / "t_label_batch.asc", _res("R1", 96, 244))
        data = await apply_ops(
            asc_state,
            "t_label_batch.asc",
            [
                {"op": "add_net_label", "net": "vfb", "x": 240, "y": 196},
                {"op": "wire_pins", "from_pin": "R1.1", "to_pin": {"x": 240, "y": 196}},
            ],
        )
        assert data["commit_state"] == "committed", data.get("error") or data.get("failures")
        assert not [w for w in data.get("warnings", []) if "(240,196)" in w]

    async def test_a_coordinate_endpoint_at_a_wire_end_is_a_plain_join(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The stub's free lower end, approached end-on: an ordinary connection,
        # not a T, so there is no junction to report.
        asc = _write_sheet(work_dir / "t_end.asc", *_RAIL, _res("R3", 192, 356))
        result = await wire_pins(asc_state, asc, "R3.1", {"x": 192, "y": 260})
        assert "junctions" not in result
        assert await _net_pins(asc_state, asc, "R3.1") == {"R1.1", "R2.1", "R3.1"}

    async def test_a_coordinate_endpoint_at_a_crossing_of_two_nets_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The export keeps the crossing wires on separate nets; a wire ending at
        # the crossing would touch both and join them.
        asc = _copy_t_junction_sheet("crossing_wires", work_dir)
        await add_component(asc_state, asc, "R4", "res", 400, 144)
        before = _wire_segments(asc)
        with pytest.raises(NetlistError, match="separate nets cross"):
            await wire_pins(asc_state, asc, "R4.1", {"x": 192, "y": 96})
        assert _wire_segments(asc) == before

    async def test_the_leg_may_not_run_along_the_wire_it_joins(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "t_along.asc", *_RAIL, _res("R4", 400, 244))
        with pytest.raises(NetlistError, match="runs along the wire"):
            await wire_pins(asc_state, asc, "R4.1", {"x": 240, "y": 196})

    async def test_a_waypoint_on_another_nets_wire_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # Each leg ends on the rail's interior, which LTspice joins (see
        # wire_end_on_wire_interior), so the route would put R3 and R6 on the
        # rail's net. The plain crossing check never saw it: neither leg crosses.
        asc = _write_sheet(
            work_dir / "wp_other_net.asc", *_RAIL, _res("R3", 240, 100), _res("R6", 240, 388)
        )
        before = _wire_segments(asc)
        with pytest.raises(NetlistError) as exc_info:
            await wire_pins(asc_state, asc, "R3.2", "R6.1", waypoints=[{"x": 240, "y": 196}])
        message = str(exc_info.value)
        assert "waypoint (240,196)" in message
        assert "(96,196)->(288,196)" in message
        assert '{"x": 240, "y": 196}' in message
        assert _wire_segments(asc) == before

    async def test_a_plain_crossing_is_drawn_and_joins_nothing(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The same route without the waypoint crosses the rail with neither wire
        # ending there. The export leaves such a crossing unjoined
        # (crossing_wires), so the route is drawn, the nets stay apart, and the
        # finished sheet says where the wires cross.
        asc = _write_sheet(
            work_dir / "plain_cross.asc", *_RAIL, _res("R3", 240, 100), _res("R6", 240, 388)
        )
        result = await wire_pins(asc_state, asc, "R3.2", "R6.1")
        assert [f.points for f in _found(asc_state, asc, "unjoined_crossing")] == [((240, 196),)]
        assert "junctions" not in result
        assert await _net_pins(asc_state, asc, "R3.2") == {"R3.2", "R6.1"}
        assert await _net_pins(asc_state, asc, "R1.1") == {"R1.1", "R2.1"}

    async def test_a_route_through_another_nets_wire_end_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "through_end.asc", *_RAIL, _res("R4", 400, 308), _res("R5", 48, 308)
        )
        with pytest.raises(NetlistError, match=r"the end of the wire \(192,196\)->\(192,260\)"):
            await wire_pins(asc_state, asc, "R4.1", "R5.1")

    async def test_a_route_through_a_lone_label_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "through_label.asc",
            _res("R4", 400, 308),
            _res("R5", 48, 308),
            "FLAG 192 260 vref",
        )
        with pytest.raises(NetlistError, match="net label 'vref'"):
            await wire_pins(asc_state, asc, "R4.1", "R5.1")

    async def test_touching_the_routes_own_net_is_reported(
        self, asc_state: SessionState, work_dir: Path
    ):
        # R1.1 is on the rail, so passing through the stub's end joins the net
        # the route already joins: allowed, and listed as a junction it made.
        asc = _write_sheet(work_dir / "own_net.asc", *_RAIL, _res("R4", 400, 308))
        result = await wire_pins(asc_state, asc, "R4.1", "R1.1", waypoints=[{"x": 96, "y": 260}])
        assert result["junctions"] == [
            {
                "x": 192,
                "y": 260,
                "via": "wire_end",
                "wire": {"from": {"x": 192, "y": 196}, "to": {"x": 192, "y": 260}},
            }
        ]
        assert await _net_pins(asc_state, asc, "R4.1") == {"R1.1", "R2.1", "R4.1"}

    async def test_passing_over_a_pin_already_on_the_net_is_reported(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "over_pin.asc",
            "WIRE 96 196 288 196",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
        )
        await add_component(asc_state, asc, "R7", "res", 0, 244)
        result = await wire_pins(asc_state, asc, "R2.1", "R7.1")
        assert {"x": 96, "y": 196, "via": "pin", "pin": "R1.1"} in result["junctions"]

    async def test_a_crossing_a_route_makes_reaches_the_edit_response(
        self, asc_state: SessionState, work_dir: Path
    ):
        # Said by the sheet rule, once the batch is drawn, and not by the route.
        envelope = await build_sheet(
            asc_state,
            "crossed",
            [
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 0, "y": 100},
                {"op": "add_component", "reference": "R2", "symbol": "res", "x": 640, "y": 100},
                {"op": "add_component", "reference": "R3", "symbol": "res", "x": 320, "y": -100},
                {"op": "add_component", "reference": "R4", "symbol": "res", "x": 320, "y": 300},
                {"op": "wire_pins", "from_pin": "R3.2", "to_pin": "R4.1"},
                {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R2.1"},
            ],
        )
        assert envelope["outcome"] == "complete"
        assert (
            "Wires cross at (320,52) without joining: neither ends there and nothing sits "
            "on the crossing"
        ) in envelope["warnings"]
        # 640 units long, and nothing is said of that.
        assert not [w for w in envelope["warnings"] if "ong" in w]


async def _build_name_wired_rc(name: str, state: SessionState, work_dir: Path) -> str:
    """Build an RC schematic wired by net label (one FLAG per pin), the way a
    label-based layout connects: R1(in,out), C1(out,0), V1(in,0). Returns the
    .asc filename. Pins are connected only by shared label name, not by wires,
    so trace_net must fold same-name FLAGs together.
    """
    asc = work_dir / f"{name}.asc"
    asc.write_text("Version 4\nSHEET 1 880 680\n")
    await batch_view(
        state,
        asc,
        [  # type: ignore[arg-type]  # pydantic validates dicts
            {"op": "add_component", "reference": "R1", "symbol": "res", "x": 128, "y": 128},
            {"op": "add_component", "reference": "C1", "symbol": "cap", "x": 384, "y": 128},
            {
                "op": "add_component",
                "reference": "V1",
                "symbol": "voltage",
                "x": 640,
                "y": 128,
            },
            {"op": "add_net_label", "net": "in", "pin": "R1.1"},
            {"op": "add_net_label", "net": "out", "pin": "R1.2"},
            {"op": "add_net_label", "net": "out", "pin": "C1.1"},
            {"op": "add_net_label", "net": "0", "pin": "C1.2"},
            {"op": "add_net_label", "net": "in", "pin": "V1.+"},
            {"op": "add_net_label", "net": "0", "pin": "V1.-"},
        ],
        stop_on_error=True,
    )
    return asc.name


@pytest.mark.asyncio
class TestTraceNet:
    async def test_name_based_net_on_label_wiring(self, asc_state: SessionState, work_dir: Path):
        # R1.1 is on net "in". V1.+ is also on "in" — they are at different
        # coordinates connected only by the shared label name.
        path = await _build_name_wired_rc("trace_rc", asc_state, work_dir)
        res = await handle_trace_net(TraceNetInput(path=path, pin="R1.1"), asc_state)
        sc = res.structured_content
        assert sc is not None
        assert sc["labels"] == ["in"]
        refs = {p["reference"] for p in sc["pins"]}
        assert refs == {"R1", "V1"}
        assert "is_shorted" not in sc

    async def test_trace_by_net_name(self, asc_state: SessionState, work_dir: Path):
        # net:in matches one FLAG per pin (V1.+ and R1.1) — resolve_pin would
        # refuse the ambiguity, but trace_net seeds from a match and name-merges.
        path = await _build_name_wired_rc("trace_byname", asc_state, work_dir)
        res = await handle_trace_net(TraceNetInput(path=path, pin="net:in"), asc_state)
        sc = res.structured_content
        assert sc is not None
        assert sc["labels"] == ["in"]
        assert {p["reference"] for p in sc["pins"]} == {"R1", "V1"}

    async def test_trace_by_missing_net_name_raises(self, asc_state: SessionState, work_dir: Path):
        path = await _build_name_wired_rc("trace_miss", asc_state, work_dir)
        # A name on no net: the file is sound, so the net query reports it as
        # not_found, as it does a node no card of a netlist is on.
        with pytest.raises(_QueryError, match="not found") as refused:
            await handle_trace_net(TraceNetInput(path=path, pin="net:nonexistent"), asc_state)
        assert refused.value.code == "not_found"

    async def test_short_detection(self, asc_state: SessionState, work_dir: Path):
        asc = work_dir / "short.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\nWIRE 0 0 100 0\nFLAG 0 0 a\nFLAG 100 0 b\n")
        res = await handle_trace_net(TraceNetInput(path="short.asc", x=0, y=0), asc_state)
        sc = res.structured_content
        assert sc is not None
        assert sc["is_shorted"] is True
        assert set(sc["labels"]) == {"a", "b"}

    async def test_empty_coordinate_raises(self, asc_state: SessionState, work_dir: Path):
        asc = work_dir / "empty.asc"
        asc.write_text("Version 4\nSHEET 1 880 680\nFLAG 0 0 a\n")
        with pytest.raises(NetlistError, match="Nothing found"):
            await handle_trace_net(TraceNetInput(path="empty.asc", x=500, y=500), asc_state)

    async def test_same_instance_wire_surfaced_as_warning(
        self, asc_state: SessionState, work_dir: Path
    ):
        # An inherited .asc can already contain a same-instance tie a hand edit
        # drew (our wire_pins now refuses to create one). trace_net must not
        # silently report a connection LTspice drops — it surfaces the fact.
        # Fixture res pins: 1=(200,152), 2=(200,248); the WIRE ties them directly.
        asc = work_dir / "self_tie_trace.asc"
        asc.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 200 152 200 248\n"
            "SYMBOL res 200 200 R0\n"
            "SYMATTR InstName R1\n"
            "SYMATTR Value 1k\n"
        )
        res = await handle_trace_net(
            TraceNetInput(path="self_tie_trace.asc", pin="R1.1"), asc_state
        )
        sc = res.structured_content
        assert sc is not None
        warnings = sc.get("warnings", [])
        assert len(warnings) == 1, sc
        assert "R1.1" in warnings[0] and "R1.2" in warnings[0]
        assert "LTspice drops" in warnings[0]

    async def test_collinear_multi_segment_tie_surfaced_as_warning(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A same-instance tie drawn as TWO collinear segments meeting at an
        # in-line vertex ((200,200)) is what LTspice merges + drops. trace_net
        # collinear-merges before checking, so it must still surface the fact —
        # a per-segment check alone would miss this (neither segment joins two
        # pins directly).
        asc = work_dir / "collinear_trace.asc"
        asc.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 200 152 200 200\n"
            "WIRE 200 200 200 248\n"
            "SYMBOL res 200 200 R0\n"
            "SYMATTR InstName R1\n"
            "SYMATTR Value 1k\n"
        )
        res = await handle_trace_net(
            TraceNetInput(path="collinear_trace.asc", pin="R1.1"), asc_state
        )
        sc = res.structured_content
        assert sc is not None
        warnings = sc.get("warnings", [])
        assert len(warnings) == 1, sc
        assert "R1.1" in warnings[0] and "R1.2" in warnings[0]

    async def test_zero_length_wire_no_self_warning(self, asc_state: SessionState, work_dir: Path):
        # A hand-corrupted zero-length WIRE record sitting on a pin must not
        # produce a self-referential "R1.1 and R1.1 joined" warning.
        asc = work_dir / "zero_len.asc"
        asc.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 200 152 200 152\n"
            "SYMBOL res 200 200 R0\n"
            "SYMATTR InstName R1\n"
            "SYMATTR Value 1k\n"
        )
        res = await handle_trace_net(TraceNetInput(path="zero_len.asc", pin="R1.1"), asc_state)
        sc = res.structured_content
        assert sc is not None
        assert sc.get("warnings", []) == []

    async def test_same_instance_subsegment_over_interior_pin_surfaced(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A wire from R1.1 runs straight DOWN through R1.2 and past it to a bare
        # end (200,300). R1.2 sits on the run's interior, where LTspice splits the
        # wire — so the R1.1->R1.2 sub-run is a same-instance tie LTspice drops.
        # The interior pin is not a wire endpoint, so a cut built from endpoints
        # alone would miss it and report no tie; the pin-on-interior cut splits the
        # run there and surfaces the dropped sub-segment. Fixture res pins:
        # 1=(200,152), 2=(200,248).
        asc = work_dir / "interior_self_tie.asc"
        asc.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 200 152 200 300\n"
            "SYMBOL res 200 200 R0\n"
            "SYMATTR InstName R1\n"
            "SYMATTR Value 1k\n"
        )
        res = await handle_trace_net(
            TraceNetInput(path="interior_self_tie.asc", pin="R1.1"), asc_state
        )
        sc = res.structured_content
        assert sc is not None
        warnings = sc.get("warnings", [])
        assert len(warnings) == 1, sc
        assert "R1.1" in warnings[0] and "R1.2" in warnings[0]
        assert "LTspice drops" in warnings[0]

    async def test_foreign_interior_pin_yields_no_false_same_instance_warning(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A straight run between R1's two pins (200,152)->(200,248) would read as a
        # dropped self-tie — EXCEPT a foreign pin R2.2 sits on its interior at
        # (200,200). LTspice splits the wire at that pin, so the run becomes two
        # cross-instance segments (R1.1->R2.2, R2.2->R1.2) that LTspice keeps.
        # The interior-pin cut must split there too, so no false same-instance
        # warning is raised. R2 placed at (200,152): pins 1=(200,104), 2=(200,200).
        asc = work_dir / "foreign_interior.asc"
        asc.write_text(
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 200 152 200 248\n"
            "SYMBOL res 200 200 R0\n"
            "SYMATTR InstName R1\n"
            "SYMATTR Value 1k\n"
            "SYMBOL res 200 152 R0\n"
            "SYMATTR InstName R2\n"
            "SYMATTR Value 2k\n"
        )
        res = await handle_trace_net(
            TraceNetInput(path="foreign_interior.asc", pin="R1.1"), asc_state
        )
        sc = res.structured_content
        assert sc is not None
        assert sc.get("warnings", []) == []


class TestOnWirePredicate:
    def test_matches_point_on_segment(self):
        segments = [((0, 0), (100, 0)), ((100, 0), (100, 80)), ((50, 50), (50, 50))]
        on_wire = build_on_wire_predicate(segments)
        probes = [(0, 0), (50, 0), (100, 0), (100, 40), (100, 80), (50, 50), (10, 10), (200, 0)]
        for p in probes:
            expected = any(point_on_segment(p, v1, v2) for v1, v2 in segments)
            assert on_wire(p) == expected, p

    def test_endpoints_and_spans(self):
        on_wire = build_on_wire_predicate([((0, 0), (0, 100))])
        assert on_wire((0, 0))
        assert on_wire((0, 50))
        assert on_wire((0, 100))
        assert not on_wire((10, 50))


def _real_symbol_dir() -> str | None:
    """Locate the real LTspice .asy library (NOT the test fixtures), or None.

    Every other test in this module runs against the tiny fabricated fixture
    .asy files registered by the ``asc_symbols`` fixture. That means a
    regression that only manifests against the *real* LTspice symbol library —
    e.g. an add_component that throws on a real symbol, or a pin-geometry drift
    between fixtures and reality — is invisible to the whole suite. This finds
    the actual library so the smoke test below runs wherever LTspice symbols
    are installed (dev boxes, WSL) and skips cleanly on bare CI.
    """
    import os

    from ltspice_mcp.lib.wsl import get_ltspice_lib_paths, is_wsl

    candidates: list[str] = []
    env = os.environ.get("LTSPICE_MCP_SYMBOL_PATHS")
    if env:
        candidates.extend(env.split(os.pathsep))
    if is_wsl():
        candidates.extend(get_ltspice_lib_paths())
    for c in candidates:
        if (Path(c) / "res.asy").is_file():
            return c
    return None


_REAL_SYM = _real_symbol_dir()


@pytest.mark.skipif(_REAL_SYM is None, reason="real LTspice symbol library not installed")
@pytest.mark.asyncio
class TestAddComponentRealSymbols:
    """add_component against the REAL LTspice symbol library, not the fixtures.

    The fixture .asy files are minimal hand-written stand-ins; this exercises
    the actual symbol parse → SchematicComponent build → .asc save → reopen
    round-trip that the rest of the suite never touches.
    """

    @pytest.fixture
    def real_state(self, state_no_sim: SessionState, work_dir: Path):
        from spicelib import AscEditor

        saved_paths = AscEditor.custom_lib_paths
        saved_cache = AscEditor.symbol_cache
        AscEditor.custom_lib_paths = [_REAL_SYM]  # type: ignore[list-item]
        AscEditor.symbol_cache = {}
        assert _REAL_SYM is not None  # the class skips without a real library
        state_no_sim.symbols = SymbolLibrary([Path(_REAL_SYM)])
        try:
            yield state_no_sim
        finally:
            AscEditor.custom_lib_paths = saved_paths
            AscEditor.symbol_cache = saved_cache

    async def test_add_real_symbols_round_trip(self, real_state: SessionState):
        blank_sheet_file(real_state, "real")
        for ref, sym, x, y, val in [
            ("R1", "res", 100, 100, "1k"),
            ("C1", "cap", 300, 100, "1n"),
            ("M1", "nmos", 500, 100, "NMOS1"),
        ]:
            facts = await add_component(real_state, _sheet("real.asc"), ref, sym, x, y, value=val)
            assert facts["reference"] == ref
            # Geometry comes from parsing the real .asy; empty pins = a broken parse.
            assert facts["pins"]

    async def test_real_resistor_pins_are_a_b(self, real_state: SessionState):
        # The fixture res uses numeric pins 1/2; the real LTspice res uses A/B.
        # Guards against the suite silently drifting onto fabricated geometry.
        data = await inspect_one(real_state, {"kind": "symbol", "name": "res"})
        assert {p["name"] for p in data["pins_by_rotation"]["R0"]} == {"A", "B"}

    async def test_real_nmos4_pins_match_the_fixture(self, real_state: SessionState):
        # The mirrored quarter-turn sheet is checked against the fixture nmos4,
        # whose pins claim to be the stock symbol's. Hold the claim to it.
        data = await inspect_one(real_state, {"kind": "symbol", "name": "nmos4"})
        pins = {p["name"]: (p["x"], p["y"]) for p in data["pins_by_rotation"]["R0"]}
        assert pins == {"D": (48, 0), "G": (0, 80), "S": (48, 96), "B": (48, 48)}

    async def test_batch_adds_a_real_symbol(self, real_state: SessionState):
        blank_sheet_file(real_state, "real2")
        view = await batch_view(
            real_state,
            _sheet("real2.asc"),
            [
                {
                    "op": "add_component",
                    "reference": "R1",
                    "symbol": "res",
                    "x": 100,
                    "y": 100,
                    "value": "1k",
                }
            ],
        )
        assert view["applied_count"] == 1
        assert view["failed_count"] == 0


@pytest.mark.asyncio
class TestRepeatedLabels:
    """The documented per-pin-label style labels a net several times under one
    name. Each label ties its point to that net, as meant, and nothing is said
    of it: a build that labelled every pin was once told so on each one."""

    async def test_labels_of_a_name_already_on_the_sheet_are_said_nothing_of(
        self, asc_state: SessionState, work_dir: Path
    ):
        # 'vin' is already on the sheet; ops 0 and 2 land on wires that carry
        # it (directly, or through op 1's label), op 1 on a separate wire.
        asc = work_dir / "labels.asc"
        asc.write_text(
            "Version 4\n"
            "SHEET 1 880 680\n"
            "WIRE 100 52 100 0\n"
            "WIRE 100 148 100 200\n"
            "WIRE 300 52 300 0\n"
            "FLAG 100 0 vin\n"
            "SYMBOL res 100 100 R0\n"
            "SYMATTR InstName R1\n"
            "SYMATTR Value 1k\n",
            encoding="utf-8",
            newline="\n",
        )
        data = await apply_ops(
            asc_state,
            "labels.asc",
            [
                {"op": "add_net_label", "net": "vin", "x": 100, "y": 52},
                {"op": "add_net_label", "net": "vin", "x": 300, "y": 0},
                {"op": "add_net_label", "net": "vin", "x": 300, "y": 52},
            ],
        )
        assert data["commit_state"] == "committed"
        assert "warnings" not in data


@pytest.mark.asyncio
class TestSchematicReadability:
    """Readability eval for a schematic built the way the guide recommends:
    one edit_schematic batch, wire_pins for the signal path, add_net_label only
    for the ground/global nets. The result must come out WIRED — not 'net-label
    soup', where every component pin floats on its own same-named FLAG and there
    are no wires. This is the regression guard for the blind spot that let a
    label-only build ship: the signal junctions have to be real WIRE records,
    and net labels stay scoped to the terminal nets.
    """

    async def test_built_schematic_is_wired_not_label_soup(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A 3-resistor chain stacked on x=200: the two internal junctions are
        # wired by wire_pins; only the two terminal nets (in, ground) get a
        # label. Fixture res pins: 1=(0,-48), 2=(0,48), so Rn at (200, y) has
        # pins at (200, y-48) and (200, y+48).
        view = await batch_view(
            asc_state,
            blank_sheet_file(asc_state, "readable"),
            [
                {"op": "add_component", "reference": "R1", "symbol": "res", "x": 200, "y": 200},
                {"op": "add_component", "reference": "R2", "symbol": "res", "x": 200, "y": 400},
                {"op": "add_component", "reference": "R3", "symbol": "res", "x": 200, "y": 600},
                {"op": "wire_pins", "from_pin": "R1.2", "to_pin": "R2.1"},
                {"op": "wire_pins", "from_pin": "R2.2", "to_pin": "R3.1"},
                {"op": "add_net_label", "net": "in", "pin": "R1.1"},
                {"op": "add_net_label", "net": "0", "pin": "R3.2"},
            ],
        )
        assert view["failed_count"] == 0
        assert view["saved"] is True

        asc = _sheet("readable.asc")
        wires = _wire_segments(asc)
        flags = _flag_records(asc)
        flag_coords = {coord for coord, _net in flags}

        # The signal path is WIRED: both internal junctions are real segments.
        assert _has_segment(wires, (200, 248), (200, 352)), wires  # R1.2 - R2.1
        assert _has_segment(wires, (200, 448), (200, 552)), wires  # R2.2 - R3.1

        # Net labels are scoped to the two terminal nets, placed at the terminal
        # pins — not one FLAG per junction.
        assert sorted(net for _coord, net in flags) == ["0", "in"]
        assert flag_coords == {(200, 152), (200, 648)}  # R1.1 (in), R3.2 (gnd)

        # The anti-soup invariant: no internal junction is realized as a label.
        for junction in ((200, 248), (200, 352), (200, 448), (200, 552)):
            assert junction not in flag_coords, f"junction {junction} labeled, not wired"


def _records(asc: Path) -> list[str]:
    """The sheet's placed records, in order: what a move changes."""
    kinds = ("SYMBOL ", "WIRE ", "FLAG ", "TEXT ")
    return [
        line for line in asc.read_text(encoding="utf-8").splitlines() if line.startswith(kinds)
    ]


# R1 and R2 side by side, their top pins wired along y=196, a label "a" on
# R1.1 and a directive at the sheet's corner.
_PAIR = (
    _res("R1", 96, 244),
    _res("R2", 288, 244),
    "WIRE 96 196 288 196",
    "FLAG 96 196 a",
    "TEXT 16 16 Left 2 !.op",
)


# A wire between R1 and R2's top pins, and a wire crossing it at (192,196)
# with its ends on nothing.
_CROSSED = (
    _res("R1", 96, 244),
    _res("R2", 288, 244),
    "WIRE 96 196 288 196",
    "WIRE 192 148 192 244",
)


@pytest.mark.asyncio
class TestJudgedOnTheFinishedSheet:
    """What an edit says of the sheet is judged once, on the sheet the batch
    commits (the sheet rules, the ones verify_circuit reports). A state the
    batch only passes through is not said, and a condition is said in one way
    whichever op made it."""

    async def test_a_net_relabelled_in_remove_and_add_pairs_says_nothing(
        self, asc_state: SessionState, work_dir: Path
    ):
        # Halfway through, the wired net carries VB2 and VBX; at the end, VBX alone.
        _write_sheet(
            work_dir / "relabel.asc",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
            _res("R3", 480, 244),
            "WIRE 96 196 288 196",
            "FLAG 96 196 VB2",
            "FLAG 288 196 VB2",
            "FLAG 480 196 VB2",
        )
        ops: list[dict] = []
        for x in (96, 288, 480):
            ops.append({"op": "remove_net_label", "x": x, "y": 196})
            ops.append({"op": "add_net_label", "net": "VBX", "x": x, "y": 196})
        data = await apply_ops(asc_state, "relabel.asc", ops)
        assert data["commit_state"] == "committed"
        assert "warnings" not in data

    async def test_a_label_put_on_a_crossing_is_said_by_the_sheet(
        self, asc_state: SessionState, work_dir: Path
    ):
        _write_sheet(work_dir / "label_cross.asc", *_CROSSED)
        data = await apply_ops(
            asc_state,
            "label_cross.asc",
            [{"op": "add_net_label", "net": "OUT", "x": 192, "y": 196}],
        )
        assert (
            "label 'OUT' at (192,196) sits where 2 wires cross, and joins 2 nets there "
            "that are apart without it"
        ) in data["warnings"]

    async def test_a_part_moved_onto_a_crossing_is_said_whichever_op_moved_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        said = []
        for name, op in (
            ("by_move", {"op": "move", "dx": -208, "dy": 0, "references": ["R3"]}),
            ("by_move_component", {"op": "move_component", "reference": "R3", "x": 192, "y": 244}),
        ):
            _write_sheet(work_dir / f"{name}.asc", *_CROSSED, _res("R3", 400, 244))
            data = await apply_ops(asc_state, f"{name}.asc", [op])
            said.append([w for w in data["warnings"] if "wires cross" in w])
        assert said[0] == said[1]
        (sentence,) = said[0]
        assert sentence.startswith("R3.") and "at (192,196) sits where 2 wires cross" in sentence

    async def test_a_wire_dragged_diagonal_is_said_by_the_sheet(
        self, asc_state: SessionState, work_dir: Path
    ):
        _write_sheet(work_dir / "drag_diag.asc", *_PAIR)
        data = await apply_ops(
            asc_state,
            "drag_diag.asc",
            [{"op": "move", "dx": 0, "dy": 64, "references": ["R2"], "drag": True}],
        )
        assert (
            "Wire (96,196)->(288,260) is diagonal; LTspice joins anything on it, along its "
            "length as at its ends"
        ) in data["warnings"]

    async def test_a_route_across_a_wire_is_said_by_the_sheet(
        self, asc_state: SessionState, work_dir: Path
    ):
        _write_sheet(
            work_dir / "route_cross.asc",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
            "WIRE 192 148 192 244",
        )
        data = await apply_ops(
            asc_state,
            "route_cross.asc",
            [{"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R2.1"}],
        )
        assert (
            "Wires cross at (192,196) without joining: neither ends there and nothing sits "
            "on the crossing"
        ) in data["warnings"]


@pytest.mark.asyncio
class TestMoveOp:
    """The general ``move``: one offset for any mix of parts, wires, labels and
    texts, chosen by name or by a region, optionally dragging attached wires."""

    async def test_a_dragged_part_keeps_its_wire(self, asc_state: SessionState, work_dir: Path):
        asc = _write_sheet(work_dir / "mv_drag.asc", *_PAIR)
        result = await apply_one(
            asc_state,
            asc,
            {"op": "move", "dx": 64, "dy": 0, "references": ["R2"], "drag": True},
        )
        assert result["moved"] == {
            "parts": ["R2"],
            "labels": 0,
            "wires": 0,
            "texts": 0,
            "dragged_wire_ends": 1,
        }
        assert "WIRE 96 196 352 196" in _records(asc)
        assert await _net_pins(asc_state, asc, "R2.1") == {"R1.1", "R2.1"}

    async def test_without_drag_the_wire_stays_where_it_was(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "mv_nodrag.asc", *_PAIR)
        await apply_one(asc_state, asc, {"op": "move", "dx": 64, "dy": 0, "references": ["R2"]})
        assert "WIRE 96 196 288 196" in _records(asc)
        assert await _net_pins(asc_state, asc, "R2.1") == {"R2.1"}

    async def test_a_dragged_part_takes_the_labels_on_its_pins(
        self, asc_state: SessionState, work_dir: Path
    ):
        # A ground on R2's bottom pin, the guide's way of grounding a pin with
        # no wire: it is attached to the pin as a wire end is, so it follows.
        asc = _write_sheet(work_dir / "mv_drag_label.asc", *_PAIR, "FLAG 288 292 0")
        result = await apply_one(
            asc_state,
            asc,
            {"op": "move", "dx": 64, "dy": 0, "references": ["R2"], "drag": True},
        )
        assert result["moved"]["labels"] == 1
        records = _records(asc)
        # R2 now stands at x=352, so its bottom pin is at (352, 292).
        assert "SYMBOL res 352 244 R0" in records
        assert "FLAG 352 292 0" in records
        assert "FLAG 96 196 a" in records

    async def test_a_label_along_a_moved_wire_goes_with_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        # LTspice joins a label anywhere along a wire, so one on the wire's
        # interior is attached to it as one on its end is.
        asc = _write_sheet(
            work_dir / "mv_wire_label.asc",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
            "WIRE 96 196 288 196",
            "FLAG 192 196 mid",
        )
        await apply_one(
            asc_state,
            asc,
            {
                "op": "move",
                "dx": 0,
                "dy": -32,
                "references": ["R1", "R2"],
                "wires": [{"x1": 96, "y1": 196, "x2": 288, "y2": 196}],
                "drag": True,
            },
        )
        assert "FLAG 192 164 mid" in _records(asc)

    async def test_a_wire_teed_onto_a_moved_wire_is_dragged_with_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The stem ends on the moved wire's interior, a T-junction LTspice
        # joins, so with drag its end goes with the wire.
        asc = _write_sheet(
            work_dir / "mv_tee.asc",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
            _res("R3", 192, 340),
            "WIRE 96 196 288 196",
            "WIRE 192 196 192 292",
        )
        result = await apply_one(
            asc_state,
            asc,
            {
                "op": "move",
                "dx": 0,
                "dy": -32,
                "references": ["R1", "R2"],
                "wires": [{"x1": 96, "y1": 196, "x2": 288, "y2": 196}],
                "drag": True,
            },
        )
        assert result["moved"]["dragged_wire_ends"] == 1
        assert "WIRE 192 164 192 292" in _records(asc)

    async def test_names_that_differ_only_in_case_are_one_net_to_a_move(
        self, asc_state: SessionState, work_dir: Path
    ):
        # LTspice makes VDD and vdd one node (the connectivity recordings), so
        # a move that wires the two together joins nothing that was apart.
        asc = _write_sheet(
            work_dir / "mv_case.asc",
            _res("R1", 96, 244),
            _res("R2", 288, 244),
            "WIRE 96 196 192 196",
            "FLAG 96 196 VDD",
            "FLAG 288 196 vdd",
        )
        await apply_one(
            asc_state,
            asc,
            {"op": "move", "dx": -96, "dy": 0, "references": ["R2"], "drag": True},
        )
        assert "FLAG 192 196 vdd" in _records(asc)

    async def test_without_drag_a_label_on_a_moved_pin_stays(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "mv_nodrag_label.asc", *_PAIR, "FLAG 288 292 0")
        result = await apply_one(
            asc_state, asc, {"op": "move", "dx": 64, "dy": 0, "references": ["R2"]}
        )
        assert result["moved"]["labels"] == 0
        assert "FLAG 288 292 0" in _records(asc)

    async def test_a_wire_dragged_off_its_axis_stays_attached_and_is_diagonal(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "mv_diag.asc", *_PAIR)
        await apply_one(
            asc_state,
            asc,
            {"op": "move", "dx": 0, "dy": 64, "references": ["R2"], "drag": True},
        )
        assert [f.points for f in _found(asc_state, asc, "diagonal_wire")] == [
            ((96, 196), (288, 260))
        ]
        assert await _net_pins(asc_state, asc, "R2.1") == {"R1.1", "R2.1"}

    async def test_a_region_moves_what_lies_inside_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        # R1's box, its label and the part of the wire at its pin are inside;
        # the wire's far end and R2 are not, so with drag the wire stretches.
        asc = _write_sheet(work_dir / "mv_region.asc", *_PAIR)
        result = await apply_one(
            asc_state,
            asc,
            {
                "op": "move",
                "dx": -32,
                "dy": 0,
                "region": {"x1": 48, "y1": 180, "x2": 160, "y2": 320},
                "drag": True,
            },
        )
        assert result["moved"]["parts"] == ["R1"]
        assert result["moved"]["labels"] == 1
        assert result["moved"]["texts"] == 0
        records = _records(asc)
        assert "SYMBOL res 64 244 R0" in records
        assert "FLAG 64 196 a" in records
        assert "WIRE 64 196 288 196" in records
        assert "TEXT 16 16 Left 2 !.op" in records

    async def test_texts_move_by_their_text_or_a_pattern(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "mv_text.asc", *_PAIR, "TEXT 16 48 Left 2 ;a note")
        await apply_one(asc_state, asc, {"op": "move", "dx": 0, "dy": 400, "texts": [".op"]})
        await apply_one(
            asc_state, asc, {"op": "move", "dx": 32, "dy": 0, "texts": ["regex:note$"]}
        )
        records = _records(asc)
        assert "TEXT 16 416 Left 2 !.op" in records
        assert "TEXT 48 48 Left 2 ;a note" in records

    async def test_a_move_that_would_short_two_named_nets_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # Label b dropped on the end of net a's wire would make one net of both.
        asc = _write_sheet(work_dir / "mv_short.asc", *_PAIR, "FLAG 480 196 b")
        before = asc.read_bytes()
        with pytest.raises(NetlistError, match=r"join nets that each carry a name \['a', 'b'\]"):
            await apply_one(
                asc_state,
                asc,
                {"op": "move", "dx": -192, "dy": 0, "labels": [{"x": 480, "y": 196}]},
            )
        assert asc.read_bytes() == before

    async def test_a_refused_move_in_a_batch_that_goes_on_changes_nothing(
        self, asc_state: SessionState, work_dir: Path
    ):
        # With stop_on_error off the batch keeps going past a refused op, so
        # the move must refuse before it changes anything. Such a batch is a
        # dry run, so the sheet it leaves is read off the editor it mutated.
        asc = _write_sheet(work_dir / "mv_goes_on.asc", *_PAIR, "FLAG 480 196 b")
        data = await batch_view(
            asc_state,
            asc,
            [
                {"op": "move", "dx": -192, "dy": 0, "labels": [{"x": 480, "y": 196}]},
                {"op": "add_net_label", "net": "c", "x": 600, "y": 100},
            ],
            stop_on_error=False,
        )
        assert [entry["ok"] for entry in data["results"]] == [False, True]
        left = editor_text(data["editor"]).splitlines()
        assert "FLAG 480 196 b" in left
        assert "FLAG 600 100 c" in left
        assert sorted(line for line in left if line.startswith(("SYMBOL ", "WIRE "))) == sorted(
            line for line in _records(asc) if line.startswith(("SYMBOL ", "WIRE "))
        )

    @pytest.mark.parametrize(
        ("op", "refusal"),
        [
            ({"dx": 16, "dy": 0}, "selects nothing"),
            ({"dx": 0, "dy": 0, "references": ["R1"]}, "non-zero dx or dy"),
            ({"dx": 16, "dy": 0, "references": ["R9"]}, "Component 'R9' not found"),
            ({"dx": 16, "dy": 0, "labels": [{"x": 0, "y": 0}]}, r"No net label at \(0,0\)"),
            ({"dx": 16, "dy": 0, "texts": [".tran 1"]}, "No directive or comment matched"),
            (
                {"dx": 16, "dy": 0, "wires": [{"x1": 0, "y1": 0, "x2": 16, "y2": 0}]},
                r"No wire from \(0,0\) to \(16,0\)",
            ),
        ],
    )
    async def test_what_is_not_there_is_refused(
        self, asc_state: SessionState, work_dir: Path, op: dict, refusal: str
    ):
        asc = _write_sheet(work_dir / "mv_none.asc", *_PAIR)
        with pytest.raises(NetlistError, match=refusal):
            await apply_one(asc_state, asc, {"op": "move", **op})

    async def test_the_opposite_offset_puts_everything_back(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "mv_back.asc", *_PAIR)
        before = _records(asc)
        selection = {
            "references": ["R1", "R2"],
            "labels": [{"x": 96, "y": 196}],
            "wires": [{"x1": 96, "y1": 196, "x2": 288, "y2": 196}],
        }
        await apply_one(asc_state, asc, {"op": "move", "dx": 48, "dy": -32, **selection})
        moved = {
            "references": ["R1", "R2"],
            "labels": [{"x": 144, "y": 164}],
            "wires": [{"x1": 144, "y1": 164, "x2": 336, "y2": 164}],
        }
        await apply_one(asc_state, asc, {"op": "move", "dx": -48, "dy": 32, **moved})
        # The editor writes wires before parts; every record is where it was.
        assert sorted(_records(asc)) == sorted(before)


#: R1 between R2 and R3, the wires from R2.1 and R3.1 meeting only at R1.1,
#: and a stub from R1.2 to nothing.
_BUS_AT_A_PIN = (
    _res("R1", 96, 244),
    _res("R2", 16, 244),
    _res("R3", 176, 244),
    "WIRE 16 196 96 196",
    "WIRE 96 196 176 196",
    "WIRE 96 292 96 340",
)

#: A stub from R1.1 to nothing, and a wire from R1.2 to R5.1 that R4.1 lies inside.
_PIN_INSIDE_A_PINS_WIRE = (
    _res("R1", 96, 244),
    _res("R4", 192, 340),
    _res("R5", 288, 340),
    "WIRE 96 196 96 148",
    "WIRE 96 292 288 292",
)


@pytest.mark.asyncio
class TestNoEditSplitsANetItWasNotAskedTo:
    """Which nets an op divides that it was not asked to divide, read by one
    comparison of the sheet's nets before and after it (``nets.net_change``):
    the wires ``cleanup_wires`` takes, a move with ``drag``, the copies of a
    duplicated wire and a replaced part all ask it."""

    async def test_cleanup_keeps_wires_that_still_join_each_other_at_the_pin(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "rm_bus.asc", *_BUS_AT_A_PIN)
        result = await apply_one(
            asc_state, asc, {"op": "remove_component", "reference": "R1", "cleanup_wires": True}
        )
        assert result["removed_wires"] == [
            {"from": {"x": 96, "y": 292}, "to": {"x": 96, "y": 340}}
        ]
        assert [kept["joins"] for kept in result["kept_wires"]] == [
            ["R2.1", "R3.1"],
            ["R2.1", "R3.1"],
        ]
        records = _records(asc)
        assert "WIRE 16 196 96 196" in records
        assert "WIRE 96 196 176 196" in records
        assert "WIRE 96 292 96 340" not in records
        assert await _net_pins(asc_state, asc, "R2.1") == {"R2.1", "R3.1"}

    async def test_cleanup_keeps_a_wire_that_joins_pins_along_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "rm_along.asc", *_PIN_INSIDE_A_PINS_WIRE)
        result = await apply_one(
            asc_state, asc, {"op": "remove_component", "reference": "R1", "cleanup_wires": True}
        )
        assert result["removed_wires"] == [
            {"from": {"x": 96, "y": 196}, "to": {"x": 96, "y": 148}}
        ]
        assert result["kept_wires"] == [
            {
                "wire": {"from": {"x": 96, "y": 292}, "to": {"x": 288, "y": 292}},
                "joins": ["R4.1", "R5.1"],
            }
        ]
        assert "WIRE 96 292 288 292" in _records(asc)
        assert await _net_pins(asc_state, asc, "R4.1") == {"R4.1", "R5.1"}

    async def test_a_dragged_region_that_would_cut_a_part_it_does_not_take_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # The region holds R1's top pin, the wire's end there and label a, but
        # not R1's whole box, so R1 stays while the wire end would move off it.
        asc = _write_sheet(work_dir / "mv_half.asc", *_PAIR)
        before = asc.read_bytes()
        with pytest.raises(NetlistError) as refusal:
            await apply_one(
                asc_state,
                asc,
                {
                    "op": "move",
                    "dx": 0,
                    "dy": -32,
                    "region": {"x1": 48, "y1": 150, "x2": 160, "y2": 220},
                    "drag": True,
                },
            )
        said = str(refusal.value)
        assert "R1.1" in said and "R2.1" in said
        assert "R1 is not taken" in said and "region" in said
        assert asc.read_bytes() == before
        # The way round it names: R1 in references as well.
        await apply_one(
            asc_state,
            asc,
            {
                "op": "move",
                "dx": 0,
                "dy": -32,
                "region": {"x1": 48, "y1": 150, "x2": 160, "y2": 220},
                "references": ["R1"],
                "drag": True,
            },
        )
        assert "SYMBOL res 96 212 R0" in _records(asc)
        assert await _net_pins(asc_state, asc, "R1.1") == {"R1.1", "R2.1"}

    async def test_a_drag_that_would_leave_a_pin_on_a_pin_behind_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        # R3.1 sits on R1.2 with no wire: dragging R1 cannot take R3 along.
        asc = _write_sheet(work_dir / "mv_pin_on_pin.asc", *_PAIR, _res("R3", 96, 340))
        with pytest.raises(NetlistError, match=r"R3\.1"):
            await apply_one(
                asc_state,
                asc,
                {"op": "move", "dx": -64, "dy": 0, "references": ["R1"], "drag": True},
            )

    @pytest.mark.parametrize(
        ("sheet", "moving", "stays", "named"),
        [
            # A label inside the wire R1 stretches would fall off it.
            ((*_PAIR[:2], "WIRE 96 196 288 196", "FLAG 192 196 out"), {}, "R2 stays", ["R2"]),
            # A wire ending inside that wire, R3's, would be left behind.
            (
                (*_PAIR[:2], "WIRE 96 196 288 196", _res("R3", 192, 340), "WIRE 192 196 192 292"),
                {},
                "R2 and R3 stay",
                ["R2", "R3"],
            ),
            # R1's top pin lies inside a wire whose ends stay.
            (
                (
                    _res("R1", 192, 244),
                    _res("R2", 96, 244),
                    _res("R3", 288, 244),
                    "WIRE 96 196 288 196",
                ),
                {},
                "R2 and R3 stay",
                ["R2", "R3"],
            ),
            # The wire alone moves off both pins it joins.
            (
                _PAIR,
                {"references": [], "wires": [{"x1": 96, "y1": 196, "x2": 288, "y2": 196}]},
                "R1 and R2 stay",
                ["R1", "R2"],
            ),
        ],
        ids=[
            "label_on_a_stretched_wire",
            "wire_end_on_a_stretched_wire",
            "pin_inside_a_wire",
            "wire_alone",
        ],
    )
    async def test_a_drag_that_cuts_off_what_stays_is_refused_with_a_way_round_that_works(
        self,
        asc_state: SessionState,
        work_dir: Path,
        sheet: tuple[str, ...],
        moving: dict[str, Any],
        stays: str,
        named: list[str],
    ):
        asc = _write_sheet(work_dir / "mv_cut.asc", *sheet)
        before = asc.read_bytes()
        nets_before = await _net_pins(asc_state, asc, "R2.1")
        op = {"op": "move", "dx": 0, "dy": -32, "references": ["R1"], "drag": True, **moving}
        with pytest.raises(NetlistError) as refusal:
            await apply_one(asc_state, asc, op)
        assert f"{stays}. Name" in str(refusal.value)
        assert asc.read_bytes() == before
        await apply_one(asc_state, asc, {**op, "references": [*op["references"], *named]})
        assert await _net_pins(asc_state, asc, "R2.1") == nets_before
        assert _found(asc_state, asc, "dangling_label") == []

    async def test_cleanup_keeps_a_wire_from_a_label_on_the_removed_pin(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The ground flag on R1.1 grounds R2.1 through the wire, part or no part."""
        asc = _write_sheet(
            work_dir / "rm_flag.asc", *_PAIR[:2], "WIRE 96 196 288 196", "FLAG 96 196 0"
        )
        result = await apply_one(
            asc_state, asc, {"op": "remove_component", "reference": "R1", "cleanup_wires": True}
        )
        assert "removed_wires" not in result
        assert result["kept_wires"] == [
            {
                "wire": {"from": {"x": 96, "y": 196}, "to": {"x": 288, "y": 196}},
                "joins": ["R2.1", "label '0'"],
            }
        ]
        assert "WIRE 96 196 288 196" in _records(asc)

    async def test_cleanup_keeps_a_wire_between_labels_of_one_name(
        self, asc_state: SessionState, work_dir: Path
    ):
        """Wiring alone decides what is dangling: the two wires still join R2.1
        and R3.1 on the sheet, though their labels' name joins them as well."""
        asc = _write_sheet(
            work_dir / "rm_named.asc",
            *_BUS_AT_A_PIN[:5],
            "FLAG 16 196 a",
            "FLAG 176 196 a",
        )
        result = await apply_one(
            asc_state, asc, {"op": "remove_component", "reference": "R1", "cleanup_wires": True}
        )
        assert "removed_wires" not in result and "removed_labels" not in result
        assert len(result["kept_wires"]) == 2
        records = _records(asc)
        assert "WIRE 16 196 96 196" in records and "WIRE 96 196 176 196" in records

    async def test_a_route_over_a_pin_already_on_its_net_is_not_said_to_join_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        """``wire_pins`` reports the touch as a junction; the label on R2.1
        already puts it on the net, so the sheet does not say it again."""
        _write_sheet(
            work_dir / "route_over.asc",
            _res("R1", 96, 244),
            _res("R2", 192, 244),
            _res("R3", 288, 244),
            "FLAG 192 196 a",
            "FLAG 288 196 a",
        )
        data = await apply_ops(
            asc_state,
            "route_over.asc",
            [{"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R3.1"}],
        )
        assert not [w for w in data.get("warnings", []) if "lies inside the wire" in w]

    async def test_removing_a_duplicated_wire_that_holds_a_label_on_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(
            work_dir / "dup_label.asc",
            _res("R1", 96, 244),
            "WIRE 96 196 96 100",
            "WIRE 96 196 96 100",
            "FLAG 96 100 a",
        )
        with pytest.raises(NetlistError, match=r"label 'a' disconnected from R1\.1"):
            await apply_one(
                asc_state, asc, {"op": "remove_wire", "x1": 96, "y1": 196, "x2": 96, "y2": 100}
            )

    async def test_removing_a_duplicated_wire_between_pins_of_one_name_takes_every_copy(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The two pins stay one net by their labels' name, so the wire joined
        nothing that is not joined without it."""
        asc = _write_sheet(
            work_dir / "dup_named.asc",
            *_PAIR[:2],
            "WIRE 96 196 288 196",
            "WIRE 96 196 288 196",
            "FLAG 96 196 a",
            "FLAG 288 196 a",
        )
        result = await apply_one(
            asc_state, asc, {"op": "remove_wire", "x1": 96, "y1": 196, "x2": 288, "y2": 196}
        )
        assert result["removed"] == 2
        assert await _net_pins(asc_state, asc, "R1.1") == {"R1.1", "R2.1"}

    @pytest.mark.parametrize("direction", ["down", "up"])
    @pytest.mark.parametrize(
        ("lines", "cut", "left"),
        [
            pytest.param(
                ["WIRE 96 100 96 400"],
                [((96, 100, 96, 400), [(96, 100, 96, 196), (96, 292, 96, 400)])],
                ["WIRE 96 100 96 196", "WIRE 96 292 96 400"],
                id="a line past both pins",
            ),
            pytest.param(
                ["WIRE 96 400 96 196"],
                [((96, 400, 96, 196), [(96, 400, 96, 292)])],
                ["WIRE 96 400 96 292"],
                id="a line past one pin",
            ),
            pytest.param(
                ["WIRE 96 196 96 292", "WIRE 96 100 96 292"],
                [((96, 196, 96, 292), []), ((96, 100, 96, 292), [(96, 100, 96, 196)])],
                ["WIRE 96 100 96 196"],
                id="its own line and a longer one over it",
            ),
        ],
    )
    async def test_a_stretch_between_two_pins_of_one_part_is_cut_out_of_the_wires_through_it(
        self,
        asc_state: SessionState,
        work_dir: Path,
        lines: list[str],
        cut: list[tuple[tuple[int, ...], list[tuple[int, ...]]]],
        left: list[str],
        direction: str,
    ):
        """LTspice nets no wire there, and a line that goes on past the pins is
        one record, so no other op could take the stretch and leave the rest.
        The nets stay as they were."""
        asc = _write_sheet(
            work_dir / "past.asc",
            _res("R1", 96, 244),
            *lines,
            "WIRE 288 100 288 400",
            "FLAG 96 100 a",
            "FLAG 96 400 b",
        )
        nets = [await _net_pins(asc_state, asc, f"R1.{pin}") for pin in (1, 2)]
        ends = {"x1": 96, "y1": 196, "x2": 96, "y2": 292}
        if direction == "up":
            ends["y1"], ends["y2"] = ends["y2"], ends["y1"]
        op = {"op": "remove_wire", **ends}

        data = await batch_view(asc_state, asc, [op, op], stop_on_error=True)  # type: ignore[list-item]

        first, again = data["results"]
        assert [
            (tuple(_flat(each["wire"])), [tuple(_flat(part)) for part in each.get("left", [])])
            for each in first["cut_wires"]
        ] == cut
        assert "removed" not in first
        assert again["already_removed_by"] == 0
        on_disk = [line for line in asc.read_text().splitlines() if line.startswith("WIRE")]
        assert sorted(on_disk) == sorted([*left, "WIRE 288 100 288 400"])
        assert [await _net_pins(asc_state, asc, f"R1.{pin}") for pin in (1, 2)] == nets

    @pytest.mark.parametrize(
        ("lines", "ends"),
        [
            pytest.param(["WIRE 288 100 288 400"], (288, 196, 288, 292), id="a wire at no pin"),
            pytest.param(["WIRE 96 100 96 400"], (96, 100, 96, 292), id="more than the stretch"),
            pytest.param(["WIRE 96 100 96 400"], (96, 196, 96, 244), id="part of the stretch"),
            # A label in the middle joins the wire, so LTspice nets both halves.
            pytest.param(
                ["WIRE 96 100 96 400", "FLAG 96 244 mid"], (96, 196, 96, 292), id="a joined wire"
            ),
        ],
    )
    async def test_no_other_part_of_a_wire_is_cut_out(
        self, asc_state: SessionState, work_dir: Path, lines: list[str], ends: tuple[int, ...]
    ):
        """guard: a wire that joins something goes whole or not at all."""
        asc = _write_sheet(work_dir / "whole.asc", _res("R1", 96, 244), *lines)
        before = asc.read_bytes()
        op = {"op": "remove_wire", **dict(zip(("x1", "y1", "x2", "y2"), ends, strict=True))}
        with pytest.raises(NetlistError, match="No wire to remove"):
            await apply_one(asc_state, asc, op)
        assert asc.read_bytes() == before

    async def test_a_line_a_stretch_was_cut_out_of_is_not_said_to_be_removed(
        self, asc_state: SessionState, work_dir: Path
    ):
        """Named whole after the cut, the line is no longer there, but most of
        it is: that is refused, not taken for done."""
        asc = _write_sheet(work_dir / "then.asc", _res("R1", 96, 244), "WIRE 96 100 96 400")
        cut = {"op": "remove_wire", "x1": 96, "y1": 196, "x2": 96, "y2": 292}
        whole = {"op": "remove_wire", "x1": 96, "y1": 100, "x2": 96, "y2": 400}
        data = await batch_view(asc_state, asc, [cut, whole], stop_on_error=True)  # type: ignore[list-item]
        assert data["saved"] is False
        assert "No wire to remove" in data["results"][1]["error"]

    async def test_a_move_without_drag_may_leave_its_wiring(
        self, asc_state: SessionState, work_dir: Path
    ):
        """Without ``drag`` a part moves alone: what it leaves is the finished
        sheet's to say, not a refusal."""
        asc = _write_sheet(work_dir / "mv_alone.asc", *_PAIR)
        await apply_one(asc_state, asc, {"op": "move", "dx": -64, "dy": 0, "references": ["R1"]})
        assert "SYMBOL res 32 244 R0" in _records(asc)

    async def test_a_part_moved_inside_a_wire_is_said_to_join_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        # R3's top pin lands on the interior of the wire from R1.1 to R2.1.
        _write_sheet(work_dir / "mv_inside.asc", *_PAIR, _res("R3", 480, 400))
        data = await apply_ops(
            asc_state,
            "mv_inside.asc",
            [{"op": "move_component", "reference": "R3", "x": 192, "y": 244}],
        )
        assert (
            "R3.1 at (192,196) lies inside the wire (96,196)->(288,196), so it is joined to "
            "that wire's net, though no wire ends on it"
        ) in data["warnings"]


#: R1 and R2 side by side, R1's pin 1 labelled ``a``, and a wire between their
#: pins 2.
_TWO_PARTS = (
    _res("R1", 96, 96),
    _res("R2", 288, 96),
    "WIRE 96 144 288 144",
    "FLAG 96 48 a",
)

#: Every op that names a part, with ``REF`` where the part's reference goes.
_NAMING_OPS: tuple[dict[str, Any], ...] = (
    {"op": "set_component_value", "reference": "REF", "value": "2k"},
    {
        "op": "set_component_attribute",
        "reference": "REF",
        "attribute": "SpiceLine",
        "value": "x=1",
    },
    {"op": "set_component_attribute", "reference": "REF", "attribute": "InstName", "value": "R5"},
    {"op": "remove_component", "reference": "REF"},
    {"op": "move_component", "reference": "REF", "x": 96, "y": 400},
    {"op": "move", "references": ["REF"], "dx": 0, "dy": 400},
    {"op": "add_net_label", "net": "b", "pin": "REF.2"},
    {"op": "remove_net_label", "pin": "REF.1"},
    {"op": "wire_pins", "from_pin": "REF.1", "to_pin": "R2.1"},
    {"op": "remove_wire", "pin": "REF.2"},
)


def _naming(op: dict[str, Any], reference: str) -> dict[str, Any]:
    """``op`` with ``REF`` replaced by ``reference``."""
    return json.loads(json.dumps(op).replace('"REF', f'"{reference}'))


class TestAReferenceNamesThePartLTspiceDoes:
    """LTspice compares references without case (recorded as
    ``connectivity/shared_reference_case``), so ``r1`` names R1 for every op,
    as it already did for ``add_component``'s check that a name is free. A
    reference that names no part is refused with the parts there are."""

    @pytest.mark.parametrize("op", _NAMING_OPS, ids=lambda op: op["op"])
    async def test_every_op_reads_a_reference_in_any_case(
        self, asc_state: SessionState, work_dir: Path, op: dict[str, Any]
    ):
        written: dict[str, bytes] = {}
        # Files named apart by more than case: on Windows two names that
        # differ only by case are one file.
        for spelling, name in (("R1", "upper"), ("r1", "lower")):
            asc = _write_sheet(work_dir / f"spelled_{name}.asc", *_TWO_PARTS)
            await apply_one(asc_state, asc, _naming(op, spelling))
            written[spelling] = asc.read_bytes()
        assert written["r1"] == written["R1"]

    async def test_a_sheet_rewritten_within_one_file_time_tick_reads_as_written(
        self, asc_state: SessionState, work_dir: Path
    ):
        """An op batch saved through the test helper leaves no cached editor
        behind, as edit_schematic's commit leaves none: a sheet then written
        back with bytes of the same size, in the same file-time tick (set
        back here with ``os.utime``), reads as written, not as the edited
        editor."""
        asc = _write_sheet(work_dir / "rewritten.asc", *_TWO_PARTS)
        original = asc.read_bytes()
        before = asc.stat()
        rename = {"op": "set_component_attribute", "reference": "R1"}
        await apply_one(asc_state, asc, {**rename, "attribute": "InstName", "value": "R5"})
        asc.write_bytes(original)
        os.utime(asc, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert asc.stat().st_size == before.st_size
        assert sorted(load_editor(asc_state, asc).get_components()) == ["R1", "R2"]

    @pytest.mark.parametrize("op", _NAMING_OPS, ids=lambda op: op["op"])
    async def test_a_reference_no_part_has_is_refused_with_the_parts_there_are(
        self, asc_state: SessionState, work_dir: Path, op: dict[str, Any]
    ):
        asc = _write_sheet(work_dir / "missing.asc", *_TWO_PARTS)
        before = asc.read_bytes()
        with pytest.raises(NetlistError, match=r"^Component 'R9' not found\. Available: R1, R2$"):
            await apply_one(asc_state, asc, _naming(op, "R9"))
        assert asc.read_bytes() == before

    async def test_adding_a_part_under_another_case_of_a_reference_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        asc = _write_sheet(work_dir / "taken.asc", *_TWO_PARTS)
        add = {"op": "add_component", "symbol": "res", "x": 600, "y": 96}
        with pytest.raises(NetlistError, match="'r1' names it too"):
            await apply_one(asc_state, asc, {**add, "reference": "r1"})

    @pytest.mark.parametrize("spelling", ["R1", "r1", "R9"])
    async def test_inspect_traces_the_net_of_a_pin_in_any_case(
        self, asc_state: SessionState, work_dir: Path, spelling: str
    ):
        from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect

        asc = _write_sheet(work_dir / "traced.asc", *_TWO_PARTS)
        query = {"kind": "net", "path": str(asc), "at": f"{spelling}.1"}
        result = await handle_inspect(InspectInput.model_validate({"queries": [query]}), asc_state)
        assert result.structured_content is not None
        (item,) = result.structured_content["results"]
        if spelling == "R9":
            assert item["error"]["message"] == "Component 'R9' not found. Available: R1, R2"
        else:
            assert item["ok"], item
            assert item["data"]["labels"] == ["a"]
            assert [(p["reference"], p["pin"]) for p in item["data"]["pins"]] == [("R1", "1")]


#: R1 and R2 side by side: R1.1 at (200,52) and R2.1 at (400,52) in line.
_SIDE_BY_SIDE = (_res("R1", 200, 100), _res("R2", 400, 100))


@pytest.mark.parametrize(
    ("labels", "short"),
    [
        pytest.param({}, False, id="no_names"),
        pytest.param({"R1": "A", "R2": "B"}, True, id="two_names"),
        pytest.param(
            {"R1": "A", "R2": "B", "joined": "A B"}, False, id="two_names_joined_by_a_third_net"
        ),
        pytest.param({"R1": "out", "R2": "OUT"}, False, id="one_name_in_two_cases"),
        pytest.param({"R1": "A", "R2": "A"}, False, id="one_name"),
        pytest.param({"R1": "0", "R2": "B"}, False, id="ground_and_a_name"),
    ],
)
async def test_wire_pins_add_net_label_and_move_agree_on_a_short(
    asc_state: SessionState, work_dir: Path, labels: dict[str, str], short: bool
):
    """Each op joins R1.1's net to R2.1's: a wire between them, a label of
    R2.1's name on R1.1, and R2 moved with its labels until R2.1 is on R1.1.
    Names compare as LTspice compares them: nets that share a name, in any
    case, are one node already, and ground is no name."""
    lines = list(_SIDE_BY_SIDE)
    for ref, x in (("R1", 200), ("R2", 400)):
        if ref in labels:
            lines.append(f"FLAG {x} 52 {labels[ref]}")
    if "joined" in labels:
        first, second = labels["joined"].split()
        lines += ["WIRE 0 400 64 400", f"FLAG 0 400 {first}", f"FLAG 64 400 {second}"]
    ops = {
        "wire_pins": {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R2.1"},
        "add_net_label": {"op": "add_net_label", "net": labels.get("R2", "N"), "pin": "R1.1"},
        "move": {"op": "move", "references": ["R2"], "dx": -200, "dy": 0, "drag": True},
    }
    refusals: dict[str, str] = {}
    for name, op in ops.items():
        asc = _write_sheet(work_dir / f"short_{name}.asc", *lines)
        try:
            await apply_one(asc_state, asc, op)
        except NetlistError as refusal:
            refusals[name] = str(refusal)
    assert sorted(refusals) == (sorted(ops) if short else []), refusals
    assert all("short" in refusal for refusal in refusals.values()), refusals


#: R1.1 at (100,52) and R3.1 at (500,52): a route between them in line passes
#: (300,52).
_ROUTE_ENDS = (_res("R1", 100, 100), _res("R3", 500, 100))

#: What is at (300,52): a pin, a wire's end or a label, and the wiring that puts
#: it on the route's own net, on another net, or on none.
_AT_THE_POINT = {
    "pin": _res("R2", 300, 100),
    "wire_end": "WIRE 300 52 300 16",
    "label": "FLAG 300 52 A",
}
_ITS_NET = {
    "own": ("WIRE 100 52 100 0", "WIRE 100 0 300 0", "WIRE 300 0 300 52", "FLAG 100 52 A"),
    "other": ("WIRE 300 52 300 0", "WIRE 300 0 700 0", "FLAG 700 0 B", "FLAG 300 0 B"),
    "none": (),
}


@pytest.mark.parametrize("kind", list(_AT_THE_POINT))
@pytest.mark.parametrize("net", list(_ITS_NET))
async def test_a_route_joins_what_is_already_on_its_net_and_nothing_else(
    asc_state: SessionState, work_dir: Path, kind: str, net: str
):
    """A pin, a wire's end and a label the route passes are judged alike: on
    the net the route already joins, a junction; on any other net, or on none,
    a refusal, since the route would connect it."""
    lines = [*_ROUTE_ENDS, _AT_THE_POINT[kind], *_ITS_NET[net]]
    if kind == "label" and net == "other":
        lines.remove("FLAG 300 52 A")
        lines.append("FLAG 300 52 B")
    asc = _write_sheet(work_dir / "route.asc", *lines)
    route = {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R3.1"}
    if net == "own":
        result = await apply_one(asc_state, asc, route)
        junctions = result.get("junctions")
        assert isinstance(junctions, list)
        assert {(j["x"], j["y"]) for j in junctions} == {(300, 52)}, junctions
    else:
        with pytest.raises(NetlistError, match=r"Refused to connect R1\.1 to R3\.1"):
            await apply_one(asc_state, asc, route)


#: R1 with a wire straight between its pins, which LTspice drops, and a label
#: of its own name on each pin (recorded as ``connectivity/same_instance_wire``).
_TIED = (_res("R1", 96, 144), "WIRE 96 96 96 192", "FLAG 96 96 a", "FLAG 96 192 b")


@pytest.mark.parametrize(
    "op",
    [
        {"op": "add_component", "reference": "R2", "symbol": "res", "x": 96, "y": 192},
        {"op": "move_component", "reference": "R2", "x": 96, "y": 192},
        {"op": "add_net_label", "net": "c", "x": 96, "y": 144},
        {"op": "add_net_label", "net": "0", "x": 96, "y": 144},
        {"op": "wire_pins", "from_pin": "R2.1", "to_pin": {"x": 96, "y": 144}},
    ],
    ids=lambda op: f"{op['op']}_{op.get('net', '')}",
)
async def test_what_lands_on_a_wire_ltspice_drops_keeps_it_and_a_short_is_refused(
    asc_state: SessionState, work_dir: Path, op: dict[str, Any]
):
    """A pin, a label or a wire's end between the ends of the dropped wire
    keeps it (the ``same_instance_pin_inside``, ``same_instance_label_inside``
    and ``same_instance_t_junction`` recordings), joining R1's two pins, whose
    nets each carry a name. R2 waits at (400,144), its pin 1 at (400,96)."""
    asc = _write_sheet(work_dir / "tied.asc", *_TIED, _res("R2", 400, 144))
    if op["op"] == "add_component":
        asc = _write_sheet(work_dir / "tied.asc", *_TIED)
    if op["op"] == "wire_pins":
        asc = _write_sheet(
            work_dir / "tied.asc", *_TIED, _res("R2", 400, 144), "WIRE 400 96 400 144"
        )
        op = {**op, "from_pin": {"x": 400, "y": 144}}
    before = asc.read_bytes()
    with pytest.raises(NetlistError, match=r"\['a'\]; \['b'\]|\['a'\] and .* \['a', 'b'\]"):
        await apply_one(asc_state, asc, op)
    assert asc.read_bytes() == before
