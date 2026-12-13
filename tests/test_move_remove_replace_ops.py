"""``edit_schematic``'s ops that move, remove and replace what a sheet holds:
``replace_component``, ``remove_directive``, ``remove_wire``,
``remove_net_label``, ``move`` and ``move_component``, each through the tool.

Each is applied to a sheet in every encoding and line ending the editor reads,
where the lines it does not touch keep their bytes; to the parts that make a
placement harder (turned and mirrored, a hierarchical block, two parts of one
symbol, a wire that ends on a pin); and asked for each thing it refuses. The
expected sheets come from ``docs/design/mcp_surface.md`` ("A.3 Edit ops") and,
where one exists, a recording of LTspice. A sheet is compared as its records
(a part with its attribute lines is one), since the editor may write records
in another order than it read them.
"""

from __future__ import annotations

import codecs
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import NetlistError, SymbolResolutionError
from ltspice_mcp.lib.schematic_ops import blank_sheet, sheet_nets
from ltspice_mcp.state import SessionState
from tests._asc_ops import apply_one, apply_ops, run_ops, sheet_findings
from tests._schematic_fixtures import open_editor

pytestmark = pytest.mark.asyncio


def _write(path: Path, *lines: str) -> Path:
    """A blank sheet plus ``lines``, UTF-8 with LF line ends on every platform."""
    path.write_bytes((blank_sheet() + "".join(f"{line}\n" for line in lines)).encode())
    return path


def _records(text: str) -> list[tuple[str, ...]]:
    """The records of a sheet's text: each line, a part's ``WINDOW`` and
    ``SYMATTR`` lines joined to its ``SYMBOL`` line, in no order."""
    groups: list[tuple[str, ...]] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        if not line:
            continue
        if line.startswith(("WINDOW ", "SYMATTR ")) and groups:
            groups[-1] = (*groups[-1], line)
        else:
            groups.append((line,))
    return sorted(groups)


def _sheet_records(path: Path, encoding: str = "utf-8") -> list[tuple[str, ...]]:
    return _records(path.read_bytes().decode(encoding))


def _with(
    lines: tuple[str, ...], *, drop: tuple[str, ...] = (), swap: dict[str, str] | None = None
) -> list[tuple[str, ...]]:
    """The records of a blank sheet with ``lines``, ``drop`` taken out and each
    line of ``swap`` replaced."""
    swap = swap or {}
    kept = [swap.get(line, line) for line in lines if line not in drop]
    return _records(blank_sheet() + "\n".join(kept))


async def _refused(state: SessionState, sheet: Path, op: dict[str, Any], message: str) -> None:
    """``op`` is refused with ``message``, and the sheet is left as it was."""
    before = sheet.read_bytes()  # noqa: ASYNC240
    with pytest.raises(NetlistError, match=message):
        await apply_one(state, sheet, op)
    assert sheet.read_bytes() == before  # noqa: ASYNC240


# --------------------------------------------------------------------------- encodings

#: R1 between label 'in' and ground, R2 alone, a loose wire, a directive, and a
#: comment holding a character outside ASCII that no op below touches.
_SHEET = (
    "WIRE 0 -96 0 -48",
    "WIRE 0 48 0 96",
    "WIRE 160 -128 256 -128",
    "FLAG 0 -96 in",
    "FLAG 0 96 0",
    "SYMBOL res 0 0 R0",
    "SYMATTR InstName R1",
    "SYMATTR Value 1k",
    "SYMBOL res 400 0 R0",
    "SYMATTR InstName R2",
    "SYMATTR Value 2k",
    "TEXT 0 160 Left 2 !.tran 1m",
)

#: Each op, with the lines of ``_SHEET`` it takes out and those it changes.
_EDITS: dict[str, tuple[dict[str, Any], tuple[str, ...], dict[str, str]]] = {
    "replace_component": (
        # ind's pins are where res's are, so no wire is drawn.
        {"op": "replace_component", "reference": "R1", "symbol": "ind"},
        (),
        {"SYMBOL res 0 0 R0": "SYMBOL ind 0 0 R0"},
    ),
    "remove_directive": (
        {"op": "remove_directive", "instruction": ".tran 1m"},
        ("TEXT 0 160 Left 2 !.tran 1m",),
        {},
    ),
    "remove_wire": (
        {"op": "remove_wire", "x1": 160, "y1": -128, "x2": 256, "y2": -128},
        ("WIRE 160 -128 256 -128",),
        {},
    ),
    "remove_net_label": (
        {"op": "remove_net_label", "x": 0, "y": -96},
        ("FLAG 0 -96 in",),
        {},
    ),
    "move": (
        {"op": "move", "dx": 32, "dy": 0, "texts": [".tran 1m"]},
        (),
        {"TEXT 0 160 Left 2 !.tran 1m": "TEXT 32 160 Left 2 !.tran 1m"},
    ),
    "move_component": (
        {"op": "move_component", "reference": "R2", "x": 480, "y": 0},
        (),
        {"SYMBOL res 400 0 R0": "SYMBOL res 480 0 R0"},
    ),
}

#: How a sheet is stored: its codec, its byte order mark and line end as read,
#: and the codec and mark it is written back in.
_STORED: dict[str, tuple[str, bytes, str, str]] = {
    # 8-bit text, read as Windows-1252 (lib/encoding.py), kept.
    "cp1252-crlf": ("cp1252", b"", "\r\n", "cp1252"),
    "cp1252": ("cp1252", b"", "\n", "cp1252"),
    # Neither LTspice build reads a sheet behind a UTF-16 mark, and both read
    # UTF-16 LE without one (export/micro_utf16le_bom, export/micro_utf16le).
    "utf-16-le-mark": ("utf-16-le", codecs.BOM_UTF16_LE, "\n", "utf-16-le"),
    "utf-16-le": ("utf-16-le", b"", "\n", "utf-16-le"),
    # No recording shows a big-endian sheet; mcp_surface.md has a sheet written
    # back in the encoding it was read in.
    "utf-16-be": ("utf-16-be", b"", "\n", "utf-16-be"),
}


@pytest.mark.parametrize("stored", list(_STORED))
@pytest.mark.parametrize("edit", list(_EDITS))
async def test_an_edit_keeps_the_encoding_line_ends_and_every_line_it_does_not_touch(
    asc_state: SessionState, work_dir: Path, edit: str, stored: str
):
    codec, mark, newline, written = _STORED[stored]
    op, drop, swap = _EDITS[edit]
    comment = f"TEXT 0 200 Left 2 ;café {stored}"
    text = (blank_sheet() + "".join(f"{line}\n" for line in (*_SHEET, comment))).replace(
        "\n", newline
    )
    sheet = work_dir / "coded.asc"
    sheet.write_bytes(mark + text.encode(codec))

    data = await apply_ops(asc_state, sheet.name, [op])

    assert data["commit_state"] == "committed", data
    after = sheet.read_bytes()
    assert not after.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
    assert (comment + newline).encode(written) in after
    read = after.decode(written)
    if newline == "\r\n":
        assert "\n" not in read.replace("\r\n", "")
    else:
        assert "\r" not in read
    assert _records(read) == _with((*_SHEET, comment), drop=drop, swap=swap)


# --------------------------------------------------------------------------- replace_component

#: R1 turned and mirrored (M90 takes a pin's (x, y) to (y, x): the
#: symbol-orientation recordings, export/orientation_res), so res's pins
#: (0,-48) and (0,48) are at (-48,0) and (48,0), each wired out to a label.
_MIRRORED = (
    "WIRE -96 0 -48 0",
    "WIRE 48 0 96 0",
    "FLAG -96 0 a",
    "FLAG 96 0 b",
    "SYMBOL res 0 0 M90",
    "SYMATTR InstName R1",
    "SYMATTR Value 1k",
    "SYMATTR SpiceLine tol=1",
)


def _joined(sheet: Path, reference: str) -> dict[str, set[str]]:
    """Each pin of ``reference`` with the labels its net carries."""
    nets = sheet_nets(open_editor(sheet))
    return {
        pin.name: set(nets.texts(nets.of_pin(pin)))
        for pin in nets.pins
        if pin.reference == reference
    }


class TestReplaceComponent:
    async def test_a_turned_and_mirrored_part_keeps_its_turn_attributes_and_nets(
        self, asc_state: SessionState, work_dir: Path
    ):
        """cap's pins (0,-32) and (0,32) land at (-32,0) and (32,0) under M90,
        so each is wired back to where res's pin was."""
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        result = await apply_one(
            asc_state, sheet, {"op": "replace_component", "reference": "R1", "symbol": "cap"}
        )
        assert result["was"] == "res"
        assert sorted(
            (w["from"]["x"], w["from"]["y"], w["to"]["x"], w["to"]["y"]) for w in result["wires"]
        ) == [(-32, 0, -48, 0), (32, 0, 48, 0)]
        assert _sheet_records(sheet) == _with(
            (*_MIRRORED, "WIRE -32 0 -48 0", "WIRE 32 0 48 0"),
            swap={"SYMBOL res 0 0 M90": "SYMBOL cap 0 0 M90"},
        )
        assert _joined(sheet, "R1") == {"1": {"a"}, "2": {"b"}}

    async def test_a_symbol_not_found_is_refused_naming_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        await _refused(
            asc_state,
            sheet,
            {"op": "replace_component", "reference": "R1", "symbol": "nosuch"},
            "Symbol 'nosuch' was not found",
        )

    async def test_a_part_whose_own_symbol_is_not_found_stops_the_sheet_opening(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The op's own refusal of a part whose old pins are unknown is not
        reached: the tool does not open a sheet with a symbol it cannot use
        (mcp_surface.md, ``symbol_unresolved``)."""
        sheet = _write(work_dir / "unknown.asc", "SYMBOL nosuch 0 0 R0", "SYMATTR InstName R1")
        before = sheet.read_bytes()
        with pytest.raises(
            SymbolResolutionError, match=r"Symbol 'nosuch' of R1 at \(0,0\) was not found"
        ):
            await apply_ops(
                asc_state,
                sheet.name,
                [{"op": "replace_component", "reference": "R1", "symbol": "res"}],
            )
        assert sheet.read_bytes() == before

    async def test_a_moved_pin_with_no_wire_back_to_its_net_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        """cap's pin 1 lands at (0,-32), on the line of res's pin at (0,-48);
        the one route back, straight, runs through label x at (0,-40), which
        would join x to net in."""
        sheet = _write(
            work_dir / "no_bridge.asc",
            "WIRE 0 -96 0 -48",
            "WIRE 0 48 0 96",
            "FLAG 0 -96 in",
            "FLAG 0 96 0",
            "FLAG 0 -40 x",
            "SYMBOL res 0 0 R0",
            "SYMATTR InstName R1",
        )
        await _refused(
            asc_state,
            sheet,
            {"op": "replace_component", "reference": "R1", "symbol": "cap"},
            r"Refused to replace R1: its pin 1 moves to \(0,-32\), and no wire back to "
            r"\(0,-48\), where its wiring ends, can be drawn: .*merge named nets \['in', 'x'\]",
        )

    async def test_a_pin_landing_on_a_crossing_of_two_named_nets_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        """res's pin 1 would land at (0,-48), where wire a and wire b cross
        with neither ending there; a pin there joins both."""
        sheet = _write(
            work_dir / "crossing.asc",
            "WIRE -32 -48 32 -48",
            "WIRE 0 -80 0 -40",
            "FLAG -32 -48 a",
            "FLAG 0 -80 b",
            "SYMBOL cap 0 0 R0",
            "SYMATTR InstName C1",
            "SYMATTR Value 1n",
        )
        await _refused(
            asc_state,
            sheet,
            {"op": "replace_component", "reference": "C1", "symbol": "res"},
            r"Refused to replace C1: C1\.1 would land at \(0,-48\), where wires of nets "
            r"that each carry a name cross",
        )

    async def test_one_of_two_parts_of_a_symbol_is_replaced_and_the_other_kept(
        self, asc_state: SessionState, work_dir: Path
    ):
        lines = (
            "SYMBOL res 0 0 R0",
            "SYMATTR InstName R1",
            "SYMATTR Value 1k",
            "SYMBOL res 160 0 R0",
            "SYMATTR InstName R2",
            "SYMATTR Value 1k",
        )
        sheet = _write(work_dir / "two.asc", *lines)
        await apply_one(
            asc_state,
            sheet,
            {"op": "replace_component", "reference": "R2", "symbol": "ind", "value": "1u"},
        )
        assert _sheet_records(sheet) == _records(
            blank_sheet()
            + "SYMBOL res 0 0 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
            + "SYMBOL ind 160 0 R0\nSYMATTR InstName R2\nSYMATTR Value 1u\n"
        )

    async def test_a_block_is_replaced_by_a_block_whose_pins_are_where_its_were(
        self, asc_state: SessionState, work_dir: Path
    ):
        _blocks(work_dir, "blk", "blk2")
        lines = (
            "WIRE -96 0 -32 0",
            "WIRE 32 0 96 0",
            "FLAG -96 0 a",
            "FLAG 96 0 b",
            "SYMBOL blk 0 0 R0",
            "SYMATTR InstName X1",
        )
        sheet = _write(work_dir / "top.asc", *lines)
        result = await apply_one(
            asc_state, sheet, {"op": "replace_component", "reference": "X1", "symbol": "blk2"}
        )
        assert result["was"] == "blk"
        assert "wires" not in result
        assert _sheet_records(sheet) == _with(
            lines, swap={"SYMBOL blk 0 0 R0": "SYMBOL blk2 0 0 R0"}
        )
        assert _joined(sheet, "X1") == {"IN": {"a"}, "OUT": {"b"}}


def _blocks(folder: Path, *names: str) -> None:
    """A hierarchical block for each of ``names``: its symbol, with pin IN at
    (-32,0) and OUT at (32,0), and its own sheet beside it, with a port for each."""
    for name in names:
        (folder / f"{name}.asy").write_bytes(
            b"Version 4\nSymbolType BLOCK\nRECTANGLE Normal -32 -32 32 32\n"
            b"PIN -32 0 LEFT 8\nPINATTR PinName IN\nPINATTR SpiceOrder 1\n"
            b"PIN 32 0 RIGHT 8\nPINATTR PinName OUT\nPINATTR SpiceOrder 2\n"
        )
        _write(
            folder / f"{name}.asc",
            "WIRE -32 0 32 0",
            "FLAG -32 0 IN",
            "IOPIN -32 0 In",
            "FLAG 32 0 OUT",
            "IOPIN 32 0 Out",
        )


# --------------------------------------------------------------------------- remove_directive

_TWO_EQUAL = (
    "TEXT 16 16 Left 2 !.tran 1m",
    "TEXT 16 64 Left 2 ;.tran 1m",
    "TEXT 16 112 Left 2 !.op",
)


class TestRemoveDirective:
    async def test_a_text_two_records_hold_removes_both_and_names_each(
        self, asc_state: SessionState, work_dir: Path
    ):
        """A literal names every text equal to it, directive or comment, and
        the op removes every text it names (mcp_surface.md, A.3)."""
        sheet = _write(work_dir / "equal.asc", *_TWO_EQUAL)
        result = await apply_one(
            asc_state, sheet, {"op": "remove_directive", "instruction": ".tran 1m"}
        )
        assert result["removed_texts"] == [
            {"kind": "directive", "text": ".tran 1m", "x": 16, "y": 16},
            {"kind": "comment", "text": ".tran 1m", "x": 16, "y": 64},
        ]
        assert _sheet_records(sheet) == _with(("TEXT 16 112 Left 2 !.op",))

    @pytest.mark.parametrize(
        ("instruction", "message"),
        [
            (".ac", r"No directive or comment matched '\.ac' exactly"),
            ("regex:^\\.ac", r"No directive or comment matched regex '\^\\\\\.ac'"),
            ("regex: ", "Empty regex pattern would match every directive"),
            ("regex:(", r"Invalid regex '\('"),
        ],
        ids=["literal", "regex", "empty-regex", "bad-regex"],
    )
    async def test_what_names_no_text_is_refused(
        self, asc_state: SessionState, work_dir: Path, instruction: str, message: str
    ):
        sheet = _write(work_dir / "equal.asc", *_TWO_EQUAL)
        await _refused(
            asc_state, sheet, {"op": "remove_directive", "instruction": instruction}, message
        )


# --------------------------------------------------------------------------- remove_wire

#: R1 with a wire from each pin: up to label 'in', down to a duplicated pair
#: of segments that go on to ground.
_WIRED = (
    "WIRE 0 -96 0 -48",
    "WIRE 0 48 0 96",
    "WIRE 0 96 0 144",
    "WIRE 0 96 0 144",
    "FLAG 0 -96 in",
    "FLAG 0 144 0",
    "SYMBOL res 0 0 R0",
    "SYMATTR InstName R1",
    "SYMATTR Value 1k",
)


class TestRemoveWire:
    async def test_a_wire_ending_on_a_pin_goes_the_pin_stays_and_is_said_to_float(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The reply says of the open pin what the sheet's findings say."""
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        data = await apply_ops(
            asc_state, sheet.name, [{"op": "remove_wire", "x1": 0, "y1": -48, "x2": 0, "y2": -96}]
        )
        assert data["commit_state"] == "committed", data
        assert data["results"] == [{"index": 0, "op": "remove_wire", "removed": 1}]
        assert _sheet_records(sheet) == _with(_WIRED, drop=("WIRE 0 -96 0 -48",))
        floating = [
            found.detail
            for found in sheet_findings(open_editor(sheet))
            if found.rule == "floating_pin"
        ]
        assert len(floating) == 1
        assert floating[0].startswith("Floating pin: R1.1 at (0,-48)")
        assert any(warning.startswith(floating[0]) for warning in data["warnings"]), data

    async def test_the_point_form_removes_every_wire_ending_there(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        result = await apply_one(asc_state, sheet, {"op": "remove_wire", "x": 0, "y": 96})
        assert result["removed"] == 3
        assert _sheet_records(sheet) == _with(_WIRED, drop=("WIRE 0 48 0 96", "WIRE 0 96 0 144"))

    async def test_the_pin_form_removes_the_wires_ending_on_the_pin(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        result = await apply_one(asc_state, sheet, {"op": "remove_wire", "pin": "R1.2"})
        assert result["removed"] == 1
        assert _sheet_records(sheet) == _with(_WIRED, drop=("WIRE 0 48 0 96",))

    async def test_a_duplicated_segment_whose_removal_splits_no_net_goes_whole(
        self, asc_state: SessionState, work_dir: Path
    ):
        """With a third path from R1.2 to the ground label, the two copies are
        not the only connection, so both go."""
        lines = (*_WIRED, "WIRE 0 96 64 96", "WIRE 64 96 64 144", "WIRE 64 144 0 144")
        sheet = _write(work_dir / "redundant.asc", *lines)
        result = await apply_one(
            asc_state, sheet, {"op": "remove_wire", "x1": 0, "y1": 144, "x2": 0, "y2": 96}
        )
        assert result["removed"] == 2
        assert _sheet_records(sheet) == _with(lines, drop=("WIRE 0 96 0 144",))

    async def test_a_wire_an_earlier_op_took_is_said_to_be_taken_by_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        data = await apply_ops(
            asc_state,
            sheet.name,
            [
                {"op": "remove_wire", "pin": "R1.1"},
                {"op": "remove_wire", "x1": 0, "y1": -96, "x2": 0, "y2": -48},
            ],
        )
        assert data["commit_state"] == "committed", data
        assert data["results"] == [
            {"index": 0, "op": "remove_wire", "removed": 1},
            {"index": 1, "op": "remove_wire", "already_removed_by": 0},
        ]

    @pytest.mark.parametrize(
        ("op", "message"),
        [
            ({}, "remove_wire needs either all of x1,y1,x2,y2"),
            ({"x1": 0, "y1": -96, "x2": 0}, "remove_wire needs either all of x1,y1,x2,y2"),
            ({"x1": 160, "y1": 0, "x2": 160, "y2": 96}, r"\(160,0\)"),
            ({"x": 320, "y": 320}, r"\(320,320\)"),
            ({"pin": "R9.1"}, r"Component 'R9' not found\. Available: R1"),
            (
                {"x1": 0, "y1": 96, "x2": 0, "y2": 144},
                "Refusing to remove the 2 copies of \\(0,96\\)->\\(0,144\\): they are one "
                "connection drawn 2 times, and removing it would split the net",
            ),
        ],
        ids=["no-form", "half-a-segment", "no-segment", "no-point", "no-part", "split"],
    )
    async def test_what_cannot_be_removed_is_refused(
        self, asc_state: SessionState, work_dir: Path, op: dict[str, Any], message: str
    ):
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        await _refused(asc_state, sheet, {"op": "remove_wire", **op}, message)


# --------------------------------------------------------------------------- remove_net_label


class TestRemoveNetLabel:
    async def test_the_label_on_a_pin_goes(self, asc_state: SessionState, work_dir: Path):
        lines = ("FLAG 0 -48 top", "SYMBOL res 0 0 R0", "SYMATTR InstName R1")
        sheet = _write(work_dir / "label.asc", *lines)
        result = await apply_one(asc_state, sheet, {"op": "remove_net_label", "pin": "R1.1"})
        assert result["removed"] == 1
        assert _sheet_records(sheet) == _with(lines, drop=("FLAG 0 -48 top",))

    async def test_a_label_an_earlier_op_took_is_said_to_be_taken_by_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        data = await apply_ops(
            asc_state,
            sheet.name,
            [
                {"op": "remove_net_label", "x": 0, "y": -96},
                {"op": "remove_net_label", "x": 0, "y": -96},
            ],
        )
        assert data["commit_state"] == "committed", data
        assert data["results"] == [
            {"index": 0, "op": "remove_net_label", "removed": 1},
            {"index": 1, "op": "remove_net_label", "already_removed_by": 0},
        ]

    @pytest.mark.parametrize(
        ("op", "message"),
        [
            ({}, "remove_net_label needs either pin or both x and y"),
            ({"x": 320, "y": 320}, r"No net label at \(320, ?320\), and nothing else is there"),
            ({"x": 0, "y": -48}, r"No net label at \(0, ?-48\); there: "),
        ],
        ids=["no-place", "nothing-there", "a-pin-there"],
    )
    async def test_where_no_label_is_it_is_refused(
        self, asc_state: SessionState, work_dir: Path, op: dict[str, Any], message: str
    ):
        sheet = _write(work_dir / "wired.asc", *_WIRED)
        await _refused(asc_state, sheet, {"op": "remove_net_label", **op}, message)


# --------------------------------------------------------------------------- move


class TestMove:
    async def test_a_region_holding_a_wire_takes_the_label_on_it(
        self, asc_state: SessionState, work_dir: Path
    ):
        lines = (
            "WIRE 160 0 320 0",
            "FLAG 240 0 mid",
            "SYMBOL res 0 0 R0",
            "SYMATTR InstName R1",
        )
        sheet = _write(work_dir / "region.asc", *lines)
        result = await apply_one(
            asc_state,
            sheet,
            {
                "op": "move",
                "dx": 0,
                "dy": 64,
                "region": {"x1": 144, "y1": -16, "x2": 336, "y2": 16},
            },
        )
        assert result["moved"]["labels"] == 1
        assert _sheet_records(sheet) == _with(
            lines,
            swap={"WIRE 160 0 320 0": "WIRE 160 64 320 64", "FLAG 240 0 mid": "FLAG 240 64 mid"},
        )

    async def test_a_turned_and_mirrored_part_keeps_its_turn(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        result = await apply_one(
            asc_state,
            sheet,
            {"op": "move", "dx": 0, "dy": 160, "references": ["R1"], "drag": True},
        )
        assert result["moved"]["parts"] == ["R1"]
        # With drag each wire's end on a pin moves with it; the other end and
        # the label on it stay, so the wire runs off its axis.
        assert _sheet_records(sheet) == _with(
            _MIRRORED,
            swap={
                "SYMBOL res 0 0 M90": "SYMBOL res 0 160 M90",
                "WIRE -96 0 -48 0": "WIRE -96 0 -48 160",
                "WIRE 48 0 96 0": "WIRE 48 160 96 0",
            },
        )

    async def test_a_block_moves_with_its_wires_dragged(
        self, asc_state: SessionState, work_dir: Path
    ):
        _blocks(work_dir, "blk")
        lines = (
            "WIRE -96 0 -32 0",
            "FLAG -96 0 a",
            "SYMBOL blk 0 0 R0",
            "SYMATTR InstName X1",
        )
        sheet = _write(work_dir / "top.asc", *lines)
        await apply_one(
            asc_state, sheet, {"op": "move", "dx": 64, "dy": 0, "references": ["X1"], "drag": True}
        )
        # The wire's end on IN moves with the pin; its other end and the label stay.
        assert _sheet_records(sheet) == _with(
            lines,
            swap={
                "WIRE -96 0 -32 0": "WIRE -96 0 32 0",
                "SYMBOL blk 0 0 R0": "SYMBOL blk 64 0 R0",
            },
        )

    async def test_a_move_joining_two_named_nets_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "two_nets.asc", "FLAG 0 0 a", "WIRE 64 0 128 0", "FLAG 128 0 b")
        await _refused(
            asc_state,
            sheet,
            {"op": "move", "dx": 64, "dy": 0, "labels": [{"x": 0, "y": 0}]},
            r"Refused to move: it would join nets that each carry a name \['a', 'b'\]",
        )

    async def test_a_drag_that_would_cut_what_stays_off_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        """R2's pin 1 touches R1's pin 2 with no wire; dragging R1 alone would
        part them."""
        sheet = _write(
            work_dir / "touching.asc",
            "SYMBOL res 0 0 R0",
            "SYMATTR InstName R1",
            "SYMBOL res 0 96 R0",
            "SYMATTR InstName R2",
        )
        await _refused(
            asc_state,
            sheet,
            {"op": "move", "dx": 160, "dy": 0, "references": ["R1"], "drag": True},
            r"would cut R2\.1 off from R1\.2\. R2 stays\. Name it in references to move it too",
        )


# --------------------------------------------------------------------------- move_component


class TestMoveComponent:
    async def test_a_turn_given_replaces_the_old_one(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        await apply_one(
            asc_state,
            sheet,
            {"op": "move_component", "reference": "R1", "x": 320, "y": 320, "rotation": "R180"},
        )
        assert _sheet_records(sheet) == _with(
            _MIRRORED, swap={"SYMBOL res 0 0 M90": "SYMBOL res 320 320 R180"}
        )

    async def test_with_no_turn_given_a_mirrored_part_keeps_its_turn(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        await apply_one(
            asc_state, sheet, {"op": "move_component", "reference": "R1", "x": 320, "y": 320}
        )
        assert _sheet_records(sheet) == _with(
            _MIRRORED, swap={"SYMBOL res 0 0 M90": "SYMBOL res 320 320 M90"}
        )

    async def test_the_wires_a_moved_part_leaves_are_said_as_the_sheet_holds_them(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The part goes alone: its wires stay where its pins were, each end
        there on nothing, and its pins at the new place on nothing; the reply
        says what the sheet's findings say."""
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        data = await apply_ops(
            asc_state,
            sheet.name,
            [{"op": "move_component", "reference": "R1", "x": 320, "y": 320}],
        )
        assert data["commit_state"] == "committed", data
        assert _sheet_records(sheet) == _with(
            _MIRRORED, swap={"SYMBOL res 0 0 M90": "SYMBOL res 320 320 M90"}
        )
        found = sheet_findings(open_editor(sheet))
        rules = Counter(one.rule for one in found)
        assert rules["dangling_wire_end"] == 2
        assert rules["floating_pin"] == 2
        for one in found:
            if one.rule in ("dangling_wire_end", "floating_pin"):
                assert any(warning.startswith(one.detail) for warning in data["warnings"]), (
                    one.detail,
                    data["warnings"],
                )
        points = {
            point for one in found if one.rule == "dangling_wire_end" for point in one.points
        }
        assert points == {(-48, 0), (48, 0)}

    async def test_a_block_moves(self, asc_state: SessionState, work_dir: Path):
        _blocks(work_dir, "blk")
        lines = ("SYMBOL blk 0 0 R0", "SYMATTR InstName X1")
        sheet = _write(work_dir / "top.asc", *lines)
        await apply_one(
            asc_state,
            sheet,
            {"op": "move_component", "reference": "X1", "x": 160, "y": 0, "rotation": "R90"},
        )
        assert _sheet_records(sheet) == _with(
            lines, swap={"SYMBOL blk 0 0 R0": "SYMBOL blk 160 0 R90"}
        )

    async def test_a_reference_no_part_has_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(work_dir / "mirrored.asc", *_MIRRORED)
        await _refused(
            asc_state,
            sheet,
            {"op": "move_component", "reference": "R9", "x": 0, "y": 0},
            r"Component 'R9' not found\. Available: R1",
        )

    async def test_a_pin_landing_on_a_crossing_of_two_named_nets_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        sheet = _write(
            work_dir / "crossing.asc",
            "WIRE 288 400 352 400",
            "WIRE 320 368 320 432",
            "FLAG 288 400 a",
            "FLAG 320 368 b",
            "SYMBOL res 0 0 R0",
            "SYMATTR InstName R1",
        )
        await _refused(
            asc_state,
            sheet,
            {"op": "move_component", "reference": "R1", "x": 320, "y": 448},
            r"Refused to move R1: R1\.1 would land at \(320,400\), where wires of nets "
            r"that each carry a name cross",
        )

    async def test_a_pin_landing_on_a_wire_ltspice_drops_is_refused(
        self, asc_state: SessionState, work_dir: Path
    ):
        """The wire runs straight from R2's pin 1 to its pin 2, which LTspice
        leaves out; a pin on it keeps it, shorting R2's two named nets."""
        sheet = _write(
            work_dir / "dropped.asc",
            "WIRE 320 -48 320 48",
            "FLAG 320 -48 a",
            "FLAG 320 48 b",
            "SYMBOL res 320 0 R0",
            "SYMATTR InstName R2",
            "SYMBOL res 0 0 R0",
            "SYMATTR InstName R1",
        )
        await _refused(
            asc_state,
            sheet,
            {"op": "move_component", "reference": "R1", "x": 320, "y": 48},
            r"Refused to move R1: R1\.1 would land at \(320,0\) on the wire .*, which "
            r"runs straight between two pins of one part",
        )


# --------------------------------------------------------------------------- one batch


def _batch_sheet() -> tuple[str, ...]:
    lines: list[str] = []
    for i in range(1, 9):
        x = 160 * i
        lines += [
            f"WIRE {x} -96 {x} -48",
            f"WIRE {x} 48 {x} 96",
            f"FLAG {x} -96 n{i}",
            f"FLAG {x} 96 0",
            f"SYMBOL res {x} 0 R0",
            f"SYMATTR InstName R{i}",
            "SYMATTR Value 1k",
        ]
    lines += [f"TEXT 0 {200 + 32 * k} Left 2 !.param p{k}=1" for k in range(1, 7)]
    lines += [f"WIRE 0 {400 + 32 * k} 64 {400 + 32 * k}" for k in range(1, 7)]
    return tuple(lines)


def _batch_ops() -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = [
        {"op": "remove_directive", "instruction": ".param p1=1"},
        {"op": "remove_directive", "instruction": "regex:p2="},
        {"op": "move", "dx": 16, "dy": 0, "texts": [".param p3=1"]},
        {"op": "move", "dx": 16, "dy": 0, "texts": ["regex:p4="]},
        {"op": "move", "dx": 0, "dy": 320, "references": ["R7"]},
        {"op": "move", "dx": 0, "dy": 320, "references": ["R8"]},
        {"op": "remove_net_label", "x": 160, "y": -96},
        {"op": "remove_net_label", "x": 320, "y": -96},
        {"op": "move_component", "reference": "R3", "x": 480, "y": 700},
        {"op": "move_component", "reference": "R4", "x": 640, "y": 700, "rotation": "R90"},
        {"op": "replace_component", "reference": "R5", "symbol": "ind"},
        {"op": "replace_component", "reference": "R6", "symbol": "cap"},
    ]
    ops += [
        {"op": "remove_wire", "x1": 0, "y1": 400 + 32 * k, "x2": 64, "y2": 400 + 32 * k}
        for k in range(1, 5)
    ]
    ops += [
        {"op": "set_component_value", "reference": f"R{i}", "value": f"{i}k"} for i in range(1, 9)
    ]
    ops += [
        {"op": "add_directive", "instruction": f".param q{j}=1", "x": 0, "y": 800 + 32 * j}
        for j in range(6)
    ]
    ops += [
        {
            "op": "add_component",
            "reference": f"R{20 + j}",
            "symbol": "res",
            "x": 1600 + 160 * j,
            "y": 0,
        }
        for j in range(6)
    ]
    ops += [
        {"op": "add_net_label", "net": "f5", "x": 0, "y": 560},
        {"op": "add_net_label", "net": "f6", "x": 0, "y": 592},
        {
            "op": "set_component_attribute",
            "reference": "R1",
            "attribute": "SpiceLine",
            "value": "tol=1",
        },
        {
            "op": "set_component_attribute",
            "reference": "R2",
            "attribute": "SpiceLine",
            "value": "tol=5",
        },
    ]
    return ops


async def test_a_batch_of_forty_ops_applies_each_as_one_call_at_a_time_does(
    asc_state: SessionState, work_dir: Path
):
    """A batch is the sequence of its ops (mcp_surface.md, ``edit_schematic``):
    forty ops of every kind applied in one call leave the sheet that the same
    ops applied one call each leave."""
    ops = _batch_ops()
    assert len(ops) == 40
    counted = Counter(op["op"] for op in ops)
    for kind in (
        "replace_component",
        "remove_directive",
        "remove_wire",
        "remove_net_label",
        "move",
        "move_component",
    ):
        assert counted[kind] >= 2
    batch = _write(work_dir / "batch.asc", *_batch_sheet())
    single = _write(work_dir / "single.asc", *_batch_sheet())

    data = await apply_ops(asc_state, batch.name, ops)
    assert data["commit_state"] == "committed", (data.get("failures"), data.get("error"))
    assert data["applied"] == 40
    for op in ops:
        await apply_one(asc_state, single, op)

    assert _sheet_records(batch) == _sheet_records(single)
    text = batch.read_text(encoding="utf-8").splitlines()
    assert not any(".param p1=1" in line or ".param p2=1" in line for line in text)
    assert "FLAG 160 -96 n1" not in text and "FLAG 320 -96 n2" not in text
    assert "SYMBOL res 1120 320 R0" in text and "SYMBOL res 640 700 R90" in text
    assert "SYMBOL ind 800 0 R0" in text and "SYMBOL cap 960 0 R0" in text
    assert "WIRE 0 432 64 432" not in text and "WIRE 0 592 64 592" in text


async def test_a_dry_run_of_a_refused_op_leaves_the_editor_as_it_was(
    asc_state: SessionState, work_dir: Path
):
    """A refused remove_wire changes nothing, so a later op of a dry run that
    goes on past it sees the wires as they were."""
    sheet = _write(work_dir / "wired.asc", *_WIRED)
    entries, _, editor = await run_ops(
        asc_state,
        sheet,
        [
            {"op": "remove_wire", "x1": 0, "y1": 96, "x2": 0, "y2": 144},
            {"op": "remove_wire", "x": 0, "y": 144},
        ],
        stop_on_error=False,
    )
    assert [entry["ok"] for entry in entries] == [False, True]
    assert entries[1]["removed"] == 2
    assert len(editor.wires) == 2
