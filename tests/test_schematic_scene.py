"""Scene-graph tests: .asc/.asy parsing, symbol resolution + caching, placement
under the 8-orientation matrix, missing-symbol handling, and degenerate input.

All fixtures are authored inline and written to ``tmp_path`` — nothing here
requires a stock LTspice symbol library to be installed.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import pytest
from spicelib import AscEditor

from ltspice_mcp.lib import symbol_library
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.schematic_ops import make_editor, symbol_info_for
from ltspice_mcp.lib.schematic_scene import (
    DrawEllipse,
    DrawLine,
    DrawPolyline,
    DrawRect,
    NetFlag,
    PlacedSymbol,
    Scene,
    Wire,
    build_scene,
    decode_text_lines,
    drawn_text_extent,
    flag_label_bbox,
    flag_label_layout,
    font_px,
    ground_polygon,
    line_height,
    resolve_flag_placement,
    scene_of_text,
    sheet_view,
    text_extent,
    text_layout,
    text_width,
    wire_directions_at,
)
from ltspice_mcp.lib.sheet_findings import findings
from ltspice_mcp.lib.symbol_file import read_symbol
from ltspice_mcp.lib.symbol_geometry import (
    _apply_rotation,  # pyright: ignore[reportPrivateUsage]  # shared rotation/mirror transform
    compute_placed_geometry,
    symbol_info_of,
)
from ltspice_mcp.lib.symbol_library import SymbolLibrary, SymbolResolver
from tests._schematic_fixtures import (
    BOX2_ALT_ASY,
    BOX2_ASY,
    STACKED_ATTRS_ASY,
    open_editor,
    suite_resolver,
)
from tests._schematic_fixtures import (
    asc_with_box2 as _asc_with_box2,
)
from tests._schematic_fixtures import (
    asc_with_stacked_attrs as _asc_with_stacked_attrs,
)
from tests._schematic_fixtures import (
    write_file as _write,
)

SUITE_SYMBOLS = Path(__file__).parent / "fixtures" / "symbols"
ROTATIONS = ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270")
#: A box whose pin ``E`` is on its left edge and ``I`` inside it.
INNER_PIN_ASY = """Version 4
SymbolType CELL
RECTANGLE Normal 0 0 64 64
PIN 0 32 NONE 0
PINATTR PinName E
PINATTR SpiceOrder 1
PIN 48 32 NONE 0
PINATTR PinName I
PINATTR SpiceOrder 2
"""


def _drawn_ground(at: tuple[int, int], way: str) -> tuple[tuple[int, int], ...]:
    """The corners of the ground triangle both builds draw at ``at``, pointing
    ``way``: a base 18 units either side of the point and an apex 18 units
    away (``draw/ground_flags``)."""
    x, y = at
    apex = {"down": (x, y + 18), "up": (x, y - 18), "right": (x + 18, y), "left": (x - 18, y)}
    if way in ("down", "up"):
        return ((x - 18, y), (x + 18, y), apex[way])
    return ((x, y - 18), (x, y + 18), apex[way])


class TestAsyParse:
    def test_parses_elements_pins_windows(self, tmp_path: Path) -> None:
        asy = _write(tmp_path / "box2.asy", BOX2_ASY)
        symbol = read_symbol(read_spice_text(asy))
        assert symbol.rects == ((0, 0, 32, 16),)
        assert len(symbol.lines) == 1
        assert [p.name for p in symbol.pins] == ["A", "B"]
        assert symbol.pins[1].x == 32 and symbol.pins[1].y == 8
        # WINDOW 0 (InstName) and 3 (Value) captured.
        assert {window.number for window in symbol.windows} == {0, 3}
        # bbox encloses rect + pins.
        assert (symbol.bbox.x1, symbol.bbox.y1, symbol.bbox.x2, symbol.bbox.y2) == (0, 0, 32, 16)

    def test_degenerate_lines_do_not_crash(self, tmp_path: Path) -> None:
        asy = _write(
            tmp_path / "junk.asy",
            "Version 4\nLINE Normal 0\nRECTANGLE Normal a b c d\nARC Normal 0 0 0 0 0 0 0 0\n"
            "PIN 5\nPIN 1 2 NONE 0\nPINATTR PinName Z\nPINATTR SpiceOrder 1\n",
        )
        symbol = read_symbol(read_spice_text(asy))
        assert symbol.lines == () and symbol.rects == ()
        # The one well-formed pin survives; the malformed 'PIN 5' is skipped.
        assert [p.name for p in symbol.pins] == ["Z"]


class TestDecodeTextLines:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("plain", ["plain"]),
            ("a\\nb", ["a", "b"]),  # backslash-n is a line break
            ("a\\nb\\nc", ["a", "b", "c"]),
            ("C:\\\\new", ["C:\\new"]),  # escaped backslash, NOT a break
            ("a\\\\nb", ["a\\nb"]),  # escaped backslash then literal 'n'
            ("trail\\n", ["trail", ""]),  # trailing break yields an empty line
            ("lone\\", ["lone\\"]),  # dangling backslash kept verbatim
            ("tab\\tx", ["tab\\tx"]),  # unknown escape passed through
            ("", [""]),
        ],
    )
    def test_decoding(self, raw: str, expected: list[str]) -> None:
        assert decode_text_lines(raw) == expected


class TestTextLayout:
    """The arithmetic of laying text out. Where LTspice puts each justification
    at each placement and size is checked against its own drawing in
    ``test_ltspice_screenshots.py``."""

    def test_width_adds_up_the_fonts_advances(self) -> None:
        # Tahoma Bold's digits advance 637 thousandths of an em; a size-2 em is
        # 23 sheet units.
        assert font_px(2) == 23
        assert text_width("1234567890", 2) == round(10 * 637 * 23 / 1000)
        assert text_width("il", 2) < text_width("WM", 2)

    @pytest.mark.parametrize(("align", "edge"), [("Left", "x1"), ("Right", "x2")])
    def test_a_line_starts_or_ends_at_its_point(self, align: str, edge: str) -> None:
        layout = text_layout(align, 2)
        assert layout is not None
        box = text_extent(100, 50, ["abcd"], 2, layout)
        assert getattr(box, edge) == 100
        assert box.y1 < 50 < box.y2

    def test_center_straddles_its_point(self) -> None:
        layout = text_layout("Center", 2)
        assert layout is not None
        box = text_extent(100, 50, ["abcd"], 2, layout)
        assert abs((box.x1 + box.x2) / 2 - 100) <= 1
        assert box.y1 < 50 < box.y2

    def test_top_and_bottom_put_their_point_on_an_edge(self) -> None:
        top, bottom = text_layout("Top", 2), text_layout("Bottom", 2)
        assert top is not None and bottom is not None
        assert text_extent(100, 50, ["abcd"], 2, top).y1 > 50
        assert text_extent(100, 50, ["abcd"], 2, bottom).y2 <= 50

    def test_a_block_stacks_its_lines_one_line_apart(self) -> None:
        lines = ["ab", "abcdef", "c"]
        line = text_layout("Left", 2)
        block = text_layout("Left", 2, lines=3)
        assert line is not None and block is not None
        one = text_extent(0, 0, ["abcdef"], 2, line)
        many = text_extent(0, 0, lines, 2, block)
        assert many.x2 == one.x2  # the widest line sets the width
        assert many.y2 - one.y2 == 2 * line_height(2)

    def test_bottom_ends_a_block_at_its_point(self) -> None:
        lines = ["ab", "abcdef", "c"]
        single, block = text_layout("Bottom", 2), text_layout("Bottom", 2, lines=3)
        assert single is not None and block is not None
        assert text_extent(0, 0, lines, 2, block).y2 == text_extent(0, 0, ["c"], 2, single).y2

    def test_invisible_is_not_drawn(self) -> None:
        assert text_layout("Invisible", 2) is None


class TestFlagPlacement:
    """The verified LTspice rule: a flag glyph continues the wire's travel.

    Directions below are the direction the WIRE extends away from the flag, so
    ``{"up"}`` means the wire arrives from the north.
    """

    def test_wire_directions_at_point(self) -> None:
        wires = [Wire(100, 100, 100, 140), Wire(100, 100, 160, 100), Wire(500, 500, 520, 500)]
        assert wire_directions_at(wires, 100, 100) == ({"down", "right"}, False)
        assert wire_directions_at(wires, 100, 140) == ({"up"}, False)
        assert wire_directions_at(wires, 7, 7) == (set(), False)

    def test_a_diagonal_wire_at_the_point_is_told(self) -> None:
        """At its end or through its middle, on the axis it runs closer to."""
        wires = [Wire(0, 0, 96, 64)]
        assert wire_directions_at(wires, 0, 0) == ({"right"}, True)
        assert wire_directions_at(wires, 48, 32) == ({"left", "right"}, True)

    @pytest.mark.parametrize(
        ("wire_side", "orientation", "vertical"),
        [
            ("up", "down", True),  # wire from N -> glyph below, text rotated
            ("down", "up", True),  # wire from S -> glyph above, text rotated
            ("left", "right", False),  # wire from W -> glyph right, horizontal
            ("right", "left", False),  # wire from E -> glyph left, horizontal
        ],
    )
    def test_single_wire_glyph_continues_the_wire(
        self, wire_side: str, orientation: str, vertical: bool
    ) -> None:
        for is_ground in (True, False):
            assert resolve_flag_placement(is_ground, {wire_side}) == (orientation, vertical, True)

    @pytest.mark.parametrize(
        ("rotation", "on_a", "on_b"),
        [
            ("R0", ("left", False), ("right", False)),
            ("R180", ("right", False), ("left", False)),
            ("M0", ("right", False), ("left", False)),
            ("R90", ("up", True), ("down", True)),
        ],
    )
    def test_a_label_on_a_bare_pin_faces_out_of_the_part(
        self, tmp_path: Path, rotation: str, on_a: tuple[str, bool], on_b: tuple[str, bool]
    ) -> None:
        """box2's pin A is on its box's left edge and B on its right, so a label
        on either with no wire puts its text out of the part, turned with it,
        as both builds draw it (``draw/suite_nmos4_orientations``), and a
        ground there points out of the part too
        (``draw/suite_two_stage_opamp_drawn``). A wire there decides instead."""
        _write(tmp_path / "box2.asy", BOX2_ASY)
        resolver = SymbolResolver(local_dir=tmp_path)
        sheet = _asc_with_box2(rotation, 96, 96)
        (part,) = build_scene(_write(tmp_path / "bare.asc", sheet), resolver).symbols
        a, b = ((pin.x, pin.y) for pin in part.pins)
        labelled = sheet + f"FLAG {a[0]} {a[1]} in\nFLAG {b[0]} {b[1]} out\n"
        flags = build_scene(_write(tmp_path / "labels.asc", labelled), resolver).flags
        assert [(f.orientation, f.text_vertical) for f in flags] == [on_a, on_b]
        wired = sheet + f"WIRE {a[0]} {a[1]} {a[0]} {a[1] - 64}\nFLAG {a[0]} {a[1]} in\n"
        (flag,) = build_scene(_write(tmp_path / "wired.asc", wired), resolver).flags
        assert (flag.orientation, flag.text_vertical) == ("down", True)
        grounded = sheet + f"FLAG {a[0]} {a[1]} 0\n"
        (flag,) = build_scene(_write(tmp_path / "ground.asc", grounded), resolver).flags
        assert flag.orientation == on_a[0]
        assert ground_polygon(flag) == _drawn_ground(a, on_a[0])

    @pytest.mark.parametrize("rotation", ROTATIONS)
    def test_a_pins_wiring_direction_is_the_side_its_flags_are_drawn_on(
        self, tmp_path: Path, rotation: str
    ) -> None:
        """The ``dir`` the tools give a pin and the side a label or ground on
        it is drawn on are one answer (``symbol_geometry.pin_side``), at every
        placement of every symbol the suite holds, a transistor's corner pins
        included, where LTspice draws the flag above or below the part."""
        names = sorted(path.stem for path in SUITE_SYMBOLS.glob("*.asy"))
        sheet = "Version 4\nSHEET 1 8000 800\n" + "".join(
            f"SYMBOL {name} {i * 256} 0 {rotation}\nSYMATTR InstName X{i}\n"
            for i, name in enumerate(names)
        )
        path = _write(tmp_path / "every_symbol.asc", sheet)
        scene = build_scene(path, suite_resolver(path))
        drawn = {(pin.x, pin.y): pin.outward for part in scene.symbols for pin in part.pins}
        compared, inside = 0, set()
        for i, name in enumerate(names):
            info = symbol_info_of(
                name, read_symbol(read_spice_text(SUITE_SYMBOLS / f"{name}.asy"))
            )
            for pin in compute_placed_geometry(info, i * 256, 0, rotation)["pins"]:
                side = drawn[pin["x"], pin["y"]]
                if side:
                    assert side == pin["dir"], (name, pin)
                    compared += 1
                else:
                    inside.add((name, pin["name"]))
        assert compared > 2 * len(names)
        # The stand-in nmos draws a box round its gate's lead.
        assert inside == {("nmos", "G")}

    def test_a_pin_inside_its_symbols_box_has_a_wiring_direction_and_no_label_side(
        self, tmp_path: Path
    ) -> None:
        """A pin inside its symbol's box gets the edge it lies nearest as its
        ``dir``, since a caller wiring it needs one. No recording shows where
        LTspice draws a label on such a pin, so the scene keeps the label's
        resting side there."""
        _write(tmp_path / "inner.asy", INNER_PIN_ASY)
        info = symbol_info_of("inner", read_symbol(INNER_PIN_ASY))
        assert [p["dir"] for p in compute_placed_geometry(info, 96, 96)["pins"]] == [
            "left",
            "right",
        ]
        sheet = (
            "Version 4\nSHEET 1 880 680\nSYMBOL inner 96 96 R0\nSYMATTR InstName U1\n"
            "FLAG 96 128 edge\nFLAG 144 128 inside\n"
        )
        resolver = SymbolResolver(local_dir=tmp_path)
        scene = build_scene(_write(tmp_path / "inner.asc", sheet), resolver)
        assert [pin.outward for pin in scene.symbols[0].pins] == ["left", ""]
        assert [f.orientation for f in scene.flags] == ["left", "up"]

    def test_no_wire_uses_resting_orientation(self) -> None:
        assert resolve_flag_placement(True, set()) == ("down", False, True)
        assert resolve_flag_placement(False, set()) == ("up", False, True)

    @pytest.mark.parametrize(
        ("occupied", "placement"),
        [
            # Both builds: centred above the middle of a level wire and at a
            # corner of wires below and to either side
            # (draw/label_mid_span_and_corner, draw/suite_two_stage_opamp_drawn).
            ({"left", "right"}, ("up", False, True)),
            ({"down", "right"}, ("up", False, True)),
            ({"down", "left"}, ("up", False, True)),
            # Turned along the middle of an upright wire, on its left
            # (draw/label_mid_span_and_corner, 'mid_upright').
            ({"up", "down"}, ("left", True, True)),
            # Centred below a corner of wires to its left and above
            # (draw/suite_nmos4_mirrored, 'SRC').
            ({"left", "up"}, ("down", False, True)),
            # Not recorded: drawn on the first free side of its resting order.
            ({"right", "up"}, ("left", False, False)),
            ({"left", "right", "down"}, ("up", False, False)),
            ({"left", "right", "up", "down"}, ("up", False, False)),
        ],
    )
    def test_a_labels_place_at_a_junction_is_the_recorded_one_or_not_recorded(
        self, occupied: set[str], placement: tuple[str, bool, bool]
    ) -> None:
        assert resolve_flag_placement(False, occupied) == placement

    def test_a_flag_on_a_diagonal_wire_is_not_recorded_and_keeps_its_place(self) -> None:
        # Drawn away from the wire, as before any recording placed it.
        assert resolve_flag_placement(False, {"right"}, diagonal=True) == ("left", False, False)
        assert resolve_flag_placement(True, {"down"}, diagonal=True) == ("up", True, False)

    def test_a_ground_where_two_wires_meet_is_not_recorded(self) -> None:
        # Drawn off the wires, on the first free side of its resting order.
        assert resolve_flag_placement(True, {"left", "down"}) == ("up", False, False)
        assert resolve_flag_placement(True, {"left", "right"}) == ("down", False, False)

    def test_wire_directions_include_a_span_the_point_lies_inside(self) -> None:
        # A flag dropped mid-span has wire on both sides of it.
        horizontal = [Wire(100, 100, 200, 100)]
        assert wire_directions_at(horizontal, 150, 100) == ({"left", "right"}, False)
        vertical = [Wire(100, 100, 100, 200)]
        assert wire_directions_at(vertical, 100, 150) == ({"up", "down"}, False)
        # Endpoints still claim only the one direction they run off in.
        assert wire_directions_at(horizontal, 100, 100) == ({"right"}, False)

    @pytest.mark.parametrize(
        ("orientation", "expected"),
        [
            # Both builds draw the base 18 units either side of the point and
            # the apex 18 units away (draw/ground_flags).
            ("down", ((82, 108), (118, 108), (100, 126))),
            ("up", ((82, 108), (118, 108), (100, 90))),
            ("right", ((100, 90), (100, 126), (118, 108))),
            ("left", ((100, 90), (100, 126), (82, 108))),
        ],
    )
    def test_ground_polygon_geometry(self, orientation: str, expected: tuple) -> None:
        flag = NetFlag(100, 108, "0", is_ground=True, orientation=orientation)
        assert ground_polygon(flag) == expected

    @pytest.mark.parametrize(
        ("orientation", "vertical", "turn", "edge"),
        [
            # LTspice starts or ends a label's text at its point, centred across
            # the wire's line, and turns it to read bottom to top on a vertical one.
            ("right", False, 0, "x1"),
            ("left", False, 0, "x2"),
            ("up", True, -90, "y2"),
            ("down", True, -90, "y1"),
        ],
    )
    def test_label_runs_from_its_point(
        self, orientation: str, vertical: bool, turn: int, edge: str
    ) -> None:
        flag = NetFlag(
            100, 108, "OUT", is_ground=False, orientation=orientation, text_vertical=vertical
        )
        assert flag_label_layout(flag).rotation == turn
        box = flag_label_bbox(flag)
        assert getattr(box, edge) == (100 if edge.startswith("x") else 108)
        if turn:
            assert box.x1 < 100 < box.x2
        else:
            assert box.y1 < 108 < box.y2

    def test_a_label_mid_upright_wire_is_turned_and_centred_on_the_wires_left(self) -> None:
        flag = NetFlag(
            100, 108, "OUT", is_ground=False, orientation="left", text_vertical=True
        )
        assert flag_label_layout(flag).rotation == -90
        box = flag_label_bbox(flag)
        assert box.x2 == 100 and box.y1 < 108 < box.y2
        assert box.y1 + box.y2 == pytest.approx(2 * 108, abs=1)

    def test_label_without_a_wire_sits_above_or_below_its_point(self) -> None:
        # The junction fallbacks: text centred over the point, above or below it.
        above = flag_label_bbox(NetFlag(100, 108, "OUT", is_ground=False, orientation="up"))
        below = flag_label_bbox(NetFlag(100, 108, "OUT", is_ground=False, orientation="down"))
        assert above.y2 <= 108 and above.x1 < 100 < above.x2
        assert below.y1 > 108 and below.x1 < 100 < below.x2

    @pytest.mark.parametrize(
        ("wire", "flag_xy", "expected"),
        [
            # Mirrors the four reference cases; wire endpoint listed away from the flag.
            ("WIRE 96 32 96 96", (96, 96), "down"),  # from N
            ("WIRE 288 160 288 96", (288, 96), "up"),  # from S
            ("WIRE 416 96 480 96", (480, 96), "right"),  # from W
            ("WIRE 736 96 672 96", (672, 96), "left"),  # from E
        ],
    )
    def test_scene_ground_orientation_matches_probe(
        self, tmp_path: Path, wire: str, flag_xy: tuple[int, int], expected: str
    ) -> None:
        x, y = flag_xy
        asc = _write(tmp_path / "s.asc", f"Version 4\nSHEET 1 880 680\n{wire}\nFLAG {x} {y} 0\n")
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert scene.flags[0].orientation == expected
        assert scene.flags[0].unconnected is False
        assert ground_polygon(scene.flags[0]) == _drawn_ground(flag_xy, expected)

    def test_scene_label_rotation_matches_probe(self, tmp_path: Path) -> None:
        asc = _write(
            tmp_path / "s.asc",
            "Version 4\nSHEET 1 880 680\n"
            "WIRE 96 256 96 320\nFLAG 96 320 NORTH\n"
            "WIRE 416 320 480 320\nFLAG 480 320 WEST\n",
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        by_text = {f.text: (f.orientation, f.text_vertical) for f in scene.flags}
        assert by_text["NORTH"] == ("down", True)  # vertical wire -> rotated, below
        assert by_text["WEST"] == ("right", False)  # horizontal wire -> upright, right

    def test_isolated_flag_is_marked_unconnected(self, tmp_path: Path) -> None:
        asc = _write(
            tmp_path / "s.asc", "Version 4\nSHEET 1 880 680\nFLAG 96 480 0\nFLAG 288 480 ISO\n"
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert all(f.unconnected for f in scene.flags)
        by_text = {f.text: f.orientation for f in scene.flags}
        assert by_text["0"] == "down"
        assert by_text["ISO"] == "up"

    def test_flag_on_a_symbol_pin_is_not_unconnected(self, tmp_path: Path) -> None:
        # A flag sitting on a pin with no wire is connected; it must not get the
        # unconnected marker (this is the common ground-on-a-pin pattern).
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(
            tmp_path / "s.asc",
            "Version 4\nSHEET 1 880 680\n"
            "SYMBOL box2 100 100 R0\nSYMATTR InstName X1\nFLAG 100 108 0\n",
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert scene.flags[0].unconnected is False

    def test_flag_mid_wire_is_not_unconnected(self, tmp_path: Path) -> None:
        asc = _write(
            tmp_path / "s.asc",
            "Version 4\nSHEET 1 880 680\nWIRE 100 100 200 100\nFLAG 150 100 MID\n",
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert scene.flags[0].unconnected is False


class TestOrientationMatrix:
    # Hand-computed absolute position of pin B (local 32,8) for a symbol placed
    # at the origin, one per orientation. These are the ground-truth goldens.
    EXPECTED_PIN_B: ClassVar[dict[str, tuple[int, int]]] = {
        "R0": (32, 8),
        "R90": (-8, 32),
        "R180": (-32, -8),
        "R270": (8, -32),
        "M0": (-32, 8),
        "M90": (8, 32),
        "M180": (32, -8),
        "M270": (-8, -32),
    }

    @pytest.mark.parametrize("rotation", list(EXPECTED_PIN_B))
    def test_pin_b_placement(self, tmp_path: Path, rotation: str) -> None:
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(tmp_path / "s.asc", _asc_with_box2(rotation, 0, 0))
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert len(scene.symbols) == 1
        sym = scene.symbols[0]
        assert not sym.missing
        # pins sorted by SpiceOrder: [A, B]
        pin_b = sym.pins[1]
        assert (pin_b.x, pin_b.y) == self.EXPECTED_PIN_B[rotation]

    @pytest.mark.parametrize("rotation", list(EXPECTED_PIN_B))
    def test_placement_matches_shared_transform(self, tmp_path: Path, rotation: str) -> None:
        # Placement must go through symbol_geometry's transform, offset by a
        # non-zero origin — proves it is wired to the shared machinery.
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(tmp_path / "s.asc", _asc_with_box2(rotation, 100, 200))
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        pin_b = scene.symbols[0].pins[1]
        rx, ry = _apply_rotation(32, 8, rotation)
        assert (pin_b.x, pin_b.y) == (100 + rx, 200 + ry)


class TestSymbolResolution:
    def test_local_beats_project_collision(self, tmp_path: Path) -> None:
        local = tmp_path / "local"
        project = tmp_path / "project"
        _write(local / "box2.asy", BOX2_ASY)
        _write(project / "box2.asy", BOX2_ALT_ASY)
        r = SymbolResolver(local_dir=local, project_paths=[project])
        assert r.resolve("box2") == local / "box2.asy"
        proto = r.load("box2")
        assert proto is not None
        # Local body has a rectangle; the project alt has a circle.
        assert len(proto.file.rects) == 1 and len(proto.file.circles) == 0

    def test_two_dirs_share_name_precedence_follows_order(self, tmp_path: Path) -> None:
        a = tmp_path / "a"
        b = tmp_path / "b"
        _write(a / "box2.asy", BOX2_ASY)
        _write(b / "box2.asy", BOX2_ALT_ASY)
        assert SymbolResolver(local_dir=a, project_paths=[b]).resolve("box2") == a / "box2.asy"
        assert SymbolResolver(local_dir=b, project_paths=[a]).resolve("box2") == b / "box2.asy"

    def test_a_rewritten_file_is_read_again_by_the_next_request(self, tmp_path: Path) -> None:
        asy = _write(tmp_path / "box2.asy", BOX2_ASY)
        library = SymbolLibrary()
        first = library.for_sheet(tmp_path / "s.asc").load("box2")
        assert first is not None and len(first.file.rects) == 1
        # Rewrite the same path with different content (and different size, so
        # the content stamp changes even on a coarse-mtime filesystem).
        _write(asy, BOX2_ALT_ASY)
        second = library.for_sheet(tmp_path / "s.asc").load("box2")
        assert second is not None
        assert len(second.file.rects) == 0 and len(second.file.circles) == 1

    def test_caches_within_instance_and_not_across(self, tmp_path: Path) -> None:
        # A second load of the same symbol on one resolver returns the cached
        # object (identity), but a distinct resolver instance has its own cache.
        _write(tmp_path / "box2.asy", BOX2_ASY)
        r1 = SymbolResolver(local_dir=tmp_path)
        a = r1.load("box2")
        b = r1.load("box2")
        assert a is not None and a is b  # served from r1's cache
        r2 = SymbolResolver(local_dir=tmp_path, project_paths=[tmp_path / "extra"])
        assert r1.roots != r2.roots
        c = r2.load("box2")
        assert c is not None and c.file is not a.file  # r2 parsed independently

    def test_one_file_is_read_once_for_every_sheet_that_uses_it(self, tmp_path: Path) -> None:
        _write(tmp_path / "lib" / "box2.asy", BOX2_ASY)
        library = SymbolLibrary([tmp_path / "lib"])
        first = library.for_sheet(tmp_path / "a" / "s.asc").load("box2")
        second = library.for_sheet(tmp_path / "b" / "s.asc").load("box2")
        assert first is not None and second is not None and second.file is first.file

    def test_unresolved_returns_none(self, tmp_path: Path) -> None:
        r = SymbolResolver(local_dir=tmp_path)
        assert r.resolve("nope") is None
        assert r.load("nope") is None


class TestMissingSymbol:
    def test_placeholder_and_diagnostic(self, tmp_path: Path) -> None:
        asc = _write(
            tmp_path / "s.asc",
            "Version 4\nSHEET 1 880 680\nSYMBOL ghost 100 100 R0\nSYMATTR InstName U9\n",
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert len(scene.symbols) == 1
        sym: PlacedSymbol = scene.symbols[0]
        assert sym.missing is True
        assert sym.resolved_path is None
        # A placeholder box is drawn.
        assert any(isinstance(g, DrawRect) for g in sym.graphics)
        # The symbol is named once, with its part, as unusable, not as a diagnostic.
        assert scene.diagnostics == []
        (unresolved,) = scene.unresolved
        assert (unresolved.symbol, unresolved.references) == ("ghost", ("U9",))
        assert unresolved.detail.startswith("Symbol 'ghost' of U9 at (100,100) was not found")


class TestAscParsing:
    def test_wires_flags_directives(self, tmp_path: Path) -> None:
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(
            tmp_path / "s.asc",
            _asc_with_box2("R0", 100, 100) + "WIRE 132 108 200 108\n"
            "FLAG 200 108 OUT\n"
            "FLAG 100 108 0\n"
            "TEXT 40 300 Left 2 ;a comment\n"
            "TEXT 40 340 Left 2 !.tran 1m\n",
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert len(scene.wires) == 1
        assert (scene.wires[0].x1, scene.wires[0].y1) == (132, 108)
        assert len(scene.flags) == 2
        gnd = [f for f in scene.flags if f.is_ground]
        net = [f for f in scene.flags if not f.is_ground]
        assert len(gnd) == 1 and len(net) == 1 and net[0].text == "OUT"
        assert len(scene.directives) == 2
        directive = next(d for d in scene.directives if d.is_directive)
        assert directive.text == ".tran 1m"
        comment = next(d for d in scene.directives if not d.is_directive)
        assert comment.text == "a comment"

    def test_attr_text_placed_at_window(self, tmp_path: Path) -> None:
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(tmp_path / "s.asc", _asc_with_box2("R0", 100, 100))
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        texts = {t.text: (t.x, t.y) for t in scene.symbols[0].texts}
        # WINDOW 0 (InstName) local (16,-4) + origin (100,100) at R0.
        assert texts["X1"] == (116, 96)
        # WINDOW 3 (Value) local (16,24) + origin (100,100).
        assert texts["5"] == (116, 124)

    def test_each_attribute_with_a_window_is_laid_out_there(self, tmp_path: Path) -> None:
        """Value2, SpiceModel, SpiceLine and SpiceLine2 shown through a visible
        window are laid out, as both builds draw them (``draw/value2``,
        ``draw/attribute_windows``). An invisible window, an attribute written
        as "" and a window no attribute is known for draw nothing here."""
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(
            tmp_path / "s.asc",
            "Version 4\nSHEET 1 880 680\nSYMBOL box2 100 100 R0\n"
            "WINDOW 123 16 52 Left 2\nWINDOW 39 16 80 Left 2\nWINDOW 40 16 108 Left 2\n"
            "WINDOW 38 16 136 Invisible 2\nWINDOW 7 16 164 Left 2\n"
            "SYMATTR InstName X1\nSYMATTR Value 5\nSYMATTR Value2 AC 1\n"
            'SYMATTR SpiceLine tc=1\nSYMATTR SpiceLine2 ""\nSYMATTR SpiceModel M\n',
        )
        (part,) = build_scene(asc, SymbolResolver(local_dir=tmp_path)).symbols
        assert [(t.attribute, t.text, t.x, t.y) for t in part.texts] == [
            ("InstName", "X1", 116, 96),
            ("Value", "5", 116, 124),
            ("SpiceLine", "tc=1", 116, 180),
            ("Value2", "AC 1", 116, 152),
        ]

    def test_sideways_symbol_attributes_do_not_overprint(self, tmp_path: Path) -> None:
        # Field regression: readers of a rendered sheet read a sideways
        # capacitor's "C1" and "100n" as the single string "1001n". The windows
        # are stacked in the symbol's y; a quarter turn moved that gap onto the
        # baseline, where a four-character value is wider than it.
        _write(tmp_path / "stacked.asy", STACKED_ATTRS_ASY)
        asc = _write(tmp_path / "s.asc", _asc_with_stacked_attrs("R90"))
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        texts = {t.text: t for t in scene.symbols[0].texts}
        assert texts["C1"].layout.rotation == -90
        assert texts["100n"].layout.rotation == -90
        # Turned glyphs run down the sheet, so the strings occupy separate
        # columns — neither can grow into the other however long the value gets.
        assert texts["C1"].y == texts["100n"].y
        name, value = (drawn_text_extent(texts["C1"]), drawn_text_extent(texts["100n"]))
        assert min(name.x2, value.x2) < max(name.x1, value.x1)

    @pytest.mark.parametrize(
        ("rotation", "expected"),
        [
            # The run follows the symbol's own +x axis, so a Left window's text
            # leaves the body the way it did upright: it starts at its point
            # where that axis points right or up and ends there where it points
            # left or down, and turns sideways where it is vertical.
            ("R0", (0, "start")),
            ("R180", (0, "end")),
            ("M0", (0, "end")),
            ("M180", (0, "start")),
            ("R90", (-90, "end")),
            ("M90", (-90, "end")),
            ("R270", (-90, "start")),
            ("M270", (-90, "start")),
        ],
    )
    def test_attr_text_turns_with_the_symbol(
        self, tmp_path: Path, rotation: str, expected: tuple[int, str]
    ) -> None:
        _write(tmp_path / "stacked.asy", STACKED_ATTRS_ASY)
        asc = _write(tmp_path / "s.asc", _asc_with_stacked_attrs(rotation))
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        value = next(t for t in scene.symbols[0].texts if t.text == "100n")
        assert (value.layout.rotation, value.layout.anchor) == expected

    @pytest.mark.parametrize(
        ("align", "expected"),
        [
            # The token lays the text out in the symbol's frame and the placement
            # turns that frame: at R90 a plain token's text turns sideways, and a
            # V token's, which runs up the symbol, comes back upright.
            ("Left", (-90, "end")),
            ("Right", (-90, "start")),
            ("VLeft", (0, "start")),
            ("VRight", (0, "end")),
            ("VCenter", (0, "middle")),
        ],
    )
    def test_explicit_window_justification_turns_with_the_symbol(
        self, tmp_path: Path, align: str, expected: tuple[int, str]
    ) -> None:
        # A per-instance WINDOW is laid out like the symbol's own default.
        _write(tmp_path / "stacked.asy", STACKED_ATTRS_ASY)
        asc = _write(
            tmp_path / "s.asc",
            _asc_with_stacked_attrs("R90", windows=f"WINDOW 3 48 0 {align} 2\n"),
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        value = next(t for t in scene.symbols[0].texts if t.text == "100n")
        assert (value.layout.rotation, value.layout.anchor) == expected

    def test_asy_default_window_may_ask_for_turned_text(self, tmp_path: Path) -> None:
        # A .asy default can be V-prefixed too, and then it means the same thing
        # it means in a .asc: turned text, on an upright instance included.
        _write(tmp_path / "stacked.asy", STACKED_ATTRS_ASY.replace("Left 2", "VRight 2"))
        asc = _write(tmp_path / "s.asc", _asc_with_stacked_attrs("R0"))
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        value = next(t for t in scene.symbols[0].texts if t.text == "100n")
        assert (value.layout.rotation, value.layout.anchor) == (-90, "end")

    def test_sheet_graphics_parsed(self, tmp_path: Path) -> None:
        asc = _write(
            tmp_path / "s.asc",
            "Version 4\nSHEET 1 880 680\n"
            "LINE Normal 0 0 40 0\n"
            "RECTANGLE Normal 0 0 10 10\n"
            "CIRCLE Normal 0 0 8 8\n",
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        kinds = {type(g) for g in scene.sheet_graphics}
        assert DrawLine in kinds and DrawRect in kinds and DrawEllipse in kinds

    def test_degenerate_records_do_not_crash(self, tmp_path: Path) -> None:
        asc = _write(
            tmp_path / "bad.asc",
            "Version 4\nSHEET 1 880 680\n"
            "SYMBOL\n"  # no name/coords
            "SYMBOL box2 x y R0\n"  # non-int coords
            "WIRE 1 2\n"  # too few
            "WIRE a b c d\n"  # non-int
            "FLAG 10\n"  # too few
            "LINE Normal 0 0\n"  # too few coords
            "TEXT 1\n"  # too few
            "\n",  # blank
        )
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        assert scene.wires == []
        # 'SYMBOL box2 x y R0' has non-int coords → dropped, not raised.
        assert scene.symbols == []


class TestArcPlacement:
    def test_arc_becomes_polyline(self, tmp_path: Path) -> None:
        asy = _write(
            tmp_path / "arcsym.asy",
            "Version 4\nSymbolType CELL\nARC Normal 0 0 40 40 40 20 20 40\n"
            "PIN 20 20 NONE 0\nPINATTR PinName C\nPINATTR SpiceOrder 1\n",
        )
        assert len(read_symbol(read_spice_text(asy)).arcs) == 1
        asc = _write(tmp_path / "s.asc", "Version 4\nSHEET 1 880 680\nSYMBOL arcsym 0 0 R0\n")
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        polys = [g for g in scene.symbols[0].graphics if isinstance(g, DrawPolyline)]
        assert len(polys) == 1 and len(polys[0].pts) > 2

    def test_arc_sweep_is_displayed_ccw_major(self, tmp_path: Path) -> None:
        # ARC bbox (0,0)-(40,40): centre (20,20), r=20. Start (40,20) is angle
        # 0, end (20,40) is angle +90deg (screen, y-down). The displayed
        # counter-clockwise sweep is a DECREASING angle → the 270deg MAJOR arc
        # through the upper-left, whose midpoint is (6,6). The wrong (minor)
        # sweep would put the midpoint at the lower-right (34,34). See the stock
        # ind.asy grounding in _arc_polyline's docstring.
        asy = _write(
            tmp_path / "arcsym.asy",
            "Version 4\nSymbolType CELL\nARC Normal 0 0 40 40 40 20 20 40\n",
        )
        assert len(read_symbol(read_spice_text(asy)).arcs) == 1
        asc = _write(tmp_path / "s.asc", "Version 4\nSHEET 1 880 680\nSYMBOL arcsym 0 0 R0\n")
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        poly = next(g for g in scene.symbols[0].graphics if isinstance(g, DrawPolyline))
        pts = poly.pts
        assert pts[0] == (40, 20)  # start point
        assert pts[-1] == (20, 40)  # end point
        assert pts[len(pts) // 2] == (6, 6)  # major-arc midpoint, upper-left

    def test_degenerate_arc_skipped(self, tmp_path: Path) -> None:
        asy = _write(
            tmp_path / "flat.asy",
            "Version 4\nSymbolType CELL\nARC Normal 0 10 40 10 0 10 40 10\n",
        )
        assert len(read_symbol(read_spice_text(asy)).arcs) == 1  # parsed
        asc = _write(tmp_path / "s.asc", "Version 4\nSHEET 1 880 680\nSYMBOL flat 0 0 R0\n")
        scene = build_scene(asc, SymbolResolver(local_dir=tmp_path))
        # Zero-height ellipse → no polyline emitted, no crash.
        assert [g for g in scene.symbols[0].graphics if isinstance(g, DrawPolyline)] == []


class TestSceneOfText:
    """A sheet that is not on disk is drawn from its text."""

    def test_it_is_the_scene_of_the_file_holding_that_text(self, tmp_path: Path) -> None:
        _write(tmp_path / "box2.asy", BOX2_ASY)
        text = (
            _asc_with_box2("R90", 96, 64)
            + "WIRE 96 64 200 64\nFLAG 200 64 OUT\nTEXT 0 0 Left 2 !.op\n"
        )
        asc = _write(tmp_path / "s.asc", text)
        resolver = SymbolResolver(local_dir=tmp_path)
        from_the_file = build_scene(asc, resolver)
        assert scene_of_text(text, asc, resolver, from_the_file.source_sha256) == from_the_file
        assert from_the_file.symbols and from_the_file.wires and from_the_file.flags

    def test_nothing_is_read_from_the_path(self, tmp_path: Path) -> None:
        scene = scene_of_text(
            "Version 4\nSHEET 1 880 680\nWIRE 0 0 16 0\n",
            tmp_path / "not_written_yet.asc",
            SymbolResolver(local_dir=tmp_path),
        )
        assert scene.wires == [Wire(0, 0, 16, 0)]
        assert scene.source_sha256 is None

    def test_a_placed_pin_keeps_its_name(self, tmp_path: Path) -> None:
        _write(tmp_path / "box2.asy", BOX2_ASY)
        asc = _write(tmp_path / "s.asc", _asc_with_box2("R0"))
        (part,) = build_scene(asc, SymbolResolver(local_dir=tmp_path)).symbols
        assert [(pin.name, pin.x, pin.y) for pin in part.pins] == [("A", 0, 8), ("B", 32, 8)]


class TestALineTheDrawingDoesNotRead:
    """The scene reads a sheet through ``asc_document``. A line it cannot read
    is reported with its line number, and nothing is guessed from it."""

    def scene(self, tmp_path: Path, body: str) -> Scene:
        _write(tmp_path / "box2.asy", BOX2_ASY)
        text = "Version 4\nSHEET 1 880 680\n" + body
        return scene_of_text(text, tmp_path / "s.asc", SymbolResolver(local_dir=tmp_path))

    @pytest.mark.parametrize(
        ("body", "unread"),
        [
            # A part's name after a line that ends the part: the part keeps no name.
            ("SYMBOL box2 96 0 R0\nWIRE 0 0 16 0\nSYMATTR InstName U1\n", [("SYMATTR", 5)]),
            # A part with no rotation is no part, and the name under it no name.
            ("SYMBOL box2 96 0\nSYMATTR InstName U1\n", [("SYMBOL", 3), ("SYMATTR", 4)]),
            ("TEXT 0 0 Left 2 hello\n", [("TEXT", 3)]),
            ("WIRE 0 0 16\n", [("WIRE", 3)]),
            ("FLAG 0 0\n", [("FLAG", 3)]),
            ("SYMBOL box2 96 0 R0\nWINDOW 0 x y Left 2\nSYMATTR InstName U1\n", [("WINDOW", 4)]),
            # A port direction with no label of its own before it, and a header
            # line that does not read: neither is skipped as a known record.
            ("IOPIN 0 0 In\n", [("IOPIN", 3)]),
            ("SHEET 2 wide\n", [("SHEET", 3)]),
        ],
    )
    def test_it_is_reported_and_not_guessed_at(
        self, tmp_path: Path, body: str, unread: list[tuple[str, int]]
    ) -> None:
        scene = self.scene(tmp_path, body)
        assert scene.diagnostics == [
            f"line {line}: a {keyword} record, which the drawing does not read; it is "
            "not drawn and no check built on the drawing includes it"
            for keyword, line in unread
        ]
        assert [sym.reference for sym in scene.symbols if sym.reference] == (
            ["U1"] if unread == [("WINDOW", 4)] else []
        )
        assert scene.wires == ([Wire(0, 0, 16, 0)] if unread == [("SYMATTR", 5)] else [])
        assert not scene.directives and not scene.flags

    def test_a_symbol_with_a_pin_line_that_does_not_read_is_a_placeholder(
        self, tmp_path: Path
    ) -> None:
        """As the schematic editor treats it: a pin left out is a terminal no
        wire could be checked against."""
        _write(tmp_path / "broken.asy", BOX2_ASY + "PIN 32\n")
        scene = self.scene(tmp_path, "SYMBOL broken 96 0 R0\nSYMATTR InstName U1\n")
        (part,) = scene.symbols
        problem = "has a pin line that does not read ('PIN 32')"
        assert (part.missing, part.problem, part.pins) == (True, problem, [])
        assert scene.diagnostics == []
        (found,) = findings(sheet_view(scene), ["unresolved_symbol"])
        assert found.detail.startswith("Symbol 'broken' of U1 at (96,0), read from ")
        assert found.detail.endswith(
            ", has a pin line that does not read ('PIN 32'). U1 has no known pins, so what "
            "they join is not checked."
        )
        assert found.facts == {"symbol": "broken", "problem": problem}


# A frame drawn one unit outside its two pins, as many of LTspice's own
# symbols of an integrated circuit are.
_FRAMED_ASY = """\
Version 4
SymbolType CELL
RECTANGLE Normal -1 -16 65 48
PIN 0 16 LEFT 8
PINATTR PinName IN
PINATTR SpiceOrder 1
PIN 64 16 RIGHT 8
PINATTR PinName OUT
PINATTR SpiceOrder 2
"""


class TestAPinInsideWhatItsPartDraws:
    """A wire to it has a stretch inside the part's body, and is not for that
    a wire through the part."""

    def through(self, tmp_path: Path, wires: str) -> list[tuple[tuple[int, int], ...]]:
        _write(tmp_path / "framed.asy", _FRAMED_ASY)
        text = f"Version 4\nSHEET 1 880 680\n{wires}SYMBOL framed 96 96 R0\nSYMATTR InstName U1\n"
        view = sheet_view(
            scene_of_text(text, tmp_path / "s.asc", SymbolResolver(local_dir=tmp_path))
        )
        (part,) = view.parts
        assert part.body is not None
        assert all(part.body.strictly_contains(x, y) for _name, x, y in part.pins)
        return [found.points for found in findings(view, ["wire_through_symbol"])]

    def test_a_wire_out_from_each_pin(self, tmp_path: Path) -> None:
        assert self.through(tmp_path, "WIRE 96 112 32 112\nWIRE 224 112 160 112\n") == []

    def test_a_wire_from_one_pin_across_the_part(self, tmp_path: Path) -> None:
        assert self.through(tmp_path, "WIRE 96 112 224 112\n") == [((96, 112), (224, 112))]


class TestSessionSymbolLibrary:
    """Every reader of a sheet's symbols asks the session's library: the edit's pin
    geometry, the check, the inspection and the drawing find the same file."""

    @pytest.fixture
    def libraries(self, tmp_path: Path) -> Path:
        _write(tmp_path / "sheet" / "local.asy", BOX2_ASY)
        _write(tmp_path / "configured" / "folder" / "shelved.asy", BOX2_ASY)
        _write(tmp_path / "build" / "sym" / "stock.asy", BOX2_ASY)
        _write(tmp_path / "elsewhere" / "only_there.asy", BOX2_ASY)
        _write(tmp_path / "sheet" / "s.asc", "Version 4\nSHEET 1 880 680\n")
        return tmp_path

    @staticmethod
    def library(libraries: Path) -> SymbolLibrary:
        return SymbolLibrary([libraries / "configured"], [libraries / "build"])

    @pytest.mark.parametrize(
        ("symbol", "found_in"),
        [
            ("local", "sheet"),
            ("shelved", "configured"),
            ("folder\\shelved", "configured"),
            ("stock", "build"),
            ("only_there", None),
            ("absent", None),
        ],
    )
    def test_the_edit_finds_what_the_library_finds(
        self, symbol: str, found_in: str | None, libraries: Path
    ) -> None:
        sheet = libraries / "sheet" / "s.asc"
        resolver = self.library(libraries).for_sheet(sheet)
        found = resolver.resolve(symbol)
        editor = open_editor(sheet, resolver)
        assert (found is not None) == (symbol_info_for(editor, symbol) is not None)
        if found_in is None:
            assert found is None
        else:
            assert found is not None and (libraries / found_in) in found.parents

    def test_the_search_order_is_the_sheet_the_configured_folders_then_the_build(
        self, libraries: Path
    ) -> None:
        library = self.library(libraries)
        sheet = libraries / "sheet" / "s.asc"
        assert library.for_sheet(sheet).roots == (
            libraries / "sheet",
            libraries / "configured",
            libraries / "build" / "sym",
        )
        assert library.for_sheet(sheet).precedence == (
            (libraries / "sheet", "schematic-local"),
            (libraries / "configured", "configured"),
            (libraries / "build" / "sym", "stock"),
        )

    def test_the_build_library_is_searched_once_per_session(
        self, libraries: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The build's library is the LTspice install, which does not change while
        the server runs; the sheet's folder and the configured ones are searched
        again by each request."""
        library = self.library(libraries)
        sheet = libraries / "sheet" / "s.asc"
        stock = libraries / "build" / "sym"
        searched: Counter[bool] = Counter()
        real_find = symbol_library.find_symbol

        def counting(symbol: str, sheet_folder: Path | None, roots: Sequence[Path]):
            searched[stock in roots] += 1
            return real_find(symbol, sheet_folder, roots)

        monkeypatch.setattr(symbol_library, "find_symbol", counting)
        for _ in range(3):
            assert library.for_sheet(sheet).resolve("stock") is not None
            assert library.for_sheet(sheet).resolve("absent") is None
        assert searched == {False: 6, True: 2}

    def test_an_editor_with_no_library_does_not_look_anywhere(self, libraries: Path) -> None:
        editor = make_editor(libraries / "sheet" / "s.asc")
        assert isinstance(editor, AscEditor)
        with pytest.raises(RuntimeError, match="no symbol library attached"):
            symbol_info_for(editor, "local")

    def test_a_symbol_added_to_a_library_is_found_by_the_next_request(
        self, libraries: Path
    ) -> None:
        library = self.library(libraries)
        sheet = libraries / "sheet" / "s.asc"
        assert library.for_sheet(sheet).load("late") is None
        _write(libraries / "configured" / "late.asy", BOX2_ASY)
        assert library.for_sheet(sheet).load("late") is not None

    def test_a_symbol_redrawn_in_a_library_is_read_again(self, libraries: Path) -> None:
        library = self.library(libraries)
        sheet = libraries / "sheet" / "s.asc"
        first = library.for_sheet(sheet).load("stock")
        assert first is not None and len(first.file.pins) == 2
        one_pin = BOX2_ASY[: BOX2_ASY.index("PIN ", BOX2_ASY.index("PIN ") + 1)]
        (libraries / "build" / "sym" / "stock.asy").write_text(one_pin, encoding="utf-8")
        again = library.for_sheet(sheet).load("stock")
        assert again is not None and len(again.file.pins) == 1
