"""Whether a committed sheet edit changes only the lines of the records it reports
(``tests/sheet_edit_lines.py``), and what the edit path does to each recorded
sheet it writes back with no change of content.

``tests/sheet_edit_record.py`` runs the same check over every committed
``edit_schematic`` call of the suite and holds each to
``fixtures/sheet_edit_lines.json``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import LTSpiceMCPError
from ltspice_mcp.lib.asc_document import parse_asc
from ltspice_mcp.lib.schematic_ops import OpSetComponentValue
from ltspice_mcp.lib.schematic_scene import decode_text_lines
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import schematic_edit
from ltspice_mcp.tools.schematic_edit import EditSchematicInput, handle_edit_schematic
from tests import _ltspice_recorded as rec
from tests import sheet_edit_record
from tests.sheet_edit_lines import CONTENT_LOST, KINDS, kinds_of_change

RECORDED = Path(__file__).parent / "fixtures" / "ltspice_recorded"
SHEETS = sorted(path.relative_to(RECORDED).as_posix() for path in RECORDED.rglob("*.asc"))


def _value(reference: str, value: str) -> list[OpSetComponentValue]:
    return [OpSetComponentValue(op="set_component_value", reference=reference, value=value)]


_R1 = "SYMBOL res 16 0 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
_R2 = "SYMBOL res 96 0 R0\nWINDOW 0 36 40 Left 2\nSYMATTR InstName R2\nSYMATTR Value 2k\n"
_HEAD = "Version 4\nSHEET 1 880 680\n"


def _kinds(before: str, after: str, ops: Any = (), results: Any = ()) -> list[str]:
    return kinds_of_change(before.encode(), after.encode(), list(ops), list(results))


# The check -------------------------------------------------------------------


def test_a_change_to_the_named_part_alone_is_the_calls_own():
    after = _R1.replace("1k", "10k")
    assert _kinds(_HEAD + _R1 + _R2, _HEAD + after + _R2, _value("R1", "10k")) == []


def test_a_line_of_a_part_no_op_names_is_not_the_calls_own():
    # A value written into R2 while the call named R1: the edit rewrote a record
    # it does not report.
    after = _R1.replace("1k", "10k") + _R2.replace("2k", "3k")
    assert _kinds(_HEAD + _R1 + _R2, _HEAD + after, _value("R1", "10k")) == [
        "content lost: SYMATTR InstName R2",
        "content lost: SYMATTR Value 2k",
        "content lost: SYMBOL res 96 0 R0",
        "content lost: WINDOW 0 36 40 Left 2",
        "unexplained: record added: 'SYMBOL res 96 0 R0'",
    ]


@pytest.mark.parametrize(
    ("before", "after", "kind"),
    [
        pytest.param(
            _HEAD + "TEXT 0 0 Left 2 !.op\nWIRE 0 0 16 0\n",
            _HEAD + "WIRE 0 0 16 0\nTEXT 0 0 Left 2 !.op\n",
            "records regrouped by kind",
            id="regrouped",
        ),
        pytest.param(
            _HEAD + _R2,
            _HEAD + "SYMBOL res 96 0 R0\nSYMATTR InstName R2\nWINDOW 0 36 40 Left 2\n"
            "SYMATTR Value 2k\n",
            "attribute lines reordered",
            id="attributes",
        ),
        pytest.param(
            _HEAD + "SYMBOL sub 0 0 R0\nSYMATTR InstName X1\nSYMATTR Prefix x\n",
            _HEAD + "SYMBOL sub 0 0 R0\nSYMATTR InstName X1\nSYMATTR Prefix X\n",
            "Prefix letter case rewritten",
            id="prefix",
        ),
        pytest.param(
            _HEAD + _R2.replace("Value 2k", "Value  2k"),
            _HEAD + _R2,
            "spacing inside a line normalised",
            id="spacing",
        ),
    ],
)
def test_each_kind_is_named_where_no_op_reports_the_record(before: str, after: str, kind: str):
    # The op names a part the sheet does not hold, so no line is the call's.
    assert _kinds(before, after, _value("R9", "1")) == [kind]


def test_a_byte_order_mark_dropped_is_named_and_its_codec_is_the_same_change():
    text = _HEAD + _R1
    before = b"\xff\xfe" + text.encode("utf-16-le")
    assert kinds_of_change(before, text.encode("utf-16-le"), _value("R9", "1"), []) == [
        "byte order mark dropped"
    ]


def test_a_changed_line_ending_or_codec_is_named_by_no_kind():
    # A rewritten line ending and an 8-bit sheet written as UTF-16 are changes
    # the editor is not known to make: they fail every entry.
    text = _HEAD + _R1
    crlf = text.replace("\n", "\r\n").encode()
    assert kinds_of_change(text.encode(), crlf, _value("R9", "1"), []) == [
        "unexplained: line ending '\\n' became '\\r\\n'"
    ]
    assert kinds_of_change(text.encode(), text.encode("utf-16-le"), _value("R9", "1"), []) == [
        "unexplained: codec utf-8 became utf-16-le"
    ]


def test_a_byte_order_mark_dropped_with_another_codec_names_the_codec_too():
    text = _HEAD + _R1
    before = b"\xff\xfe" + text.encode("utf-16-le")
    assert kinds_of_change(before, text.encode("utf-8"), _value("R9", "1"), []) == [
        "byte order mark dropped",
        "unexplained: codec utf-16-le became utf-8",
    ]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param("WIRE 0 0 16 0\n", "WIRE  0 0 16 0\n", id="spaces-added"),
        pytest.param(
            "SYMBOL sub 0 0 R0\nSYMATTR InstName X1\nSYMATTR Prefix X\n",
            "SYMBOL sub 0 0 R0\nSYMATTR InstName X1\nSYMATTR Prefix x\n",
            id="prefix-lowered",
        ),
    ],
)
def test_the_inverse_of_a_kind_is_named_by_no_kind(before: str, after: str):
    assert _kinds(_HEAD + before, _HEAD + after, _value("R9", "1")) == [
        f"unexplained: line respelled: {before.splitlines()[-1]!r}"
    ]


def test_records_reordered_other_than_by_kind_are_named_by_no_kind():
    before = _HEAD + "WIRE 0 0 16 0\nWIRE 0 32 16 32\n"
    after = _HEAD + "WIRE 0 32 16 32\nWIRE 0 0 16 0\n"
    assert _kinds(before, after, _value("R9", "1")) == ["unexplained: records reordered"]


def test_a_data_label_regrouped_ahead_of_the_symbols_is_regrouped_by_kind():
    before = _HEAD + 'FLAG 0 0 IN\nDATAFLAG 80 0 ""\nFLAG 160 0 OUT\n'
    after = _HEAD + 'FLAG 0 0 IN\nFLAG 160 0 OUT\nDATAFLAG 80 0 ""\n'
    assert _kinds(before, after, _value("R9", "1")) == ["records regrouped by kind"]


def _ops(*ops: dict[str, Any]) -> list[Any]:
    return list(EditSchematicInput.model_validate({"path": "a.asc", "ops": list(ops)}).ops)


_FAR_WIRE = "WIRE 400 400 500 400\n"
_NEAR = {"x1": -8, "y1": -8, "x2": 72, "y2": 72}
_AT_0 = {"x1": 0, "y1": 0, "x2": 0, "y2": 64}


@pytest.mark.parametrize(
    ("ops", "results", "before", "after", "kinds"),
    [
        pytest.param(
            _ops({"op": "move_component", "reference": "R1", "x": 32, "y": 0}),
            [],
            _R1 + "TEXT 400 400 Left 2 !.tran 1m\n",
            _R1.replace("16 0", "32 0") + "TEXT 400 400 Left 2 !.tran 9m\n",
            [
                "content lost: TEXT 400 400 Left 2 !.tran 1m",
                "unexplained: record added: 'TEXT 400 400 Left 2 !.tran 9m'",
            ],
            id="move_component-and-a-text",
        ),
        pytest.param(
            _ops({"op": "move_component", "reference": "R1", "x": 32, "y": 0}),
            [],
            _R1 + _FAR_WIRE,
            _R1.replace("16 0", "32 0"),
            ["content lost: WIRE 400 400 500 400"],
            id="move_component-and-a-wire",
        ),
        pytest.param(
            _ops({"op": "move", "labels": [{"x": 0, "y": 0}], "dx": 16, "dy": 0}),
            [{"index": 0, "op": "move", "moved": {"labels": 1}}],
            "FLAG 0 0 a\nFLAG 400 400 in\n",
            "FLAG 16 0 a\nFLAG 400 400 out\n",
            ["content lost: FLAG 400 400 in", "unexplained: record added: 'FLAG 400 400 out'"],
            id="move-and-a-flag-renamed",
        ),
        pytest.param(
            _ops({"op": "move", "region": _NEAR, "dx": 16, "dy": 0}),
            [{"index": 0, "op": "move", "moved": {"wires": 2}}],
            "WIRE 0 0 0 64\nWIRE 16 0 16 64\n" + _FAR_WIRE,
            "WIRE 16 0 16 64\nWIRE 32 0 32 64\nWIRE 420 400 520 400\n",
            [
                "content lost: WIRE 400 400 500 400",
                "unexplained: record added: 'WIRE 420 400 520 400'",
            ],
            id="move-onto-the-place-of-one-that-moved-on-and-another-wire",
        ),
        pytest.param(
            _ops({"op": "move", "wires": [_AT_0], "dx": 16, "dy": 0}),
            [{"index": 0, "op": "move", "moved": {"wires": 1}}],
            "WIRE 0 0 0 64\nWIRE 16 0 16 64\n",
            "WIRE 16 0 16 64\nWIRE 32 0 32 64\n",
            ["content lost: WIRE 0 0 0 64", "unexplained: record added: 'WIRE 32 0 32 64'"],
            id="move-of-one-wire-that-took-the-one-in-its-way",
        ),
        pytest.param(
            _ops(
                {"op": "move", "region": {**_NEAR, "x1": 8}, "dx": 16, "dy": 0},
                {"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R1.2"},
            ),
            [{"index": 0, "op": "move", "moved": {"wires": 1}}],
            "WIRE 0 0 0 64\nWIRE 16 0 16 64\n",
            "WIRE 16 0 16 64\nWIRE 32 0 32 64\n",
            ["content lost: WIRE 0 0 0 64"],
            id="move-and-a-wire-drawn-in-the-old-place-and-another-wire",
        ),
        pytest.param(
            _ops({"op": "remove_net_label", "x": 0, "y": 0}),
            [{"index": 0, "op": "remove_net_label", "removed": 1}],
            "FLAG 0 0 a\nFLAG 400 400 b\n",
            "",
            ["content lost: FLAG 400 400 b"],
            id="remove_net_label-and-another-flag",
        ),
        pytest.param(
            _ops({"op": "replace_component", "reference": "R1", "symbol": "cap"}),
            [],
            _R1 + _FAR_WIRE,
            _R1.replace("res", "cap") + "WIRE 400 404 500 400\n",
            [
                "content lost: WIRE 400 400 500 400",
                "unexplained: record added: 'WIRE 400 404 500 400'",
            ],
            id="replace_component-and-a-wire",
        ),
        pytest.param(
            _ops({"op": "remove_wire", "pin": "R1.1"}),
            [{"index": 0, "op": "remove_wire", "removed": 1}],
            _R1 + "WIRE 16 16 0 16\n" + _FAR_WIRE,
            _R1,
            ["content lost: WIRE 400 400 500 400"],
            id="remove_wire-by-pin-and-another-wire",
        ),
        pytest.param(
            _ops({"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R1.2"}),
            [],
            _R1,
            _R1 + "WIRE 16 16 16 64\nWIRE 16 64 16 96\nWIRE 700 700 800 700\n",
            ["unexplained: record added: 'WIRE 700 700 800 700'"],
            id="wire_pins-and-a-stray-wire",
        ),
        pytest.param(
            _ops({"op": "add_net_label", "net": "x", "x": 0, "y": 0}),
            [],
            _R1,
            _R1 + "FLAG 0 0 x\nFLAG 900 900 y\n",
            ["unexplained: record added: 'FLAG 900 900 y'"],
            id="add_net_label-and-a-stray-flag",
        ),
    ],
)
def test_an_op_excuses_only_the_records_its_reply_reports(
    ops: list[Any], results: list[Any], before: str, after: str, kinds: list[str]
):
    assert _kinds(_HEAD + before, _HEAD + after, ops, results) == kinds


def test_an_op_of_a_kind_excuses_only_records_whose_value_changed():
    # wire_pins draws a wire: the new wire is the call's, but a wire it moved
    # among the texts is not.
    ops = [
        schematic_edit.EditSchematicInput.model_validate(
            {"path": "a.asc", "ops": [{"op": "wire_pins", "from_pin": "R1.1", "to_pin": "R1.2"}]}
        ).ops[0]
    ]
    before = _HEAD + "WIRE 0 0 16 0\nTEXT 0 0 Left 2 !.op\nWIRE 0 32 16 32\n"
    drawn = _HEAD + "WIRE 0 0 16 0\nWIRE 0 64 16 64\nTEXT 0 0 Left 2 !.op\nWIRE 0 32 16 32\n"
    moved = _HEAD + "WIRE 0 0 16 0\nWIRE 0 32 16 32\nWIRE 0 64 16 64\nTEXT 0 0 Left 2 !.op\n"
    assert _kinds(before, drawn, ops) == []
    assert _kinds(before, moved, ops) == ["records regrouped by kind"]


def test_a_removal_the_results_name_excuses_that_wire_alone():
    ops = [
        schematic_edit.EditSchematicInput.model_validate(
            {
                "path": "a.asc",
                "ops": [{"op": "remove_component", "reference": "R1", "cleanup_wires": True}],
            }
        ).ops[0]
    ]
    results = [
        {
            "index": 0,
            "op": "remove_component",
            "removed_wires": [{"from": {"x": 0, "y": 0}, "to": {"x": 16, "y": 0}}],
        }
    ]
    before = _HEAD + "WIRE 0 0 16 0\nWIRE 0 32 16 32\n" + _R1
    assert _kinds(before, _HEAD + "WIRE 0 32 16 32\n", ops, results) == []
    assert _kinds(before, _HEAD + "WIRE 0 0 16 0\n", ops, results) == [
        "content lost: WIRE 0 32 16 32"
    ]


# The pinned file --------------------------------------------------------------


def _pinned() -> dict[str, Any]:
    return json.loads(sheet_edit_record.LINES.read_text(encoding="utf-8"))


def test_every_pinned_kind_is_a_listed_kind():
    assert {kind for entry in _pinned().values() for kind in entry["kinds"]} <= set(KINDS)


def test_every_listed_kind_is_held_by_a_pinned_call_or_a_recorded_sheet():
    held = {kind for entry in _pinned().values() for kind in entry["kinds"]}
    held |= {kind for kinds in CHANGED.values() for kind in kinds}
    assert set(KINDS) - held == set(), "remove the kinds no entry holds from KINDS"


# The recorded sheets, written back -------------------------------------------

#: Each recorded sheet the edit path writes back with other bytes, with the kinds
#: of change; every sheet listed in neither table is written back byte for byte.
CHANGED: dict[str, list[str]] = {
    "inputs/connectivity/collinear_overlap.asc": ["records regrouped by kind"],
    "inputs/connectivity/crossing_wires.asc": ["records regrouped by kind"],
    "inputs/connectivity/diagonal_end_on_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/diagonal_wire_end.asc": ["records regrouped by kind"],
    "inputs/connectivity/diagonal_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/floating_label.asc": ["records regrouped by kind"],
    "inputs/connectivity/label_and_ground.asc": ["records regrouped by kind"],
    "inputs/connectivity/label_at_crossing.asc": ["records regrouped by kind"],
    "inputs/connectivity/label_on_vertical_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/label_on_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/pin_at_crossing.asc": ["records regrouped by kind"],
    "inputs/connectivity/pin_on_pin.asc": ["records regrouped by kind"],
    "inputs/connectivity/pin_on_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_detour.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_inline_vertex.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_overlap_from_first_pin.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_overlap_from_second_pin.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_overlap_within.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_run_past_second_pin.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_waypoint_on_wire.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_instance_wire.asc": ["records regrouped by kind"],
    "inputs/connectivity/same_name_labels.asc": ["records regrouped by kind"],
    "inputs/connectivity/two_instance_wire.asc": ["records regrouped by kind"],
    "inputs/connectivity/two_labels_alpha_first.asc": ["records regrouped by kind"],
    "inputs/connectivity/two_labels_corner.asc": ["records regrouped by kind"],
    "inputs/connectivity/two_labels_later_on_left.asc": ["records regrouped by kind"],
    "inputs/connectivity/two_labels_zeta_first.asc": ["records regrouped by kind"],
    "inputs/connectivity/unconnected_pins.asc": ["records regrouped by kind"],
    "inputs/connectivity/unlabelled_nets.asc": ["records regrouped by kind"],
    "inputs/connectivity/wire_end_on_vertical_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/wire_end_on_wire_interior.asc": ["records regrouped by kind"],
    "inputs/connectivity/wire_end_on_wire_interior_reversed.asc": ["records regrouped by kind"],
    "inputs/connectivity/wire_ends_meeting_on_wire_interior.asc": ["records regrouped by kind"],
    "inputs/export/adevice_prefix_lower_case.asc": ["Prefix letter case rewritten"],
    "inputs/export/directives.asc": ["records regrouped by kind"],
    "inputs/export/greek_mu_utf8.asc": ["records regrouped by kind"],
    "inputs/export/instance_prefix.asc": [
        "Prefix letter case rewritten",
        "attribute lines reordered",
    ],
    "inputs/export/micro_cp1252.asc": ["records regrouped by kind"],
    "inputs/export/micro_cp1252_v41.asc": ["records regrouped by kind"],
    "inputs/export/micro_utf16le.asc": ["records regrouped by kind"],
    "inputs/export/micro_utf16le_bom.asc": [
        "byte order mark dropped",
        "records regrouped by kind",
    ],
    "inputs/export/micro_utf8.asc": ["records regrouped by kind"],
    "inputs/export/micro_utf8_v41.asc": ["records regrouped by kind"],
    "inputs/export/value_spaces.asc": ["spacing inside a line normalised"],
    "inputs/save/shuffled.asc": ["attribute lines reordered", "records regrouped by kind"],
    "ltspice17/save/shuffled.asc": ["attribute lines reordered"],
    "ltspice26/save/shuffled.asc": ["attribute lines reordered"],
    "inputs/draw/pin_inside_box.asc": ["records regrouped by kind"],
    "inputs/draw/port_on_pin.asc": ["records regrouped by kind"],
    "inputs/draw/single_line_symbol.asc": ["records regrouped by kind"],
    "inputs/export/block_and_card_x1.asc": ["records regrouped by kind"],
    "inputs/export/diode_named_rx.asc": ["records regrouped by kind"],
    "inputs/export/flag_e0_byte_8d.asc": ["records regrouped by kind"],
    "inputs/export/hier_gnd_port_top.asc": ["records regrouped by kind"],
    "inputs/export/micro_utf8_run.asc": ["records regrouped by kind"],
    "inputs/export/net_numbering_after.asc": ["records regrouped by kind"],
    "inputs/export/net_numbering_before.asc": ["records regrouped by kind"],
    "inputs/export/symbol_case_mixed.asc": ["records regrouped by kind"],
    "inputs/export/symbol_case_upper.asc": ["records regrouped by kind"],
}

#: Each recorded sheet the edit path refuses, with the refusal's code.
REFUSED: dict[str, str] = {
    "inputs/connectivity/missing_symbol.asc": "symbol_unresolved",
    "inputs/connectivity/shared_reference.asc": "netlist_invalid",
    "inputs/deck/libname/sheet_sub_part.asc": "symbol_unresolved",
    "inputs/draw/window_short.asc": "netlist_invalid",
    "inputs/export/adevice_and_grounded_input.asc": "symbol_unresolved",
    "inputs/export/adevice_and_open_input.asc": "symbol_unresolved",
    "inputs/export/adevice_open_pin_stock_and.asc": "symbol_unresolved",
    "inputs/export/blank_line.asc": "netlist_invalid",
    "inputs/export/boilerplate.asc": "symbol_unresolved",
    "inputs/export/bus_tap.asc": "netlist_invalid",
    "inputs/export/micro_utf8_bom.asc": "netlist_invalid",
    "inputs/export/open_pin_controlled.asc": "symbol_unresolved",
    "inputs/export/open_pin_letters.asc": "symbol_unresolved",
    "inputs/export/text_irregular_spacing.asc": "netlist_invalid",
    "inputs/export/unknown_record.asc": "netlist_invalid",
    "inputs/export/window_no_justification.asc": "netlist_invalid",
    "inputs/export/window_no_size.asc": "netlist_invalid",
    "inputs/export/window_short_symbol.asc": "netlist_invalid",
    "inputs/save/missing_symbol.asc": "symbol_unresolved",
    "inputs/search/in_subfolder.asc": "symbol_unresolved",
    "inputs/search/library_folder_bare.asc": "symbol_unresolved",
    "inputs/search/library_folder_named.asc": "symbol_unresolved",
    "inputs/search/library_folder_wrong.asc": "symbol_unresolved",
}

#: The counts of the two tables, which may only fall.
CHANGED_PIN = 59
REFUSED_PIN = 23

_SOURCE_CASE: dict[str, str] = {}
for _case in rec.CASES.cases:
    _SOURCE_CASE.setdefault(_case.source, _case.case_id)


def _stage(sheet: str, folder: Path) -> tuple[Path, list[Path]]:
    """The recorded ``sheet`` staged as the suite stages a recorded case
    (``rec.stage_sheet``): with the symbols the recorder put beside it and the
    stock symbols of the build's library; and the folders the case's
    ``SymbolSearchPath`` names, as symbol paths. A sheet a build saved replaces
    the input it saved; a sheet that is no case's source (a block's own sheet)
    gets the files of its folder."""
    first, *rest = sheet.split("/")
    build = "ltspice26" if first == "inputs" else first
    source = "/".join(rest)
    # A sheet a build saved is the case's own (``<build>/<case id>.asc``).
    case_id = _SOURCE_CASE.get(source) if first == "inputs" else source.removesuffix(".asc")
    if case_id is not None:
        staged = rec.stage_sheet(build, case_id, folder)
        shutil.copyfile(RECORDED / sheet, staged)
        search = rec.CASES.case(case_id).ini.get("SymbolSearchPath", "")
        paths = [
            folder / part.replace("<dir>", "").replace("\\", "/").strip("/")
            for part in search.split(",")
            if part
        ]
        return staged, paths
    folder.mkdir(parents=True, exist_ok=True)
    for path in (RECORDED / "inputs" / source).parent.iterdir():
        if path.is_file():
            shutil.copyfile(path, folder / path.name)
    for name, facts in rec.manifest(build)["library"]["symbols"].items():
        target = folder / f"{name}.asy"
        if not target.exists():
            target.write_text(rec._stock_symbol(name, facts), encoding="utf-8", newline="\n")  # pyright: ignore[reportPrivateUsage]
    return folder / Path(source).name, []


def _smallest_edit(sheet: bytes) -> list[dict[str, Any]]:
    """The smallest edit of ``sheet`` that names one record: a part's value set
    to the value it has, on a part whose value is one word, which the op writes
    as it is; else a part moved to where it is; else a text given the words it
    reads as; else a label moved one grid step, the one change of content, as
    ``move`` refuses to move by nothing."""
    doc = parse_asc(sheet)
    part = next(
        (
            s
            for s in doc.symbols
            if s.reference
            and (value := s.attr("Value"))
            and len(value.split()) == 1
            and "=" not in value
        ),
        None,
    )
    if part is not None:
        return [
            {"op": "set_component_value", "reference": part.reference, "value": part.attr("Value")}
        ]
    part = next((s for s in doc.symbols if s.reference), None)
    if part is not None:
        return [{"op": "move_component", "reference": part.reference, "x": part.x, "y": part.y}]
    if doc.texts:
        text = doc.texts[0]
        reads = "\n".join(decode_text_lines(text.body))
        return [
            {
                "op": "replace_directive",
                "instruction": reads,
                "text": reads,
                "x": text.x,
                "y": text.y,
            }
        ]
    if doc.flags:
        flag = doc.flags[0]
        return [{"op": "move", "labels": [{"x": flag.x, "y": flag.y}], "dx": 16, "dy": 0}]
    return []


async def _written_back(sheet: str, config: ServerConfig, folder: Path) -> tuple[str, Any]:
    """What the edit path does to ``sheet`` when a call makes its smallest edit
    (``_smallest_edit``): ``("same", None)``, ``("changed", kinds)`` or
    ``("refused", code)``."""
    staged, paths = _stage(sheet, folder)
    state = SessionState.create(
        dataclasses.replace(config, symbol_paths=[*config.symbol_paths, *paths]), available={}
    )
    before = staged.read_bytes()
    ops = _smallest_edit(before)
    args = EditSchematicInput.model_validate(
        {"path": str(staged), "ops": ops, "expected_sha256": hashlib.sha256(before).hexdigest()}
    )
    try:
        result = await handle_edit_schematic(args, state)
    except LTSpiceMCPError as exc:
        return "refused", exc.code
    data = dict(result.structured_content or {})
    if data.get("commit_state") != "committed":
        return "refused", data["error"]["code"]
    # Only a moved label changes content, and the check excuses that label
    # alone; every other edit here leaves each line the sheet's own, so no line
    # is excused.
    moved = [op for op in args.ops if op.op == "move"]
    kinds = kinds_of_change(before, staged.read_bytes(), moved, data.get("results", ()))
    return ("changed", kinds) if kinds else ("same", None)


@pytest.mark.parametrize("sheet", SHEETS)
async def test_a_recorded_sheet_written_back(
    sheet: str, config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The edit path that commits a call, run on each recorded sheet with the
    smallest call that names one of its records (``_smallest_edit``). The call
    is made past the suite's edit record, which holds the suite's own calls."""
    monkeypatch.setattr(
        schematic_edit,
        "_evaluate_edit_schematic",
        sheet_edit_record._evaluate,  # pyright: ignore[reportPrivateUsage]
    )
    found = await _written_back(sheet, config, work_dir / "sheet")
    expected = (
        ("changed", CHANGED[sheet])
        if sheet in CHANGED
        else ("refused", REFUSED[sheet])
        if sheet in REFUSED
        else ("same", None)
    )
    assert found == expected


def test_the_recorded_sheets_written_back_are_counted():
    assert set(CHANGED) | set(REFUSED) <= set(SHEETS)
    assert not set(CHANGED) & set(REFUSED)
    assert len(CHANGED) <= CHANGED_PIN
    assert len(REFUSED) <= REFUSED_PIN
    assert len(CHANGED) == CHANGED_PIN, f"lower CHANGED_PIN to {len(CHANGED)}"
    assert len(REFUSED) == REFUSED_PIN, f"lower REFUSED_PIN to {len(REFUSED)}"


# The hook over the suite's calls ---------------------------------------------

_REGROUPED = (
    (_HEAD + "TEXT 0 0 Left 2 !.op\nWIRE 0 0 16 0\n").encode(),
    (_HEAD + "WIRE 0 0 16 0\nTEXT 0 0 Left 2 !.op\n").encode(),
)


def _call(before: bytes) -> EditSchematicInput:
    return EditSchematicInput.model_validate(
        {
            "path": "a.asc",
            "ops": [{"op": "set_component_value", "reference": "R9", "value": "1"}],
            "expected_sha256": hashlib.sha256(before).hexdigest(),
        }
    )


@pytest.fixture
def hook(monkeypatch: pytest.MonkeyPatch) -> Any:
    """``sheet_edit_record`` with a pinned file of one entry, taking calls as
    outside a recording, and none of this run's own calls."""
    monkeypatch.setattr(sheet_edit_record, "_recording", False)
    monkeypatch.setattr(sheet_edit_record, "_race", False)
    monkeypatch.setattr(sheet_edit_record, "_lines_seen", {})
    monkeypatch.setattr(sheet_edit_record, "_lost_seen", {})
    monkeypatch.setattr(
        sheet_edit_record,
        "_lines_record",
        {"k": {"kinds": ["records regrouped by kind"], "tests": ["t.py::test_it"]}},
    )
    monkeypatch.setattr(sheet_edit_record, "_line_counts", type(sheet_edit_record._line_counts)())  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(sheet_edit_record, "_outcomes", {"t.py::test_it": "passed"})
    sheet_edit_record.take_mismatches()
    yield sheet_edit_record
    sheet_edit_record.take_mismatches()


def test_a_call_may_show_its_pinned_kinds_and_no_other(hook: Any):
    before, after = _REGROUPED
    hook._check_lines("k", before, after, _call(before), {})
    assert hook.take_mismatches() == []
    hook._check_lines("other", before, after, _call(before), {})
    assert hook.take_mismatches() == [
        "call other changed lines outside the records its reply reports: "
        "records regrouped by kind (at line 3: 'WIRE 0 0 16 0')"
    ]


def test_an_entry_whose_call_no_longer_shows_a_kind_is_stale(hook: Any):
    before = _REGROUPED[0]
    hook._check_lines("k", before, before, _call(before), {})
    assert hook.take_mismatches() == []
    assert hook._find_lines_stale(whole=False) == ["k: no longer records regrouped by kind"]


def test_a_call_on_a_sheet_another_writer_changed_first_is_not_checked(hook: Any):
    before, after = _REGROUPED
    hook._check_lines("other", before, after, _call(after), {})
    assert hook.take_mismatches() == []
    assert hook._line_counts == {"not checked: another writer changed the sheet first": 1}


def test_a_loss_content_lost_does_not_list_fails_the_call(hook: Any):
    before = (_HEAD + "WIRE 0 0 16 0\n").encode()
    hook._check_lines("other", before, _HEAD.encode(), _call(before), {})
    assert hook.take_mismatches() == [
        "call other lost content its reply does not report: [\"line 3: 'WIRE 0 0 16 0'\"]"
    ]


def test_a_listed_loss_that_no_longer_happens_fails_until_its_entry_goes(
    hook: Any, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        sheet_edit_record,
        "CONTENT_LOST",
        {"gone": {"test": "t.py::test_it", "lost": ["WIRE 0 0 16 0"], "should": "kept"}},
    )
    before = (_HEAD + "WIRE 0 0 16 0\n").encode()
    hook._check_lines("gone", before, before, _call(before), {})
    assert hook.take_mismatches() == [
        "call gone no longer loses exactly the lines CONTENT_LOST lists "
        "(['WIRE 0 0 16 0']), but []: correct or remove its entry (tests/sheet_edit_lines.py)"
    ]


def test_every_listed_loss_names_its_test_its_lines_and_what_should_happen():
    for entry in CONTENT_LOST.values():
        assert set(entry) == {"test", "lost", "should"}
        assert entry["lost"] and entry["should"] and entry["test"].startswith("tests/")
    record = json.loads(sheet_edit_record.RECORD.read_text(encoding="utf-8"))
    assert {key: record[key]["tests"] for key in CONTENT_LOST} == {
        key: [entry["test"]] for key, entry in CONTENT_LOST.items()
    }
