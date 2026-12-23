"""Where a net label's text is drawn, and what the layout check says it did not compare.

Both LTspice builds draw a label in the middle of an upright wire turned along
it, on its left, and one at a corner of wires to its left and above centred
below its point (``draw/label_mid_span_and_corner``, ``draw/suite_nmos4_mirrored``).
The overlap rules compare text where the builds draw it. A label or a ground
whose placement no recording establishes is compared with nothing, and the
layout check of ``verify_circuit`` and an edit that placed it say so, in the
same words through the Python API.
"""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.state import SessionState
from tests._schematic_fixtures import TESTS
from tests.conftest import SyncApi, dispatched
from tests.ltspice_recorder import INPUTS

RES_ASY = INPUTS / "export" / "res.asy"


def _sheet(work_dir: Path, name: str, *records: str) -> Path:
    path = work_dir / name
    path.write_text("Version 4\nSHEET 1 880 680\n" + "".join(f"{r}\n" for r in records))
    return path


async def _layout(state: SessionState, path: Path) -> dict[str, Any]:
    return await dispatched(state, "verify_circuit", path=str(path), checks=["layout"])


def _overlapping(data: dict[str, Any], label: str) -> set[str]:
    """The texts the layout check finds drawn across ``label``'s text."""
    out: set[str] = set()
    for finding in data["findings"]:
        if finding["rule_id"] != "sheet_text_overlap":
            continue
        evidence = finding["evidence"]
        pair = {evidence["text"], evidence["other_text"]}
        if label in pair:
            out |= pair - {label}
    return out


def _unplaced(data: dict[str, Any]) -> list[str]:
    return [line for line in data.get("observations", []) if line.startswith("Where LTspice draws")]


RCORNER = (
    "Where LTspice draws the text of net label 'rcorner' at (160,160) is not recorded "
    "(wires to its right and above), so sheet_text_overlap and attribute_text_overlap "
    "compare no text with it."
)
_RCORNER_RECORDS = ("WIRE 160 160 224 160", "WIRE 160 96 160 160", "FLAG 160 160 rcorner")


async def test_an_upright_mid_span_labels_text_is_compared_on_the_wires_left(
    state_no_sim: SessionState, work_dir: Path
):
    """Both builds draw it turned along the wire, on its left, centred on its
    point: a comment there is drawn across it, one to the right of the wire
    is not (the scene laid the text across the wire, to the right)."""
    path = _sheet(
        work_dir,
        "upright.asc",
        "WIRE 320 0 320 320",
        "FLAG 320 160 upright_label",
        "TEXT 280 150 Left 2 ;abc",
        "TEXT 336 160 Left 2 ;right_side_comment",
    )
    data = await _layout(state_no_sim, path)
    assert _overlapping(data, "upright_label") == {"abc"}
    assert _unplaced(data) == []


async def test_a_corner_labels_text_left_and_above_is_compared_below_its_point(
    state_no_sim: SessionState, work_dir: Path
):
    """Wires to its left and above: both builds centre the text below the
    point, where a comment below meets it and one to the right does not."""
    path = _sheet(
        work_dir,
        "corner.asc",
        "WIRE 96 160 160 160",
        "WIRE 160 96 160 160",
        "FLAG 160 160 cornerlabel",
        "TEXT 176 160 Left 2 ;right",
        "TEXT 120 172 Left 2 ;below",
    )
    data = await _layout(state_no_sim, path)
    assert _overlapping(data, "cornerlabel") == {"below"}
    assert _unplaced(data) == []


async def test_a_corner_label_right_and_above_is_compared_with_nothing_and_said(
    state_no_sim: SessionState, work_dir: Path
):
    """No recording shows where LTspice draws it: the comment where the scene
    draws the text (left of the point) is not compared, and the layout check
    names the label and its place."""
    path = _sheet(work_dir, "rcorner.asc", *_RCORNER_RECORDS, "TEXT 60 160 Left 2 ;leftside")
    data = await _layout(state_no_sim, path)
    assert _overlapping(data, "rcorner") == set()
    assert _unplaced(data) == [RCORNER]
    # Said only beside the layout check that compares text.
    quality = await dispatched(state_no_sim, "verify_circuit", path=str(path), checks=["quality"])
    assert _unplaced(quality) == []


async def test_several_unrecorded_labels_are_named_in_one_observation(
    state_no_sim: SessionState, work_dir: Path
):
    path = _sheet(
        work_dir,
        "several.asc",
        *_RCORNER_RECORDS,
        "WIRE 336 160 464 160",
        "WIRE 400 160 400 224",
        "FLAG 400 160 tee",
    )
    data = await _layout(state_no_sim, path)
    assert _unplaced(data) == [
        "Where LTspice draws the text of 2 net labels is not recorded, so "
        "sheet_text_overlap and attribute_text_overlap compare no text with them: "
        "'rcorner' at (160,160) (wires to its right and above), "
        "'tee' at (400,160) (wires to its left, right and below)."
    ]


CROSSING = (
    "Where LTspice draws the text of net label 'c' at (192,96) is not recorded "
    "(wires to its left, right, above and below), so sheet_text_overlap and "
    "attribute_text_overlap compare no text with it."
)
DIAGONAL = (
    "Where LTspice draws the text of net label 'd' at (0,0) is not recorded "
    "(a diagonal wire), so sheet_text_overlap and attribute_text_overlap compare "
    "no text with it."
)


@pytest.mark.parametrize(
    ("sheet", "said"),
    [
        (INPUTS / "connectivity" / "label_at_crossing.asc", CROSSING),
        (TESTS / "fixtures" / "t_junctions" / "label_at_crossing.asc", CROSSING),
        (INPUTS / "connectivity" / "diagonal_wire_end.asc", DIAGONAL),
        (INPUTS / "connectivity" / "diagonal_wire_interior.asc", DIAGONAL),
    ],
    ids=["crossing", "t_junctions_crossing", "diagonal_end", "diagonal_interior"],
)
async def test_a_label_where_four_wires_meet_or_on_a_diagonal_wire_is_said(
    state_no_sim: SessionState, work_dir: Path, sheet: Path, said: str
):
    shutil.copyfile(RES_ASY, work_dir / "res.asy")
    path = Path(shutil.copyfile(sheet, work_dir / sheet.name))
    assert _unplaced(await _layout(state_no_sim, path)) == [said]


async def test_a_ground_where_wires_meet_is_compared_with_no_text_and_said(
    state_no_sim: SessionState, work_dir: Path
):
    """R1's value is drawn from (32,32) to its right, over where the scene
    draws a ground at a corner of wires; no recording shows where LTspice
    draws a ground there."""
    shutil.copyfile(RES_ASY, work_dir / "res.asy")
    path = _sheet(
        work_dir,
        "ground_corner.asc",
        "WIRE 48 32 48 -32",
        "WIRE 48 32 160 32",
        "SYMBOL res 0 0 R0",
        "SYMATTR InstName R1",
        "SYMATTR Value 1k",
        "FLAG 48 32 0",
    )
    data = await _layout(state_no_sim, path)
    across = [
        f["evidence"]["detail"]
        for f in data["findings"]
        if f["rule_id"] == "attribute_text_overlap" and f["evidence"].get("across") == "ground"
    ]
    assert across == []
    assert _unplaced(data) == [
        "Where LTspice draws the ground at (48,32) is not recorded (wires to its right "
        "and above), so attribute_text_overlap compares no text with it."
    ]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def test_an_edit_says_it_placed_an_unrecorded_label_once(
    state_no_sim: SessionState, work_dir: Path
):
    """A label the batch put where three wires meet, which no recording
    covers, is said in the edit's observations; a later batch that leaves it
    where it was does not say it again."""
    path = _sheet(
        work_dir, "edit_tee.asc", "WIRE 96 160 224 160", "WIRE 160 160 160 224", "WIRE 400 0 400 96"
    )
    placed = await dispatched(
        state_no_sim,
        "edit_schematic",
        path=str(path),
        ops=[{"op": "add_net_label", "net": "tee", "x": 160, "y": 160}],
        expected_sha256=_sha(path),
    )
    assert placed["commit_state"] == "committed", placed
    assert _unplaced(placed) == [
        "Where LTspice draws the text of net label 'tee' at (160,160) is not recorded "
        "(wires to its left, right and below), so sheet_text_overlap and "
        "attribute_text_overlap compare no text with it."
    ]
    later = await dispatched(
        state_no_sim,
        "edit_schematic",
        path=str(path),
        ops=[{"op": "add_net_label", "net": "top", "x": 400, "y": 0}],
        expected_sha256=_sha(path),
    )
    assert later["commit_state"] == "committed", later
    assert _unplaced(later) == []


async def test_the_python_api_says_the_same(state_no_sim: SessionState, work_dir: Path):
    """The Python API's verify_circuit and edit_schematic name the label in
    the tools' own words."""
    path = _sheet(work_dir, "api_corner.asc", *_RCORNER_RECORDS)
    api = SyncApi(state_no_sim)
    verified = await asyncio.to_thread(
        lambda: api.verify_circuit(path=str(path), checks=["layout"])
    )
    assert _unplaced(verified) == [RCORNER]
    edit_path = _sheet(work_dir, "api_edit.asc", *_RCORNER_RECORDS[:2])
    edited = await asyncio.to_thread(
        lambda: api.edit_schematic(
            path=str(edit_path),
            ops=[{"op": "add_net_label", "net": "rcorner", "x": 160, "y": 160}],
            expected_sha256=_sha(edit_path),
        )
    )
    assert edited["commit_state"] == "committed", edited
    assert _unplaced(edited) == [RCORNER]
