"""Findings beside a part whose symbol cannot be used.

A sheet can place a part whose symbol the server cannot use: no ``.asy`` file
of its name is found, the file found has a pin line that does not read, or the
name could mean more than one file. Where that part's pins are is then not
known, so a wire end, label or pin on one of them looks loose.

One method answers which parts place such a symbol, where they are and where
the symbol was looked for (``Sheet.unresolved``); every reply that speaks of
such a symbol says its one sentence. Each rule whose finding says "this point
meets nothing" gives one finding on such a sheet, which keeps every place and
names the parts whose pins are not known (``sheet_findings``).

Each sheet here is made in the test's folder with ``res.asy`` (and ``a3.asy``,
an A-device) beside it, in a session with no symbol library at all, so the
folders searched are the sheet's own and nothing else. Every case runs through
the tool call and through the Python API.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import SymbolResolutionError
from ltspice_mcp.lib import circuit_checks, experiment_store, now
from ltspice_mcp.lib.experiment_types import Completeness, ExperimentJob, SourceRecord
from ltspice_mcp.lib.sheet import UNRESOLVED_REMEDY, UnresolvedSymbol, searched_phrase
from ltspice_mcp.lib.sheet_findings import AT_UNKNOWN_PINS, open_pins
from ltspice_mcp.lib.sheet_findings import (
    findings as rules_of,
)
from ltspice_mcp.lib.store import Store
from ltspice_mcp.lib.symbol_library import SymbolLibrary
from ltspice_mcp.state import SessionState
from tests._fake_netlister import install_fixed_exporter
from tests._schematic_fixtures import SUITE_LIBRARY_DIR
from tests.conftest import LIVENESS_S, SyncApi, dispatched, fake_simulator

_INPUTS = Path(__file__).parent / "fixtures" / "ltspice_recorded" / "inputs"
_RES = _INPUTS / "export" / "res.asy"
_A3 = _INPUTS / "export" / "a3.asy"

_NONE_CONFIGURED = "under [schematic] symbol_paths (no folder of it exists)"
_NO_STOCK = "under LTspice's symbol library (none found)"


def _state(config: ServerConfig, **available: Any) -> SessionState:
    """A session with no symbol library: only a sheet's own folder is searched."""
    return SessionState.create(dataclasses.replace(config, symbol_paths=[]), available=available)


def _sheet(folder: Path, name: str, *records: str) -> Path:
    """``name``.asc in ``folder`` holding ``records``, with res.asy and a3.asy beside it."""
    for symbol in (_RES, _A3):
        shutil.copy(symbol, folder / symbol.name)
    sheet = folder / f"{name}.asc"
    sheet.write_text("Version 4\nSHEET 1 880 680\n" + "\n".join(records) + "\n", encoding="utf-8")
    return sheet


def _part(symbol: str, x: int, y: int, reference: str, *attributes: str) -> str:
    return "\n".join(
        [f"SYMBOL {symbol} {x} {y} R0", f"SYMATTR InstName {reference}"]
        + [f"SYMATTR {attribute}" for attribute in attributes]
    )


def _wire(x1: int, y1: int, x2: int, y2: int) -> str:
    return f"WIRE {x1} {y1} {x2} {y2}"


def _flag(x: int, y: int, name: str) -> str:
    return f"FLAG {x} {y} {name}"


# One missing part, X1, with two wires and a label where its pins may be, and
# loose ends far from it. R1 is grounded and wired to (160,160); R2's pin 2 is
# wired to (224,160) and its pin 1 is open; R3 is placed on nothing; the
# wire at the bottom meets nothing at either end.
_MISSING_ONE = (
    _part("mychip", 192, 160, "X1"),
    _part("res", 96, 112, "R1"),
    _part("res", 320, 96, "R2"),
    _part("res", 784, 400, "R3"),
    _wire(96, 160, 160, 160),
    _wire(224, 160, 320, 160),
    _wire(320, 160, 320, 144),
    _wire(640, 640, 800, 640),
    _flag(96, 64, "0"),
    _flag(192, 128, "out"),
)


def _by_rule(findings: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    rules = [finding["rule_id"] for finding in findings]
    assert len(rules) == len(set(rules)), rules
    return {finding["rule_id"]: finding for finding in findings}


async def _verify(state: SessionState, sheet: Path, checks: list[str]) -> list[dict[str, Any]]:
    """The tool call's reply and the Python API's, for one check of ``sheet``."""
    tool = await dispatched(state, "verify_circuit", path=str(sheet), checks=checks)
    api = await asyncio.to_thread(SyncApi(state).verify_circuit, path=str(sheet), checks=checks)
    return [tool, api]


def _folder(finding: dict[str, Any], sheet: Path) -> str:
    """The one folder an ``unresolved_symbol`` finding says was searched, as
    the reply spells it, checked to be the sheet's own."""
    (searched,) = finding["evidence"]["searched"]
    assert _same(searched, sheet.parent)
    return searched


def _same(said: str, path: Path) -> bool:
    """Whether a path a reply spells names ``path``."""
    return Path(said).resolve() == path.resolve()


def _not_found(symbol: str, parts: str, folder: str, tail: str) -> str:
    return (
        f"Symbol '{symbol}' of {parts} was not found: searched beside the sheet in {folder}, "
        f"{_NONE_CONFIGURED} and {_NO_STOCK}. {tail}"
    )


# ---------------------------------------------------------------------------
# verify_circuit
# ---------------------------------------------------------------------------


async def test_a_part_with_no_symbol_gets_one_finding_and_the_loose_ends_beside_it_fold(
    config: ServerConfig, work_dir: Path
):
    """X1's symbol is not found. The finding names the part, its place and
    the folder searched; the wire ends, the pins and the label that may be on
    X1's pins are each one finding, with every place, and the label's makes no
    claim about the netlist. The scene's own line about the symbol is not
    sent beside the finding."""
    state = _state(config)
    sheet = _sheet(work_dir, "missing_one", *_MISSING_ONE)
    for reply in await _verify(state, sheet, ["symbols", "layout", "quality"]):
        found = _by_rule(reply["findings"])
        assert list(found) == [
            "unresolved_symbol",
            "floating_pin",
            "dangling_wire_end",
            "dangling_label",
        ]
        unresolved = found["unresolved_symbol"]
        folder = _folder(unresolved, sheet)
        assert unresolved["subject"] == "mychip"
        assert (unresolved["at"]["x"], unresolved["at"]["y"]) == (192, 160)
        assert unresolved["evidence"]["detail"] == _not_found(
            "mychip",
            "X1 at (192,160)",
            folder,
            "X1 has no known pins, so what they join is not checked.",
        )
        assert unresolved["evidence"]["refs"] == ["X1"]
        assert unresolved["evidence"]["coords"] == [[192, 160]]
        assert "instances" not in unresolved["evidence"]

        clause = "X1 has no usable symbol, so its pins are not known and"
        pins = found["floating_pin"]["evidence"]
        assert pins["detail"] == (
            "3 pins have nothing else on their nets: R2.1 at (320,48), R3.1 at (784,352), "
            f"R3.2 at (784,448). {clause} any of these nets may reach one of them."
        )
        assert pins["pins"] == ["R2.1", "R3.1", "R3.2"]
        assert pins["coords"] == [[320, 48], [784, 352], [784, 448]]
        assert (pins["count"], pins["unknown_pins"]) == (3, ["X1"])

        ends = found["dangling_wire_end"]["evidence"]
        assert ends["detail"] == (
            "4 wire ends meet no pin, net label or other wire: (160,160), (224,160), "
            f"(640,640), (800,640). {clause} any of these may be on one of them."
        )
        assert ends["coords"] == [[160, 160], [224, 160], [640, 640], [800, 640]]
        assert ends["count"] == 4

        label = found["dangling_label"]["evidence"]
        assert label["detail"] == (
            "1 net label is on no wire and no pin: 'out' at (192,128). "
            f"{clause} this label may be on one of them."
        )
        assert label["labels"] == ["out"]
        assert "netlist" not in label["detail"]

        assert reply["rules_run"]["dangling_wire_end"] == 1
        assert not [line for line in reply.get("observations", []) if "mychip" in line]


async def test_two_unusable_symbols_are_two_findings_with_every_part_and_place(
    config: ServerConfig, work_dir: Path
):
    """chipa is placed three times and chipb once, each with a wire that
    meets nothing at either end: one finding per symbol, naming every part
    with its place, and one finding of the eight loose ends."""
    state = _state(config)
    sheet = _sheet(work_dir, "missing_two_symbols", *_TWO_SYMBOLS)
    for reply in await _verify(state, sheet, ["symbols", "layout"]):
        chipa, chipb, ends = reply["findings"]
        folder = _folder(chipa, sheet)
        assert chipa["evidence"]["detail"] == _not_found(
            "chipa",
            "U1 at (128,0), U2 at (328,0) and U3 at (528,0)",
            folder,
            "U1, U2 and U3 have no known pins, so what they join is not checked.",
        )
        assert chipa["evidence"]["refs"] == ["U1", "U2", "U3"]
        assert chipa["evidence"]["coords"] == [[128, 0], [328, 0], [528, 0]]
        assert chipb["evidence"]["detail"] == _not_found(
            "chipb", "U4 at (128,200)", folder, _U4_TAIL
        )
        assert ends["rule_id"] == "dangling_wire_end"
        assert ends["evidence"]["count"] == 8
        assert ends["evidence"]["unknown_pins"] == ["U1", "U2", "U3", "U4"]
        assert ends["evidence"]["detail"].endswith(
            "U1, U2, U3 and U4 have no usable symbols, so their pins are not known and "
            "any of these may be on one of them."
        )


_TWO_SYMBOLS = (
    _part("chipa", 128, 0, "U1"),
    _part("chipa", 328, 0, "U2"),
    _part("chipa", 528, 0, "U3"),
    _part("chipb", 128, 200, "U4"),
    _wire(160, 0, 224, 0),
    _wire(360, 0, 424, 0),
    _wire(560, 0, 624, 0),
    _wire(160, 200, 224, 200),
)
_U4_TAIL = "U4 has no known pins, so what they join is not checked."


async def test_a_crossing_where_a_part_with_unknown_pins_sits_says_a_pin_may_join_it(
    config: ServerConfig, work_dir: Path
):
    state = _state(config)
    sheet = _sheet(
        work_dir,
        "missing_on_crossing",
        _part("mychip", 160, 160, "X1"),
        _wire(96, 160, 224, 160),
        _wire(160, 96, 160, 224),
    )
    for reply in await _verify(state, sheet, ["layout"]):
        found = _by_rule(reply["findings"])
        assert found["unjoined_crossing"]["evidence"]["detail"] == (
            "Wires cross without joining at 1 point: (160,160). X1 has no usable symbol, "
            "so its pins are not known; one of them on a crossing would join the wires there."
        )
        assert found["dangling_wire_end"]["evidence"]["coords"] == [
            [96, 160],
            [224, 160],
            [160, 96],
            [160, 224],
        ]


async def test_a_hundred_loose_ends_beside_twenty_unknown_parts_are_sent_whole(
    config: ServerConfig, work_dir: Path
):
    """Twenty parts of one missing symbol, each with five wires that end in
    the air, the other end of each on a bus: the reply is not cut and holds
    all hundred places, in one finding."""
    records: list[str] = []
    for index in range(20):
        x = index * 400
        records.append(_part("chip", x + 64, -96, f"U{index + 1}"))
        records.append(_wire(x, 64, x + 128, 64))
        records.extend(_wire(x + 32 * k, 0, x + 32 * k, 64) for k in range(5))
    state = _state(config)
    sheet = _sheet(work_dir, "hundred", *records)
    for reply in await _verify(state, sheet, ["symbols", "layout", "quality"]):
        assert "cut" not in reply
        found = _by_rule(reply["findings"])
        ends = found["dangling_wire_end"]["evidence"]
        assert ends["count"] == 100
        assert sorted(map(tuple, ends["coords"])) == sorted(
            (index * 400 + 32 * k, 0) for index in range(20) for k in range(5)
        )
        assert ends["detail"].endswith(
            "U1, U2, U3, U4, U5 and 15 more parts have no usable symbols, so their pins "
            "are not known and any of these may be on one of them."
        )
        assert found["unresolved_symbol"]["evidence"]["detail"].endswith(
            "and 15 more parts was not found: searched beside the sheet in "
            f"{_folder(found['unresolved_symbol'], sheet)}, {_NONE_CONFIGURED} and "
            f"{_NO_STOCK}. These 20 parts have no known pins, so what they join is not checked."
        )


@pytest.mark.parametrize(
    ("count", "named", "who"),
    [
        (
            5,
            "U1 at (0,0), U2 at (0,0), U3 at (0,0), U4 at (0,0) and U5 at (0,0)",
            "U1, U2, U3, U4 and U5 have",
        ),
        (
            6,
            "U1 at (0,0), U2 at (0,0), U3 at (0,0), U4 at (0,0), U5 at (0,0) and U6 at (0,0)",
            "U1, U2, U3, U4, U5 and U6 have",
        ),
        (
            7,
            "U1 at (0,0), U2 at (0,0), U3 at (0,0), U4 at (0,0), U5 at (0,0) and 2 more parts",
            "These 7 parts have",
        ),
    ],
)
def test_a_symbols_sentence_names_every_part_or_leaves_out_more_than_one(
    count: int, named: str, who: str
):
    """A sentence names five parts, or six when only one would be left over:
    it never says "1 more parts"."""
    symbol = UnresolvedSymbol.of(
        "chip", None, (), parts=[(f"U{index}", (0, 0)) for index in range(1, count + 1)]
    )
    assert symbol.detail.startswith(f"Symbol 'chip' of {named} was not found")
    assert symbol.detail.endswith(f"{who} no known pins, so what they join is not checked.")


@pytest.mark.parametrize(("count", "said"), [(10, ""), (11, ""), (12, " and 2 more folders")])
def test_the_folders_searched_are_named_or_more_than_one_counted(count: int, said: str):
    folders = [(Path(f"lib{index}"), "configured") for index in range(count)]
    phrase = searched_phrase(folders)
    assert phrase.endswith(f"(none found){said}")
    assert "1 more" not in phrase
    named = 10 if count > 11 else count
    assert all(str(Path(f"lib{index}")) in phrase for index in range(named))


async def test_a_loose_end_with_every_symbol_usable_is_said_per_place_as_before(
    config: ServerConfig, work_dir: Path
):
    """Guards the fold applied to a sheet with no unusable symbol: the sheet
    of the first case without X1 gets one finding per loose end, in today's
    words."""
    state = _state(config)
    sheet = _sheet(work_dir, "all_found", *_MISSING_ONE[1:])
    for reply in await _verify(state, sheet, ["layout"]):
        ends = [f for f in reply["findings"] if f["rule_id"] == "dangling_wire_end"]
        assert [f["evidence"]["detail"] for f in ends] == [
            f"Wire end at ({x},{y}) meets no pin, net label, or other wire"
            for x, y in ((160, 160), (224, 160), (640, 640), (800, 640))
        ]
        (label,) = [f for f in reply["findings"] if f["rule_id"] == "dangling_label"]
        assert label["evidence"]["detail"] == (
            "Dangling label 'out' at (192,128), which LTspice leaves out of the netlist"
        )


def _bad_symbol(folder: Path) -> Path:
    """bad.asy: res.asy with its first pin line cut short."""
    path = folder / "bad.asy"
    path.write_text(
        _RES.read_text(encoding="utf-8").replace("PIN 0 -48 NONE 0", "PIN 0"),
        encoding="utf-8",
    )
    return path


async def test_a_symbol_found_with_a_pin_line_that_does_not_read_names_its_file(
    config: ServerConfig, work_dir: Path
):
    state = _state(config)
    sheet = _sheet(work_dir, "bad_pin", _part("bad", 64, 64, "X1"), _wire(64, 112, 64, 176))
    bad = _bad_symbol(work_dir)
    for reply in await _verify(state, sheet, ["symbols", "layout"]):
        found = _by_rule(reply["findings"])
        evidence = found["unresolved_symbol"]["evidence"]
        assert "searched" not in evidence
        assert evidence["problem"] == "has a pin line that does not read ('PIN 0')"
        read_from = evidence["detail"].split(", read from ", 1)[1].split(", has ", 1)[0]
        assert _same(read_from, bad)
        assert evidence["detail"] == (
            f"Symbol 'bad' of X1 at (64,64), read from {read_from}, has a pin line that does "
            "not read ('PIN 0'). X1 has no known pins, so what they join is not checked."
        )
        assert found["dangling_wire_end"]["evidence"]["count"] == 2


@pytest.fixture
def case_sensitive(work_dir: Path) -> None:
    probe = work_dir / "Case.probe"
    probe.write_text("", encoding="utf-8")
    try:
        if (work_dir / "case.PROBE").exists():
            pytest.skip(
                "the file system ignores letter case, so two names that differ "
                "only in case cannot both be made"
            )
    finally:
        probe.unlink()


async def test_a_name_that_could_mean_two_files_says_so_and_folds(
    config: ServerConfig, work_dir: Path, case_sensitive: None
):
    library = work_dir / "lib"
    (library / "sub").mkdir(parents=True)
    for name in ("Foo.asy", "fOO.asy"):
        shutil.copy(_RES, library / "sub" / name)
    state = SessionState.create(dataclasses.replace(config, symbol_paths=[library]), available={})
    sheet = _sheet(work_dir, "ambiguous", _part("foo", 16, 16, "R1"), _wire(64, 0, 128, 0))
    problem = (
        "is ambiguous: 2 files differ from it only in letter case (Foo.asy, fOO.asy) and "
        "none is spelled exactly so; rename all but one"
    )
    for reply in await _verify(state, sheet, ["symbols", "layout"]):
        found = _by_rule(reply["findings"])
        evidence = found["unresolved_symbol"]["evidence"]
        assert evidence["detail"] == (
            f"Symbol 'foo' of R1 at (16,16) {problem}. "
            "R1 has no known pins, so what they join is not checked."
        )
        assert evidence["problem"] == problem
        assert found["dangling_wire_end"]["evidence"]["count"] == 2
    refused = await dispatched(
        state, "edit_schematic", path=str(sheet), expected_sha256=_sha(sheet), ops=[_DIRECTIVE]
    )
    assert refused["code"] == "symbol_unresolved"
    assert refused["error"] == (
        "Cannot open ambiguous.asc for editing: 1 of its symbols is not usable. "
        f"Symbol 'foo' of R1 at (16,16) {problem}. {UNRESOLVED_REMEDY}"
    )


async def test_without_the_symbols_check_the_reply_names_the_parts_it_could_not_look_at(
    config: ServerConfig, work_dir: Path
):
    """A layout or quality check reads a sheet with a part whose symbol is
    not found: the reply says which, though no unresolved_symbol finding is
    sent."""
    state = _state(config)
    sheet = _sheet(work_dir, "missing_one", *_MISSING_ONE)
    for checks in (["layout"], ["quality"]):
        for reply in await _verify(state, sheet, checks):
            assert "unresolved_symbol" not in {f["rule_id"] for f in reply.get("findings", [])}
            (line,) = [line for line in reply["observations"] if "mychip" in line]
            assert line.startswith("Symbol 'mychip' of X1 at (192,160) was not found: searched")
            assert line.endswith("X1 has no known pins, so what they join is not checked.")


# ---------------------------------------------------------------------------
# A-devices and pins of an unknown node, folded
# ---------------------------------------------------------------------------

# A1 is an A-device with its three pins on nothing; P1 is a resistor symbol
# whose own Prefix makes it a P element, whose open pin's node no recording
# shows.
_OPEN_PINS = (
    _part("a3", 400, 400, "A1"),
    _part("res", 600, 400, "P1", "Prefix P"),
)


async def test_a_folded_finding_names_its_pins_with_their_parts_and_keeps_what_is_not_known(
    config: ServerConfig, work_dir: Path
):
    """Beside a part with unknown pins, one a_device_open_pins finding names
    each pin as REF.PIN, with the node LTspice writes it as, and one
    floating_pin finding says, of each pin whose node no recording shows,
    that it is not known."""
    state = _state(config)
    sheet = _sheet(work_dir, "open_pins", _part("mychip", 160, 160, "X1"), *_OPEN_PINS)
    unknown = "no recording shows which node LTspice writes for an open pin of a part with element letter P"
    for reply in await _verify(state, sheet, ["layout"]):
        found = _by_rule(reply["findings"])
        devices = found["a_device_open_pins"]["evidence"]
        assert devices["pins"] == ["A1.1", "A1.2", "A1.3"]
        assert devices["nodes"] == [["A1.1", "0"], ["A1.2", "0"], ["A1.3", "0"]]
        assert devices["detail"] == (
            "3 pins of A-devices have nothing on them: A1.1 at (368,400), A1.2 at (368,416), "
            "A1.3 at (432,400); LTspice writes such a pin as node 0. X1 has no usable symbol, "
            "so its pins are not known and any of these may be on one of them."
        )
        floating = found["floating_pin"]["evidence"]
        assert floating["pins"] == ["P1.1", "P1.2"]
        assert floating["not_known"] == [["P1.1", unknown], ["P1.2", unknown]]
        assert floating["detail"] == (
            f"2 pins have nothing else on their nets: P1.1 at (600,352) ({unknown}), "
            f"P1.2 at (600,448) ({unknown}). X1 has no usable symbol, so its pins are not "
            "known and any of these nets may reach one of them."
        )


async def test_an_a_device_finding_with_every_symbol_usable_names_its_pins_as_beside_an_unusable_one(
    config: ServerConfig, work_dir: Path
):
    """One finding per A-device, naming the part, spells its pins as REF.PIN,
    as the finding gathered beside a part with no usable symbol does; and the
    one pin of a floating_pin finding is spelled the same way."""
    state = _state(config)
    sheet = _sheet(work_dir, "open_pins", *_OPEN_PINS)
    for reply in await _verify(state, sheet, ["layout"]):
        found = [f for f in reply["findings"] if f["rule_id"] == "a_device_open_pins"]
        (devices,) = found
        assert devices["subject"] == "A1"
        assert devices["evidence"]["pins"] == ["A1.1", "A1.2", "A1.3"]
        assert devices["evidence"]["node"] == "0"
        floating = [
            f["evidence"]["pin"] for f in reply["findings"] if f["rule_id"] == "floating_pin"
        ]
        assert floating == ["P1.1", "P1.2"]


# ---------------------------------------------------------------------------
# edit_schematic
# ---------------------------------------------------------------------------

_DIRECTIVE = {"op": "add_directive", "instruction": ".param p=1", "x": 0, "y": 600}


def _texts(reply: Any) -> list[str]:
    """Every string a reply holds, at any depth."""
    if isinstance(reply, dict):
        return [text for value in reply.values() for text in _texts(value)]
    if isinstance(reply, list):
        return [text for value in reply for text in _texts(value)]
    return [reply] if isinstance(reply, str) else []


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def test_the_editor_refuses_a_sheet_naming_every_unusable_symbol_and_the_folders_searched(
    config: ServerConfig, work_dir: Path
):
    state = _state(config)
    sheet = _sheet(work_dir, "missing_two_symbols", *_TWO_SYMBOLS)
    folder = str(sheet.parent)
    expected = (
        "Cannot open missing_two_symbols.asc for editing: 2 of its symbols are not usable. "
        "Symbol 'chipa' of U1 at (128,0), U2 at (328,0) and U3 at (528,0) was not found: "
        f"searched beside the sheet in <folder>, {_NONE_CONFIGURED} and {_NO_STOCK}. "
        "Symbol 'chipb' of U4 at (128,200) was not found in the same folders. "
        f"{UNRESOLVED_REMEDY}"
    )
    arguments = {"path": str(sheet), "expected_sha256": _sha(sheet), "ops": [_DIRECTIVE]}
    tool = await dispatched(state, "edit_schematic", **arguments)
    assert tool["code"] == "symbol_unresolved"
    said = tool["error"]
    folder = said.split("beside the sheet in ", 1)[1].split(", under", 1)[0]
    assert _same(folder, sheet.parent)
    assert said == expected.replace("<folder>", folder)
    with pytest.raises(ApiCallError) as api:
        await asyncio.to_thread(SyncApi(state).edit_schematic, **arguments)
    assert str(api.value) == said
    assert api.value.code == "symbol_unresolved"
    assert isinstance(api.value.__cause__, SymbolResolutionError)


async def test_the_editor_refuses_a_sheet_whose_symbol_file_does_not_read_naming_file_and_problem(
    config: ServerConfig, work_dir: Path
):
    """A symbol file found and unusable is refused as a symbol not found is,
    naming the file and what is wrong with it, not "not found"."""
    state = _state(config)
    sheet = _sheet(
        work_dir,
        "bad_pin",
        _part("bad", 64, 64, "X1"),
        _wire(64, 112, 64, 176),
        _wire(256, 112, 256, 176),
    )
    bad = _bad_symbol(work_dir)
    arguments = {"path": str(sheet), "expected_sha256": _sha(sheet), "ops": [_DIRECTIVE]}
    tool = await dispatched(state, "edit_schematic", **arguments)
    assert tool["code"] == "symbol_unresolved"
    said = tool["error"]
    assert said.startswith(
        "Cannot open bad_pin.asc for editing: 1 of its symbols is not usable. "
        "Symbol 'bad' of X1 at (64,64), read from "
    )
    read_from = said.split("read from ", 1)[1].split(", has a pin line", 1)[0]
    assert _same(read_from, bad)
    assert said.endswith(", has a pin line that does not read ('PIN 0'). " + UNRESOLVED_REMEDY)
    assert "not found" not in said
    with pytest.raises(ApiCallError) as api:
        await asyncio.to_thread(SyncApi(state).edit_schematic, **arguments)
    assert str(api.value) == said
    assert api.value.code == "symbol_unresolved"
    assert isinstance(api.value.__cause__, SymbolResolutionError)


def test_a_folded_finding_whose_places_change_is_another_finding(work_dir: Path):
    """A folded finding's places are part of what it is: wiring one loose end
    to another changes them, so the finding after is not the one before, and
    an edit reports it as the batch's, whole, with the places left. The
    sheet's own finding before keeps its identity when nothing changes."""
    resolver = SymbolLibrary([], []).for_sheet(work_dir / "bad_pin.asc")
    records = (
        _part("bad", 64, 64, "X1"),
        _wire(64, 112, 64, 176),
        _wire(256, 112, 256, 176),
    )
    sheet = _sheet(work_dir, "bad_pin", *records)
    _bad_symbol(work_dir)
    before = sheet.read_text(encoding="utf-8")
    after = before + _wire(64, 176, 256, 176) + "\n"

    def folded(text: str) -> Any:
        found = circuit_checks.sheet_findings_of(text, sheet, resolver).findings
        (one,) = [finding for finding in found if finding.rule == "dangling_wire_end"]
        return one

    earlier, again, later = folded(before), folded(before), folded(after)
    assert earlier.identity == again.identity
    assert earlier.points == ((64, 112), (64, 176), (256, 112), (256, 176))
    assert later.points == ((64, 112), (256, 112))
    assert later.identity != earlier.identity
    assert later.detail == (
        "2 wire ends meet no pin, net label or other wire: (64,112), (256,112). X1 has no "
        "usable symbol, so its pins are not known and any of these may be on one of them."
    )


async def test_an_unknown_symbol_in_an_op_is_refused_with_the_folders_searched_or_its_problem(
    config: ServerConfig, work_dir: Path
):
    """add_component and replace_component say "not found" only for a name
    no file is found for; for a file found and unusable they name the file
    and its problem. Each ends with the remedy."""
    state = _state(config)
    sheet = _sheet(work_dir, "plain", _part("res", 64, 64, "R1"))
    bad = _bad_symbol(work_dir)
    ops = {
        "add_component": {"op": "add_component", "reference": "R9", "x": 400, "y": 400},
        "replace_component": {"op": "replace_component", "reference": "R1"},
    }
    for name, op in ops.items():
        for symbol in ("nosuch", "bad"):
            reply = await dispatched(
                state,
                "edit_schematic",
                path=str(sheet),
                expected_sha256=_sha(sheet),
                ops=[{**op, "symbol": symbol}],
            )
            message = json.dumps(reply)
            refusals = [text for text in _texts(reply) if f"Symbol '{symbol}'" in text]
            refusal = refusals[0]
            if symbol == "nosuch":
                folder = refusal.split("beside the sheet in ", 1)[1].split(", under", 1)[0]
                assert _same(folder, sheet.parent)
                said = (
                    f"Symbol 'nosuch' was not found: searched beside the sheet in {folder}, "
                    f"{_NONE_CONFIGURED} and {_NO_STOCK}. {UNRESOLVED_REMEDY}"
                )
            else:
                read_from = refusal.split("read from ", 1)[1].split(", has a pin line", 1)[0]
                assert _same(read_from, bad)
                said = (
                    f"Symbol 'bad', read from {read_from}, has a pin line that does not read "
                    f"('PIN 0'). {UNRESOLVED_REMEDY}"
                )
            assert all(said in text for text in refusals), (name, symbol, refusals)
            assert "not found" not in message or symbol == "nosuch", (name, message)


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


async def test_the_components_of_a_sheet_list_each_unusable_symbol_once(
    config: ServerConfig, work_dir: Path
):
    state = _state(config)
    sheet = _sheet(work_dir, "missing_two_symbols", *_TWO_SYMBOLS)
    query = {"kind": "components", "path": str(sheet)}
    verified = await dispatched(state, "verify_circuit", path=str(sheet), checks=["symbols"])
    details = [finding["evidence"]["detail"] for finding in verified["findings"]]
    tool = (await dispatched(state, "inspect", queries=[query]))["results"][0]["data"]
    api = (await asyncio.to_thread(SyncApi(state).inspect, queries=[query]))["results"][0]["data"]
    for data in (tool, api):
        assert data["unresolved_symbols"] == [
            {"symbol": "chipa", "parts": ["U1", "U2", "U3"], "detail": details[0]},
            {"symbol": "chipb", "parts": ["U4"], "detail": details[1]},
        ]
        assert "hint" not in data or "symbol_paths" not in data["hint"]


# ---------------------------------------------------------------------------
# A run
# ---------------------------------------------------------------------------

_TWO_SYMBOLS_EXPORT = (
    "* missing_two_symbols\nV1 a 0 1\nXU1 a 0 chipa\nXU2 a 0 chipa\nXU3 a 0 chipa\n"
    "XU4 a 0 chipb\n.subckt chipa 1 2\nR1 1 2 1k\n.ends chipa\n"
    ".subckt chipb 1 2\nR1 1 2 1k\n.ends chipb\n.op\n.end\n"
)


def _run_state(config: ServerConfig, monkeypatch: pytest.MonkeyPatch, export: str) -> SessionState:
    fake_simulator(monkeypatch)
    state = SessionState.create(
        dataclasses.replace(config, simulator="ngspice", symbol_paths=[]),
        available={"ngspice": NGspiceSimulator},
    )
    install_fixed_exporter(state, export)
    return state


async def _runs(state: SessionState, sheet: Path, request_id: str) -> list[dict[str, Any]]:
    """The tool call's receipt and the Python API's, for one run of ``sheet``."""
    circuits = [{"path": str(sheet), "id": sheet.stem}]
    execution = {"wait_s": LIVENESS_S}
    tool = await dispatched(
        state, "run_experiments", request_id=request_id, circuits=circuits, execution=execution
    )
    api = await asyncio.to_thread(
        lambda: SyncApi(state).run_experiments(
            request_id=request_id, circuits=circuits, execution=execution
        )
    )
    return [tool, api]


def _remedy_said(hint: str) -> int:
    return hint.count(f"unresolved_symbol: {UNRESOLVED_REMEDY}")


async def test_a_run_states_each_unusable_symbol_once_and_says_its_remedy_in_the_hint(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    state = _run_state(config, monkeypatch, _TWO_SYMBOLS_EXPORT)
    sheet = _sheet(work_dir, "missing_two_symbols", *_TWO_SYMBOLS)
    # Checked in a session of its own, so the run's hint is the first to say the remedy.
    verified = await dispatched(
        _state(config), "verify_circuit", path=str(sheet), checks=["symbols"]
    )
    details = [finding["evidence"]["detail"] for finding in verified["findings"]]
    tool, api = await _runs(state, sheet, "two-symbols")
    for receipt in (tool, api):
        (row,) = [
            row
            for row in receipt["circuit_checks"]["not_checked"]
            if row["reason"] == "symbol_not_found"
        ]
        assert row == {
            "circuit": "missing_two_symbols",
            "check": "sheet_rules",
            "reason": "symbol_not_found",
            "detail": f"{details[0]} {details[1]} LTspice found it, since the export ran.",
            "symbols": [
                {"symbol": "chipa", "parts": ["U1", "U2", "U3"]},
                {"symbol": "chipb", "parts": ["U4"]},
            ],
        }
        (ends,) = [
            finding
            for finding in receipt["circuit_checks"]["findings"]
            if finding["rule_id"] == "dangling_wire_end"
        ]
        assert ends["evidence"]["count"] == 8
    assert _remedy_said(api["hint"]) == 1
    assert _remedy_said(tool["hint"]) == 1


async def test_a_run_leaves_out_a_dangling_node_whose_pin_a_folded_finding_names(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """R1's pin 1 is on nothing and X1's symbol is not found: the export's
    node of that pin, on one terminal, is the fact the folded floating_pin
    finding states, so no dangling_node repeats it. The row of the missing
    symbol says LTspice found it."""
    export = "* folded_open\nV1 in 0 1\nXX1 in 0 mychip\nR1 N001 0 1k\n" + (
        ".subckt mychip 1 2\nR1 1 2 1k\n.ends mychip\n.op\n.end\n"
    )
    state = _run_state(config, monkeypatch, export)
    sheet = _sheet(
        work_dir,
        "folded_open",
        _part("mychip", 400, 400, "X1"),
        _part("res", 96, 112, "R1"),
        _flag(96, 160, "0"),
    )
    for receipt in await _runs(state, sheet, "folded-open"):
        rules = {finding["rule_id"]: finding for finding in receipt["circuit_checks"]["findings"]}
        assert rules["floating_pin"]["evidence"]["pins"] == ["R1.1"]
        assert "dangling_node" not in rules
        (row,) = receipt["circuit_checks"]["not_checked"]
        assert row["detail"].endswith(
            "X1 has no known pins, so what they join is not checked. "
            "LTspice found it, since the export ran."
        )


async def test_a_record_written_before_keeps_its_row_remedy_and_its_hint_says_the_remedy_too(
    config: ServerConfig, work_dir: Path
):
    """A job stored before the row lost its remedy is sent as stored: the
    row keeps its own remedy, and the reply's hint says the rule's remedy
    beside it, so the reply holds two remedies."""
    stored_row = {
        "check": "sheet_rules",
        "reason": "symbol_not_found",
        "detail": "The session's symbol library has no myres.asy, so the sheet rules read "
        "nothing of the pins of Resr. LTspice found it, since the export ran.",
        "symbols": [{"symbol": "myres", "parts": ["Resr"]}],
        "remedy": "Put myres.asy beside the sheet or in [schematic] symbol_paths "
        '(LTSPICE_MCP_SYMBOL_PATHS); inspect(queries=[{"kind": "capabilities"}]) lists '
        "the folders searched.",
    }
    deck = work_dir / "ldo.cir"
    deck.write_text("* ldo\nR1 a 0 1k\n.op\n.end\n", encoding="utf-8")
    job = ExperimentJob(
        job_id="exp_old",
        request_id="request-old",
        fingerprint="fingerprint",
        canonicalizer_version=1,
        control_token="control-token",
        store_path=Store(work_dir).job_record("exp_old"),
        cases=[],
        sources=[
            SourceRecord(
                circuit="ldo",
                path=deck.resolve(),
                sha256="a" * 64,
                staged_deck=deck,
                simulator="ltspice",
                checks={"version": 1, "findings": [], "not_checked": [stored_row]},
            )
        ],
        simulator="ltspice",
        completeness=Completeness(declared=1, expanded=0),
        status="completed",
        owner_pid=0,
        completed_at=now(),
    )
    experiment_store.save_job(job)
    experiment_store.register_circuits(job, work_dir)
    state = _state(config)
    tool = await dispatched(state, "jobs", action="status", job_id="exp_old")
    api = await asyncio.to_thread(SyncApi(state).jobs, action="status", job_id="exp_old")
    for reply in (tool, api):
        assert reply["circuit_checks"]["not_checked"] == [{"circuit": "ldo", **stored_row}]
        assert _remedy_said(reply["hint"]) == 1
        assert json.dumps(reply["circuit_checks"]).count("symbol_paths") == 1


# ---------------------------------------------------------------------------
# Every sheet of the suite
# ---------------------------------------------------------------------------

#: The sheets of the suite that place a symbol the suite's library cannot use,
#: each by its path under the fixtures folder.
_UNUSABLE = {
    # The symbols of a sheet recorded from a window are beside its input only.
    "ltspice_bridge_recorded/inputs/missing_symbol",
    "ltspice_bridge_recorded/inputs/symbol_defaults",
    "ltspice_bridge_recorded/ltspice26/sheets/labels_on_one_point",
    "ltspice_bridge_recorded/ltspice26/sheets/missing_symbol",
    "ltspice_bridge_recorded/ltspice26/sheets/symbol_defaults",
    "ltspice_bridge_recorded/ltspice26/sheets/wires_and_pins",
    "ltspice_bridge_recorded/ltspice26/sheets/written_by_the_tools",
    "ltspice_recorded/inputs/blocks/nest_top",
    "ltspice_recorded/inputs/connectivity/missing_symbol",
    "ltspice_recorded/inputs/deck/libname/sheet_sub_part",
    "ltspice_recorded/inputs/draw/window_short",
    "ltspice_recorded/inputs/export/adevice_and_grounded_input",
    "ltspice_recorded/inputs/export/adevice_and_open_input",
    "ltspice_recorded/inputs/export/adevice_open_pin_stock_and",
    "ltspice_recorded/inputs/export/boilerplate",
    "ltspice_recorded/inputs/export/open_pin_controlled",
    "ltspice_recorded/inputs/export/open_pin_letters",
    "ltspice_recorded/inputs/save/missing_symbol",
    "ltspice_recorded/inputs/search/in_subfolder",
    "ltspice_recorded/inputs/search/library_folder_bare",
    "ltspice_recorded/inputs/search/library_folder_named",
    "ltspice_recorded/inputs/search/library_folder_wrong",
    "ltspice_recorded/inputs/search_flat/named_folder_absent",
    "ltspice_recorded/ltspice17/save/labels_on_one_point",
    "ltspice_recorded/ltspice26/save/labels_on_one_point",
}


def test_on_every_suite_sheet_a_folded_rule_keeps_every_place_it_finds(
    config: ServerConfig,
):
    """For each sheet of the suite, read with the suite's library: each rule
    that folds gives the places it gives when no part counts as missing, and
    at most one finding on a sheet with an unusable symbol; on a sheet with
    none, every finding is what it is unfolded."""
    library = SymbolLibrary([SUITE_LIBRARY_DIR])
    unusable: set[str] = set()
    fixtures = Path(__file__).parent / "fixtures"
    for sheet in sorted(fixtures.rglob("*.asc")):
        try:
            read = circuit_checks.sheet_findings_of(
                sheet.read_bytes(), sheet, library.for_sheet(sheet)
            )
        except (OSError, ValueError):
            continue
        view = read.view
        unfolded = rules_of(
            dataclasses.replace(
                view,
                parts=tuple(dataclasses.replace(part, missing=False) for part in view.parts),
                unresolved=(),
            )
        )
        missing = any(part.missing for part in view.parts)
        for rule in AT_UNKNOWN_PINS:
            after = [one for one in read.findings if one.rule == rule]
            before = [one for one in unfolded if one.rule == rule]
            assert [p for one in after for p in one.points] == [
                p for one in before for p in one.points
            ], (sheet, rule)
            if missing:
                assert len(after) <= 1, (sheet, rule)
            else:
                assert after == before, (sheet, rule)
        if missing:
            assert view.unresolved, sheet
            unusable.add(sheet.relative_to(fixtures).with_suffix("").as_posix())
    assert unusable == _UNUSABLE


def test_the_open_pins_of_a_folded_finding_are_read_as_those_of_its_unfolded_findings(
    config: ServerConfig, work_dir: Path
):
    """``open_pins`` reads the pins a folded finding names (REF.PIN) as those
    the unfolded findings give, a dot in a reference included."""
    sheet = _sheet(
        work_dir,
        "open_pins",
        _part("mychip", 160, 160, "X1"),
        *_OPEN_PINS,
        _part("res", 800, 400, "R.a"),
    )
    library = SymbolLibrary()
    read = circuit_checks.sheet_findings_of(sheet.read_bytes(), sheet, library.for_sheet(sheet))
    view = read.view
    unfolded = rules_of(
        dataclasses.replace(
            view,
            parts=tuple(dataclasses.replace(part, missing=False) for part in view.parts),
            unresolved=(),
        )
    )
    assert (
        open_pins(read.findings)
        == open_pins(unfolded)
        == {
            "A1.1",
            "A1.2",
            "A1.3",
            "P1.1",
            "P1.2",
            "R.a.1",
            "R.a.2",
        }
    )
