"""A refusal of a name says the file may hold it in another code page only
where a code page can be the cause.

The server reads a sheet, a deck or a results header that is 8-bit text with
bytes above 0x7F as Windows-1252. A name written there in another code page
(cp932) is then spelled otherwise in the reading, so a refusal of a name the
caller gives says so (``encoding.unmatched_name_note``). An ASCII name reads the
same in every code page: its refusal is the one an ASCII file gives, word for
word. Each case runs through every refusal of a name the caller gives, and
through the server's dispatch and the Python API.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import NetlistError, ResultError
from ltspice_mcp.lib.encoding import decode_windows_1252, unmatched_name_note
from ltspice_mcp.state import SessionState
from tests._ltspice_window import digest
from tests._source_scan import PACKAGE, modules
from tests.conftest import LIVENESS_S, FakeSim, SyncApi, dispatched, fake_simulator

#: The sentence a refusal adds where a code page can be the cause, as the
#: specification of this rule words it for each kind of text searched.
CLAUSE = "is read as Windows-1252 text, so a name written in another code page is spelled otherwise here."
DECK_CLAUSE = f"The deck {CLAUSE}"
SHEET_CLAUSE = f"The sheet {CLAUSE}"
HEADER_CLAUSE = f"The results file's header {CLAUSE}"
#: Any form of the sentence.
MARK = "spelled otherwise here"

SHEET = (
    "Version 4\nSHEET 1 880 680\nFLAG 48 -160 {label}\nFLAG 48 -64 0\n"
    "SYMBOL res 48 -112 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\n"
    "TEXT 0 80 Left 2 ;C is 10{micro}F\nTEXT 0 40 Left 2 !.op\n"
)
DECK = "* C is 10{micro}F\nR1 {node} 0 1k\nV1 {node} 0 1\n.op\n.end\n"
#: A deck that names its parts and nodes in Japanese, and the library it includes.
DECK_JA = "* 試験\n.include sub.lib\nX1 a 0 SUB名\nR名 a b 1k\nV1 a 0 1\n.op\n.end\n"
LIBRARY_JA = ".subckt SUB名 p n\nR内 p n 1k\n.ends SUB名\n"


@pytest.fixture
def ltspice_state(config: ServerConfig) -> SessionState:
    """A session whose simulator is a stand-in LTspice, the family a run names."""
    return SessionState.create(config, available={"ltspice": FakeSim})


#: Any failure code (a refusal whose code this rule does not choose).
ANY_CODE = "*"

HOW = pytest.mark.parametrize("how", ["dispatch", "api"])


def write(path: Path, text: str, codec: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(codec))
    return path


async def via_api(state: SessionState, method: str, *args: Any, **arguments: Any) -> Any:
    api = SyncApi(state)
    return await asyncio.to_thread(lambda: getattr(api, method)(*args, **arguments))


async def refused_edit(state: SessionState, how: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The reply of an edit_schematic transaction whose op fails: the tool
    call's, or the payload of the refusal the Python API raises."""
    if how == "dispatch":
        return await dispatched(state, "edit_schematic", **arguments)
    with pytest.raises(ApiCallError) as raised:
        await via_api(state, "edit_schematic", **arguments)
    assert raised.value.code == "op_failed"
    return raised.value.payload


async def query_error(state: SessionState, how: str, query: dict[str, Any]) -> str:
    """The message of the refusal of one inspect query."""
    if how == "dispatch":
        data = await dispatched(state, "inspect", queries=[query])
    else:
        data = await via_api(state, "inspect", queries=[query])
    (result,) = data["results"]
    assert "error" in result, result
    return result["error"]["message"]


async def variation_error(
    state: SessionState,
    how: str,
    deck: Path,
    target: str,
    variation: dict[str, Any] | None = None,
    code: str = "ambiguous_target",
) -> str:
    """The message of the refusal of ``variation`` (an assign of ``target``)."""
    arguments: dict[str, Any] = {
        "circuits": [{"path": str(deck), "id": "amp"}],
        "variations": [variation or {"kind": "assign", "assign": {target: ["2k"]}}],
        # A family the server models nested targeting for.
        "execution": {"simulator": "ltspice", "wait_s": LIVENESS_S},
    }
    if how == "dispatch":
        data = await dispatched(state, "run_experiments", **arguments)
    else:
        data = await via_api(state, "run_experiments", wait=False, **arguments)
    (failure,) = data["failures"]
    assert code == ANY_CODE or failure["code"] == code, failure
    return failure["message"]


# --------------------------------------------------------------------------
# An ASCII name: the refusal an ASCII file gives, on every refusal
# --------------------------------------------------------------------------


@HOW
@pytest.mark.parametrize("kind", ["sheet", "deck"])
async def test_an_ascii_net_name_is_refused_on_a_cp1252_file_as_on_an_ascii_one(
    asc_state: SessionState, work_dir: Path, how: str, kind: str
):
    """A cp1252 file whose only byte above 0x7F is a micro sign in a comment."""
    if kind == "sheet":
        name, text = "s.asc", SHEET.replace("{label}", "OUT")
    else:
        name, text = "s.cir", DECK.replace("{node}", "OUT")
    eight_bit = write(work_dir / "cp1252" / name, text.replace("{micro}", "µ"), "cp1252")
    ascii_ = write(work_dir / "ascii" / name, text.replace("{micro}", "u"), "ascii")
    query = {"kind": "net", "at": "VOUT"}
    refused = await query_error(asc_state, how, {**query, "path": str(eight_bit)})
    expected = await query_error(asc_state, how, {**query, "path": str(ascii_)})
    assert refused == expected
    route = "add_net_label" if kind == "sheet" else "Did you mean 'OUT'?"
    assert route in refused


@HOW
async def test_an_ascii_variation_target_is_refused_on_a_cp1252_deck_as_on_an_ascii_one(
    ltspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str
):
    fake_simulator(monkeypatch)
    text = DECK.replace("{node}", "OUT")
    eight_bit = write(work_dir / "cp1252" / "s.cir", text.replace("{micro}", "µ"), "cp1252")
    ascii_ = write(work_dir / "ascii" / "s.cir", text.replace("{micro}", "u"), "ascii")
    refused = await variation_error(ltspice_state, how, eight_bit, "RX")
    assert refused == (await variation_error(ltspice_state, how, ascii_, "RX"))
    assert MARK not in refused


@pytest.mark.parametrize("simulator", ["ngspice", "ltspice"])
async def test_an_ascii_instance_is_refused_on_a_cp1252_deck_without_the_clause(
    state_no_sim: SessionState, work_dir: Path, simulator: str
):
    deck = write(
        work_dir / "s.cir", DECK.replace("{node}", "OUT").replace("{micro}", "µ"), "cp1252"
    )
    refused = await query_error(
        state_no_sim,
        "dispatch",
        {"kind": "hierarchy", "path": str(deck), "simulator": simulator, "instance": ["RX"]},
    )
    assert refused == "instance segments not found: ['RX']"


# --------------------------------------------------------------------------
# A name outside ASCII on a file read as 8-bit: every refusal adds the clause
# --------------------------------------------------------------------------


@HOW
async def test_a_sheet_label_in_another_code_page_keeps_its_route_and_adds_the_clause(
    asc_state: SessionState, work_dir: Path, how: str
):
    sheet = write(
        work_dir / "s.asc", SHEET.replace("{label}", "出力").replace("{micro}", "u"), "cp932"
    )
    refused = await query_error(asc_state, how, {"kind": "net", "path": str(sheet), "at": "出力"})
    as_read = decode_windows_1252("出力".encode("cp932"))
    assert refused == (
        f"Net label '出力' not found in schematic. Its labels are {as_read}, 0. Add it with "
        "the add_net_label op of edit_schematic first, or trace a component pin / "
        f"coordinate. {SHEET_CLAUSE}"
    )


@HOW
async def test_a_deck_node_in_another_code_page_keeps_its_nodes_and_adds_the_clause(
    asc_state: SessionState, work_dir: Path, how: str
):
    deck = write(work_dir / "s.cir", DECK_JA, "cp932")
    refused = await query_error(asc_state, how, {"kind": "net", "path": str(deck), "at": "net:名"})
    assert refused.startswith("Node '名' not found in netlist")
    assert "Its nodes are" in refused
    assert refused.endswith(f". {DECK_CLAUSE}"), refused


@HOW
async def test_a_variation_target_in_another_code_page_adds_the_clause(
    ltspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str
):
    fake_simulator(monkeypatch)
    deck = write(work_dir / "s.cir", DECK_JA, "cp932")
    write(work_dir / "sub.lib", LIBRARY_JA, "cp932")
    refused = await variation_error(ltspice_state, how, deck, "R名")
    assert refused.startswith("Circuit 'amp': target 'R名' is neither a declared .param")
    assert refused.endswith(f". The deck and a file the deck includes are {CLAUSE[3:]}"), refused


@HOW
@pytest.mark.parametrize(
    ("variation", "start"),
    [
        pytest.param(
            {"kind": "assign", "assign": {"R名@model": ["RM"]}},
            "Circuit 'amp': model-swap target 'R名@model' matches no model-bearing component",
            id="model-swap",
        ),
    ],
)
async def test_every_variation_target_in_another_code_page_adds_the_clause(
    ltspice_state: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
    variation: dict[str, Any],
    start: str,
):
    fake_simulator(monkeypatch)
    deck = write(work_dir / "s.cir", DECK_JA, "cp932")
    write(work_dir / "sub.lib", LIBRARY_JA, "cp932")
    refused = await variation_error(ltspice_state, how, deck, "", variation, code=ANY_CODE)
    assert refused.startswith(start), refused
    assert refused.endswith(f". The deck and a file the deck includes are {CLAUSE[3:]}"), refused


def test_a_nested_instance_target_in_another_code_page_adds_the_clause(tmp_path: Path):
    """Through the variation expander a run uses, on a deck the call read: no
    family the stand-in simulator gives models nested targeting."""
    from pydantic import TypeAdapter

    from ltspice_mcp.lib.deck_staging import sha256_file
    from ltspice_mcp.lib.encoding import read_circuit_text, recording_eight_bit_reads
    from ltspice_mcp.lib.hierarchy import SemanticProfile
    from ltspice_mcp.lib.variations import (
        CircuitDeck,
        DeckFile,
        Variation,
        expand_variations,
        materialize_variants,
    )

    deck = write(tmp_path / "s.cir", DECK_JA, "cp932")
    library = write(tmp_path / "sub.lib", LIBRARY_JA, "cp932")
    variation = {
        "kind": "assign",
        "instances": [{"instance": ["X1", "R内"], "attribute": "value", "values": ["2k"]}],
    }
    with recording_eight_bit_reads():
        text, _ = read_circuit_text(deck)
        included, _ = read_circuit_text(library, "include")
        circuit = CircuitDeck(
            "amp",
            deck,
            text,
            (DeckFile(library, included, sha256_file(library), codec="cp1252"),),
            codec="cp1252",
            semantic_profile=SemanticProfile("ngspice", "hsa"),
        )
        variations = TypeAdapter(list[Variation]).validate_python([variation])
        with pytest.raises(NetlistError) as raised:
            materialize_variants(circuit, expand_variations([circuit], variations), tmp_path)
    assert str(raised.value) == (
        "instance ['X1', 'R内'] does not resolve exactly once. "
        f"The deck and a file the deck includes are {CLAUSE[3:]}"
    )


@HOW
async def test_a_sheet_component_in_another_code_page_adds_the_clause(
    asc_state: SessionState, work_dir: Path, how: str
):
    sheet = write(
        work_dir / "s.asc",
        SHEET.replace("{label}", "OUT")
        .replace("{micro}", "u")
        .replace("InstName R1", "InstName R名"),
        "cp932",
    )
    refused = await query_error(asc_state, how, {"kind": "net", "path": str(sheet), "at": "R内.1"})
    as_read = decode_windows_1252("R名".encode("cp932"))
    assert refused == f"Component 'R内' not found. Available: {as_read}. {SHEET_CLAUSE}"
    arguments = {
        "path": str(sheet),
        "ops": [{"op": "set_component_value", "reference": "R内", "value": "2k"}],
        "expected_sha256": digest(sheet),
    }
    data = await refused_edit(asc_state, how, arguments)
    assert f"Component 'R内' not found. Available: {as_read}. {SHEET_CLAUSE}" in str(data), data


@HOW
@pytest.mark.parametrize("simulator", ["ngspice", "ltspice"])
async def test_an_instance_in_another_code_page_adds_the_clause(
    state_no_sim: SessionState, work_dir: Path, how: str, simulator: str
):
    """``X1`` is ASCII and ``R内`` is not: one name can be the cause."""
    deck = write(work_dir / "s.cir", DECK_JA, "cp932")
    write(work_dir / "sub.lib", LIBRARY_JA, "cp932")
    query = {"kind": "hierarchy", "path": str(deck), "simulator": simulator}
    refused = await query_error(state_no_sim, how, {**query, "instance": ["X1", "R内"]})
    assert refused == (
        "instance segments not found: ['X1', 'R内']. The deck and a file the deck includes "
        + f"are {CLAUSE[3:]}"
    )


@HOW
@pytest.mark.parametrize(
    ("label", "micro", "codec", "asked", "clause"),
    [
        pytest.param("出力", "u", "cp932", "入力", True, id="cp932-name-outside-ascii"),
        pytest.param("OUT", "µ", "cp1252", "VOUT", False, id="cp1252-ascii-name"),
    ],
)
async def test_an_edit_refuses_a_net_label_with_the_clause_only_for_a_name_outside_ascii(
    asc_state: SessionState,
    work_dir: Path,
    how: str,
    label: str,
    micro: str,
    codec: str,
    asked: str,
    clause: bool,
):
    sheet = write(
        work_dir / "s.asc", SHEET.replace("{label}", label).replace("{micro}", micro), codec
    )
    arguments = {
        "path": str(sheet),
        "ops": [{"op": "remove_net_label", "pin": f"net:{asked}"}],
        "expected_sha256": digest(sheet),
    }
    data = await refused_edit(asc_state, how, arguments)
    assert data["outcome"] == "failed"
    expected = (
        f"Net label '{asked}' not found in schematic. Add it with the add_net_label op of "
        "edit_schematic first." + (f" {SHEET_CLAUSE}" if clause else "")
    )
    assert expected in str(data), data


# --------------------------------------------------------------------------
# Results whose header was read as 8-bit text
# --------------------------------------------------------------------------

_RUNS = Path(__file__).parent / "fixtures" / "ngspice_runs"


def results(work_dir: Path, name: bytes) -> Path:
    """ngspice's DC sweep raw with ``name`` in place of its ``i(v1)`` variable."""
    data = (
        (_RUNS / "dc_current_only.raw").read_bytes().replace(b"\ti(v1)\t", b"\t" + name + b"\t", 1)
    )
    raw = work_dir / "dc.raw"
    raw.write_bytes(data)
    return raw


async def recipe_error(state: SessionState, how: str, raw: Path, signal: str) -> str:
    arguments: dict[str, Any] = {
        "sources": [{"path": str(raw), "label": "run", "dialect": "ngspice"}],
        "recipes": [{"key": "m", "metric": "signal_stats", "signal": signal}],
    }
    if how == "dispatch":
        data = await dispatched(state, "analyze_results", **arguments)
    else:
        data = await via_api(state, "analyze_results", **arguments)
    return str(data)


async def selected_error(state: SessionState, raw: Path, signals: list[str]) -> str:
    with pytest.raises(ApiCallError, match="not found") as raised:
        await via_api(state, "load_raw", raw, dialect="ngspice", signals=signals)
    assert raised.value.code == "result_unreadable"
    assert isinstance(raised.value.__cause__, ResultError)
    return str(raised.value)


@HOW
async def test_a_signal_in_another_code_page_adds_the_clause_on_a_header_read_as_8_bit(
    state_no_sim: SessionState, work_dir: Path, how: str
):
    raw = results(work_dir, "i(v名)".encode("cp932"))
    refused = await recipe_error(state_no_sim, how, raw, "i(v名)")
    assert HEADER_CLAUSE in refused, refused


async def test_signals_kept_by_a_read_in_another_code_page_add_the_clause(
    state_no_sim: SessionState, work_dir: Path
):
    raw = results(work_dir, "i(v名)".encode("cp932"))
    refused = await selected_error(state_no_sim, raw, ["v(1)", "i(v名)"])
    assert refused.endswith(f". {HEADER_CLAUSE}"), refused


async def test_an_ascii_signal_on_a_header_read_as_8_bit_adds_nothing(
    state_no_sim: SessionState, work_dir: Path
):
    raw = results(work_dir, b"i(v\xe41)")
    assert MARK not in await recipe_error(state_no_sim, "dispatch", raw, "i(vx)")
    assert MARK not in await selected_error(state_no_sim, raw, ["i(vx)"])


# --------------------------------------------------------------------------
# A file not read as 8-bit text: no clause
# --------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["utf-8", "utf-16", "ascii"])
async def test_a_name_outside_ascii_is_refused_without_the_clause_where_no_8_bit_reading_was(
    asc_state: SessionState,
    ltspice_state: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    codec: str,
):
    """UTF-8 and UTF-16 spell every name; a pure ASCII file holds no other code page."""
    fake_simulator(monkeypatch)
    plain = codec == "ascii"
    deck = write(
        work_dir / "s.cir",
        DECK.replace("{node}", "OUT").replace("{micro}", "u") if plain else DECK_JA,
        codec,
    )
    if not plain:
        write(work_dir / "sub.lib", LIBRARY_JA, codec)
    sheet = write(
        work_dir / "s.asc",
        SHEET.replace("{label}", "OUT" if plain else "出力").replace("{micro}", "u"),
        "ascii" if plain else codec,
    )
    refusals = [
        await query_error(
            asc_state, "dispatch", {"kind": "net", "path": str(sheet), "at": "入力"}
        ),
        await query_error(asc_state, "dispatch", {"kind": "net", "path": str(deck), "at": "入力"}),
        await variation_error(ltspice_state, "dispatch", deck, "R入"),
    ]
    if not plain:
        refusals.append(
            await query_error(
                asc_state,
                "dispatch",
                {
                    "kind": "hierarchy",
                    "path": str(deck),
                    "simulator": "ltspice",
                    "instance": ["X1", "R入"],
                },
            )
        )
    for refused in refusals:
        assert MARK not in refused


async def test_a_signal_outside_ascii_on_a_header_not_read_as_8_bit_adds_nothing(
    state_no_sim: SessionState, work_dir: Path
):
    raw = results(work_dir, "i(v名)".encode())
    assert MARK not in await recipe_error(state_no_sim, "dispatch", raw, "i(v入)")
    assert MARK not in await selected_error(state_no_sim, raw, ["i(v入)"])


# --------------------------------------------------------------------------
# One place
# --------------------------------------------------------------------------


def test_the_clause_and_its_condition_stand_in_one_place():
    """The sentence is written, and the reads it depends on consulted, only in
    ``encoding.unmatched_name_note``; every refusal asks that function."""
    import ast

    sentence: list[str] = []
    reads: list[str] = []
    for name, tree in modules().items():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and MARK in node.value
            ):
                sentence.append(name)
            if isinstance(node, ast.Name) and node.id == "_EIGHT_BIT_READS":
                reads.append(name)
    assert sentence == ["lib/encoding.py"]
    assert set(reads) == {"lib/encoding.py"}
    source = (PACKAGE / "lib" / "encoding.py").read_text(encoding="utf-8")
    assert source.count(MARK) == 1
    assert unmatched_name_note("VOUT") is None
