"""Every reply that shows the text of a circuit file read as 8-bit text says so.

A sheet or deck with bytes above 0x7F that names no code page is shown as
Windows-1252 reads it. A name written in another code page (here cp932) is
then spelled otherwise in every reply, so each reply that shows the file's
text states the reading, once, in the words of
``encoding.eight_bit_reading_note``; a name that does not match is refused
with the names as read and its own route. Each case runs
through the server's dispatch and through the Python API.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import Api, ApiCallError
from ltspice_mcp.lib.encoding import (
    WHOLE_BYTE_CP1252,
    decode_windows_1252,
    eight_bit_reading_note,
)
from ltspice_mcp.state import SessionState
from tests._fake_netlister import install_fixed_exporter
from tests._ltspice_window import digest
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    fake_simulator,
    needs_controlled_startup,
    patch_stub_bootstrap,
)

SHEET = (
    "Version 4\nSHEET 1 880 680\nFLAG 48 -160 出力\nFLAG 48 -64 0\n"
    "SYMBOL res 48 -112 R0\nSYMATTR InstName R1\nSYMATTR Value 1k\nTEXT 0 40 Left 2 !.op\n"
)
DECK = "* 試験\nR1 出力 0 1k\nV1 出力 0 1\n.op\n.end\n"

#: The label 出力 as Windows-1252 reads its cp932 bytes.
AS_READ = decode_windows_1252("出力".encode("cp932"))


def statement(raw: bytes, part: str) -> str:
    # A sheet's statement is asked for as edit_schematic has always asked for
    # it, so its words stay the ones that tool gave before every reader gave them.
    note = (
        eight_bit_reading_note(raw, WHOLE_BYTE_CP1252)
        if part == "sheet"
        else eight_bit_reading_note(raw, "cp1252", of="deck")
    )
    assert note is not None
    return note


def sheet_file(work_dir: Path, text: str = SHEET, codec: str = "cp932") -> Path:
    path = work_dir / "amp.asc"
    path.write_bytes(text.encode(codec))
    return path


def deck_file(work_dir: Path, text: str = DECK, codec: str = "cp932") -> Path:
    path = work_dir / "amp.cir"
    path.write_bytes(text.encode(codec))
    return path


def mentions(data: dict[str, Any], note: str) -> int:
    """How many times the reply states ``note``."""
    return json.dumps(data, ensure_ascii=False).count(note)


def readings(data: dict[str, Any]) -> list[Any]:
    """The reply's observations that state an 8-bit reading."""
    return [
        one
        for one in data.get("observations", [])
        if "Windows-1252" in (one if isinstance(one, str) else str(one.get("detail")))
    ]


async def via_api(state: SessionState, method: str, **arguments: Any) -> dict[str, Any]:
    api = SyncApi(state)
    return await asyncio.to_thread(lambda: getattr(api, method)(**arguments))


async def inspect(state: SessionState, how: str, query: dict[str, Any]) -> dict[str, Any]:
    if how == "dispatch":
        data = await dispatched(state, "inspect", queries=[query])
    else:
        data = await via_api(state, "inspect", queries=[query])
    return data


def only_result(data: dict[str, Any]) -> dict[str, Any]:
    (result,) = data["results"]
    return result


async def run(state: SessionState, how: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if how == "dispatch":
        return await dispatched(state, "run_experiments", **arguments)
    # The fake simulator finishes a case on the loop that submitted it, which
    # the API's own loop leaves once the call returns: the API takes the
    # receipt without waiting, as its other run cases do.
    return await via_api(state, "run_experiments", wait=False, **arguments)


def stored_answer(reply: dict[str, Any]) -> dict[str, Any]:
    """The complete answer a cut reply stored."""
    stored = Path(reply["stored_answer"]["path"]).read_text(encoding="utf-8")
    return json.loads(stored)["answer"]


HOW = pytest.mark.parametrize("how", ["dispatch", "api"])
PART = pytest.mark.parametrize("part", ["sheet", "deck"])


def circuit(part: str, work_dir: Path) -> Path:
    return sheet_file(work_dir) if part == "sheet" else deck_file(work_dir)


@HOW
@PART
async def test_a_net_traced_on_an_8_bit_file_shows_its_names_as_read_and_says_so(
    asc_state: SessionState, work_dir: Path, how: str, part: str
):
    path = circuit(part, work_dir)
    data = await inspect(asc_state, how, {"kind": "net", "path": str(path), "at": "R1.1"})
    assert AS_READ in json.dumps(only_result(data), ensure_ascii=False)
    note = statement(path.read_bytes(), part)
    assert readings(data) == [
        {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    ]
    assert mentions(data, note) == 1


@HOW
@PART
async def test_a_name_written_in_another_code_page_is_refused_with_the_names_as_read(
    asc_state: SessionState, work_dir: Path, how: str, part: str
):
    path = circuit(part, work_dir)
    data = await inspect(asc_state, how, {"kind": "net", "path": str(path), "at": "出力"})
    error = only_result(data)["error"]
    assert error["code"] == "not_found"
    message = error["message"]
    assert "Windows-1252" in message
    assert AS_READ in message
    # The clause is added to the refusal's own text; the sheet's route stays.
    assert ("add_net_label" in message) == (part == "sheet")
    assert "LTspice shows" not in message
    note = statement(path.read_bytes(), part)
    assert readings(data) == [
        {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    ]


@HOW
@PART
async def test_the_components_of_an_8_bit_file_say_how_it_was_read(
    asc_state: SessionState, work_dir: Path, how: str, part: str
):
    path = circuit(part, work_dir)
    data = await inspect(
        asc_state, how, {"kind": "components", "path": str(path), "detail": "full"}
    )
    if part == "deck":
        assert AS_READ in json.dumps(only_result(data), ensure_ascii=False)
    note = statement(path.read_bytes(), part)
    assert readings(data) == [
        {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    ]


@HOW
@PART
async def test_verify_circuit_on_an_8_bit_file_says_how_it_was_read(
    asc_state: SessionState, work_dir: Path, how: str, part: str
):
    path = circuit(part, work_dir)
    if how == "dispatch":
        data = await dispatched(asc_state, "verify_circuit", path=str(path))
    else:
        data = await via_api(asc_state, "verify_circuit", path=str(path))
    note = statement(path.read_bytes(), part)
    assert readings(data) == [note]


@HOW
async def test_a_run_of_an_8_bit_deck_says_how_it_was_read_beside_its_lint(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str
):
    fake_simulator(monkeypatch)
    path = deck_file(work_dir)
    arguments: dict[str, Any] = {
        "circuits": [{"path": str(path), "id": "amp"}],
        "execution": {"wait_s": LIVENESS_S},
    }
    data = await run(state_with_sim, how, arguments)
    assert AS_READ in json.dumps(data.get("lint"), ensure_ascii=False)
    note = statement(path.read_bytes(), "deck")
    assert readings(data) == [
        {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    ]


@HOW
async def test_a_run_refused_for_an_8_bit_deck_says_how_it_was_read(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str
):
    fake_simulator(monkeypatch)
    path = deck_file(work_dir, "* 試験\nR1 出力 0 1k\n.include nosuch.lib\n.op\n.end\n")
    arguments: dict[str, Any] = {
        "circuits": [{"path": str(path), "id": "amp"}],
        "execution": {"wait_s": LIVENESS_S},
    }
    data = await run(state_with_sim, how, arguments)
    assert data["completeness"]["submitted"] == 0
    note = statement(path.read_bytes(), "deck")
    assert readings(data) == [
        {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    ]


@HOW
async def test_an_edit_refused_on_an_8_bit_sheet_says_how_it_was_read_once(
    asc_state: SessionState, work_dir: Path, how: str
):
    path = sheet_file(work_dir)
    arguments = {
        "path": str(path),
        "ops": [{"op": "set_component_value", "reference": "R9", "value": "2k"}],
        "expected_sha256": digest(path),
    }
    if how == "dispatch":
        data = await dispatched(asc_state, "edit_schematic", **arguments)
    else:
        with pytest.raises(ApiCallError) as refused:
            await via_api(asc_state, "edit_schematic", **arguments)
        assert refused.value.code == "op_failed"
        data = refused.value.payload
    assert data["outcome"] == "failed"
    assert readings(data) == [statement(path.read_bytes(), "sheet")]


@HOW
async def test_edit_schematic_states_its_own_reading_once_and_unchanged(
    asc_state: SessionState, work_dir: Path, how: str
):
    path = sheet_file(work_dir)
    arguments = {
        "path": str(path),
        "ops": [{"op": "set_component_value", "reference": "R1", "value": "2k"}],
        "expected_sha256": digest(path),
    }
    note = statement(path.read_bytes(), "sheet")
    if how == "dispatch":
        data = await dispatched(asc_state, "edit_schematic", **arguments)
    else:
        data = await via_api(asc_state, "edit_schematic", **arguments)
    assert readings(data) == [note]


@HOW
async def test_a_cp1252_sheet_with_a_micro_sign_is_stated_too(
    asc_state: SessionState, work_dir: Path, how: str
):
    path = sheet_file(work_dir, SHEET.replace("1k", "1µ").replace("出力", "out"), "cp1252")
    data = await inspect(asc_state, how, {"kind": "components", "path": str(path)})
    assert readings(data) == [
        {
            "code": "read_as_windows_1252",
            "kind": "provenance",
            "detail": statement(path.read_bytes(), "sheet"),
        }
    ]


@pytest.mark.parametrize(
    ("codec", "label"),
    [("utf-8", "出力"), ("utf-16", "出力"), ("cp1252", "out")],
    ids=["utf-8", "utf-16", "ascii-8-bit"],
)
@PART
@HOW
async def test_a_file_not_read_as_8_bit_text_with_high_bytes_states_nothing(
    asc_state: SessionState, work_dir: Path, codec: str, label: str, part: str, how: str
):
    if part == "sheet":
        path = sheet_file(work_dir, SHEET.replace("出力", label), codec)
    else:
        path = deck_file(work_dir, DECK.replace("出力", label).replace("試験", "test"), codec)
    for query in (
        {"kind": "net", "path": str(path), "at": "R1.1"},
        {"kind": "components", "path": str(path)},
    ):
        assert readings(await inspect(asc_state, how, query)) == []
    if how == "dispatch":
        data = await dispatched(asc_state, "verify_circuit", path=str(path))
    else:
        data = await via_api(asc_state, "verify_circuit", path=str(path))
    assert readings(data) == []


@PART
async def test_a_raw_page_of_an_8_bit_file_says_how_it_was_read(
    asc_state: SessionState, work_dir: Path, part: str
):
    path = circuit(part, work_dir)
    query = {"kind": "net", "path": str(path), "at": "R1.1"}
    data = await via_api(asc_state, "inspect", raw_page=True, queries=[query])
    note = statement(path.read_bytes(), part)
    assert readings(data) == [
        {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    ]
    assert mentions(data, note) == 1


async def test_a_cut_verify_reply_on_an_8_bit_deck_and_its_stored_answer_say_how_it_was_read(
    state_no_sim: SessionState, work_dir: Path
):
    # Enough findings that the reply is cut: the reply and the complete answer
    # it stores each state the reading once.
    cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(400))
    path = deck_file(work_dir, f"* 試験\n{cards}.end\n")
    note = statement(path.read_bytes(), "deck")
    first = await dispatched(state_no_sim, "verify_circuit", path=str(path))
    assert "cut" in first
    assert readings(first) == [note]
    assert readings(stored_answer(first)) == [note]


@HOW
@pytest.mark.parametrize("export_to", ["managed", "sidecar"])
async def test_the_export_of_a_sheet_read_as_8_bit_text_is_stated_as_the_sheet(
    asc_state: SessionState, work_dir: Path, how: str, export_to: str
):
    # The sheet is UTF-8; LTspice XVII exports it in Windows-1252, so the
    # 8-bit text the check reads is the export, which the caller knows only
    # as the sheet.
    path = sheet_file(work_dir, SHEET.replace("1k", "1µ").replace("出力", "out"), "utf-8")
    netlist = "* amp.asc\nR1 out 0 1µ\n.op\n.backanno\n.end\n"
    install_fixed_exporter(asc_state, netlist, encoding="cp1252")
    if how == "dispatch":
        data = await dispatched(
            asc_state, "verify_circuit", path=str(path), export_to=export_to
        )
    else:
        data = await via_api(asc_state, "verify_circuit", path=str(path), export_to=export_to)
    assert readings(data) == [statement(netlist.encode("cp1252"), "sheet")]


@HOW
@pytest.mark.parametrize("export_to", ["managed", "sidecar"])
async def test_the_previous_export_of_a_sheet_read_as_8_bit_text_is_stated_as_the_sheet(
    asc_state: SessionState, work_dir: Path, how: str, export_to: str
):
    # LTspice XVII exported the sheet in Windows-1252 before; it is exported
    # in UTF-8 now. The check compares the two, so it reads the previous
    # export as 8-bit text, which the caller knows only as the sheet.
    path = sheet_file(work_dir, SHEET.replace("1k", "1µ").replace("出力", "out"), "utf-8")
    netlist = "* amp.asc\nR1 out 0 1µ\n.op\n.backanno\n.end\n"
    install_fixed_exporter(asc_state, netlist, encoding="cp1252")
    if export_to == "managed":
        await dispatched(asc_state, "verify_circuit", path=str(path), export_to=export_to)
    else:
        path.with_suffix(".net").write_bytes(netlist.encode("cp1252"))
    install_fixed_exporter(asc_state, netlist, encoding="utf-8")
    if how == "dispatch":
        data = await dispatched(
            asc_state, "verify_circuit", path=str(path), export_to=export_to
        )
    else:
        data = await via_api(asc_state, "verify_circuit", path=str(path), export_to=export_to)
    assert readings(data) == [statement(netlist.encode("cp1252"), "sheet")]


async def deliver(state: SessionState, how: str, tool: str, **arguments: Any) -> dict[str, Any]:
    if how == "dispatch":
        return await dispatched(state, tool, **arguments)
    return await via_api(state, tool, **arguments)


def stated_reading(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The reply's observations of an 8-bit reading, whole or by their code."""
    return [
        one
        for one in data.get("observations", [])
        if isinstance(one, dict) and one.get("code") == "read_as_windows_1252"
    ]


@HOW
async def test_every_delivery_of_a_job_of_an_8_bit_deck_states_the_reading(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, how: str
):
    """The reading is the job's, recorded when it was submitted: a status and
    a replay, which send every note in full, state it whole; a wait at the
    tool call, which sends a note already said by its code, states it by its
    code. None of
    them reads the file again, which may have changed since."""
    fake_simulator(monkeypatch)
    path = deck_file(work_dir)
    note = statement(path.read_bytes(), "deck")
    arguments: dict[str, Any] = {
        "circuits": [{"path": str(path), "id": "amp"}],
        "execution": {"wait_s": LIVENESS_S},
        "request_id": "eight-bit-deliveries",
    }
    whole = {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    receipt = await run(state_with_sim, how, arguments)
    assert stated_reading(receipt) == [whole]
    job_id = receipt["job_id"]
    path.write_bytes(b"* now ASCII\nR1 out 0 1k\nV1 out 0 1\n.op\n.end\n")

    status = await deliver(state_with_sim, how, "jobs", action="status", job_id=job_id)
    waited = await deliver(state_with_sim, how, "jobs", action="wait", job_id=job_id, wait_s=0)
    path.write_bytes(DECK.encode("cp932"))
    replay = await run(state_with_sim, how, arguments)

    assert replay["replayed"] is True
    assert stated_reading(status) == [whole]
    assert stated_reading(replay) == [whole]
    if how == "api":
        # The Python API's automatic mode sends every note in full.
        assert stated_reading(waited) == [whole]
    else:
        assert stated_reading(waited) == [
            {"code": "read_as_windows_1252", "kind": "provenance", "said_before": 2}
        ]


_RESUME_PARENT = {
    "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
    "execution": {"recoverable": True, "wait_s": LIVENESS_S},
    "lint": "off",
    "request_id": "eight-bit-recoverable",
}


def _resume_child(parent: dict[str, Any]) -> dict[str, Any]:
    assert parent["status"] == "completed_with_failures", parent
    return {
        "action": "resume",
        "job_id": parent["job_id"],
        "resume_request_id": "eight-bit-retry",
        "retry_failed": True,
        "wait_s": LIVENESS_S,
    }


def _check_resumed_reading(
    note: str, parent: dict[str, Any], child: dict[str, Any], status: dict[str, Any]
) -> None:
    whole = {"code": "read_as_windows_1252", "kind": "provenance", "detail": note}
    assert child["job_id"] != parent["job_id"] and child["status"] == "completed", child
    assert stated_reading(child) == [whole]
    assert stated_reading(status) == [whole]


_NGSPICE = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")


@needs_controlled_startup
@_NGSPICE
async def test_a_resumed_job_of_an_8_bit_deck_states_the_reading_of_its_parent(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A resumed attempt runs the decks its parent staged: its receipt and its
    status state the reading recorded when the parent was submitted, after the
    file itself no longer needs it."""
    from tests.test_resume_surface import _fail_second_case, _state

    _fail_second_case(monkeypatch)
    path = deck_file(work_dir)
    note = statement(path.read_bytes(), "deck")
    state = _state(work_dir)
    circuits = [{"path": str(path), "id": "amp"}]
    parent = await dispatched(state, "run_experiments", circuits=circuits, **_RESUME_PARENT)
    path.write_bytes(b"* now ASCII\nR1 out 0 1k\nV1 out 0 1\n.op\n.end\n")
    child = await dispatched(state, "jobs", **_resume_child(parent))
    status = await dispatched(state, "jobs", action="status", job_id=child["job_id"])
    _check_resumed_reading(note, parent, child, status)


@needs_controlled_startup
@_NGSPICE
def test_a_resumed_job_of_an_8_bit_deck_states_the_reading_of_its_parent_in_python(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same through ``ltspice_mcp.api.Api``, whose own loop runs the job."""
    from tests.test_resume_surface import _fail_second_case, _state

    _fail_second_case(monkeypatch)
    path = deck_file(work_dir)
    note = statement(path.read_bytes(), "deck")
    patch_stub_bootstrap(monkeypatch, _state(work_dir))
    circuits = [{"path": str(path), "id": "amp"}]
    with Api(working_dir=work_dir) as api:
        parent = api.run_experiments(circuits=circuits, **_RESUME_PARENT)
        path.write_bytes(b"* now ASCII\nR1 out 0 1k\nV1 out 0 1\n.op\n.end\n")
        child = api.jobs(**_resume_child(parent))
        status = api.jobs(action="status", job_id=child["job_id"])
    _check_resumed_reading(note, parent, child, status)
