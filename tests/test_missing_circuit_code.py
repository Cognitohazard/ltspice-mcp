"""A circuit file that is not there is ``circuit_not_found`` wherever one is read.

Each argument that names a circuit file to read is sent a netlist and a sheet
that do not exist, through the server's own dispatch and through the Python
API. Each operation reports it where it reports a failure of that argument:
``run_experiments`` in the case's failure row, ``verify_circuit`` and
``edit_schematic`` as a refusal of the argument, ``inspect`` in the query's
entry. None reads it as a fault of the server
(``internal_error``) or as an unreadable file (``read_error``).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.errors import reply_error_code
from ltspice_mcp.state import SessionState
from tests.conftest import LIVENESS_S, SyncApi, dispatch, fake_simulator

MISSING = ["gone.cir", "gone.asc"]


def _deck(work_dir: Path) -> Path:
    deck = work_dir / "rc.cir"
    deck.write_text("V1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n", encoding="utf-8")
    return deck


def _replies(state: SessionState, tool: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
    """The answer at the tool call and in the Python API."""
    result = asyncio.run(dispatch(state, tool, arguments))
    assert not result.is_error, result.structured_content
    assert result.structured_content is not None
    return [result.structured_content, dict(getattr(SyncApi(state), tool)(**arguments))]


def _run_failure(reply: dict[str, Any]) -> tuple[str, str]:
    (failure,) = reply["failures"]
    return failure["code"], failure["message"]


def _entry_failure(reply: dict[str, Any]) -> tuple[str, str]:
    (entry,) = reply["results"]
    assert entry["ok"] is False
    return entry["error"]["code"], entry["error"]["message"]


#: Each argument that names a circuit file to read: the state it needs, the
#: call with the missing file's name in it, how the answer reports it, and the
#: argument the message tells the caller to correct.
WHERE = {
    "run_experiments circuits[].path": (
        "state_with_sim",
        "run_experiments",
        lambda name, _deck: {
            "circuits": [{"path": name, "id": "gone"}],
            "execution": {"wait_s": LIVENESS_S},
        },
        _run_failure,
        "circuits[].path",
    ),
    **{
        f"inspect {query['kind']}": (
            "state_no_sim",
            "inspect",
            lambda name, _deck, query=query: {"queries": [{**query, "path": name}]},
            _entry_failure,
            "queries[].path",
        )
        for query in (
            {"kind": "components"},
            {"kind": "net", "at": "out"},
            {"kind": "hierarchy", "simulator": "ngspice"},
            {"kind": "open_in_ltspice"},
        )
    },
}

#: The kinds of file each place reads: ``hierarchy`` reads a netlist only, and
#: ``open_in_ltspice`` compares a sheet only; each refuses the other kind by
#: its name before looking for the file.
READS = {"inspect hierarchy": ["gone.cir"], "inspect open_in_ltspice": ["gone.asc"]}

#: Each argument whose missing file refuses the call: the tool, the call with
#: the missing file's name in it, and the argument the message names.
REFUSED = {
    "verify_circuit path": ("verify_circuit", lambda name, _deck: {"path": name}, "path"),
    "verify_circuit compare.reference": (
        "verify_circuit",
        lambda name, deck: {
            "path": str(deck),
            "checks": ["compare"],
            "compare": {"reference": name, "mode": "structural_diff"},
        },
        "compare.reference",
    ),
    "edit_schematic compare.reference": (
        "edit_schematic",
        lambda name, deck: {
            "path": str(deck.with_name("new.asc")),
            "base": "blank",
            "ops": [],
            "compare": {"reference": name, "mode": "structural_diff"},
        },
        "compare.reference",
    ),
}


@pytest.mark.parametrize(
    ("where", "name"),
    [
        (where, name)
        for where in [*WHERE, *REFUSED]
        for name in READS.get(where, MISSING)
    ],
)
def test_a_missing_circuit_is_circuit_not_found_wherever_a_circuit_is_read(
    where: str,
    name: str,
    request: pytest.FixtureRequest,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if where in REFUSED:
        tool, call, argument = REFUSED[where]
        state: SessionState = request.getfixturevalue("state_no_sim")
        arguments = call(name, _deck(work_dir))
        result = asyncio.run(dispatch(state, tool, arguments))
        assert result.is_error
        assert result.structured_content is not None
        with pytest.raises(ApiCallError, match=r"^Circuit file not found: ") as raised:
            getattr(SyncApi(state), tool)(**arguments)
        assert raised.value.code == "circuit_not_found"
        for reply in (result.structured_content, raised.value.payload):
            assert reply_error_code(reply) == "circuit_not_found"
            error = reply["error"]
            message = error["message"] if isinstance(error, dict) else error
            assert f"`{argument}`" in message
            if tool == "verify_circuit":
                assert error["stage"] == "read"
        return
    fixture, tool, call, reported, argument = WHERE[where]
    state = request.getfixturevalue(fixture)
    fake_simulator(monkeypatch)
    for index, reply in enumerate(_replies(state, tool, call(name, _deck(work_dir)))):
        code, message = reported(reply)
        assert code == "circuit_not_found", (index, reply)
        assert message.startswith("Circuit file not found: "), index
        assert f"`{argument}`" in message, index
