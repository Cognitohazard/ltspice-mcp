"""A page read with the page call is refused where its call would be refused.

The page call reads on from a cursor alone, so it asks the sandbox again for
every file the call that cut the reply read: an ``analyze_results`` answer's
``path`` sources, the circuit a ``jobs(action="list")`` was filtered by, a
``verify_circuit`` comparison's reference, and the libraries an ``inspect``
model query searched. A session whose ``allowed_paths`` leaves one of them
out gets ``path_denied``, as the call sent now would.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import recent
from ltspice_mcp.state import SessionState
from tests.conftest import dispatched, stage_recorded_fixture

pytestmark = pytest.mark.asyncio


def _sandboxed(state: SessionState, allowed: Path) -> SessionState:
    """A session on ``state``'s store whose sandbox holds ``allowed`` only."""
    return SessionState.create(
        dataclasses.replace(state.config, allowed_paths=[allowed]), available={}
    )


async def _page_error(state: SessionState, cursor: str) -> dict[str, Any]:
    (entry,) = (await dispatched(state, "inspect", queries=[{"kind": "page", "cursor": cursor}]))[
        "results"
    ]
    assert entry["ok"] is False, entry
    return entry["error"]


def _folder(state: SessionState, name: str) -> Path:
    folder = state.working_dir / name
    folder.mkdir()
    return folder


async def test_an_analysis_page_of_a_path_source_outside_the_sandbox_is_refused(
    state_no_sim: SessionState,
):
    raw = stage_recorded_fixture(_folder(state_no_sim, "results"), "ltspice_tran_rc")
    first = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(raw), "label": f"dut{index}"} for index in range(60)],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        include={"per_run": True},
    )
    cursor = first["cut"]["/results/v/per_run/items"]["next"]

    error = await _page_error(_sandboxed(state_no_sim, _folder(state_no_sim, "elsewhere")), cursor)

    assert error["code"] == "path_denied", error
    assert str(raw.parent.resolve()) in error["message"] or raw.name in error["message"]


async def test_a_list_page_filtered_by_a_circuit_outside_the_sandbox_is_refused(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """A list filtered by a circuit holds that circuit's one group, and a cut
    keeps at least one entry of each list whole, so no call stores a page of
    one: 300 interrupted jobs make it 3352 tokens against a target of 500,
    and it is still sent whole. The stored answer is therefore made here: an
    unfiltered list cut to one group, its record edited to name the circuit
    in its snapshot as a filtered list's would. The check pinned is the one
    a filtered page would meet if a later change let one be stored."""
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state_no_sim.working_dir / "recent-state"))
    circuits = _folder(state_no_sim, "circuits")
    for index in range(3):
        circuit = circuits / f"c{index}.cir"
        circuit.write_text("* c\nR1 a 0 1k\n.end\n")
        recent.touch(circuit, cap=100)
    first = await dispatched(state_no_sim, "jobs", action="list", limit=1)
    cursor = first["cut"]["/circuits/items"]["next"]
    stored = Path(first["stored_answer"]["path"])

    def filtered_by(circuit: Path) -> None:
        record = json.loads(stored.read_text(encoding="utf-8"))
        record["snapshot"]["circuit"] = str(circuit)
        stored.write_text(json.dumps(record), encoding="utf-8")

    await asyncio.to_thread(filtered_by, circuits / "c1.cir")
    elsewhere = _folder(state_no_sim, "elsewhere")

    error = await _page_error(_sandboxed(state_no_sim, elsewhere), cursor)

    assert error["code"] == "path_denied", error
    # The same page, read in a session whose sandbox holds the circuit, is sent.
    (entry,) = (
        await dispatched(
            _sandboxed(state_no_sim, circuits),
            "inspect",
            queries=[{"kind": "page", "cursor": cursor}],
        )
    )["results"]
    assert entry["ok"] is True, entry


async def test_a_verify_page_whose_compare_reference_is_outside_the_sandbox_is_refused(
    state_no_sim: SessionState,
):
    allowed = _folder(state_no_sim, "allowed")
    cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(400))
    deck = allowed / "ohms.cir"
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    reference = _folder(state_no_sim, "baseline") / "ohms.cir"
    reference.write_bytes(deck.read_bytes())
    first = await dispatched(
        state_no_sim, "verify_circuit", path=str(deck), compare={"reference": str(reference)}
    )
    cursor = first["cut"]["/findings"]["next"]

    error = await _page_error(_sandboxed(state_no_sim, allowed), cursor)

    assert error["code"] == "path_denied", error
    assert "baseline" in error["message"]


async def test_an_inspect_page_of_a_library_outside_the_sandbox_is_refused(
    state_no_sim: SessionState,
):
    library = _folder(state_no_sim, "models") / "many.lib"
    library.write_text(
        "".join(f".model D{index:03d} D(Is=1e-14 Rs={index + 1})\n" for index in range(400))
    )
    first = await dispatched(
        state_no_sim,
        "inspect",
        queries=[{"kind": "model", "mode": "enumerate", "libs": [str(library)]}],
    )
    (entry,) = first["results"]
    cursor = next(held["next"] for held in entry["cut"].values() if held.get("next"))

    error = await _page_error(_sandboxed(state_no_sim, _folder(state_no_sim, "elsewhere")), cursor)

    assert error["code"] == "path_denied", error
