"""A cut reply of ``analyze_results`` cuts ``source_hashes`` before its other lists.

``source_hashes`` names what the answer was computed from, one entry per run;
the value rows are the answer. A reply too long to send whole holds as few
source entries as it must before it gives up a value row: the list declared
``items-first`` is chosen before the largest list, and searched as any list
is. The Python API's automatic mode returns every entry. The job is the
LTspice XVII recording ``log/meas_grid_tran_failed`` replayed for 30 runs.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import presenter
from ltspice_mcp.state import SessionState
from tests.conftest import LIVENESS_S, SyncApi, dispatched, read_page_entry
from tests.test_job_facts_said_once import _meas_grid_deck, _replay_meas_grid


@pytest.fixture
def config(config: ServerConfig) -> ServerConfig:
    """The recorded log is replayed beside the raw of another recording."""
    return dataclasses.replace(config, check_log_pairing=False)


_MEASUREMENTS = [{"key": "m", "metric": "measurements"}]
_VALUES = "/results/m/values"


async def _job(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, runs: int, **extra: Any
) -> dict[str, Any]:
    _replay_meas_grid(monkeypatch, work_dir)
    deck = _meas_grid_deck(work_dir)
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id=f"hashes-first-{runs}-{sorted(extra)}",
        circuits=[{"path": str(deck), "id": deck.stem}],
        variations=[{"kind": "assign", "assign": {"R1": [f"{k}k" for k in range(1, runs + 1)]}}],
        execution={"wait_s": LIVENESS_S},
        lint="off",
        **extra,
    )
    assert receipt["status"] == "completed", receipt
    return receipt


def _held(result: dict[str, Any], pointer: str) -> int:
    entry = result.get("cut", {}).get(pointer)
    return len(presenter.resolve_pointer(result, pointer)) if entry is None else entry["returned"]


@pytest.mark.parametrize("budget", [1200, 2000])
async def test_a_cut_analysis_holds_one_source_entry_before_it_gives_up_a_value_row(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, budget: int
):
    """At 1200 tokens the earlier order kept 12 source entries and one value
    row; at 2000, 30 and 2. A value row is about 129 tokens and a source
    entry about 40, so one entry and several rows fit in each."""
    receipt = await _job(state_with_sim, work_dir, monkeypatch, 30)
    request = {"sources": [{"job_id": receipt["job_id"]}], "recipes": _MEASUREMENTS}
    reply = await dispatched(state_with_sim, "analyze_results", **request, budget=budget)
    assert _held(reply, "/source_hashes") == 1
    assert _held(reply, _VALUES) > 2
    api = SyncApi(state_with_sim)
    raw = await asyncio.to_thread(
        lambda: api.analyze_results(**request, budget=budget, raw_page=True)
    )
    assert _held(raw, "/source_hashes") == 1
    assert _held(raw, _VALUES) == _held(reply, _VALUES)
    whole = await asyncio.to_thread(lambda: api.analyze_results(**request))
    assert len(whole["source_hashes"]) == 30
    assert len(presenter.resolve_pointer(whole, _VALUES)) == 30


async def test_an_attached_analysis_cuts_its_source_entries_before_the_receipts_rows(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """``source_hashes`` is cut first across the whole reply: before the
    receipt's run rows as well as the analysis's value rows."""
    receipt = await _job(
        state_with_sim,
        work_dir,
        monkeypatch,
        12,
        analyze={"recipes": _MEASUREMENTS},
        budget=2400,
    )
    result = receipt["analysis"]["result"]
    assert _held(result, "/source_hashes") == 1
    # Another list is cut too (how many rows fit depends on the length of
    # the paths a row holds): the source entries were cut to one first. The
    # earlier order sent every entry while it cut the run rows.
    others = [*receipt["cut"], *(p for p in result["cut"] if p != "/source_hashes")]
    assert others, receipt["cut"]


async def test_a_stored_answer_first_cut_in_the_earlier_order_pages_as_before(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A stored answer's ``first_cut`` names the lists its first reply left
    out. One written while the largest list was cut first does not name
    ``/source_hashes``: its pages read the same as the pages of the answer as
    stored now."""
    receipt = await _job(state_with_sim, work_dir, monkeypatch, 30)
    request = {"sources": [{"job_id": receipt["job_id"]}], "recipes": _MEASUREMENTS}
    reply = await dispatched(state_with_sim, "analyze_results", **request, budget=1200)
    path = Path(reply["stored_answer"]["path"])
    cursors = {pointer: entry["next"] for pointer, entry in reply["cut"].items()}
    before = {pointer: await read_page_entry(state_with_sim, c) for pointer, c in cursors.items()}
    stored = json.loads(await asyncio.to_thread(path.read_text, encoding="utf-8"))
    assert "/source_hashes" in stored["first_cut"]
    stored["first_cut"] = [
        pointer for pointer in stored["first_cut"] if pointer != "/source_hashes"
    ]
    await asyncio.to_thread(path.write_text, json.dumps(stored), encoding="utf-8")
    after = {pointer: await read_page_entry(state_with_sim, c) for pointer, c in cursors.items()}
    assert after == before
    assert stored["id"] == presenter._answer_id(
        stored["tool"], stored["answer"], stored["snapshot"]
    )
