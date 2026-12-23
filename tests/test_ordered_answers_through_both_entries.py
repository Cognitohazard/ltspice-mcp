"""Answers whose order or position is the answer, read through both entries.

A reply's schema cannot see an order or a position: a list given oldest first,
or an index off by one, validates as well as the right one. Each test here
states the expected order with literal values and reads it through the tool
call (``dispatch``) and through the Python API.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

from ltspice_mcp.state import SessionState
from tests.conftest import SyncApi, dispatched, persist_experiment_record

#: Completion times given out of order, as a record stores them.
_FINISHED = {
    "exp_middle": "2026-03-02T10:00:00+00:00",
    "exp_oldest": "2026-03-01T10:00:00+00:00",
    "exp_newest": "2026-03-03T10:00:00+00:00",
}


def _recent_job_ids(data: dict, circuit: Path) -> list[str]:
    (group,) = [
        item for item in data["circuits"]["items"] if item["path"] == str(circuit.resolve())
    ]
    return [record["job_id"] for record in group["recent_jobs"]]


async def test_a_circuits_recent_jobs_are_listed_newest_first(
    state_no_sim: SessionState, work_dir: Path
):
    """Guards the sort of a circuit's jobs by activity: listed oldest first,
    the same ids would still validate."""
    circuit = work_dir / "ordered.cir"
    circuit.write_text("* ordered\nR1 a 0 1k\n.end\n", encoding="utf-8")
    for job_id, finished in _FINISHED.items():
        persist_experiment_record(
            work_dir, circuit, job_id, completed_at=datetime.fromisoformat(finished)
        )

    newest_first = ["exp_newest", "exp_middle", "exp_oldest"]
    tool_call = await dispatched(state_no_sim, "jobs", action="list", circuit=str(circuit))
    assert _recent_job_ids(tool_call, circuit) == newest_first
    python_api = await asyncio.to_thread(
        SyncApi(state_no_sim).jobs, action="list", circuit=str(circuit)
    )
    assert _recent_job_ids(python_api, circuit) == newest_first


def _positions(data: dict) -> list[tuple[int, str, bool]]:
    return [(entry["index"], entry["kind"], entry["ok"]) for entry in data["results"]]


async def test_each_answer_of_a_batched_inspect_names_its_query_by_position(
    state_no_sim: SessionState, work_dir: Path
):
    """Guards each entry's ``index``: one off by one, at either entry, would
    still validate. The failing query keeps its place among the others."""
    deck = work_dir / "small.cir"
    deck.write_text("* small\nR1 a 0 1k\nC1 a 0 1n\n.end\n", encoding="utf-8")
    queries = [
        {"kind": "guide"},
        {"kind": "components", "path": str(deck)},
        {"kind": "components", "path": str(work_dir / "missing.cir")},
        {"kind": "capabilities"},
    ]
    expected = [
        (0, "guide", True),
        (1, "components", True),
        (2, "components", False),
        (3, "capabilities", True),
    ]
    state_no_sim.config.default_budget = 0
    tool_call = await dispatched(state_no_sim, "inspect", queries=queries)
    assert _positions(tool_call) == expected
    python_api = await asyncio.to_thread(SyncApi(state_no_sim).inspect, queries=queries)
    assert _positions(python_api) == expected
