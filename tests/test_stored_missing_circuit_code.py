"""A job recorded before 0.9.0 says ``source_not_found`` as it was recorded.

The store under ``tests/fixtures/store_of_0_8_missing_circuit`` holds a job
whose one case failed because its circuit file was missing, written when that
failure's code was ``source_not_found``. A new job writes ``circuit_not_found``
in the same fields; a stored job is read without a change of its format, so
its code is replayed as recorded, through a status, a wait and a replay of its
request, at the tool call and in the Python API. The table of ways on gives
the stored code the way on of the code that replaced it.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from typing import Any

import pytest

from ltspice_mcp.lib.pointers import STORED_ONLY_CODES, way_on
from ltspice_mcp.lib.simulator_build import executable_path
from ltspice_mcp.state import SessionState
from tests.conftest import FIXTURES_DIR, FakeSim, SyncApi, dispatched

STORE = FIXTURES_DIR / "store_of_0_8_missing_circuit"
JOB_ID = "exp_gone_1797110710_0fd2c1d0"
#: The call that wrote the job, sent again: the same request, so it replays.
REQUEST = {
    "circuits": [{"path": "nothere.cir", "id": "gone"}],
    "request_id": "recorded-missing-circuit",
}


@pytest.fixture
def recorded(state_with_sim: SessionState) -> SessionState:
    shutil.copytree(STORE, state_with_sim.store.root, dirs_exist_ok=True)
    # The record names the fake simulator as the platform that wrote it spells
    # the path; written here, it names the one this platform runs, so the
    # replay is of the same build.
    record = state_with_sim.store.root / "experiments" / f"{JOB_ID}.json"
    stored = json.loads(record.read_text(encoding="utf-8"))
    stored["simulator_executable"]["path"] = executable_path(FakeSim)
    record.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    return state_with_sim


def _code(reply: dict[str, Any]) -> str:
    (failure,) = reply["failures"]
    assert failure["message"].startswith("Circuit file not found: ")
    return failure["code"]


def test_a_job_record_of_an_earlier_release_replays_source_not_found_as_recorded(
    recorded: SessionState,
) -> None:
    api = SyncApi(recorded)
    replies = {
        "status at the tool call": asyncio.run(
            dispatched(recorded, "jobs", action="status", job_id=JOB_ID)
        ),
        "wait at the tool call": asyncio.run(
            dispatched(recorded, "jobs", action="wait", job_id=JOB_ID, wait_s=0)
        ),
        "replay at the tool call": asyncio.run(dispatched(recorded, "run_experiments", **REQUEST)),
        "status in Python": dict(api.jobs(action="status", job_id=JOB_ID)),
        "wait in Python": dict(api.wait(JOB_ID)),
        "replay in Python": dict(api.run_experiments(**REQUEST)),
    }
    for route, reply in replies.items():
        assert reply["job_id"] == JOB_ID, route
        assert _code(reply) == "source_not_found", route
    assert "source_not_found" in STORED_ONLY_CODES
    assert way_on("source_not_found") == way_on("circuit_not_found") is not None
