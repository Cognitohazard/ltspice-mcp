"""A job 0.8.0 stored after its process was killed mid-run reads as failed.

``tests/fixtures/store_of_0_8_killed_run`` holds one job not submitted as
recoverable, whose process 0.8.0 left killed while its case ran (its README
says how it was written): ``as_left`` is the folder as the process left it,
``as_read`` the same folder after a 0.8.0 reader stored the case as produced
because the killed run's raw had a valid header. Neither holds a record that
the run ended, so each reads as a failed case that names the raw it left, and
the stored rescue is withdrawn and said so, once.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.pointers import say
from ltspice_mcp.state import SessionState
from tests.conftest import FIXTURES_DIR, SyncApi, dispatched
from tests.test_stores_of_earlier_releases import WRITTEN_IN, _relocated, _stored_keys

STORE = FIXTURES_DIR / "store_of_0_8_killed_run"
JOB_ID = "exp_long_1797368142_086b43de"
CASE_ID = "long-case-0000"


def _in_place(form: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The stored ``form`` copied into ``work_dir`` with its paths moved there;
    the raw the killed run left."""
    store = STORE / form
    monkeypatch.setitem(WRITTEN_IN, store, "/tmp/store-of-0.8-killed")
    _relocated(store, work_dir, build=False)
    return work_dir / ".ltspice-mcp" / "runs" / JOB_ID / f"{JOB_ID}_case_0.raw"


async def _status(state: SessionState, route: str) -> dict[str, Any]:
    if route == "tool":
        return await dispatched(state, "jobs", action="status", job_id=JOB_ID)
    api = SyncApi(state)
    return await asyncio.to_thread(lambda: dict(api.jobs(action="status", job_id=JOB_ID)))


def _record(work_dir: Path) -> dict[str, Any]:
    path = work_dir / ".ltspice-mcp" / "experiments" / f"{JOB_ID}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _check_failed(status: dict[str, Any], raw: Path) -> None:
    assert status["status"] == "interrupted"
    assert status["completeness"]["produced"] == 0
    assert status["completeness"]["failed"] == 1
    (failure,) = status["failures"]
    assert (failure["case_id"], failure["code"]) == (CASE_ID, "server_restarted")
    assert failure["evidence"] == {"run_end": "not_recorded", "raw_left": str(raw)}
    (row,) = status["runs"]["items"]
    assert row["status"] == "failed"
    assert "raw" not in row
    assert say("server_restarted", job_id=JOB_ID, simulator="NGspiceSimulator") in status["hint"]


@pytest.mark.parametrize("route", ["tool", "python"])
async def test_a_killed_run_0_8_left_reads_as_failed(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch, route: str
):
    """The folder as the killed process left it: the reader settles the job,
    and the case fails instead of counting the killed run's files."""
    work_dir = state_no_sim.working_dir
    raw = _in_place("as_left", work_dir, monkeypatch)
    stored = _stored_keys(work_dir)

    status = await _status(state_no_sim, route)

    _check_failed(status, raw)
    codes = [item["code"] for item in status["observations"]]
    assert "unpersisted_runs_recovered" not in codes
    await state_no_sim.settled()
    assert _stored_keys(work_dir) == stored


@pytest.mark.parametrize("route", ["tool", "python"])
async def test_a_killed_run_0_8_counted_as_produced_is_withdrawn(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch, route: str
):
    """The folder after 0.8.0 counted the killed run as produced: the case
    reads as failed, and the observation that counted it is replaced by one
    that names the case withdrawn, on every read."""
    raw = _in_place("as_read", state_no_sim.working_dir, monkeypatch)

    status = await _status(state_no_sim, route)

    _check_failed(status, raw)
    codes = [item["code"] for item in status["observations"]]
    assert "unpersisted_runs_recovered" not in codes
    (withdrawn,) = [o for o in status["observations"] if o["code"] == "recovered_runs_withdrawn"]
    assert withdrawn["evidence"] == {"case_ids": [CASE_ID]}
    again = await _status(state_no_sim, route)
    assert again["failures"] == status["failures"]
    assert again["observations"] == status["observations"]


async def test_a_withdrawn_rescue_of_0_8_is_written_back_once(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """The withdrawal is written back, keeping every key the record was stored
    with, and a second read writes nothing."""
    work_dir = state_no_sim.working_dir
    _in_place("as_read", work_dir, monkeypatch)
    stored = _stored_keys(work_dir)

    await _status(state_no_sim, "tool")
    await state_no_sim.settled()
    written = _record(work_dir)
    assert written["cases"][0]["status"] == "failed"
    assert _stored_keys(work_dir) == stored

    await _status(state_no_sim, "tool")
    await state_no_sim.settled()
    assert _record(work_dir) == written
