"""A reply that fits its target is sent as it was before the old ways of
reading on were removed.

Removing the continuation arguments and the page fields filled from a cut
must change no reply that is sent whole: a whole reply never carried them.
The one exception is ``inspect``, whose entries carried a ``page`` block
(``total``, ``returned``, ``collections``) even when whole; an entry that fits
loses only that block.

Each reply is checked against the record made before the removal
(``tests/fixtures/fitting_replies_record.json``), with what differs between
machines replaced as ``tests/test_page_readers_unchanged.py`` replaces it. The
record is not made again for a change of these replies: such a change is the
fault this test finds. Record with ``LTSPICE_MCP_RECORD_FITTING_REPLIES=1``
only when a deliberate change of a whole reply is made, and say so.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import recent
from ltspice_mcp.state import SessionState
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    dispatched,
    make_experiment_job,
    recorded_fixture_simulator,
    stage_recorded_fixture,
    submit_experiment,
)
from tests.test_page_readers_unchanged import _GRID_DECK, _differences, _normal, work_dir

__all__ = ["work_dir"]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="the record holds POSIX paths, as tests/test_page_readers_unchanged.py's does",
)

_RECORD = FIXTURES_DIR / "fitting_replies_record.json"
_RECORDING = os.environ.get("LTSPICE_MCP_RECORD_FITTING_REPLIES") == "1"


def _check(name: str, state: SessionState, reply: dict[str, Any], *, drop: str = "") -> None:
    """``reply`` as recorded under ``name``; ``drop`` names the key each
    ``inspect`` entry no longer carries."""
    (seen,) = _normal(state, [reply])
    record = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.exists() else {}
    if _RECORDING:
        record[name] = seen
        _RECORD.write_text(
            json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return
    assert name in record, f"no record of {name}"
    expected = record[name]
    if drop:
        expected = {
            **expected,
            "results": [
                {key: value for key, value in entry.items() if key != drop}
                for entry in expected["results"]
            ],
        }
    assert seen == expected, "\n".join(_differences(seen, expected, ""))


@pytest.mark.asyncio
async def test_a_verify_circuit_reply_that_fits(state_no_sim: SessionState, work_dir: Path):
    deck = state_no_sim.working_dir / "ohms.cir"
    deck.write_bytes("* ohms\nR1 a 0 1Ω\nR2 a b 2k\n.end\n".encode())
    reply = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    assert "cut" not in reply
    _check("verify_circuit", state_no_sim, reply)


@pytest.mark.asyncio
async def test_an_analyze_results_reply_that_fits(state_no_sim: SessionState):
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    job = make_experiment_job(state_no_sim, job_id="exp_fit", count=3, raw=raw)
    reply = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": job.job_id, "label": "dut"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        include={"per_run": True},
    )
    assert "cut" not in reply
    _check("analyze_results", state_no_sim, reply)


@pytest.mark.asyncio
async def test_jobs_replies_that_fit(state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state_no_sim.working_dir / "recent-state"))
    circuit = state_no_sim.working_dir / "c0.cir"
    circuit.write_text(_GRID_DECK)
    await asyncio.to_thread(recent.touch, circuit)
    listed = await dispatched(state_no_sim, "jobs", action="list")
    assert "cut" not in listed
    _check("jobs list", state_no_sim, listed)
    job = make_experiment_job(state_no_sim, job_id="exp_few", count=3)
    runs = await dispatched(state_no_sim, "jobs", action="runs", job_id=job.job_id)
    assert "cut" not in runs
    _check("jobs runs", state_no_sim, runs)
    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job.job_id)
    assert "cut" not in status
    _check("jobs status", state_no_sim, status)


@pytest.mark.asyncio
async def test_a_run_receipt_that_fits(
    state_with_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    recorded_fixture_simulator(monkeypatch)
    deck = state_with_sim.working_dir / "grid.cir"
    deck.write_text(_GRID_DECK)
    payload: dict[str, Any] = {
        "request_id": "grid-fits",
        "circuits": [{"path": str(deck), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
        "variations": [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
    }
    _is_error, receipt = await submit_experiment(state_with_sim, payload)
    if receipt["status"] != "completed":
        job = state_with_sim.all_jobs[receipt["job_id"]]
        runner = state_with_sim.runners.get_experiment_runner_for(job)
        assert runner is not None
        await asyncio.wait_for(runner.settled(job), LIVENESS_S)
        _is_error, receipt = await submit_experiment(state_with_sim, payload)
    assert receipt["status"] == "completed"
    assert "cut" not in receipt
    _check("run_experiments receipt", state_with_sim, receipt)


@pytest.mark.asyncio
async def test_an_inspect_entry_that_fits_loses_only_its_page_block(
    state_no_sim: SessionState,
):
    deck = state_no_sim.working_dir / "few.cir"
    deck.write_text("* few\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.end\n")
    reply = await dispatched(
        state_no_sim,
        "inspect",
        queries=[
            {"kind": "components", "path": str(deck)},
            {"kind": "net", "path": str(deck), "net": "out"},
        ],
    )
    assert all("cut" not in entry for entry in reply["results"])
    _check("inspect", state_no_sim, reply, drop="" if _RECORDING else "page")
