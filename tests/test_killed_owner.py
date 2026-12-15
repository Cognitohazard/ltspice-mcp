"""A job whose owning process is killed while ngspice runs a case.

A script submits a long transient through the Python API and is killed, with
the simulator it started, once the case's raw holds 20 kB. ngspice has then
written the raw's header and the log, as it does when a run starts, and no
run ended. Every reader of the job (the tool, the Python API, another
process) reads the case as failed, says why, and names the raw left on disk;
``analyze_results`` lists the case as missing instead of reading that raw.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import psutil
import pytest

from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from tests.conftest import LIVENESS_S, SyncApi, dispatched, wait_until

pytestmark = pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")

_DECK = (Path(__file__).parent / "fixtures" / "ngspice_runs" / "tran_killed.cir").read_text(
    encoding="utf-8"
)

#: The owner: submits the job, prints its id, and runs until it is killed.
_OWNER = textwrap.dedent(
    """
    import json, sys, threading
    from ltspice_mcp.api import Api

    api = Api(sys.argv[1])
    receipt = api.run_experiments(
        request_id="killed-owner", circuits=[{"path": "long.cir"}], lint="off", wait=False
    )
    print(json.dumps({"job_id": receipt["job_id"]}), flush=True)
    threading.Event().wait()
    """
)

#: A reader in another process: the job's status, as the Python API reads it.
_READER = textwrap.dedent(
    """
    import json, sys
    from ltspice_mcp.api import Api

    api = Api(sys.argv[1])
    try:
        status = api.jobs(action="status", job_id=sys.argv[2])
        print(json.dumps(dict(status), default=str))
    finally:
        api.close()
    """
)


def _environment(work_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["LTSPICE_MCP_HOME"] = str(work_dir / "state-home")
    env["LTSPICE_MCP_SIMULATOR"] = "ngspice"
    env.pop("LTSPICE_MCP_STORE_DIR", None)
    return env


def _kill_tree(process: subprocess.Popen[str]) -> None:
    """Kill ``process`` and every process it started, as a crash ends them,
    and wait until each has exited: on Windows a kill returns before the
    process is gone, and a venv's ``python.exe`` runs the interpreter that
    owns the job as a child of its own."""
    parent = psutil.Process(process.pid)
    members = [*parent.children(recursive=True), parent]
    for member in members:
        with contextlib.suppress(psutil.NoSuchProcess):
            member.kill()
    _, alive = psutil.wait_procs(members, timeout=LIVENESS_S)
    assert not alive, alive
    process.wait(LIVENESS_S)


def _summary(status: dict) -> dict:
    assert "failures" in status, status
    (failure,) = status["failures"]
    return {
        "status": status["status"],
        "outcome": status["outcome"],
        "produced": status["completeness"]["produced"],
        "failed": status["completeness"]["failed"],
        "failure": (failure["code"], failure["evidence"]),
        "observations": sorted(item["code"] for item in status.get("observations", [])),
    }


def _killed_mid_run(work_dir: Path, env: dict[str, str]) -> tuple[str, Path]:
    """Start the owner, and kill it and its simulator once the case's raw holds
    20 kB: the job's id and the raw the killed run left."""
    owner = subprocess.Popen(
        [sys.executable, "-c", _OWNER, str(work_dir)],
        cwd=work_dir,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert owner.stdout is not None
        job_id = json.loads(owner.stdout.readline())["job_id"]
        runs = Store(work_dir).run_dir(job_id)

        def raw_holds_20_kb() -> Path | None:
            return next((raw for raw in runs.glob("*.raw") if raw.stat().st_size >= 20_000), None)

        raw = wait_until(raw_holds_20_kb, what="the case's raw to hold 20 kB")
    finally:
        _kill_tree(owner)
    return job_id, raw


async def test_a_job_whose_owner_was_killed_mid_run_reads_as_failed_everywhere(
    work_dir: Path, state_no_sim: SessionState
):
    (work_dir / "long.cir").write_text(_DECK, encoding="utf-8")
    env = _environment(work_dir)
    job_id, raw = await asyncio.to_thread(_killed_mid_run, work_dir, env)
    expected_evidence = {"run_end": "not_recorded", "raw_left": str(raw)}

    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job_id)
    api = SyncApi(state_no_sim)
    in_python = await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id))
    reader = await asyncio.to_thread(
        subprocess.run,
        [sys.executable, "-c", _READER, str(work_dir), job_id],
        cwd=work_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=LIVENESS_S,
        check=True,
    )
    elsewhere = json.loads(reader.stdout.strip().splitlines()[-1])

    expected = {
        "status": "interrupted",
        "outcome": "partial",
        "produced": 0,
        "failed": 1,
        "failure": ("server_restarted", expected_evidence),
        "observations": ["server_restarted"],
    }
    assert _summary(status) == expected
    assert _summary(dict(in_python)) == expected
    assert _summary(elsewhere) == expected
    assert say("server_restarted", job_id=job_id) in status["hint"]

    read = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": job_id}],
        recipes=[{"key": "summary", "metric": "summary"}],
    )
    (missing,) = read["coverage"]["missing_cases"]["items"]
    assert missing["code"] == "raw_not_produced"
