"""A job whose record is there and cannot be read is not reported as absent.

A record has three states for every reader: absent, read, and present but not
readable now. The third is what a second server process sees while another
process (the record's writer, a virus scanner, an indexer) holds the file open
past ``read_text_file``'s retries, or what a record cut short leaves. These
tests put the refusal where ``tests/test_atomic_write.py`` puts it, at the
record's ``Path.open``, and read the answer through each route that resolves
or lists jobs: the jobs tool, another tool, the Python API, a replay of the
request, and a refresh of a job another process runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store, recent, store
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import handle_run_experiments
from ltspice_mcp.tools.jobs import handle_jobs
from tests.conftest import FakeSim, SyncApi, dispatch, fake_simulator
from tests.test_jobs_tool import (
    _FOREIGN_PID,
    _args,
    _assert_jobs_schema,
    _circuit,
    _experiment,
    _persist_experiment,
)
from tests.test_run_experiments import _args as _run_args
from tests.test_run_experiments import _assert_schema as _assert_run_schema
from tests.test_run_experiments import _deck

pytestmark = pytest.mark.asyncio

# What a refused open means differs by platform: on Windows another process
# holds the file, and asking again can succeed; elsewhere it is the file's
# permissions, and it cannot.
_WINDOWS = sys.platform == "win32"
_HELD = "in use by another process" if _WINDOWS else "opening it was refused (Permission denied)"


def _assert_held(error: dict[str, Any], job_id: str) -> None:
    assert error["code"] == "job_record_unreadable"
    assert f"The record of job {job_id} exists" in error["message"]
    assert _HELD in error["message"]
    if _WINDOWS:
        assert "Ask again in a moment" in error["message"]
        assert error["retryable"] is True
    else:
        assert "until the file is repaired or can be read" in error["message"]
        assert "retryable" not in error


@contextlib.contextmanager
def held_open(record: Path) -> Iterator[list[Path]]:
    """Every open of ``record`` refused with access denied, as Windows refuses
    a file another process holds without read sharing and POSIX a file whose
    permissions refuse this process; other files open as usual."""
    refused: list[Path] = []
    real_open = Path.open

    def refusing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == record:
            refused.append(self)
            raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)

    with patch.object(Path, "open", refusing_open):
        yield refused


def _stored_job(work_dir: Path, **values: Any):
    job = _experiment(work_dir, _circuit(work_dir), **values)
    _persist_experiment(job, work_dir)
    return job


def _error(result) -> dict[str, Any]:
    assert result.is_error
    data = result.structured_content
    assert data is not None
    return data["error"]


# ---------------------------------------------------------------------------
# A call that names the job
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("action", ["status", "wait", "runs"])
async def test_a_job_whose_record_is_held_open_is_not_reported_not_found(
    state_no_sim: SessionState, work_dir: Path, action: str
):
    """Each action that addresses a job, each answered by its own route once
    the job resolves: a receipt, a wait, a page of run rows."""
    job = _stored_job(work_dir, status="completed", case_status="produced")
    values: dict[str, Any] = {"job_id": job.job_id}
    if action == "wait":
        values["timeout_s"] = 0

    with held_open(job.store_path) as refused:
        error = _error(await handle_jobs(_args(action, **values), state_no_sim))

    assert refused
    _assert_held(error, job.job_id)


async def test_a_cancel_that_re_reads_the_record_under_its_lock_says_it_could_not(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A cancel of another process's job reads its record again under the
    cancellation lock (``request_cancellation``), a second route to it."""
    job = _foreign_running(state_no_sim, work_dir, monkeypatch)

    with held_open(job.store_path):
        error = _error(
            await handle_jobs(
                _args("cancel", job_id=job.job_id, control_token=job.control_token),
                state_no_sim,
            )
        )

    _assert_held(error, job.job_id)


async def test_another_tool_and_the_python_api_give_the_same_answer(
    state_no_sim: SessionState, work_dir: Path
):
    job = _stored_job(work_dir, status="completed", case_status="produced")
    api = SyncApi(state_no_sim)

    with held_open(job.store_path):
        inspected = (
            await dispatch(
                state_no_sim,
                "inspect",
                {"queries": [{"kind": "results", "view": "measurements", "job_id": job.job_id}]},
            )
        ).structured_content
        with pytest.raises(ApiCallError, match=f"The record of job {job.job_id} exists") as raised:
            await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job.job_id))

    assert inspected is not None
    item_error = inspected["results"][0]["error"]
    assert item_error["code"] == "job_record_unreadable"
    assert _HELD in item_error["message"]
    assert raised.value.code == "job_record_unreadable"


async def test_a_record_cut_short_is_unreadable_and_not_worth_asking_again(
    state_no_sim: SessionState, work_dir: Path
):
    job = _stored_job(work_dir, status="completed", case_status="produced")
    text = job.store_path.read_text(encoding="utf-8")
    job.store_path.write_text(text[: len(text) // 2], encoding="utf-8")

    error = _error(await handle_jobs(_args("status", job_id=job.job_id), state_no_sim))

    assert error["code"] == "job_record_unreadable"
    assert "it is not valid JSON" in error["message"]
    assert "until the file is repaired or can be read" in error["message"]
    assert "retryable" not in error


async def test_an_absent_record_is_still_job_not_found(state_no_sim: SessionState, work_dir: Path):
    """Guards the first state: a record that is not there must stay "not
    found", not become unreadable, when the reader that tells them apart
    changes."""
    job = _stored_job(work_dir, status="completed", case_status="produced")
    job.store_path.unlink()

    error = _error(await handle_jobs(_args("status", job_id=job.job_id), state_no_sim))

    assert error["code"] == "job_not_found"
    assert error["message"] == f"Job not found: {job.job_id}"


async def test_a_replay_of_a_request_whose_record_is_held_open_does_not_run_it_again(
    config: ServerConfig,
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A second server process replays a request while the first one's
    record is held open: the job exists, so it is neither submitted again nor
    answered as unrecorded."""
    submissions: list[str] = []
    fake_simulator(monkeypatch, submissions)
    args = _run_args(_deck(work_dir / "replayed.cir"), "held-replay")
    first = _assert_run_schema(await handle_run_experiments(args, state_with_sim))
    assert first["status"] == "completed"
    second = SessionState.create(config, available={"fake": FakeSim})

    with held_open(Store(work_dir).job_record(first["job_id"])):
        replay = _assert_run_schema(await handle_run_experiments(args, second))

    assert replay["error"]["code"] == "job_record_unreadable"
    assert replay["error"]["commit_state"] == "committed"
    assert first["job_id"] in replay["error"]["message"]
    assert len(submissions) == 1


# ---------------------------------------------------------------------------
# A list of jobs
# ---------------------------------------------------------------------------


async def _list_group(state: SessionState, circuit: Path) -> dict[str, Any]:
    data = _assert_jobs_schema(await handle_jobs(_args("list", circuit=str(circuit)), state))
    (group,) = data["items"]
    return group


async def test_a_list_names_the_job_it_could_not_read_and_lists_the_other(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
    circuit = _circuit(work_dir)
    held = _experiment(work_dir, circuit, job_id="exp_jobs_0001", request_id="r1")
    readable = _experiment(work_dir, circuit, job_id="exp_jobs_0002", request_id="r2")
    for job in (held, readable):
        job.status = "completed"
        _persist_experiment(job, work_dir)
    await asyncio.to_thread(recent.touch, circuit)
    api = SyncApi(state_no_sim)

    with held_open(held.store_path):
        group = await _list_group(state_no_sim, circuit)
        listed = await asyncio.to_thread(lambda: api.jobs(action="list", circuit=str(circuit)))

    assert [row["job_id"] for row in group["recent_jobs"]] == [readable.job_id]
    (unreadable,) = group["unreadable_jobs"]
    assert unreadable["job_id"] == held.job_id
    assert _HELD in unreadable["reason"]
    assert listed["items"][0]["unreadable_jobs"] == group["unreadable_jobs"]


async def test_a_list_names_a_record_cut_short(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
    job = _stored_job(work_dir, status="completed")
    job.store_path.write_text('{"job_id": "exp_jo', encoding="utf-8")
    circuit = job.sources[0].path
    await asyncio.to_thread(recent.touch, circuit)

    group = await _list_group(state_no_sim, circuit)

    assert "recent_jobs" not in group
    assert group["unreadable_jobs"][0]["job_id"] == job.job_id
    assert "not valid JSON" in group["unreadable_jobs"][0]["reason"]


# ---------------------------------------------------------------------------
# A job another process runs, re-read on each request
# ---------------------------------------------------------------------------


def _foreign_running(state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch):
    job = _stored_job(work_dir, status="running", case_status="running")
    job.owner_pid = _FOREIGN_PID
    experiment_store.save_job(job)
    # Seen earlier by this process: the copy a refresh starts from.
    state.all_jobs[job.job_id] = dataclasses.replace(job)
    monkeypatch.setattr(
        experiment_store,
        "owner_liveness",
        lambda *_args, **_kwargs: store.OwnerLiveness.ALIVE,
    )
    return job


def _unread_notes(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [item for item in data.get("observations", []) if item["code"] == "job_record_unreadable"]


async def test_a_refresh_that_cannot_read_the_record_says_the_status_is_the_last_read(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    job = _foreign_running(state_no_sim, work_dir, monkeypatch)
    api = SyncApi(state_no_sim)

    with held_open(job.store_path):
        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )
        through_api = await asyncio.to_thread(
            lambda: api.jobs(action="status", job_id=job.job_id)
        )

    assert data["status"] == "running"
    (note,) = _unread_notes(data)
    assert _HELD in note["detail"]
    assert "the last ones read" in note["detail"]
    assert _unread_notes(through_api) == [note]
    # The registry keeps the job unmarked: a later read that succeeds says nothing.
    after = _assert_jobs_schema(await handle_jobs(_args("status", job_id=job.job_id), state_no_sim))
    assert _unread_notes(after) == []


async def test_a_job_this_process_runs_is_not_re_read_so_a_held_record_changes_nothing(
    state_no_sim: SessionState, work_dir: Path
):
    """Guards the owner's answer: a job this process runs is answered from
    memory, so a refusal of its record file must not reach its reply."""
    job = _stored_job(work_dir, status="running", case_status="running")
    state_no_sim.job_registry.reserve(job)

    with held_open(job.store_path) as refused:
        data = _assert_jobs_schema(
            await handle_jobs(_args("status", job_id=job.job_id), state_no_sim)
        )

    assert refused == []
    assert data["status"] == "running"
    assert _unread_notes(data) == []


# ---------------------------------------------------------------------------
# Windows' retries, and a real refusal there
# ---------------------------------------------------------------------------


async def test_a_record_refused_once_then_allowed_is_read(work_dir: Path):
    """Guards the retries: the record is read through ``read_text_file``, which
    outlasts a refusal Windows gives for a moment, so one refusal is no note."""
    job = _stored_job(work_dir, status="completed", case_status="produced")
    real_open = Path.open
    opened: list[Path] = []

    def refused_once(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == job.store_path:
            opened.append(self)
            if len(opened) == 1:
                raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)

    with (
        patch("ltspice_mcp.lib.sys.platform", "win32"),
        patch.object(Path, "open", refused_once),
        patch("ltspice_mcp.lib.time.sleep"),
    ):
        loaded = experiment_store.load_job(job.job_id, work_dir)

    assert loaded is not None and loaded.job_id == job.job_id
    assert len(opened) == 2


async def test_a_record_another_process_holds_without_read_sharing_on_windows(
    state_no_sim: SessionState, work_dir: Path
):
    if sys.platform != "win32":
        pytest.skip("Share modes that refuse readers exist only on Windows")
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    generic_read, open_existing, share_none = 0x80000000, 3, 0
    job = _stored_job(work_dir, status="completed", case_status="produced")
    handle = kernel32.CreateFileW(
        str(job.store_path), generic_read, share_none, None, open_existing, 0, None
    )
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    try:
        error = _error(await handle_jobs(_args("status", job_id=job.job_id), state_no_sim))
    finally:
        kernel32.CloseHandle(handle)

    _assert_held(error, job.job_id)


async def test_a_circuit_whose_record_was_held_during_its_load_is_loaded_again(
    state_no_sim: SessionState, work_dir: Path
):
    """The registry loads a circuit's jobs once a session; a record held open
    during that one load would otherwise stay out of every listing of the
    registry (``spice://results/``) for the rest of the session."""
    job = _stored_job(work_dir, status="completed", case_status="produced")
    circuit = job.sources[0].path

    with held_open(job.store_path):
        await state_no_sim.ensure_jobs_loaded_for_async(circuit)
    assert job.job_id not in state_no_sim.all_jobs
    await state_no_sim.ensure_jobs_loaded_for_async(circuit)

    assert state_no_sim.all_jobs[job.job_id].status == "completed"


async def test_a_circuit_read_again_does_not_repeat_its_observations(
    state_no_sim: SessionState, work_dir: Path
):
    """A record cut short keeps its circuit read again on each call; an index
    entry it cannot read is still one observation, not one per read."""
    job = _stored_job(work_dir, status="completed")
    job.store_path.write_text('{"job_id": "exp_jo', encoding="utf-8")
    circuit = job.sources[0].path
    index_dir = Store(work_dir).circuit_index_dir(circuit)
    (index_dir / "broken.json").write_text("{not-json", encoding="utf-8")

    for _ in range(3):
        await state_no_sim.ensure_jobs_loaded_for_async(circuit)

    codes = [item["code"] for item in state_no_sim.job_registry.observations]
    assert codes == ["experiment_index_invalid"]
