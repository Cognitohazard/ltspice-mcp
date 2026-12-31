"""A session's work includes a launch its stopped job left on a thread.

A case is launched on a thread. A stop cancels the task that waits for the
launch, which cannot stop the thread, so for a moment the job has ended and its
launch has not. ``SessionState.settled()``, ``ExperimentRunner.settled(job)``
and the session's shutdown each say when a job's work is over, and each counts
that launch. The launch is held on an event here, so the moment lasts until the
test ends it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp import state as state_module
from ltspice_mcp.lib import experiment_runner
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.experiment_types import ExperimentJob
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments
from tests.conftest import (
    CONTROLLED_STARTUP_REASON,
    CONTROLLED_STARTUP_REFUSED,
    LIVENESS_S,
    coordinator_returned,
    fake_simulator,
)
from tests.test_recovery_cancel_gate import _HeldWrite, _starts
from tests.test_recovery_launch import RecordedNGspice
from tests.test_recovery_launch_pool import _begin, _recoverable_job


class _HeldLaunch:
    """One job's launch, held on its thread before it does anything."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.returned = threading.Event()


class _Launches:
    """Holds the launch of every one-case job until the test releases it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._loop = asyncio.get_running_loop()
        self._held: dict[str, _HeldLaunch] = {}
        self._holding = True
        launch = ExperimentRunner._submit_case_under_cancel_gate

        def held(runner: ExperimentRunner, execution: Any, case: Any, suffix: str) -> bool:
            hold = self.of(execution.job)
            self._loop.call_soon_threadsafe(hold.entered.set)
            hold.release.wait()
            try:
                return launch(runner, execution, case, suffix)
            finally:
                hold.returned.set()

        monkeypatch.setattr(ExperimentRunner, "_submit_case_under_cancel_gate", held)

    def of(self, job: ExperimentJob) -> _HeldLaunch:
        hold = self._held.setdefault(job.job_id, _HeldLaunch())
        if not self._holding:
            hold.release.set()
        return hold

    def release_all(self) -> None:
        """Let every launch go, and hold none that begins later."""
        self._holding = False
        for hold in list(self._held.values()):
            hold.release.set()


@pytest.fixture
async def launches(monkeypatch: pytest.MonkeyPatch):
    held = _Launches(monkeypatch)
    yield held
    # So a failed test leaves no thread held.
    held.release_all()


async def _submitted(state: SessionState, work_dir: Path, name: str) -> ExperimentJob:
    """A one-case job, admitted."""
    deck = work_dir / f"{name}.cir"
    deck.write_text("V1 1 0 1\nR1 1 0 1k\n.op\n.end\n", encoding="utf-8")
    args = RunExperimentsInput.model_validate(
        {
            "request_id": name,
            "circuits": [{"path": str(deck)}],
            "execution": {"wait_s": 0},
            "lint": "off",
        }
    )
    result = await handle_run_experiments(args, state)
    assert not result.is_error, result.structured_content
    assert result.structured_content is not None
    return state.all_jobs[result.structured_content["job_id"]]


async def _launching(
    state: SessionState, work_dir: Path, launches: _Launches, name: str = "deck"
) -> tuple[ExperimentRunner, ExperimentJob]:
    """A one-case job whose launch is held, and the runner that runs it."""
    job = await _submitted(state, work_dir, name)
    await asyncio.wait_for(launches.of(job).entered.wait(), LIVENESS_S)
    runner = state.runners.get_experiment_runner_for(job)
    assert runner is not None
    return runner, job


async def _stop(state: SessionState, runner: ExperimentRunner, job: ExperimentJob) -> None:
    """Cancel ``job`` and let everything but its held launch end."""
    await asyncio.wait_for(runner.cancel(job, control_token=job.control_token), LIVENESS_S)
    await coordinator_returned(state, job)
    await state.job_registry.drain_pending()


def _launch_two_at_once(state: SessionState) -> None:
    """The default is one at a time on a machine with one processor."""
    state.config = dataclasses.replace(state.config, max_parallel_sims=2)


async def test_settled_waits_for_the_held_launch_of_a_stopped_job(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """The job is over and its launch is not: neither answer is given until the
    thread has returned, and the launch then submits nothing."""
    submitted = fake_simulator(monkeypatch)
    runner, job = await _launching(state_with_sim, work_dir, launches)
    await _stop(state_with_sim, runner, job)
    held = launches.of(job)
    assert job.status == "cancelled"
    assert not held.returned.is_set()

    async def returned_when(settled: Any) -> bool:
        await settled
        return held.returned.is_set()

    answers = [
        asyncio.ensure_future(returned_when(state_with_sim.settled())),
        asyncio.ensure_future(returned_when(runner.settled(job))),
    ]
    await asyncio.sleep(0)
    assert state_with_sim.pending(), "the session counts no work while a launch is held"
    assert not any(answer.done() for answer in answers)

    held.release.set()
    assert await asyncio.wait_for(asyncio.gather(*answers), LIVENESS_S) == [True, True]
    assert not state_with_sim.pending()
    assert submitted == []
    assert [case.status for case in job.cases] == ["cancelled"]


async def test_cancelling_a_wait_for_settled_loses_no_launch(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """A caller that gives up its wait takes nothing with it: the launch is
    still the session's work, and the next wait is answered by its return."""
    fake_simulator(monkeypatch)
    runner, job = await _launching(state_with_sim, work_dir, launches)
    await _stop(state_with_sim, runner, job)
    held = launches.of(job)

    abandoned = asyncio.ensure_future(state_with_sim.settled())
    await asyncio.sleep(0)
    abandoned.cancel()
    with pytest.raises(asyncio.CancelledError):
        await abandoned
    [launch] = state_with_sim.pending()
    assert not launch.cancelling()

    held.release.set()
    await asyncio.wait_for(state_with_sim.settled(), LIVENESS_S)
    assert held.returned.is_set()


async def test_a_stopped_launch_is_waited_for_without_the_other_jobs(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """Two jobs launch and one is stopped. The stopped one settles on its own
    launch while the other's is still held, and the other then runs."""
    submitted = fake_simulator(monkeypatch)
    _launch_two_at_once(state_with_sim)
    runner, stopped = await _launching(state_with_sim, work_dir, launches, "stopped")
    other_runner, other = await _launching(state_with_sim, work_dir, launches, "other")
    await _stop(state_with_sim, runner, stopped)

    settling = asyncio.ensure_future(runner.settled(stopped))
    await asyncio.sleep(0)
    assert not settling.done()
    launches.of(stopped).release.set()
    await asyncio.wait_for(settling, LIVENESS_S)
    assert launches.of(stopped).returned.is_set()
    assert not launches.of(other).returned.is_set()
    assert other.status == "running"

    launches.of(other).release.set()
    await asyncio.wait_for(other_runner.settled(other), LIVENESS_S)
    assert other.status == "completed"
    assert [Path(name).stem for name in submitted] == [other.cases[0].run_token]


async def test_a_stopped_launch_still_queued_for_a_thread_is_withdrawn(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """One job holds the only launch thread and another, whose launch is queued
    behind it, is stopped. The stopped job settles while the thread is still
    held, and its launch never begins."""
    fake_simulator(monkeypatch)
    _launch_two_at_once(state_with_sim)
    with ThreadPoolExecutor(max_workers=1) as one_thread:
        monkeypatch.setattr(experiment_runner, "_LAUNCH_THREADS", one_thread)
        try:
            runner, holding = await _launching(state_with_sim, work_dir, launches, "holding")
            queued = asyncio.Event()
            submit = one_thread.submit

            def submitting(*args: Any, **kwargs: Any) -> Any:
                queued.set()
                return submit(*args, **kwargs)

            monkeypatch.setattr(one_thread, "submit", submitting)
            waiting = await _submitted(state_with_sim, work_dir, "waiting")
            await asyncio.wait_for(queued.wait(), LIVENESS_S)
            await _stop(state_with_sim, runner, waiting)
            await asyncio.wait_for(runner.settled(waiting), LIVENESS_S)
            assert not launches.of(holding).returned.is_set()
        finally:
            launches.release_all()
        await asyncio.wait_for(state_with_sim.settled(), LIVENESS_S)
    assert holding.status == "completed"
    assert not launches.of(waiting).entered.is_set()


@pytest.mark.parametrize("stopped_by", ["the shutdown", "an earlier cancel"])
async def test_shutdown_ends_after_the_launch_of_a_stopped_job(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
    stopped_by: str,
):
    """The launch is let go once shutdown has stopped the jobs, and has
    returned by the time shutdown writes the last records."""
    submitted = fake_simulator(monkeypatch)
    runner, job = await _launching(state_with_sim, work_dir, launches)
    if stopped_by == "an earlier cancel":
        await _stop(state_with_sim, runner, job)
    held = launches.of(job)
    registry = state_with_sim.job_registry
    cancel_running, drain_pending = registry.cancel_running, registry.drain_pending
    returned_at_flush: list[bool] = []

    async def stopping(*args: Any) -> None:
        await cancel_running(*args)
        assert not held.returned.is_set()
        # Runs at shutdown's next wait, so not before a flush it goes straight to.
        asyncio.get_running_loop().call_soon(held.release.set)

    async def flushing() -> None:
        returned_at_flush.append(held.returned.is_set())
        await drain_pending()

    monkeypatch.setattr(registry, "cancel_running", stopping)
    monkeypatch.setattr(registry, "drain_pending", flushing)

    await asyncio.wait_for(state_with_sim.shutdown(), LIVENESS_S)

    assert returned_at_flush == [True]
    assert submitted == []


async def test_shutdown_gives_up_on_a_launch_that_never_returns(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    fake_simulator(monkeypatch)
    _runner, job = await _launching(state_with_sim, work_dir, launches)
    # timing: the bound under test; the launch it bounds does not return
    monkeypatch.setattr(state_module, "_SHUTDOWN_LAUNCH_TIMEOUT_S", 0.05)

    await asyncio.wait_for(state_with_sim.shutdown(), LIVENESS_S)

    assert not launches.of(job).returned.is_set()
    assert job.status == "interrupted"


async def test_shutdown_does_not_wait_for_a_job_admitted_while_it_stops_the_others(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """Nothing stopped the late job, so waiting for it could wait for its
    whole run. Without a bound, such a wait never ends here."""
    fake_simulator(monkeypatch)
    monkeypatch.setattr(state_module, "_SHUTDOWN_LAUNCH_TIMEOUT_S", None)
    registry = state_with_sim.job_registry
    cancel_running = registry.cancel_running
    late: list[ExperimentJob] = []

    async def admitting(*args: Any) -> None:
        await cancel_running(*args)
        _runner, job = await _launching(state_with_sim, work_dir, launches)
        late.append(job)

    monkeypatch.setattr(registry, "cancel_running", admitting)
    try:
        await asyncio.wait_for(state_with_sim.shutdown(), LIVENESS_S)
    finally:
        monkeypatch.setattr(registry, "cancel_running", cancel_running)

    assert not launches.of(late[0]).returned.is_set()


@pytest.mark.skipif(CONTROLLED_STARTUP_REFUSED, reason=CONTROLLED_STARTUP_REASON)
async def test_settled_returns_when_a_stop_ends_a_launch_waiting_on_the_loop(
    state_with_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """Guards against a deadlock: a recoverable launch waits on the loop for
    its record while ``settled()`` waits for the launch. The stop is answered
    and ends the launch while the record write is still held, and ``settled()``
    returns once that write lands."""
    state = state_with_sim
    state.job_registry.persist_enabled = True
    started, _ = _starts(monkeypatch)
    write = _HeldWrite(monkeypatch)
    job, request = _recoverable_job(
        state, job_id="exp_settled_0001", request_id="request-settled-1", cases=1
    )
    assert job.output_folder is not None
    runner = state.runners.get_experiment_runner(
        asyncio.get_running_loop(), RecordedNGspice, job.output_folder.parent, 1
    )
    returned = asyncio.Event()
    loop = asyncio.get_running_loop()
    launch = ExperimentRunner._submit_case_under_cancel_gate

    def reporting(*args: Any) -> bool:
        try:
            return launch(*args)
        finally:
            loop.call_soon_threadsafe(returned.set)

    monkeypatch.setattr(ExperimentRunner, "_submit_case_under_cancel_gate", reporting)
    try:
        await _begin(runner, request, job)
        await asyncio.wait_for(write.held.wait(), LIVENESS_S)
        settling = asyncio.ensure_future(state.settled())
        stopping = asyncio.ensure_future(runner.cancel(job, control_token=job.control_token))
        await asyncio.wait_for(returned.wait(), LIVENESS_S)
    finally:
        write.release.set()
    await asyncio.wait_for(asyncio.gather(settling, stopping), LIVENESS_S)
    assert job.status == "cancelled"
    assert started == []
