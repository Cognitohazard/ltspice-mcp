"""A session's work includes a launch its stopped job left on a thread.

A case is launched on a thread. A stop cancels the task that waits for the
launch, which cannot stop the thread, so for a moment the job has ended and its
launch has not. ``SessionState.settled()``, ``ExperimentRunner.settled(job)``
and the session's shutdown each say when a job's work is over, and each counts
that launch. The launch is held on an event here, so the moment lasts until the
test ends it.

A case launching holds one of the permits that limit parallel runs, the job's
and the runner's. The second half of these tests counts both after each way a
case ends: one kept is a run fewer at a time for as long as the server lives,
and one given back twice is a run more than the limit.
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
from ltspice_mcp.lib import experiment_runner, experiment_store
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.experiment_types import ExperimentCase, ExperimentJob
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments
from tests.conftest import (
    CONTROLLED_STARTUP_REASON,
    CONTROLLED_STARTUP_REFUSED,
    LIVENESS_S,
    await_until,
    coordinator_returned,
    fake_simulator,
    start_when,
)
from tests.test_recovery_cancel_gate import _HeldWrite, _starts
from tests.test_recovery_launch import RecordedNGspice
from tests.test_recovery_launch_pool import _begin, _recoverable_job


class _HeldLaunch:
    """One case's launch, held on its thread before it does anything."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = threading.Event()
        self.returned = threading.Event()


class _Launches:
    """Holds the launch of every case until the test releases it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._loop = asyncio.get_running_loop()
        self._held: dict[tuple[str, str], _HeldLaunch] = {}
        self._holding = True
        launch = ExperimentRunner._submit_case_under_cancel_gate

        def held(runner: ExperimentRunner, execution: Any, case: Any, suffix: str) -> bool:
            hold = self._of_case(execution.job, case)
            self._loop.call_soon_threadsafe(hold.entered.set)
            hold.release.wait()
            try:
                return launch(runner, execution, case, suffix)
            finally:
                hold.returned.set()

        monkeypatch.setattr(ExperimentRunner, "_submit_case_under_cancel_gate", held)

    def of(self, job: ExperimentJob, index: int = 0) -> _HeldLaunch:
        """The launch of ``job``'s case ``index``."""
        return self._of_case(job, job.cases[index])

    def _of_case(self, job: ExperimentJob, case: ExperimentCase) -> _HeldLaunch:
        hold = self._held.setdefault((job.job_id, case.case_id), _HeldLaunch())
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


async def _submitted(
    state: SessionState, work_dir: Path, name: str, *, cases: int = 1, **execution: Any
) -> ExperimentJob:
    """A job of ``cases`` cases, admitted."""
    deck = work_dir / f"{name}.cir"
    deck.write_text("V1 1 0 1\nR1 1 0 1k\n.op\n.end\n", encoding="utf-8")
    args = RunExperimentsInput.model_validate(
        {
            "request_id": name,
            "circuits": [{"path": str(deck)}],
            "variations": (
                [{"kind": "assign", "assign": {"R1": [f"{n + 1}k" for n in range(cases)]}}]
                if cases > 1
                else []
            ),
            "execution": {"wait_s": 0, **execution},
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


def _launch_at_once(state: SessionState, limit: int) -> None:
    """The default limit depends on the machine's processors."""
    state.config = dataclasses.replace(state.config, max_parallel_sims=limit)


def _launch_two_at_once(state: SessionState) -> None:
    _launch_at_once(state, 2)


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
    held, and its launch never begins. The permits it held are back before the
    thread is free, and none of the other job's."""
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
            stopped = runner._executions[waiting.job_id]
            assert runner._launch_slots._value == 0
            await _stop(state_with_sim, runner, waiting)
            await asyncio.wait_for(runner.settled(waiting), LIVENESS_S)
            assert not launches.of(holding).returned.is_set()
            assert runner._launch_slots._value == 1
            assert stopped.semaphore._value == stopped.capacity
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


def _assert_every_permit_is_back(runner: ExperimentRunner, execution: Any) -> None:
    """The runner and the job have exactly as many free permits as their limits."""
    assert runner._launch_slots._value == runner.max_parallel
    assert runner._slots_claimed == 0
    assert execution.semaphore._value == execution.capacity


async def _assert_a_later_job_runs(
    state: SessionState, work_dir: Path, launches: _Launches, runner: ExperimentRunner
) -> None:
    launches.release_all()
    later = await _submitted(state, work_dir, "later")
    await coordinator_returned(state, later)
    assert later.status == "completed"
    assert list(state.runners._runners.values()) == [runner], "the later job ran on another runner"


@pytest.mark.parametrize("stopped_by", ["cancel", "deadline"])
async def test_a_job_stopped_while_it_launches_gives_its_permits_back(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
    stopped_by: str,
):
    """Three cases launch at the limit of three and two wait for the job's
    permits. The stop marks every case ended and then cancels its task, so the
    permits must not depend on the case's status."""
    submitted = fake_simulator(monkeypatch)
    _launch_at_once(state_with_sim, 3)
    execution_args: dict[str, Any] = {}
    launching = asyncio.Event()
    if stopped_by == "deadline":
        # timing: the bound under test, which starts once the cases are launching
        execution_args["job_deadline_s"] = 0.01
        start_when(
            monkeypatch,
            ExperimentRunner,
            "_deadline_watch",
            lambda *_: launching.is_set(),
            what="three launches",
        )
    job = await _submitted(state_with_sim, work_dir, "stopped", cases=5, **execution_args)
    runner = state_with_sim.runners.get_experiment_runner_for(job)
    assert runner is not None
    execution = runner._executions[job.job_id]
    for index in range(3):
        await asyncio.wait_for(launches.of(job, index).entered.wait(), LIVENESS_S)
    assert runner._launch_slots._value == execution.semaphore._value == 0
    launching.set()
    if stopped_by == "cancel":
        await _stop(state_with_sim, runner, job)
    await coordinator_returned(state_with_sim, job)
    launches.release_all()
    await asyncio.wait_for(state_with_sim.settled(), LIVENESS_S)

    assert submitted == []
    assert {case.failure_code for case in job.cases} == {
        "cancelled" if stopped_by == "cancel" else "job_deadline"
    }
    _assert_every_permit_is_back(runner, execution)
    await _assert_a_later_job_runs(state_with_sim, work_dir, launches, runner)


async def test_a_case_stopped_by_another_cases_refused_launch_gives_its_permits_back(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """Two cases launch. The first finds the job cancelled by another process
    and is refused, which stops the second while its launch is held."""
    submitted = fake_simulator(monkeypatch)
    _launch_two_at_once(state_with_sim)
    state_with_sim.job_registry.persist_enabled = True

    async def no_watch(_runner: ExperimentRunner, _execution: Any) -> None:
        """The refused launch is what finds the cancel here, not the poll."""

    monkeypatch.setattr(ExperimentRunner, "_external_cancel_watch", no_watch)
    job = await _submitted(state_with_sim, work_dir, "stopped", cases=2)
    runner = state_with_sim.runners.get_experiment_runner_for(job)
    assert runner is not None
    execution = runner._executions[job.job_id]
    for index in range(2):
        await asyncio.wait_for(launches.of(job, index).entered.wait(), LIVENESS_S)
    await state_with_sim.job_registry.drain_pending()
    assert await asyncio.to_thread(
        experiment_store.request_cancellation,
        job.job_id,
        state_with_sim.working_dir,
        job.control_token,
    )

    launches.of(job, 0).release.set()
    await coordinator_returned(state_with_sim, job)
    assert not launches.of(job, 1).returned.is_set()
    launches.release_all()
    await asyncio.wait_for(state_with_sim.settled(), LIVENESS_S)

    assert submitted == []
    assert [case.status for case in job.cases] == ["cancelled", "cancelled"]
    _assert_every_permit_is_back(runner, execution)
    await _assert_a_later_job_runs(state_with_sim, work_dir, launches, runner)


@pytest.mark.parametrize(
    "ending",
    ["runs to its end", "launch fails", "stopped while launching", "stopped while running"],
)
async def test_a_case_gives_its_permits_back_once(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
    ending: str,
):
    """Of two permits another job's launch holds one throughout, so the runner
    is never idle and never gets a fresh set of permits: what is free at the
    end is what this case gave back. Guards against a permit given back twice,
    which would raise the limit."""
    _launch_two_at_once(state_with_sim)
    exits: list[Any] = []
    fake_simulator(
        monkeypatch, delay_s=None if ending == "stopped while running" else 0.0, held=exits
    )

    async def kill(_runner: ExperimentRunner, _token: str) -> None:
        exits.pop()()

    monkeypatch.setattr(ExperimentRunner, "_kill_case", kill)
    if ending == "launch fails":

        def failing(*_args: Any, **_kwargs: Any) -> None:
            raise OSError("no such simulator")

        monkeypatch.setattr(ExperimentRunner, "submit_netlist", failing)
    runner, _other = await _launching(state_with_sim, work_dir, launches, "other")
    _runner, job = await _launching(state_with_sim, work_dir, launches, "ending")
    execution = runner._executions[job.job_id]
    assert runner._launch_slots._value == 0
    assert execution.semaphore._value == execution.capacity - 1
    if ending == "stopped while launching":
        await _stop(state_with_sim, runner, job)
    launches.of(job).release.set()
    if ending == "stopped while running":
        await await_until(lambda: job.cases[0].status == "running")
        await _stop(state_with_sim, runner, job)
    await coordinator_returned(state_with_sim, job)
    await asyncio.wait_for(runner.settled(job), LIVENESS_S)

    assert job.cases[0].failure_code == {
        "runs to its end": None,
        "launch fails": "submission_failed",
    }.get(ending, "cancelled")
    assert runner._launch_slots._value == 1
    assert runner._slots_claimed == 1
    assert execution.semaphore._value == execution.capacity


async def test_a_stopped_run_whose_end_cannot_be_recorded_gives_its_permits_back(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    launches: _Launches,
):
    """The simulator is killed and reports its exit, and the work that records
    how far it got then fails: the case's task ends with that error."""
    exits: list[Any] = []
    fake_simulator(monkeypatch, delay_s=None, held=exits)
    _launch_at_once(state_with_sim, 1)
    launches.release_all()

    async def kill(_runner: ExperimentRunner, _token: str) -> None:
        exits.pop()()

    def unreadable(*_args: Any, **_kwargs: Any) -> None:
        raise MemoryError

    monkeypatch.setattr(ExperimentRunner, "_kill_case", kill)
    monkeypatch.setattr(experiment_runner, "_read_raw_progress", unreadable)
    runner, job = await _launching(state_with_sim, work_dir, launches)
    execution = runner._executions[job.job_id]
    await await_until(lambda: job.cases[0].status == "running")
    await _stop(state_with_sim, runner, job)

    [task] = execution.case_tasks.values()
    assert isinstance(task.exception(), MemoryError)
    assert job.cases[0].status == "cancelled"
    _assert_every_permit_is_back(runner, execution)


@pytest.mark.skipif(CONTROLLED_STARTUP_REFUSED, reason=CONTROLLED_STARTUP_REASON)
async def test_a_recoverable_job_stopped_while_it_launches_gives_its_permits_back(
    state_with_sim: SessionState, monkeypatch: pytest.MonkeyPatch, launches: _Launches
):
    state = state_with_sim
    state.job_registry.persist_enabled = True
    started, _ = _starts(monkeypatch)

    def recoverable(name: str) -> tuple[ExperimentJob, Any]:
        return _recoverable_job(state, job_id=f"exp_{name}", request_id=name, cases=1)

    job, request = recoverable("stopped")
    assert job.output_folder is not None
    runner = state.runners.get_experiment_runner(
        asyncio.get_running_loop(), RecordedNGspice, job.output_folder.parent, 1
    )
    await _begin(runner, request, job)
    await asyncio.wait_for(launches.of(job).entered.wait(), LIVENESS_S)
    execution = runner._executions[job.job_id]
    await _stop(state, runner, job)
    launches.release_all()
    await asyncio.wait_for(state.settled(), LIVENESS_S)

    assert started == []
    assert job.status == "cancelled"
    _assert_every_permit_is_back(runner, execution)
    later, request = recoverable("later")
    await _begin(runner, request, later)
    await coordinator_returned(state, later)
    assert later.status == "completed"
