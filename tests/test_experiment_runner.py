"""Coordinator execution tests using callback-controlled mock simulations."""

from __future__ import annotations

import asyncio
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib import experiment_store, services
from ltspice_mcp.lib.deck_staging import sha256_file
from ltspice_mcp.lib.experiment_runner import (
    SPICELIB_TIMEOUT_MARGIN_S,
    ExperimentCancellationError,
    ExperimentRunner,
    ExperimentRunRequest,
    IdempotencyConflictError,
)
from ltspice_mcp.lib.experiment_types import (
    ExperimentCase,
    ManifestEntry,
    SourceRecord,
)
from ltspice_mcp.lib.raw_parser import read_partial_raw_progress
from ltspice_mcp.lib.runner_base import RunnerBase, RunOutcome, collect_run_outcome
from ltspice_mcp.lib.store import OwnerLiveness
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    SyncApi,
    await_until,
    job_done,
    ngspice_binary_raw,
    staged_decks,
    start_when,
)
from tests.test_completion_logs import captured_completion_facts, left_beside


class MockSimulator:
    """Simulator identity used only for runner construction and scoped kills."""


def _cases(work_dir: Path, count: int) -> tuple[list[ExperimentCase], list[SourceRecord]]:
    circuit = work_dir / "deck.cir"
    circuit.write_text("* deck\n.op\n.end\n")
    # The recorded digest is the file's real one: a replay checks the manifest
    # against the source on disk, so a fictional digest reads as an edited deck.
    digest = sha256_file(circuit)
    source = SourceRecord(
        circuit="deck",
        path=circuit,
        sha256=digest,
        staged_deck=circuit,
        manifest=[
            ManifestEntry(
                path=circuit,
                sha256=digest,
                staged=True,
                live=False,
                staged_path=circuit,
            )
        ],
        simulator="MockSimulator",
    )
    cases = [
        ExperimentCase(
            case_id=f"case_{index:04d}",
            run_index=index,
            circuit="deck",
            circuit_path=circuit,
            staged_deck=circuit,
            deck_sha256=f"deck-sha-{index}",
            assignments={"R1": f"{index + 1}k"},
        )
        for index in range(count)
    ]
    return cases, [source]


def _request(
    state: SessionState,
    work_dir: Path,
    *,
    request_id: str,
    count: int = 1,
    fingerprint: str = "a" * 64,
    max_parallel: int = 1,
    run_timeout_s: float | None = None,
    job_deadline_s: float | None = None,
    kill_grace_s: float = LIVENESS_S,
    analysis_callback=None,
    keep_partial_raw: bool = False,
) -> ExperimentRunRequest:
    return _request_and_cases(
        state,
        work_dir,
        request_id=request_id,
        count=count,
        fingerprint=fingerprint,
        max_parallel=max_parallel,
        run_timeout_s=run_timeout_s,
        job_deadline_s=job_deadline_s,
        kill_grace_s=kill_grace_s,
        keep_partial_raw=keep_partial_raw,
        analysis_callback=analysis_callback,
    )[0]


def _request_and_cases(
    state: SessionState,
    work_dir: Path,
    *,
    request_id: str,
    count: int = 1,
    fingerprint: str = "a" * 64,
    max_parallel: int = 1,
    run_timeout_s: float | None = None,
    job_deadline_s: float | None = None,
    kill_grace_s: float = LIVENESS_S,
    analysis_callback=None,
    keep_partial_raw: bool = False,
) -> tuple[ExperimentRunRequest, list[ExperimentCase]]:
    """The request and the cases it will stage, for a test that needs both.

    The request carries a staging pass rather than the decks themselves, so a
    test that wants to look at (or edit) a case before submitting takes it from
    here instead of off the request.
    """
    cases, sources = _cases(work_dir, count)
    request = ExperimentRunRequest(
        state=state,
        request_id=request_id,
        fingerprint=fingerprint,
        stage=staged_decks(cases, sources),
        simulator="MockSimulator",
        max_parallel=max_parallel,
        run_timeout_s=run_timeout_s,
        job_deadline_s=job_deadline_s,
        kill_grace_s=kill_grace_s,
        analysis_request={"recipes": []} if analysis_callback is not None else None,
        analysis_callback=analysis_callback,
        keep_partial_raw=keep_partial_raw,
    )
    return request, cases


def _controlled_submit(
    monkeypatch: pytest.MonkeyPatch,
    runner: ExperimentRunner,
    launches: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Fake the launch; ``launches``, when given, collects each call's keywords."""
    callbacks: dict[str, Any] = {}
    submissions: list[str] = []

    def submit(_netlist: Path, run_filename: str, callback, **kwargs):
        token = Path(run_filename).stem
        submissions.append(token)
        callbacks[token] = callback
        if launches is not None:
            launches.append(kwargs)
        return object()

    monkeypatch.setattr(runner, "submit_netlist", submit)
    return callbacks, submissions


def _success(work_dir: Path, token: str) -> RunOutcome:
    raw = work_dir / f"{token}.raw"
    log = work_dir / f"{token}.log"
    raw.write_bytes(b"Title: mock result")
    log.write_text("ok")
    return RunOutcome(str(raw), str(log), raw.stat().st_size, None)


async def _cancel_during_launch(
    state: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, list[str], str]:
    """Cancel a case while its worker thread is inside the simulator launch.

    This is the window the coordinator has to get right: the case is handed to
    a thread, the event loop is free, and the cancel arrives before the loop
    resumes. Blocking the fake submit reproduces that interleaving exactly
    rather than racing for it. A cancel landing here must still see a case that
    launched -- otherwise it reports a run that never started, skips the
    token-scoped kill, and the simulator finishes into an unclaimed artifact.
    """
    runner = ExperimentRunner(
        asyncio.get_running_loop(),
        MockSimulator,
        work_dir,
        max_parallel=1,
    )
    launching = threading.Event()
    release = threading.Event()
    callbacks: dict[str, Any] = {}
    submissions: list[str] = []

    def submit(_netlist: Path, run_filename: str, callback, **_kwargs):
        token = Path(run_filename).stem
        launching.set()
        release.wait(LIVENESS_S)
        submissions.append(token)
        callbacks[token] = callback
        return object()

    monkeypatch.setattr(runner, "submit_netlist", submit)
    killed: list[str] = []

    async def record_kill(token: str) -> None:
        killed.append(token)

    monkeypatch.setattr(runner, "_kill_case", record_kill)
    # One kill attempt; the kill grace then waits for the exit the test delivers after it.
    monkeypatch.setattr("ltspice_mcp.lib.experiment_runner.KILL_MAX_PASSES", 1)
    receipt = await asyncio.shield(
        runner.submit(_request(state, work_dir, request_id="cancel-mid-launch"))
    )
    await await_until(launching.is_set)
    cancel_task = asyncio.create_task(
        runner.cancel(receipt.job, control_token=receipt.control_token)
    )
    # Ordering has to be exact, so wait on the stop flag itself rather than on
    # a public symptom of it: the point of the test is what the coordinator
    # does with a cancel that arrives DURING the launch.
    execution = runner._executions[receipt.job.job_id]
    await await_until(execution.cancel_event.is_set)
    release.set()
    await await_until(lambda: bool(submissions))
    await await_until(lambda: bool(killed) or cancel_task.done())
    token = submissions[0]
    # The launched process reports exit either way; a coordinator that disowned
    # it simply has nowhere to put the news.
    callbacks[token](RunOutcome("", str(work_dir / f"{token}.fail"), 0, "killed"))
    await asyncio.wait_for(cancel_task, LIVENESS_S)
    assert await job_done(state, receipt.job)
    return receipt.job, killed, token


@pytest.mark.asyncio
class TestSubmitPrimitive:
    async def test_job_agnostic_submit_bridges_outcome_to_event_loop(
        self,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        loop = asyncio.get_running_loop()
        base = RunnerBase(loop, MockSimulator, work_dir, max_parallel=1)
        netlist = work_dir / "primitive.cir"
        raw = work_dir / "primitive.raw"
        log = work_dir / "primitive.log"
        netlist.write_text(".op\n.end\n")
        raw.write_bytes(b"Title: mock result")
        log.write_text("ok")
        calls: list[dict[str, Any]] = []

        class FakeHandle:
            def run(self, _netlist: str, **kwargs):
                calls.append(kwargs)
                kwargs["callback"](raw, log)

        monkeypatch.setattr(base, "_build_sim_runner", lambda **_kwargs: FakeHandle())
        received: asyncio.Future[RunOutcome] = loop.create_future()
        handle = await asyncio.to_thread(
            base.submit_netlist,
            netlist,
            "case-token.cir",
            received.set_result,
        )
        outcome = await asyncio.wait_for(received, LIVENESS_S)
        assert isinstance(handle, FakeHandle)
        assert outcome.raw_file == str(raw)
        assert calls[0]["run_filename"] == "case-token.cir"
        assert calls[0]["callback_on_error"] is True
        assert calls[0]["exe_log"] is True

    async def test_submitted_runner_outlives_a_caller_that_discards_it(
        self,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """spicelib's SimRunner.__del__ calls wait_completion().

        So a caller that drops the returned runner has its thread pinned in
        the destructor for the whole simulation — the coroutine that submitted
        never resumes, never reaches the code watching for a cancellation, and
        the run cannot be stopped. Submission has to survive being called for
        its side effect, which is how the experiment coordinator calls it.
        """
        base = RunnerBase(asyncio.get_running_loop(), MockSimulator, work_dir, max_parallel=1)
        netlist = work_dir / "discarded.cir"
        netlist.write_text(".op\n.end\n")
        raw, log = work_dir / "discarded.raw", work_dir / "discarded.log"
        raw.write_bytes(b"Title: mock result")
        log.write_text("ok")
        simulating = threading.Event()
        finish = threading.Event()
        destroyed = threading.Event()
        threads: list[threading.Thread] = []

        class FakeSimRunner:
            def __init__(self) -> None:
                self.active_tasks: list[threading.Thread] = []

            def run(self, _netlist: str, **kwargs):
                callback = kwargs["callback"]

                # A closure, not a bound method: spicelib's RunTask does not
                # reference the SimRunner that started it, so a fake that does
                # would keep itself alive and pass on its own.
                def simulate() -> None:
                    simulating.set()
                    finish.wait(LIVENESS_S)
                    callback(raw, log)

                task = threading.Thread(target=simulate)
                self.active_tasks.append(task)
                threads.append(task)
                task.start()

            def __del__(self) -> None:
                destroyed.set()

        monkeypatch.setattr(base, "_build_sim_runner", lambda **_kwargs: FakeSimRunner())

        def submit_and_discard(token: str) -> None:
            base.submit_netlist(netlist, token, lambda _outcome: None)

        await asyncio.to_thread(submit_and_discard, "kept.cir")
        await await_until(simulating.is_set)
        assert not destroyed.is_set()

        # Released once its thread is done, so a long session does not hoard
        # one runner per run.
        finish.set()
        await await_until(lambda: not threads[0].is_alive())
        await asyncio.to_thread(submit_and_discard, "next.cir")
        assert destroyed.is_set()


def _capturing_submit(
    monkeypatch: pytest.MonkeyPatch,
    runner: ExperimentRunner,
) -> tuple[dict[str, Any], list[tuple[Path, bytes]]]:
    """Like ``_controlled_submit``, but also snapshots the deck AS SUBMITTED.

    The bytes are read inside the fake submit because a generated runnable copy
    is deleted the moment submit returns — reading it afterwards would find
    nothing and prove only that the file is gone.
    """
    callbacks: dict[str, Any] = {}
    submitted: list[tuple[Path, bytes]] = []

    def submit(netlist: Path, run_filename: str, callback, **_kwargs):
        submitted.append((netlist, netlist.read_bytes()))
        callbacks[Path(run_filename).stem] = callback
        return object()

    monkeypatch.setattr(runner, "submit_netlist", submit)
    return callbacks, submitted


@pytest.mark.asyncio
class TestLogopinfoInjection:
    """An LTspice ``.op`` case must reach the simulator with ``.options
    logopinfo``, or its log carries no per-device operating-point block and
    gm/vth/vdsat read back empty. The experiments path is the consolidated
    profile's only execution path, so the injection the single-run path already
    does has to happen here too — at submit time, on a copy, because the staged
    deck and its recorded digest are what replay and provenance compare against.
    """

    async def test_ltspice_op_case_submits_augmented_copy_leaving_staged_deck_intact(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # An LTspice that needs the option, whichever one this machine has.
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            rec.launcher("ltspice26"),
            work_dir,
            max_parallel=1,
        )
        callbacks, submitted = _capturing_submit(monkeypatch, runner)
        request, cases = _request_and_cases(state_no_sim, work_dir, request_id="logopinfo-op")
        case = cases[0]
        staged = case.staged_deck
        staged_bytes = staged.read_bytes()
        case.deck_sha256 = sha256_file(staged)

        receipt = await asyncio.shield(runner.submit(request))
        await await_until(lambda: len(submitted) == 1)
        run_deck, run_bytes = submitted[0]

        assert run_deck != staged
        assert b".options logopinfo" in run_bytes
        # The staged deck is byte-identical and still hashes to what the record
        # pins — an idempotent replay compares against exactly these.
        assert staged.read_bytes() == staged_bytes
        assert sha256_file(staged) == case.deck_sha256

        token = next(iter(callbacks))
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.completeness.produced == 1
        # The augmented copy is per-case scratch, removed on the launching
        # thread once submit returns. The case runs only after that thread has
        # returned, so by the time the job is done the copy is gone; checked
        # any earlier, the removal may not have happened yet.
        assert not run_deck.exists()

    async def test_non_ltspice_case_is_submitted_unmodified(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        # ngspice reads device params off @dev[param] raw traces and has no
        # logopinfo option, so its decks must reach the simulator untouched.
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submitted = _capturing_submit(monkeypatch, runner)
        request, cases = _request_and_cases(state_no_sim, work_dir, request_id="logopinfo-ngspice")
        staged = cases[0].staged_deck

        receipt = await asyncio.shield(runner.submit(request))
        await await_until(lambda: len(submitted) == 1)
        run_deck, run_bytes = submitted[0]

        assert run_deck == staged
        assert b"logopinfo" not in run_bytes.lower()
        token = next(iter(callbacks))
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)


class TestArtifactCleanup:
    def test_case_cleanup_unlinks_exact_heavy_artifacts_only(self, work_dir: Path):
        runner = ExperimentRunner(
            asyncio.new_event_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        try:
            case = _cases(work_dir, 1)[0][0]
            case.run_token = "exp_case_0"
            # The job names its own artifact directory; cleanup reconstructs
            # the paths inside it, not beside the runner's output folder.
            job = SimpleNamespace(job_id="exp_cleanup", output_folder=work_dir, recovery=None)
            case.log_file = work_dir / f"{case.run_token}.fail"
            run_netlist = work_dir / f"{case.run_token}.cir"
            raw = work_dir / f"{case.run_token}.raw"
            # What a transient and a frequency response analysis also write.
            beside = [work_dir / f"{case.run_token}.{kind}.raw" for kind in ("op", "fra_1")]
            unrelated = work_dir / f"{case.run_token}.tmp"
            run_netlist.write_text(".op\n.end\n")
            for heavy in (raw, *beside):
                heavy.write_bytes(b"partial")
            case.log_file.write_text("killed")
            unrelated.write_text("keep")

            runner._remove_case_artifacts(job, case)  # type: ignore[arg-type]

            assert not run_netlist.exists()
            assert not raw.exists()
            assert not any(path.exists() for path in beside)
            assert case.log_file.exists()
            assert unrelated.exists()
        finally:
            runner.loop.close()


@pytest.mark.asyncio
class TestExperimentSubmission:
    async def test_receipt_is_durable_and_cases_submit_after_registration(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        request = _request(state_no_sim, work_dir, request_id="durable-receipt")

        receipt = await asyncio.shield(runner.submit(request))
        assert receipt.job.job_id in state_no_sim.all_jobs
        assert receipt.job.store_path.is_file()
        assert submissions == []
        index = experiment_store.load_request_index(request.request_id, work_dir)
        assert index is not None
        assert index["job_id"] == receipt.job.job_id
        await await_until(lambda: len(submissions) == 1)
        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.status == "completed"
        assert receipt.job.completeness.produced == 1

    async def test_matching_replay_returns_same_job_and_control_token_without_resubmit(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        first_request = _request(state_no_sim, work_dir, request_id="replay-request")
        first = await asyncio.shield(runner.submit(first_request))
        await await_until(lambda: len(submissions) == 1)

        replay_request = _request(state_no_sim, work_dir, request_id="replay-request")
        replay = await asyncio.shield(runner.submit(replay_request))
        assert replay.replayed
        assert replay.job is first.job
        assert replay.control_token == first.control_token
        # The replay leaves the record as it was.
        assert not any(item["code"] == "idempotent_replay" for item in replay.job.observations)
        assert len(submissions) == 1

        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, first.job)

    async def test_same_request_id_different_fingerprint_conflicts(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        first = await asyncio.shield(
            runner.submit(_request(state_no_sim, work_dir, request_id="conflict"))
        )
        await await_until(lambda: len(submissions) == 1)
        with pytest.raises(IdempotencyConflictError, match="different request payload"):
            await asyncio.shield(
                runner.submit(
                    _request(
                        state_no_sim,
                        work_dir,
                        request_id="conflict",
                        fingerprint="b" * 64,
                    )
                )
            )
        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, first.job)

    async def test_transport_cancel_during_barrier_does_not_cancel_durable_job(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        request = _request(state_no_sim, work_dir, request_id="cancelled-dwell")
        entered = threading.Event()
        release = threading.Event()
        original = runner._durable_barrier

        async def blocked_barrier(run_request):
            entered.set()
            # Wait off the loop: the barrier now runs as part of the pipeline
            # coroutine, so blocking here would stall the whole test.
            if not await asyncio.to_thread(release.wait, LIVENESS_S):
                raise TimeoutError("test barrier was not released")
            return await original(run_request)

        monkeypatch.setattr(runner, "_durable_barrier", blocked_barrier)

        async def handler_dwell():
            return await asyncio.shield(runner.submit(request))

        handler = asyncio.create_task(handler_dwell())
        assert await asyncio.to_thread(entered.wait, LIVENESS_S)
        handler.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await handler

        await await_until(
            lambda: experiment_store.load_request_index(request.request_id, work_dir) is not None
        )
        index = experiment_store.load_request_index(request.request_id, work_dir)
        assert index is not None
        await await_until(lambda: len(submissions) == 1)
        persisted = experiment_store.load_job(str(index["job_id"]), work_dir)
        assert persisted is not None
        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        local_job = state_no_sim.all_jobs[str(index["job_id"])]
        assert await job_done(state_no_sim, local_job)


@pytest.mark.asyncio
class TestCaseConcurrencyAndTimeouts:
    async def test_case_progress_persistence_uses_sparse_checkpoints(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=40,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        # Tag each persist with whether a case-progress checkpoint made it; the
        # real checkpoint still runs.
        persisted: list[tuple[str, bool]] = []
        case_events = 0
        in_checkpoint = False
        real_checkpoint = runner._checkpoint_case_transition

        def counting_checkpoint(execution) -> None:
            nonlocal case_events, in_checkpoint
            case_events += 1
            in_checkpoint = True
            try:
                real_checkpoint(execution)
            finally:
                in_checkpoint = False

        monkeypatch.setattr(runner, "_checkpoint_case_transition", counting_checkpoint)
        monkeypatch.setattr(
            state_no_sim,
            "persist_job",
            lambda job: persisted.append((job.status, in_checkpoint)),
        )

        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="sparse-case-persistence",
                    count=40,
                    max_parallel=40,
                )
            )
        )
        await await_until(lambda: len(submissions) == 40)
        for token in submissions:
            callbacks[token](_success(work_dir, token))

        assert await job_done(state_no_sim, receipt.job)
        # Every case starts and finishes, and progress is written once per
        # total // 20 case events (every second event for 40 cases).
        assert case_events >= 2 * 40
        checkpoint_writes = sum(1 for _, from_checkpoint in persisted if from_checkpoint)
        assert checkpoint_writes == case_events // max(1, 40 // 20)
        assert persisted[-1][0] == "completed"

    async def test_one_runner_caps_cases_across_concurrent_jobs(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """The concurrency cap belongs to the runner, not to one job's share of it.

        Every experiment used to get a private semaphore and nothing else
        bounded a launch, so a server capped at one simulator process launched
        one process PER JOB: three concurrent run_experiments calls meant three
        simulators. The per-job semaphore still divides a job's own share; the
        runner's is what the machine is actually protected by.
        """
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)

        first = await asyncio.shield(
            runner.submit(_request(state_no_sim, work_dir, request_id="shared-cap-first"))
        )
        second = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="shared-cap-second",
                    fingerprint="b" * 64,
                )
            )
        )
        await await_until(lambda: len(submissions) == 1)
        # The second job's case is parked on the runner's one permit, not
        # launched: it is waiting for the permit the first case holds.
        await await_until(lambda: len(runner._launch_slots._waiters or ()) == 1)
        assert len(submissions) == 1

        callbacks[submissions[0]](_success(work_dir, submissions[0]))
        await await_until(lambda: len(submissions) == 2)
        callbacks[submissions[1]](_success(work_dir, submissions[1]))

        assert await job_done(state_no_sim, first.job)
        assert await job_done(state_no_sim, second.job)
        assert first.job.completeness.produced == 1
        assert second.job.completeness.produced == 1

    async def test_a_job_cannot_raise_its_share_above_the_runner_cap(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """max_parallel on a request lowers a job's share; it never raises the cap."""
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="cap-override",
                    count=3,
                    max_parallel=3,
                )
            )
        )
        execution = runner._executions[receipt.job.job_id]
        await await_until(lambda: len(submissions) == 1)
        # The other two cases are parked on the job's share, which the runner's
        # cap lowered to one, not launched.
        await await_until(lambda: len(execution.semaphore._waiters or ()) == 2)
        assert len(submissions) == 1
        assert execution.capacity == 1

        for index in range(3):
            await await_until(lambda wanted=index + 1: len(submissions) == wanted)
            token = submissions[index]
            callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.completeness.produced == 3

    async def test_semaphore_is_held_from_submission_until_callback(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="semaphore-hold",
                    count=2,
                    max_parallel=1,
                )
            )
        )
        # The stub records a submission in the worker thread; the job's count
        # is stamped on the loop a hop later, so wait on the count itself.
        await await_until(lambda: receipt.job.completeness.submitted == 1)
        execution = runner._executions[receipt.job.job_id]
        assert execution.semaphore._value == 0
        assert len(execution.slots_held) == 1
        assert len(submissions) == 1

        first = submissions[0]
        callbacks[first](_success(work_dir, first))
        await await_until(lambda: receipt.job.completeness.submitted == 2)
        second = submissions[1]
        callbacks[second](_success(work_dir, second))
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.completeness.produced == 2

    # asyncio fires a timer up to one clock resolution early, 15.6 ms on Windows,
    # so the loop clock can read short of a deadline the kill grace already ran
    # to. The coarse case shows every platform what Windows does.
    @pytest.mark.parametrize("clock_resolution", [None, 0.015625], ids=["native", "windows"])
    async def test_run_timeout_retains_permit_until_late_callback(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        clock_resolution: float | None,
    ):
        loop = asyncio.get_running_loop()
        if clock_resolution is not None:
            monkeypatch.setattr(loop, "_clock_resolution", clock_resolution)
        runner = ExperimentRunner(loop, MockSimulator, work_dir, max_parallel=1)
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        kill_started = asyncio.Event()
        kills: list[str] = []

        async def no_kill(token: str) -> None:
            kills.append(token)
            kill_started.set()

        monkeypatch.setattr(runner, "_kill_case", no_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="run-timeout",
                    # timing: the bounds under test; the run never exits and its kill does nothing
                    run_timeout_s=0.01,
                    kill_grace_s=0.01,
                )
            )
        )
        assert await job_done(state_no_sim, receipt.job)
        execution = runner._executions[receipt.job.job_id]
        case = receipt.job.cases[0]
        assert case.failure_code == "kill_unconfirmed"
        assert case.case_id in execution.retained_slots
        assert execution.semaphore._value == 0
        assert runner._launch_slots._value == 0
        assert receipt.job.status == "completed_with_failures"

        token = submissions[0]
        assert kills == [token]
        assert await runner.cancel(receipt.job, control_token=receipt.control_token) == []
        assert kills == [token, token]
        raw = work_dir / f"{token}.raw"
        raw.write_bytes(b"partial")
        # The late exit's log says something, and is read once the run lands.
        log = work_dir / f"{token}.log"
        shutil.copy(FIXTURES_DIR / "ltspice_recorded/ltspice26/log/unknown_model_param.log", log)
        callbacks[token](RunOutcome(str(raw), str(log), 0, "killed"))
        await runner.settled(receipt.job)
        assert case.case_id not in execution.retained_slots
        assert not raw.exists()
        assert execution.semaphore._value == 1
        assert runner._launch_slots._value == 1
        assert any(item["code"] == "late_simulator_exit" for item in case.observations)
        assert case.log_diagnostics is not None
        assert [entry["code"] for entry in case.log_diagnostics["diagnostics"]] == [
            "unknown_model_parameter"
        ]
        assert receipt.job.completeness.failed == 1

    async def test_run_timeout_callback_within_grace_releases_capacity(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        kill_started = asyncio.Event()

        async def record_kill(_token: str) -> None:
            kill_started.set()

        monkeypatch.setattr(runner, "_kill_case", record_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="run-timeout-grace",
                    # timing: the run timeout under test; the run never exits on its own
                    run_timeout_s=0.01,
                )
            )
        )
        await asyncio.wait_for(kill_started.wait(), LIVENESS_S)
        token = submissions[0]
        raw = work_dir / f"{token}.raw"
        raw.write_bytes(b"partial")
        callbacks[token](
            RunOutcome(
                str(raw),
                str(work_dir / f"{token}.fail"),
                raw.stat().st_size,
                "killed",
            )
        )

        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.cases[0].failure_code == "run_timeout"
        assert receipt.job.cases[0].raw_file is None
        # Execution cleanup runs after the job is done, past the watcher-task
        # cancellation awaits — poll instead of asserting synchronously.
        await await_until(lambda: runner._executions.get(receipt.job.job_id) is None)
        assert not await asyncio.to_thread(raw.exists)

    async def test_all_zombie_capacity_fails_queued_cases_without_overlaunch(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        _callbacks, submissions = _controlled_submit(monkeypatch, runner)

        async def no_kill(_token: str) -> None:
            return None

        monkeypatch.setattr(runner, "_kill_case", no_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="capacity-backstop",
                    count=3,
                    max_parallel=1,
                    # timing: the bounds under test; the run never exits and its kill does nothing
                    run_timeout_s=0.01,
                    kill_grace_s=0.01,
                )
            )
        )
        assert await job_done(state_no_sim, receipt.job)
        assert len(submissions) == 1
        assert receipt.job.completeness.submitted == 1
        assert receipt.job.completeness.failed == 3
        assert {case.failure_code for case in receipt.job.cases} == {
            "kill_unconfirmed",
            "kill_unconfirmed_capacity",
        }
        assert receipt.job.completeness.terminal == receipt.job.completeness.expanded

    async def test_job_deadline_stops_active_and_queued_cases(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        _callbacks, submissions = _controlled_submit(monkeypatch, runner)

        async def no_kill(_token: str) -> None:
            return None

        analysis_started = False

        async def analyze(_job):
            nonlocal analysis_started
            analysis_started = True
            return {}

        monkeypatch.setattr(runner, "_kill_case", no_kill)
        # The deadline counts from once the first case is running, so it finds
        # one case active and one queued however long the launch took.
        start_when(
            monkeypatch,
            runner,
            "_deadline_watch",
            lambda *_: len(submissions) == 1,
            what="the first case to launch",
        )
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="job-deadline",
                    count=2,
                    max_parallel=1,
                    # timing: the bounds under test; the launched run never exits, its kill
                    # does nothing, and the queued case waits on the permit that run holds
                    job_deadline_s=0.1,
                    kill_grace_s=0.01,
                    analysis_callback=analyze,
                )
            )
        )
        assert await job_done(state_no_sim, receipt.job)
        assert len(submissions) == 1
        assert receipt.job.status == "completed_with_failures"
        assert receipt.job.completeness.failed == 2
        assert receipt.job.analysis.status == "cancelled"
        assert not analysis_started
        assert any(item["code"] == "job_deadline" for item in receipt.job.observations)
        assert {case.failure_code for case in receipt.job.cases} == {
            "kill_unconfirmed",
            "job_deadline",
        }


def _partial_ngspice_raw(times: list[float]) -> bytes:
    """A killed ngspice transient: unpatched count, whole records, a torn one."""
    return ngspice_binary_raw([(time, 0.5) for time in times], ["time", "v(out)"], tail=b"\0" * 11)


def _deliver_killed_run(
    callback: Any,
    run_dir: Path,
    token: str,
    *,
    log_text: str = "Circuit: deck\n",
    raw: bytes | None = None,
) -> None:
    """Leave what a killed run leaves, and report it the way spicelib does.

    A ``.fail`` log (spicelib renames it on a nonzero exit), the partial raw if
    any, and the outcome the real collector builds: no raw reported, exit -9.
    """
    fail_log = run_dir / f"{token}.fail"
    fail_log.write_text(log_text)
    if raw is not None:
        (run_dir / f"{token}.raw").write_bytes(raw)
    callback(
        collect_run_outcome(
            "",
            str(fail_log),
            exit_code=-9,
            left=left_beside(fail_log),
            logs=captured_completion_facts(run_dir, fail_log),
        )
    )


@pytest.mark.asyncio
class TestStoppedCaseRecord:
    """What a case the coordinator stopped keeps of the run it killed.

    The outcome handed to the callback is the one the real collector builds for
    a killed run: spicelib reports no raw for a nonzero exit and has renamed
    the log to ``.fail``.
    """

    async def _timed_out(
        self,
        state: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        request_id: str,
        # timing: the run timeout under test; the run never exits on its own
        run_timeout_s: float | None = 0.01,
        log_text: str = "Circuit: deck\n",
        raw: bytes | None = None,
        keep_partial_raw: bool = False,
    ):
        runner = ExperimentRunner(asyncio.get_running_loop(), MockSimulator, work_dir, 1)
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        kill_started = asyncio.Event()

        async def record_kill(_token: str) -> None:
            kill_started.set()

        monkeypatch.setattr(runner, "_kill_case", record_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state,
                    work_dir,
                    request_id=request_id,
                    run_timeout_s=run_timeout_s,
                    keep_partial_raw=keep_partial_raw,
                )
            )
        )
        await asyncio.wait_for(kill_started.wait(), LIVENESS_S)
        token = submissions[0]
        assert receipt.job.output_folder is not None
        _deliver_killed_run(
            callbacks[token], receipt.job.output_folder, token, log_text=log_text, raw=raw
        )
        assert await job_done(state, receipt.job)
        return receipt.job

    async def test_run_timeout_keeps_the_killed_runs_diagnostics(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-diagnostics",
            log_text=(
                "Circuit: deck\nTime step too small; time = 1.700000e-05, timestep = 1.2000e-19\n"
            ),
        )
        case = job.cases[0]

        assert case.failure_code == "run_timeout"
        assert case.error == "Case stopped because the run timeout of 0.01s elapsed"
        evidence = case.failure_evidence
        assert evidence is not None
        assert evidence["run_timeout_s"] == 0.01
        assert evidence["run_timeout_source"] == "request"
        assert evidence["exit_code"] == -9
        assert evidence["log_failure_code"] == "convergence_failed"
        assert "Time step too small" in evidence["log_excerpt"]
        assert job.failures[-1]["evidence"] == evidence

    async def test_a_log_naming_no_cause_adds_no_classification(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        job = await self._timed_out(
            state_no_sim, work_dir, monkeypatch, request_id="timeout-quiet-log"
        )
        evidence = job.cases[0].failure_evidence

        assert evidence is not None
        assert "log_failure_code" not in evidence
        assert evidence["exit_code"] == -9

    async def test_partial_raw_is_read_for_progress_before_it_is_removed(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        times = [0.0, 1e-6, 2e-6, 3e-6]
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-progress",
            raw=_partial_ngspice_raw(times),
        )
        case = job.cases[0]
        assert job.output_folder is not None
        raw = job.output_folder / f"{case.run_token}.raw"

        progress = [item for item in case.observations if item["code"] == "partial_progress"]
        assert len(progress) == 1
        evidence = progress[0]["evidence"]
        assert evidence["case_id"] == case.case_id
        assert evidence["raw_present"] is True
        assert (evidence["plot"], evidence["axis"]) == ("Transient Analysis", "time")
        assert evidence["points"] == 4
        assert evidence["last_axis_value"] == pytest.approx(3e-6)
        assert case.case_id in progress[0]["detail"]
        # The raw was there when it was read, and the record says it is gone.
        assert evidence["raw_kept"] is False
        assert "The raw is removed" in progress[0]["detail"]
        assert not await asyncio.to_thread(raw.exists)

    async def test_a_kept_partial_raw_is_cut_named_and_readable(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """keep_partial_raw keeps the raw a stopped case left, cut to its whole
        points under a count a full read accepts, and names it in the case's
        evidence and row; reads of the case take it and say where it ends."""
        times = [0.0, 1e-6, 2e-6, 3e-6]
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-keep-partial",
            raw=_partial_ngspice_raw(times),
            keep_partial_raw=True,
        )
        case = job.cases[0]
        assert job.output_folder is not None
        raw = job.output_folder / f"{case.run_token}.raw"

        assert case.status == "failed" and case.failure_code == "run_timeout"
        assert case.raw_file == raw
        assert case.failure_evidence is not None
        held = case.failure_evidence["partial_raw"]
        assert (held["points"], held["axis"]) == (4, "time")
        assert held["last_axis_value"] == pytest.approx(3e-6)
        assert job.failures[-1]["evidence"]["partial_raw"] == held
        cut = await asyncio.to_thread(read_partial_raw_progress, raw, "ngspice")
        assert cut is not None and cut.points == 4
        [progress] = [item for item in case.observations if item["code"] == "partial_progress"]
        assert progress["evidence"]["raw_kept"] is True
        assert "reads of this case take it" in progress["detail"]

        context = await services.experiment_run_context(job, state_no_sim, case_id=case.case_id)
        assert context.raw == raw
        [read] = context.observations
        assert read["code"] == "partial_raw"
        assert read["evidence"]["points"] == 4
        assert read["evidence"]["last_axis_value"] == pytest.approx(3e-6)

    async def test_a_kept_ltspice_raw_reads_the_same_points_by_job_and_copied_out(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """LTspice 26's killed stepped transient (``raw/tran_step_killed``)
        declares 6077 points and holds 6418 whole records and part of one
        more. Kept, it is cut to the 6077 points a read by path reads of the
        uncut file; read by its job and copied out with its log, it holds the
        same samples. How far the run
        got still counts every whole record."""
        recorded = rec.recorded("ltspice26", "raw/tran_step_killed.raw")
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-keep-ltspice",
            raw=recorded.read_bytes(),
            log_text=rec.recorded("ltspice26", "raw/tran_step_killed.log").read_text("ascii"),
            keep_partial_raw=True,
        )
        case = job.cases[0]
        assert case.raw_file is not None
        [progress] = [item for item in case.observations if item["code"] == "partial_progress"]
        assert progress["evidence"]["points"] == 6418
        assert case.failure_evidence is not None
        assert case.failure_evidence["partial_raw"]["points"] == 6077

        api = SyncApi(state_no_sim)
        by_job = await asyncio.to_thread(api.load_raw, job_id=job.job_id, case_id=case.case_id)
        out = work_dir / "out"
        out.mkdir()
        shutil.copyfile(case.raw_file, out / "x.raw")
        shutil.copyfile(rec.recorded("ltspice26", "raw/tran_step_killed.log"), out / "x.log")
        copied = await asyncio.to_thread(api.load_raw, str(out / "x.raw"))
        uncut = work_dir / "uncut"
        uncut.mkdir()
        shutil.copyfile(recorded, uncut / "x.raw")
        shutil.copyfile(rec.recorded("ltspice26", "raw/tran_step_killed.log"), uncut / "x.log")
        by_path = await asyncio.to_thread(api.load_raw, str(uncut / "x.raw"))
        for read in (by_job, copied, by_path):
            assert read.step_count == 2
            held = [np.asarray(read.trace("V(n40)", step=step)) for step in range(2)]
            assert sum(len(values) for values in held) == 6077
            for step in range(2):
                np.testing.assert_array_equal(
                    held[step], np.asarray(by_path.trace("V(n40)", step=step))
                )

    async def test_without_keep_partial_raw_a_stopped_case_is_not_readable(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-no-keep",
            raw=_partial_ngspice_raw([0.0, 1e-6]),
        )
        case = job.cases[0]

        assert case.raw_file is None
        assert "partial_raw" not in (case.failure_evidence or {})
        # Nor is the raw it deleted named.
        assert not {"raw_left", "raw_left_holds"} & set(case.failure_evidence or {})
        with pytest.raises(ResultError, match="did not count as produced, so no read of the job"):
            await services.experiment_run_context(job, state_no_sim, case_id=case.case_id)

    async def test_a_raw_with_no_whole_point_is_not_kept(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-keep-nothing",
            raw=_partial_ngspice_raw([]),
            keep_partial_raw=True,
        )
        case = job.cases[0]
        assert job.output_folder is not None

        assert case.raw_file is None
        assert "partial_raw" not in (case.failure_evidence or {})
        assert not await asyncio.to_thread((job.output_folder / f"{case.run_token}.raw").exists)

    async def test_no_raw_on_disk_is_reported_as_such(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        job = await self._timed_out(
            state_no_sim, work_dir, monkeypatch, request_id="timeout-no-raw"
        )

        progress = [
            item for item in job.cases[0].observations if item["code"] == "partial_progress"
        ]
        assert len(progress) == 1
        assert progress[0]["evidence"]["raw_present"] is False
        assert progress[0]["evidence"]["raw_kept"] is False
        assert progress[0]["evidence"]["points"] == 0

    async def test_server_default_bounds_a_request_that_sets_no_timeout(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        state_no_sim.config.run_timeout = 0.05
        job = await self._timed_out(
            state_no_sim,
            work_dir,
            monkeypatch,
            request_id="timeout-server-default",
            run_timeout_s=None,
        )
        case = job.cases[0]

        assert case.failure_code == "run_timeout"
        assert case.failure_evidence is not None
        assert case.failure_evidence["run_timeout_s"] == 0.05
        assert case.failure_evidence["run_timeout_source"] == "server_default"
        assert "(the server default)" in (case.error or "")

    async def test_spicelib_bound_sits_past_the_coordinators_own(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(asyncio.get_running_loop(), MockSimulator, work_dir, 1)
        launches: list[dict[str, Any]] = []
        callbacks, _submissions = _controlled_submit(monkeypatch, runner, launches)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="spicelib-bound",
                    run_timeout_s=30.0,
                    # timing: data; read back in the bound handed to spicelib, and nothing is killed
                    kill_grace_s=2.0,
                )
            )
        )
        await await_until(lambda: bool(launches))
        token = next(iter(callbacks))
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)

        assert launches[0]["timeout_s"] == 30.0 + 2.0 + SPICELIB_TIMEOUT_MARGIN_S

    async def test_nothing_bounds_a_case_unless_something_sets_a_timeout(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """No request timeout and no [simulation] run_timeout: the case runs on.

        ``[simulation] timeout`` bounds netlist export only; set low here, it
        must not reach the case.
        """
        state_no_sim.config.default_timeout = 0.01
        runner = ExperimentRunner(asyncio.get_running_loop(), MockSimulator, work_dir, 1)
        launches: list[dict[str, Any]] = []
        callbacks, _submissions = _controlled_submit(monkeypatch, runner, launches)
        kills: list[str] = []

        async def record_kill(token: str) -> None:
            kills.append(token)

        monkeypatch.setattr(runner, "_kill_case", record_kill)
        receipt = await asyncio.shield(
            runner.submit(_request(state_no_sim, work_dir, request_id="no-default-timeout"))
        )
        await await_until(lambda: bool(launches))
        # timing: a negative window; a bound, had one been set, could fire here
        await asyncio.sleep(0.2)
        assert kills == []
        assert launches[0]["timeout_s"] is None
        token = next(iter(callbacks))
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.cases[0].status == "produced"

    async def test_a_simulator_the_first_kill_missed_is_killed_by_the_next(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A stop landing between launch and spawn finds no process on its first scan."""
        runner = ExperimentRunner(asyncio.get_running_loop(), MockSimulator, work_dir, 1)
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        kills: list[str] = []
        run_dirs: list[Path] = []

        async def kill(token: str) -> None:
            kills.append(token)
            if len(kills) == 2:
                # The simulator exists by the second scan, and this kill ends it.
                _deliver_killed_run(callbacks[token], run_dirs[0], token)

        monkeypatch.setattr(runner, "_kill_case", kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="kill-rescan",
                    # timing: the run timeout under test; the run exits only when killed
                    run_timeout_s=0.01,
                )
            )
        )
        assert receipt.job.output_folder is not None
        run_dirs.append(receipt.job.output_folder)

        assert await job_done(state_no_sim, receipt.job)
        case = receipt.job.cases[0]
        assert kills == [submissions[0], submissions[0]]
        assert case.failure_code == "run_timeout"
        # Exit confirmed, so no permit is held back for it.
        await await_until(lambda: runner._executions.get(receipt.job.job_id) is None)

    async def test_late_exit_records_progress_and_the_bound_that_applied(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(asyncio.get_running_loop(), MockSimulator, work_dir, 1)
        callbacks, submissions = _controlled_submit(monkeypatch, runner)

        async def no_kill(_token: str) -> None:
            return None

        monkeypatch.setattr(runner, "_kill_case", no_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="late-exit-progress",
                    # timing: the bounds under test; the run never exits and its kill does nothing
                    run_timeout_s=0.01,
                    kill_grace_s=0.01,
                )
            )
        )
        assert await job_done(state_no_sim, receipt.job)
        case = receipt.job.cases[0]
        assert case.failure_code == "kill_unconfirmed"
        # timing: data; the bounds the request set, as the case records them
        assert case.failure_evidence == {
            "stop_reason": "run_timeout",
            "run_timeout_s": 0.01,
            "run_timeout_source": "request",
            "kill_grace_s": 0.01,
        }

        token = submissions[0]
        run_dir = receipt.job.output_folder
        assert run_dir is not None
        raw = run_dir / f"{token}.raw"
        _deliver_killed_run(
            callbacks[token], run_dir, token, raw=_partial_ngspice_raw([0.0, 5e-7, 1e-6])
        )
        await runner.settled(receipt.job)

        assert not raw.exists()
        progress = [item for item in case.observations if item["code"] == "partial_progress"]
        assert len(progress) == 1
        assert progress[0]["evidence"]["points"] == 3
        assert progress[0]["evidence"]["last_axis_value"] == pytest.approx(1e-6)

    async def test_late_exit_progress_is_recorded_before_the_raw_is_removed(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """Anything that sees a stopped case's artifacts gone sees its progress.

        The raw is read and removed off the loop, and the observation is
        recorded on it. Recording it only after the removal left a window in
        which a reader found neither the raw nor the progress read from it.
        """
        runner = ExperimentRunner(asyncio.get_running_loop(), MockSimulator, work_dir, 1)
        callbacks, submissions = _controlled_submit(monkeypatch, runner)

        async def no_kill(_token: str) -> None:
            return None

        monkeypatch.setattr(runner, "_kill_case", no_kill)
        recorded_at_removal: list[bool] = []
        remove = runner._remove_case_artifacts

        def observe_then_remove(job: Any, case: Any, kept: Path | None = None) -> None:
            recorded_at_removal.append(
                any(item["code"] == "partial_progress" for item in case.observations)
            )
            remove(job, case, kept)

        monkeypatch.setattr(runner, "_remove_case_artifacts", observe_then_remove)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="late-exit-order",
                    # timing: the bounds under test; the run never exits and its kill does nothing
                    run_timeout_s=0.01,
                    kill_grace_s=0.01,
                )
            )
        )
        assert await job_done(state_no_sim, receipt.job)
        token = submissions[0]
        run_dir = receipt.job.output_folder
        assert run_dir is not None
        _deliver_killed_run(
            callbacks[token], run_dir, token, raw=_partial_ngspice_raw([0.0, 5e-7, 1e-6])
        )
        await runner.settled(receipt.job)

        assert recorded_at_removal == [True]


@pytest.mark.asyncio
class TestCancellationAndAnalysis:
    async def test_cancel_barrier_prevents_queued_submission_and_kills_active_case(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        killed: list[str] = []

        async def record_kill(token: str) -> None:
            killed.append(token)

        monkeypatch.setattr(runner, "_kill_case", record_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="explicit-cancel",
                    count=2,
                    max_parallel=1,
                )
            )
        )
        await await_until(lambda: len(submissions) == 1)
        cancel_task = asyncio.create_task(
            runner.cancel(receipt.job, control_token=receipt.control_token)
        )
        await await_until(lambda: bool(killed))
        token = submissions[0]
        callbacks[token](RunOutcome("", str(work_dir / f"{token}.fail"), 0, "killed"))
        cancel_receipts = await asyncio.wait_for(cancel_task, LIVENESS_S)
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.status == "cancelled"
        assert len(submissions) == 1
        assert receipt.job.completeness.cancelled == 2
        assert {item["case_id"] for item in cancel_receipts} == {
            "case_0000",
            "case_0001",
        }
        stopped = next(case for case in receipt.job.cases if case.run_token == token)
        assert stopped.error == "Case stopped because the job was cancelled"

    async def test_two_cancels_of_an_active_case_claim_the_transition_once(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A launched case stays non-terminal until its kill lands.

        Both calls would otherwise take their own snapshot of the case
        statuses, both see the same case still running, and both report having
        stopped it — two acknowledgements for one transition, with no way for
        either caller to tell which one actually did anything.
        """
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        killed: list[str] = []

        async def record_kill(token: str) -> None:
            killed.append(token)

        monkeypatch.setattr(runner, "_kill_case", record_kill)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="cancel-an-active-case-twice",
                )
            )
        )
        # The case is launched, so it is provably non-terminal when both
        # cancels arrive — the state in which each call has work to claim.
        # Launch happens in a worker thread and the case is marked running
        # once the loop resumes, so wait for that mark, not for the launch.
        await await_until(lambda: receipt.job.cases[0].status == "running")
        assert len(submissions) == 1
        assert receipt.job.cases[0].submitted_at is not None

        cancels = [
            asyncio.create_task(runner.cancel(receipt.job, control_token=receipt.control_token))
            for _ in range(2)
        ]
        await await_until(lambda: bool(killed))
        token = submissions[0]
        callbacks[token](RunOutcome("", str(work_dir / f"{token}.fail"), 0, "killed"))
        reports = await asyncio.wait_for(asyncio.gather(*cancels), LIVENESS_S)

        reporting = [rows for rows in reports if rows]
        assert len(reporting) == 1, reports
        assert [row["case_id"] for row in reporting[0]] == ["case_0000"]
        # The launched, still-running state both calls would otherwise claim.
        assert reporting[0][0]["prior_status"] == "running"
        assert reporting[0][0]["status"] == "cancelled"

    async def test_cancel_handed_a_copy_of_the_record_follows_the_live_job(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        """A cancel given a record read back from disk still waits on, and
        reports from, the job this runner is running: the copy is never
        finished by anything."""
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        killed: list[str] = []

        async def record_kill(token: str) -> None:
            killed.append(token)

        monkeypatch.setattr(runner, "_kill_case", record_kill)
        receipt = await asyncio.shield(
            runner.submit(_request(state_no_sim, work_dir, request_id="cancel-a-copy"))
        )
        await await_until(lambda: len(submissions) == 1)
        copy = experiment_store.deserialize_job(
            experiment_store.serialize_job(receipt.job),
            receipt.job.store_path,
            liveness=OwnerLiveness.ALIVE,
        )
        cancel_task = asyncio.create_task(runner.cancel(copy, control_token=receipt.control_token))
        await await_until(lambda: bool(killed))
        token = submissions[0]
        callbacks[token](RunOutcome("", str(work_dir / f"{token}.fail"), 0, "killed"))

        rows = await asyncio.wait_for(cancel_task, LIVENESS_S)

        assert receipt.job.status == "cancelled"
        assert [row["case_id"] for row in rows] == ["case_0000"]

    async def test_cancel_mid_launch_counts_the_case_as_submitted(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        job, _killed, _token = await _cancel_during_launch(state_no_sim, work_dir, monkeypatch)
        case = job.cases[0]
        assert case.submitted_at is not None
        assert job.completeness.submitted == 1
        assert "before submission" not in (case.error or "")

    async def test_cancel_mid_launch_kills_the_simulator_it_started(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        _job, killed, token = await _cancel_during_launch(state_no_sim, work_dir, monkeypatch)
        assert killed == [token]

    async def test_wrong_control_token_cannot_cancel_foreign_owned_job(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        receipt = await asyncio.shield(
            runner.submit(_request(state_no_sim, work_dir, request_id="token-auth"))
        )
        await await_until(lambda: len(submissions) == 1)
        # The record's pid says nothing about who runs the job; a runner that
        # does not run it is a stranger to it, and needs the token.
        receipt.job.owner_pid = -1
        stranger = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        with pytest.raises(ExperimentCancellationError, match="not authorized"):
            await stranger.cancel(receipt.job, control_token="wrong-token")
        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)

    async def test_matching_control_token_can_cancel_foreign_owned_job(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        kill_started = asyncio.Event()

        async def no_kill(_token: str) -> None:
            kill_started.set()

        monkeypatch.setattr(runner, "_kill_case", no_kill)
        receipt = await asyncio.shield(
            runner.submit(_request(state_no_sim, work_dir, request_id="token-owner"))
        )
        await await_until(lambda: len(submissions) == 1)
        receipt.job.owner_pid = -1
        cancel_task = asyncio.create_task(
            runner.cancel(receipt.job, control_token=receipt.control_token)
        )
        await asyncio.wait_for(kill_started.wait(), LIVENESS_S)
        token = submissions[0]
        callbacks[token](RunOutcome("", str(work_dir / f"{token}.fail"), 0, "killed"))
        await asyncio.wait_for(cancel_task, LIVENESS_S)
        assert receipt.job.status == "cancelled"

    async def test_runs_done_precedes_attached_analysis_terminality(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        analysis_started = asyncio.Event()
        release_analysis = asyncio.Event()

        async def analyze(_job):
            analysis_started.set()
            await release_analysis.wait()
            return {"summary": "done"}

        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="analysis-stage",
                    analysis_callback=analyze,
                )
            )
        )
        await await_until(lambda: len(submissions) == 1)
        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        await asyncio.wait_for(analysis_started.wait(), LIVENESS_S)
        live = state_no_sim.job_registry.live[receipt.job.job_id]
        assert live.runs_done
        assert not live.done
        assert receipt.job.status == "analyzing"
        assert receipt.job.analysis.status == "running"
        # timing: the runs event is already set, so this returns at once
        assert await job_done(state_no_sim, receipt.job, timeout_s=0.01, wait_for="runs")
        # timing: asserts this wait times out while the analysis is held
        assert not await job_done(state_no_sim, receipt.job, timeout_s=0.01, wait_for="all")

        release_analysis.set()
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.status == "completed"
        assert receipt.job.analysis.result == {"summary": "done"}

    async def test_analysis_failure_keeps_runs_and_completes_with_failures(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        async def analyze(_job):
            raise RuntimeError("recipe failed")

        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="analysis-failure",
                    analysis_callback=analyze,
                )
            )
        )
        await await_until(lambda: len(submissions) == 1)
        token = submissions[0]
        callbacks[token](_success(work_dir, token))
        assert await job_done(state_no_sim, receipt.job)
        assert receipt.job.status == "completed_with_failures"
        assert receipt.job.analysis.status == "failed"
        assert receipt.job.completeness.produced == 1
        assert receipt.job.cases[0].raw_file is not None

    async def test_cancel_during_analysis_preserves_produced_run(
        self,
        state_no_sim: SessionState,
        work_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        analysis_started = asyncio.Event()
        analysis_stopped = asyncio.Event()

        async def analyze(_job):
            analysis_started.set()
            try:
                await asyncio.Future()
            finally:
                analysis_stopped.set()

        runner = ExperimentRunner(
            asyncio.get_running_loop(),
            MockSimulator,
            work_dir,
            max_parallel=1,
        )
        callbacks, submissions = _controlled_submit(monkeypatch, runner)
        receipt = await asyncio.shield(
            runner.submit(
                _request(
                    state_no_sim,
                    work_dir,
                    request_id="cancel-analysis",
                    analysis_callback=analyze,
                )
            )
        )
        await await_until(lambda: len(submissions) == 1)
        token = submissions[0]
        outcome = _success(work_dir, token)
        callbacks[token](outcome)
        await asyncio.wait_for(analysis_started.wait(), LIVENESS_S)

        await asyncio.wait_for(
            runner.cancel(receipt.job, control_token=receipt.control_token),
            LIVENESS_S,
        )
        assert analysis_stopped.is_set()
        assert receipt.job.status == "cancelled"
        assert receipt.job.analysis.status == "cancelled"
        assert receipt.job.cases[0].status == "produced"
        assert receipt.job.cases[0].raw_file == Path(outcome.raw_file)
        assert await asyncio.to_thread(Path(outcome.raw_file).exists)
