"""A refusal names a way on that works for the reply it ends.

Design principle "Refusals say how to fix the request" (``docs/DESIGN.md``):
the call or the argument a refusal names answers for that reply, at the tool
call (``server.call_tool``) and in the Python API.

* A result file read by path whose header names no simulator: every route
  that reads it by path names ``dialect``, never a job's status.
* A resume that finds no case to run: it names the flag that left the cases
  out (``retry_failed``, ``retry_cancelled``), or says nothing can be run.
* A resume of a job that was not submitted as recoverable: the reply states
  the job as it was read and names a recoverable submission.
* An unknown argument close to an argument of another meaning: the offer says
  what each name it offers means.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError, ApiValidationError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.state import SessionState
from tests.call_check import _arguments, calls_named, calls_refused
from tests.conftest import (
    LIVENESS_S,
    FakeSim,
    SyncApi,
    dispatch,
    dispatched,
    needs_controlled_startup,
    recorded_fixture_simulator,
)
from tests.test_resume_surface import _DECK, _fail_second_case, _state

_NGSPICE_RAW = Path(__file__).parent / "fixtures" / "ngspice_runs" / "op_device_params.raw"

#: The job-status call the result family's hint writes, which a read by path
#: has no job for.
_STATUS_CALL = 'jobs(action="status"'


def _filled(call: str, **values: str) -> dict[str, Any]:
    """The arguments ``call`` names, each ``<placeholder>`` replaced by the
    JSON of ``values[placeholder]``."""
    for placeholder, value in values.items():
        call = call.replace(f"<{placeholder}>", json.dumps(value))
    return _arguments(call.partition("(")[2][:-1]).arguments


# ---------------------------------------------------------------------------
# A result file whose header names no simulator
# ---------------------------------------------------------------------------


def _unnamed_raw(work_dir: Path) -> Path:
    """ngspice's recorded ``op_device_params.raw``, whose header has no
    ``Command:`` line, so it names no simulator."""
    raw = work_dir / "unnamed.raw"
    shutil.copyfile(_NGSPICE_RAW, raw)
    return raw


def _says_dialect(text: str, raw: Path) -> list[str]:
    """The calls ``text`` writes, held to say ``dialect`` and no job status,
    each one a call its tool takes."""
    assert "`dialect`" in text, text
    assert _STATUS_CALL not in text, text
    calls = calls_named(text)
    assert calls, text
    assert all(calls_refused(call) == [] for call in calls), text
    assert any(json.dumps(str(raw)) in call for call in calls), text
    return calls


async def _follow_dialect_call(state: SessionState, calls: list[str]) -> None:
    """Each call the refusal writes, with the simulator filled in, reads the
    file."""
    for call in calls:
        tool = call.partition("(")[0]
        arguments = _filled(call, **{"the simulator that wrote it": "ngspice"})
        reply = await dispatched(state, tool, **arguments)
        assert reply.get("outcome") in (None, "complete"), (call, reply)
        assert not reply.get("error"), (call, reply)


@pytest.mark.asyncio
async def test_a_raw_whose_header_names_no_simulator_is_refused_with_dialect_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _unnamed_raw(work_dir)
    api = SyncApi(state_no_sim)
    source = [{"path": str(raw), "label": "run"}]
    recipe = [{"key": "s", "metric": "summary"}]
    query = [{"kind": "results", "view": "signals", "path": str(raw)}]

    analyzed = await dispatched(state_no_sim, "analyze_results", sources=source, recipes=recipe)
    (failure,) = analyzed["failures"]
    calls = _says_dialect(failure["message"], raw)
    api_analyzed = await asyncio.to_thread(api.analyze_results, sources=source, recipes=recipe)
    assert api_analyzed["failures"] == analyzed["failures"]

    (entry,) = (await dispatched(state_no_sim, "inspect", queries=query))["results"]
    _says_dialect(entry["error"]["message"], raw)
    assert entry["error"]["code"] == "result_unreadable"
    (api_entry,) = (await asyncio.to_thread(api.inspect, queries=query))["results"]
    assert api_entry["error"] == entry["error"]

    plotted = await dispatch(state_no_sim, "plot_waveform", {"path": str(raw)})
    assert plotted.is_error
    assert plotted.structured_content is not None
    _says_dialect(plotted.structured_content["error"], raw)

    await _follow_dialect_call(state_no_sim, calls)


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


_TWO_CASES = [{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}]


def _request(state: SessionState, request_id: str, **execution: Any) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "circuits": [{"path": str(state.working_dir / "divider.cir")}],
        "variations": _TWO_CASES,
        "execution": {"wait_s": LIVENESS_S, **execution},
        "lint": "off",
    }


async def _run(state: SessionState, request_id: str, **execution: Any) -> dict[str, Any]:
    return await dispatched(state, "run_experiments", **_request(state, request_id, **execution))


def _resume_calls(hint: str) -> list[str]:
    return [call for call in calls_named(hint) if call.startswith('jobs(action="resume"')]


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_resume_that_left_a_failed_case_out_names_retry_failed(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    (work_dir / "divider.cir").write_text(_DECK, encoding="utf-8")
    state = _state(work_dir)
    _fail_second_case(monkeypatch)
    job = await _run(state, "left-out", recoverable=True)
    assert job["status"] == "completed_with_failures"
    try:
        resumed = await dispatched(
            state, "jobs", action="resume", job_id=job["job_id"], resume_request_id="first"
        )
        assert resumed["resumed"] is False
        hint = resumed["hint"]
        assert "analyze_results" not in hint
        assert "retry_cancelled" not in hint
        (call,) = _resume_calls(hint)
        assert "retry_failed=true" in call and calls_refused(call) == []
        api_resumed = await asyncio.to_thread(
            SyncApi(state).jobs,
            action="resume",
            job_id=job["job_id"],
            resume_request_id="first",
        )
        assert _resume_calls(api_resumed["hint"]) == [call]

        followed = await dispatched(
            state, "jobs", **_filled(call, **{"a new resume_request_id": "second"})
        )
        assert followed["resumed"] is True, followed
    finally:
        await state.job_registry.drain_pending()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_resume_with_nothing_left_to_run_says_so_and_names_no_flag(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):

    (work_dir / "divider.cir").write_text(_DECK, encoding="utf-8")
    state = _state(work_dir)
    recorded_fixture_simulator(monkeypatch)
    job = await _run(state, "all-produced", recoverable=True)
    assert job["status"] == "completed"
    try:
        resumed = await dispatched(
            state,
            "jobs",
            action="resume",
            job_id=job["job_id"],
            resume_request_id="nothing",
            retry_failed=True,
            retry_cancelled=True,
        )
        assert resumed["resumed"] is False
        hint = resumed["hint"]
        assert hint.startswith(say("resume_nothing_to_run")), hint
        assert not _resume_calls(hint) and "analyze_results" not in hint
        api_resumed = await asyncio.to_thread(
            SyncApi(state).jobs,
            action="resume",
            job_id=job["job_id"],
            resume_request_id="nothing",
            retry_failed=True,
            retry_cancelled=True,
        )
        assert api_resumed["hint"].startswith(say("resume_nothing_to_run"))
    finally:
        await state.job_registry.drain_pending()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_resume_that_left_a_cancelled_case_out_names_retry_cancelled(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A cancel recorded on the case is left out of a resume without
    ``retry_cancelled``, which the reply names."""
    (work_dir / "divider.cir").write_text(_DECK, encoding="utf-8")
    state = _state(work_dir)
    launched = asyncio.Event()
    callbacks: dict[str, Any] = {}

    def held_submission(self, netlist, run_filename, callback, **kwargs):
        callbacks[Path(run_filename).stem] = callback
        self.loop.call_soon_threadsafe(launched.set)
        return object()

    async def confirmed_kill(self, token):
        callbacks.pop(token)(RunOutcome("", "", 0, "Stopped by test simulator"))

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", held_submission)
    monkeypatch.setattr(ExperimentRunner, "_kill_case", confirmed_kill)
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id="cancelled-root",
        circuits=[{"path": "divider.cir"}],
        execution={"recoverable": True, "wait_s": 0},
        lint="off",
    )
    job = state.all_jobs[receipt["job_id"]]
    try:
        await asyncio.wait_for(launched.wait(), LIVENESS_S)
        runner = state.runners.get_experiment_runner_for(job)
        assert runner is not None
        await runner.cancel(job, control_token=job.control_token)
        await runner.settled(job)
        resumed = await dispatched(
            state,
            "jobs",
            action="resume",
            job_id=job.job_id,
            resume_request_id="left-out",
            control_token=receipt["control_token"],
        )
        assert resumed["resumed"] is False, resumed
        (call,) = _resume_calls(resumed["hint"])
        assert "retry_cancelled=true" in call and "retry_failed" not in call
        assert calls_refused(call) == []
        api_resumed = await asyncio.to_thread(
            SyncApi(state).jobs,
            action="resume",
            job_id=job.job_id,
            resume_request_id="left-out",
            control_token=receipt["control_token"],
        )
        assert _resume_calls(api_resumed["hint"]) == [call]
    finally:
        await state.job_registry.cancel_running(state.runners, state)
        await state.job_registry.drain_pending()


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
@needs_controlled_startup
@pytest.mark.asyncio
async def test_a_resume_of_a_job_not_submitted_as_recoverable_states_the_job_and_the_way_on(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    (work_dir / "divider.cir").write_text(_DECK, encoding="utf-8")
    state = _state(work_dir)
    _fail_second_case(monkeypatch)
    job = await _run(state, "plain")
    assert job["status"] == "completed_with_failures"
    arguments = {"action": "resume", "job_id": job["job_id"], "resume_request_id": "again"}
    try:
        refused = await dispatch(state, "jobs", arguments)
        assert refused.is_error
        reply = refused.structured_content
        assert reply is not None
        assert reply["error"]["code"] == "not_recoverable"
        # The job as it was read: two cases, the second failed (by hand).
        assert reply["status"] == "completed_with_failures"
        assert reply["job_type"] == "experiment"
        assert reply["completeness"]["produced"] == 1
        assert reply["completeness"]["failed"] == 1
        assert reply["runs"]["total"] == 2
        assert "unknown" not in (reply["status"], reply["job_type"])
        assert reply["hint"] == say("not_recoverable", simulator="NGspiceSimulator")
        (call,) = [c for c in calls_named(reply["hint"]) if c.startswith("run_experiments(")]
        assert calls_refused(call) == []

        with pytest.raises(ApiCallError, match="not submitted as recoverable") as raised:
            await asyncio.to_thread(SyncApi(state).jobs, **arguments)
        assert raised.value.code == "not_recoverable"
        assert raised.value.hint == reply["hint"]
        assert raised.value.payload is not None
        assert raised.value.payload["status"] == reply["status"]
        assert raised.value.payload["completeness"] == reply["completeness"]

        # The call, over the caller's own request with a new request_id, runs
        # a job that resumes.
        sent = _request(state, "plain")
        written = _filled(call, **{"a new request_id": "plain-recoverable"})
        again = await dispatched(
            state,
            "run_experiments",
            **{
                **sent,
                **written,
                "execution": {**sent["execution"], **written["execution"]},
            },
        )
        assert again["status"] == "completed", again
        resumed = await dispatched(
            state, "jobs", action="resume", job_id=again["job_id"], resume_request_id="retry"
        )
        assert "error" not in resumed, resumed
        assert resumed["resumed"] is False
    finally:
        await state.job_registry.drain_pending()


@pytest.mark.skipif(
    sys.platform == "win32", reason="the server runs a recoverable LTspice job on Windows"
)
@pytest.mark.asyncio
async def test_a_resume_of_a_job_whose_simulator_cannot_run_recoverable_here_names_no_resubmit(
    config: ServerConfig, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The capability table declares controlled LTspice startup on Windows
    only, so elsewhere a resubmission with ``recoverable`` set is refused: the
    refusal names none."""
    (work_dir / "divider.cir").write_text(_DECK, encoding="utf-8")
    state = SessionState.create(config, available={"ltspice": type("LTspice", (FakeSim,), {})})
    recorded_fixture_simulator(monkeypatch)
    job = await _run(state, "plain-ltspice")
    arguments = {"action": "resume", "job_id": job["job_id"], "resume_request_id": "again"}
    try:
        refused = await dispatch(state, "jobs", arguments)
        assert refused.is_error
        reply = refused.structured_content
        assert reply is not None
        assert reply["error"]["code"] == "not_recoverable"
        assert "cannot run a recoverable experiment" in reply["hint"], reply["hint"]
        assert not calls_named(reply["hint"]), reply["hint"]
        with pytest.raises(ApiCallError, match="not submitted as recoverable") as raised:
            await asyncio.to_thread(SyncApi(state).jobs, **arguments)
        assert raised.value.hint == reply["hint"]

        # The submission the reply leaves out is refused here.
        sent = _request(state, "plain-ltspice-recoverable")
        resubmitted = await dispatch(
            state,
            "run_experiments",
            {**sent, "execution": {**sent["execution"], "recoverable": True}},
        )
        assert resubmitted.is_error
        assert "recovery_startup_unsupported" in json.dumps(resubmitted.structured_content)
    finally:
        await state.job_registry.drain_pending()


# ---------------------------------------------------------------------------
# An offer of the closest name
# ---------------------------------------------------------------------------


_EXECUTION_REQUEST = {"request_id": "x", "circuits": [{"path": "divider.cir"}]}


def _offer(message: str) -> str:
    return message[message.index("Did you mean") :].partition("?")[0] + "?"


#: What ``wait_s`` and ``run_timeout_s`` bound, as their argument descriptions
#: begin (``ExecutionOptions``).
_WAIT_S = "'wait_s' (dwell before returning)"
_RUN_TIMEOUT_S = (
    "'run_timeout_s' (kill any single case whose simulator exceeds this and mark it failed)"
)


@pytest.mark.parametrize(
    "written",
    [
        # Shares only its unit with wait_s, and a word with run_timeout_s.
        "timeout_s",
        # Shares a word with each, and its first word is not run's.
        "wait_timeout_s",
    ],
)
@pytest.mark.asyncio
async def test_a_time_bound_of_another_meaning_is_offered_with_what_each_bounds(
    state_no_sim: SessionState, written: str
):
    """``run_timeout_s`` is the limit of one run, not the bound of the wait:
    the offer names both, each with what it bounds."""
    arguments = {**_EXECUTION_REQUEST, "execution": {written: LIVENESS_S}}
    refused = await dispatched(state_no_sim, "run_experiments", **arguments)
    offer = _offer(refused["error"])
    assert offer == f"Did you mean {_RUN_TIMEOUT_S} or {_WAIT_S} for {written!r}?"
    with pytest.raises(ApiValidationError, match=re.escape(offer)):
        await asyncio.to_thread(SyncApi(state_no_sim).run_experiments, **arguments)


@pytest.mark.parametrize(
    ("written", "meant"),
    [
        # One letter dropped inside a word.
        ("run_timout_s", "run_timeout_s"),
        # A word separator dropped: as many letters, one word fewer.
        ("runtimeout_s", "run_timeout_s"),
    ],
)
@pytest.mark.asyncio
async def test_a_respelled_name_is_offered_alone(
    state_no_sim: SessionState, written: str, meant: str
):
    """A name that differs from the written one by its spelling only has the
    same meaning: it is offered alone."""
    arguments = {**_EXECUTION_REQUEST, "execution": {written: LIVENESS_S}}
    refused = await dispatched(state_no_sim, "run_experiments", **arguments)
    offer = f"Did you mean {meant!r} for {written!r}?"
    assert _offer(refused["error"]) == offer
    with pytest.raises(ApiValidationError, match=re.escape(offer)):
        await asyncio.to_thread(SyncApi(state_no_sim).run_experiments, **arguments)


@pytest.mark.asyncio
async def test_a_name_with_a_separator_dropped_is_offered_where_no_meanings_are_known(
    state_no_sim: SessionState,
):
    """A refusal whose names carry no descriptions (an edit_schematic op)
    still offers a name the written one respells by joining its words."""
    arguments = {"path": "sheet.asc", "ops": [{"op": "addnetlabel"}]}
    refused = await dispatch(state_no_sim, "edit_schematic", arguments)
    assert refused.is_error
    message = refused.structured_content["error"]
    assert "Did you mean 'add_net_label'" in message, message


def test_every_refusal_code_that_goes_on_by_a_pointer_renders_without_facts():
    """``errors.recovery_hint`` renders a refusal's pointer from no fact of the
    reply, on every error path: a pointer that needs one would fail there."""
    from ltspice_mcp.lib.pointers import WAY_ON, Way, refusal_pointer
    from tests.test_error_codes import FROZEN_ERROR_CODES

    pointed = [
        code
        for code in FROZEN_ERROR_CODES
        if code in WAY_ON and WAY_ON[code][0] is Way.POINTER
    ]
    assert "not_recoverable" in pointed
    for code in pointed:
        assert refusal_pointer(code), code
