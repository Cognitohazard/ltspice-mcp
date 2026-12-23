"""A job's facts are said in full once per session and by their code after.

Every observation of a job's answer, each ``circuit_checks.not_checked`` row
and each failure's recovery ``hint`` reads the same on every reply about the
job, so a wait, a run receipt and a resume send one this session was already
sent in full by its code and how many replies carried it before. A status and
a replay send every one in full, and so does the Python API's automatic mode,
which keeps no memory; ``raw_page=True`` returns the reply as the tool sends
it. A note of kind ``presentation`` is about the reply that carries it and is
never shortened. Two notes of one code in one reply are sent whole, so each
can be told apart.

The finished job is the LTspice XVII recording ``log/meas_grid_tran_failed``
(13 ``.meas``, each printed ``FAIL'ed``) beside the raw of
``raw/tran_uncompressed``, run for 12 cases through the recorded-run
stand-in (``replaying_simulator``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import said_once
from ltspice_mcp.lib.circuit_checks import RECORD_VERSION
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    make_experiment_job,
    replaying_simulator,
    rows_as_stated,
)
from tests.ltspice_recorder import INPUTS


@pytest.fixture
def config(config: ServerConfig) -> ServerConfig:
    """The recorded log is replayed beside the raw of another recording, so
    the pairing check (``tests/test_log_pairing.py``) is off here."""
    return dataclasses.replace(config, check_log_pairing=False)


_EVERY_RUN = "meas_failed_in_every_run"
_TWELVE = [{"kind": "assign", "assign": {"R1": [f"{k}k" for k in range(1, 13)]}}]


def _meas_grid_deck(directory: Path, name: str = "meas_grid_tran_failed") -> Path:
    deck = directory / f"{name}.cir"
    shutil.copyfile(INPUTS / "log/meas_grid_tran_failed.cir", deck)
    return deck


def _replay_meas_grid(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    log = directory / "recorded.log"
    raw = directory / "recorded.raw"
    shutil.copyfile(rec.recorded("ltspice17", "log/meas_grid_tran_failed.log"), log)
    shutil.copyfile(rec.recorded("ltspice17", "raw/tran_uncompressed.raw"), raw)
    replaying_simulator(monkeypatch, raw, log)


async def _run(
    state: SessionState, decks: list[Path], request_id: str, **extra: Any
) -> dict[str, Any]:
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id=request_id,
        circuits=[{"path": str(deck), "id": deck.stem} for deck in decks],
        variations=_TWELVE,
        execution={"wait_s": LIVENESS_S},
        lint="off",
        **extra,
    )
    assert receipt["status"] == "completed", receipt
    return receipt


def _codes(data: dict[str, Any], code: str) -> list[dict[str, Any]]:
    return [item for item in data.get("observations", []) if item["code"] == code]


def _whole_every_run(data: dict[str, Any]) -> None:
    (sent,) = _codes(data, _EVERY_RUN)
    assert "said_before" not in sent
    assert len(sent["evidence"]["measurements"]) == 13


def _deck_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for row in data["circuit_checks"]["not_checked"] if row["check"] == "deck_checks"]


@pytest.mark.parametrize("budget", [600, None])
async def test_a_wait_sends_the_jobs_facts_by_code_once_sent_and_a_status_in_full(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    budget: int | None,
):
    """The run receipt sends the observation and the row of what the deck
    checks did not read in full; every later wait sends them by code, with how
    many replies carried them before; a status sends them in full and counts
    as a reply that carried them."""
    _replay_meas_grid(monkeypatch, work_dir)
    deck = _meas_grid_deck(work_dir)
    extra = {} if budget is None else {"budget": budget}
    receipt = await _run(state_with_sim, [deck], f"said-once-{budget}", **extra)
    job_id = receipt["job_id"]
    _whole_every_run(receipt)
    (row,) = _deck_rows(receipt)
    assert row["reason"] == "read_as_ltspice" and "detail" in row

    async def wait() -> dict[str, Any]:
        return await dispatched(
            state_with_sim, "jobs", action="wait", job_id=job_id, wait_s=0, **extra
        )

    for before in (1, 2):
        waited = await wait()
        assert _codes(waited, _EVERY_RUN) == [
            {"code": _EVERY_RUN, "kind": "reconciliation", "said_before": before}
        ]
        assert _deck_rows(waited) == [
            {
                "circuit": deck.stem,
                "check": "deck_checks",
                "reason": "read_as_ltspice",
                "said_before": before,
            }
        ]
        # Run rows are never shortened.
        assert (
            rows_as_stated(waited)[0]["failed_measurements"]
            == rows_as_stated(receipt)[0]["failed_measurements"]
        )

    status = await dispatched(state_with_sim, "jobs", action="status", job_id=job_id, **extra)
    _whole_every_run(status)
    assert "detail" in _deck_rows(status)[0]

    after = await wait()
    assert _codes(after, _EVERY_RUN)[0]["said_before"] == 4
    assert _deck_rows(after)[0]["said_before"] == 4


async def test_the_python_api_sends_the_jobs_facts_in_full_and_raw_page_as_the_tool_does(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The Python API's automatic mode keeps no memory: every wait and status
    sends each fact in full. ``raw_page=True`` returns the tool's reply, so it
    continues the session's count."""
    _replay_meas_grid(monkeypatch, work_dir)
    deck = _meas_grid_deck(work_dir)
    receipt = await _run(state_with_sim, [deck], "said-once-api")
    job_id = receipt["job_id"]
    api = SyncApi(state_with_sim)
    for action in ("wait", "wait", "status"):
        data = await asyncio.to_thread(
            lambda action=action: api.jobs(action=action, job_id=job_id)
        )
        _whole_every_run(data)
        assert "detail" in _deck_rows(data)[0]
    for before in (1, 2):
        raw = await asyncio.to_thread(
            lambda: api.jobs(action="wait", job_id=job_id, wait_s=0, raw_page=True)
        )
        assert _codes(raw, _EVERY_RUN)[0]["said_before"] == before
        assert _deck_rows(raw)[0]["said_before"] == before


async def test_a_replay_of_the_run_sends_every_fact_in_full(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A replay by ``request_id`` is how a caller recovers a reply it lost, so
    it sends every fact in full, after waits that shortened them."""
    _replay_meas_grid(monkeypatch, work_dir)
    deck = _meas_grid_deck(work_dir)
    receipt = await _run(state_with_sim, [deck], "said-once-replay")
    await dispatched(state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0)
    replay = await _run(state_with_sim, [deck], "said-once-replay")
    assert replay["replayed"] is True
    _whole_every_run(replay)
    assert "detail" in _deck_rows(replay)[0]


async def test_two_observations_of_one_code_are_both_sent_whole_on_every_wait(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A job of two circuits has one ``meas_failed_in_every_run`` for each;
    a short form names only the code, so it could not say which circuit it
    stands for: both are sent whole on every reply."""
    _replay_meas_grid(monkeypatch, work_dir)
    decks = [_meas_grid_deck(work_dir, "first"), _meas_grid_deck(work_dir, "second")]
    receipt = await _run(state_with_sim, decks, "said-once-two-circuits")
    for _ in range(2):
        waited = await dispatched(
            state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0
        )
        sent = _codes(waited, _EVERY_RUN)
        assert sorted(item["evidence"]["circuit"] for item in sent) == ["first", "second"]
        assert all("said_before" not in item for item in sent)


async def test_a_second_job_in_the_session_sends_its_own_facts_in_full(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The memory is keyed by job: the same observation of another job is new."""
    _replay_meas_grid(monkeypatch, work_dir)
    deck = _meas_grid_deck(work_dir)
    first = await _run(state_with_sim, [deck], "said-once-first-job")
    await dispatched(state_with_sim, "jobs", action="wait", job_id=first["job_id"], wait_s=0)
    second = await _run(state_with_sim, [deck], "said-once-second-job")
    assert second["job_id"] != first["job_id"]
    _whole_every_run(second)
    assert "detail" in _deck_rows(second)[0]


# ---------------------------------------------------------------------------
# Jobs built from a record
# ---------------------------------------------------------------------------


def _two_deck_rows(state: SessionState, *more: dict[str, Any]) -> str:
    """A finished job whose one circuit carries two rows of one check, and ``more``."""
    job = make_experiment_job(state, job_id="exp_two_rows", count=2)
    job.sources[0].checks = {
        "version": RECORD_VERSION,
        "findings": [],
        "not_checked": [
            {
                "check": "deck_checks",
                "reason": "read_as_ltspice",
                "detail": "The deck checks read the deck as LTspice reads it.",
            },
            {
                "check": "deck_checks",
                "reason": "subcircuit_not_read",
                "detail": "The definition of X1 is in no file this check read.",
                "subcircuits": ["X1"],
            },
            *more,
        ],
    }
    return job.job_id


_DOUBLED = {
    "check": "deck_checks",
    "reason": "subcircuit_not_read",
    "detail": "X2 is defined more than once and this check read none of the definitions.",
    "subcircuits": ["X2"],
}


@pytest.mark.parametrize("more", [(), (_DOUBLED,)], ids=["two_reasons", "one_reason_twice"])
async def test_two_rows_of_one_check_stay_distinguishable_when_both_are_repeated(
    more: tuple[dict[str, Any], ...],
    state_no_sim: SessionState,
):
    """By their reasons; two rows of one reason, which their short forms could
    not tell apart, are sent whole on every reply."""
    job_id = _two_deck_rows(state_no_sim, *more)
    first = await dispatched(state_no_sim, "jobs", action="wait", job_id=job_id, wait_s=0)
    assert all("detail" in row for row in first["circuit_checks"]["not_checked"])
    second = await dispatched(state_no_sim, "jobs", action="wait", job_id=job_id, wait_s=0)
    short = [
        {"circuit": "dut", "check": "deck_checks", "reason": reason, "said_before": 1}
        for reason in ("read_as_ltspice", "subcircuit_not_read")
    ]
    if more:
        short[1:] = first["circuit_checks"]["not_checked"][1:]
        assert [row["subcircuits"] for row in short[1:]] == [["X1"], ["X2"]]
    assert second["circuit_checks"]["not_checked"] == short
    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job_id)
    assert status["circuit_checks"]["not_checked"] == first["circuit_checks"]["not_checked"]


_PLACED = {
    "code": "results_placed_beside_sheet",
    "kind": "provenance",
    "detail": "Case case-0000's results were copied beside amp.asc, under its name.",
    "evidence": {"sheet": "amp.asc", "case_id": "case-0000"},
}


async def test_a_placement_observation_is_whole_on_the_first_reply_and_by_code_after(
    state_no_sim: SessionState,
):
    """A placement observation is written to the job's record once, when the
    job ends, and every later reply reads the same text from the record, so it
    is a note like any other: whole on the session's first reply about the
    job, even when that reply is a wait; by its code on a later wait; whole on
    a status."""
    job = make_experiment_job(state_no_sim, job_id="exp_placed", count=1)
    job.observations = [dict(_PLACED)]
    first = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    assert _codes(first, _PLACED["code"]) == [_PLACED]
    second = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    assert _codes(second, _PLACED["code"]) == [
        {"code": _PLACED["code"], "kind": "provenance", "said_before": 1}
    ]
    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job.job_id)
    assert _codes(status, _PLACED["code"]) == [_PLACED]


async def test_a_job_that_placed_two_cases_sends_both_placements_whole(
    state_no_sim: SessionState,
):
    job = make_experiment_job(state_no_sim, job_id="exp_placed_two", count=2)
    other = {
        **_PLACED,
        "detail": "Case case-0001's results were copied beside amp.asc, under its name.",
        "evidence": {"sheet": "amp.asc", "case_id": "case-0001"},
    }
    job.observations = [dict(_PLACED), other]
    for _ in range(2):
        waited = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
        assert _codes(waited, _PLACED["code"]) == [_PLACED, other]


async def test_a_running_jobs_progress_whose_text_changed_is_sent_in_full(
    state_no_sim: SessionState,
):
    """A running job's observation whose text changes between waits (how many
    runs were read) is a new note each time; the one that did not change goes
    by code."""
    job = make_experiment_job(state_no_sim, job_id="exp_running", count=3, status="running")
    standing = {"code": "micro_sign_folded", "kind": "staging", "detail": "Read as micro."}

    def read(count: int) -> dict[str, Any]:
        return {
            "code": "partial_progress",
            "kind": "progress",
            "detail": f"{count} of 3 runs read.",
        }

    job.observations = [standing, read(1)]
    await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    job.observations = [standing, read(2)]
    second = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    assert _codes(second, "partial_progress") == [read(2)]
    assert _codes(second, "micro_sign_folded")[0]["said_before"] == 1


_TIMEOUT_MESSAGE = "The run did not finish within its run timeout of 0.01 s."


def _timed_out_job(state: SessionState) -> str:
    """A finished job whose 12 runs each ended ``run_timeout``, as its record
    holds them: one failure row, collapsed, with the code's recovery hint."""
    job = make_experiment_job(state, job_id="exp_timed_out", count=12)
    for case in job.cases:
        case.status = "failed"
        case.failure_code = "run_timeout"
    job.failures = [
        {"case_id": case.case_id, "code": "run_timeout", "message": _TIMEOUT_MESSAGE}
        for case in job.cases
    ]
    return job.job_id


async def test_a_failure_hint_is_sent_once_and_then_by_how_often_it_was_sent(
    state_no_sim: SessionState,
):
    job_id = _timed_out_job(state_no_sim)
    first = await dispatched(state_no_sim, "jobs", action="wait", job_id=job_id, wait_s=0)
    (whole,) = first["failures"]
    assert whole["count"] == 12 and "run_timeout_s" in whole["hint"]

    second = await dispatched(state_no_sim, "jobs", action="wait", job_id=job_id, wait_s=0)
    (short,) = second["failures"]
    assert "hint" not in short
    assert short == {**{k: v for k, v in whole.items() if k != "hint"}, "hint_said_before": 1}
    assert say("notes_said_before") in second["hint"]

    status = await dispatched(state_no_sim, "jobs", action="status", job_id=job_id)
    assert status["failures"] == [whole]
    api = SyncApi(state_no_sim)
    automatic = await asyncio.to_thread(lambda: api.jobs(action="wait", job_id=job_id))
    assert automatic["failures"][0]["hint"] == whole["hint"]


async def test_a_failure_hint_of_a_failed_run_is_sent_once(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Through a run whose cases fail as the runner classifies a log that
    did not converge (``convergence_failed``): the run receipt carries the
    hint; the wait after it sends the failure by code."""

    def submit(self: Any, _netlist: Path, _run_filename: str, callback: Any, **_kwargs: Any):
        self.loop.call_soon_threadsafe(
            callback,
            RunOutcome("", "", 0, "Time step too small", failure_code="convergence_failed"),
        )
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)
    deck = _meas_grid_deck(work_dir)
    receipt = await dispatched(
        state_with_sim,
        "run_experiments",
        request_id="said-once-failed",
        circuits=[{"path": str(deck), "id": deck.stem}],
        variations=_TWELVE[:1],
        execution={"wait_s": LIVENESS_S},
        lint="off",
    )
    (whole,) = receipt["failures"]
    assert whole["code"] == "convergence_failed" and whole["hint"]
    waited = await dispatched(
        state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0
    )
    (short,) = waited["failures"]
    assert "hint" not in short and short["hint_said_before"] == 1
    assert short["message"] == whole["message"]


async def test_a_forgotten_note_is_sent_in_full_again(state_no_sim: SessionState):
    """The session's memory is bounded: once newer notes push a note out, it
    is new again and goes out in full."""
    state_no_sim.notes_sent = said_once.NotesSent(limit=2)
    job = make_experiment_job(state_no_sim, job_id="exp_forgotten", count=1)
    job.observations = [{"code": "micro_sign_folded", "kind": "staging", "detail": "micro."}]
    await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    # A wait on another job commits at least its source entry and its
    # not_checked row, two notes, which push the first job's notes out.
    other = make_experiment_job(state_no_sim, job_id="exp_newer", count=1)
    await dispatched(state_no_sim, "jobs", action="wait", job_id=other.job_id, wait_s=0)
    again = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    assert _codes(again, "micro_sign_folded")[0]["detail"] == "micro."


def test_an_observation_about_the_reply_itself_is_never_shortened():
    """An observation of kind ``presentation`` (``budget_not_met``) measures
    the reply that carries it, so even a repeat of the same text goes whole.
    The presenter adds ``budget_not_met`` after the notes are planned, so no
    reply reaches this rule today; it guards an answer that carries one."""
    memory = said_once.NotesSent()
    over = {"code": "budget_not_met", "kind": "presentation", "detail": "over 600."}
    answer = {"job_id": "exp_over", "observations": [over]}
    for _ in range(2):
        data = dict(answer)
        planned = said_once.plan(data, memory=memory, delivery="wait")
        said_once.apply(data, planned)
        said_once.commit(planned, memory)
        assert data["observations"] == [over]


def test_a_failure_hint_whose_text_changed_is_sent_in_full():
    """A failure's hint is remembered by its text as well as the failure's
    code: the sandbox guidance of a denied path can change while a session
    runs, and the changed guidance goes out in full."""
    memory = said_once.NotesSent()

    def reply(hint: str) -> dict[str, Any]:
        failure = {"case_id": "c0", "code": "path_denied", "message": "denied", "hint": hint}
        data = {"job_id": "exp_denied", "failures": [failure]}
        planned = said_once.plan(data, memory=memory, delivery="wait")
        said_once.apply(data, planned)
        said_once.commit(planned, memory)
        return data["failures"][0]

    reply("Add the folder to allowed_paths.")
    assert reply("Add the folder to allowed_paths.")["hint_said_before"] == 1
    assert reply("Paths are not restricted now.")["hint"] == "Paths are not restricted now."
