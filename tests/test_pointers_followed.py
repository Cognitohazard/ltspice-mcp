"""Every pointer that writes a call is followed, and leads somewhere.

A reply's hint points the caller on (``lib/pointers.py``). A pointer that
names a route is said only where the route answers, and its call is one the
tool takes. Here each pointer with a call is said on a recorded case, the call
it writes is run on that case, and the call does not fail; the route to the
``measurements`` recipe is also run where it must not be said (LTspice 26 on
``deck/save_omits_meas``, whose log printed no measurement).

A pointer of job or session scope is said in full once and short after
(``lib/said_once.py``): the explanation of notes said before once per
session, a job's route once per job. The Python API's automatic mode gets
every pointer in full.

Every case is built from recordings under ``tests/fixtures/ltspice_recorded``
through the recorded-run stand-in (``replaying_simulator``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from spicelib.simulators.ngspice_simulator import NGspiceSimulator

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store, lint_rules
from ltspice_mcp.lib.continuation import inspect_call
from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.pointers import POINTERS, say
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.server import GUIDE_REMINDER
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests import test_chart_signal_expressions as charts
from tests._fake_netlister import install_fixed_exporter
from tests.call_check import _arguments, calls_named, calls_refused
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    fake_simulator,
    read_page_entry,
    replaying_simulator,
    rows_as_stated,
    stage_recorded_fixture,
)
from tests.ltspice_recorder import INPUTS
from tests.test_run_checks import _LDO_OPEN_STAND_IN, _sheet


@pytest.fixture
def config(config: ServerConfig) -> ServerConfig:
    """A run here may replay a recorded log beside the raw of another
    recording, whose log names another run (the pairing check is covered in
    ``tests/test_log_pairing.py``)."""
    return dataclasses.replace(config, check_log_pairing=False)


_THREE_CASES = [{"kind": "assign", "assign": {"R1": ["1k", "2k", "3k"]}}]

#: The full sentence of the explanation of notes said before.
_EXPLAINED = say("notes_said_before")
#: The route's short form, once the session was sent it in full.
_SHORT_ROUTE = POINTERS["measurements_route"].short
assert _SHORT_ROUTE is not None


def _tokens(text: str) -> int:
    """A text's size in tokens, estimated as the characters of its compact
    JSON divided by 4."""
    return len(json.dumps(text, ensure_ascii=False)) // 4


def _recorded_run(build: str, case: str, raw_case: str, directory: Path) -> Path:
    """The deck of recording ``case`` in ``directory``, with the log ``build``
    wrote for it and the raw ``build`` wrote for ``raw_case`` beside it."""
    name = Path(case).name
    deck = directory / f"{name}.cir"
    shutil.copyfile(INPUTS / f"{case}.cir", deck)
    shutil.copyfile(rec.recorded(build, f"{case}.log"), directory / f"{name}.log")
    shutil.copyfile(rec.recorded(build, f"{raw_case}.raw"), directory / f"{name}.raw")
    return deck


async def _run(
    state: SessionState,
    deck: Path,
    request_id: str,
    variations: list[dict[str, Any]] = _THREE_CASES,
    **extra: Any,
) -> dict[str, Any]:
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id=request_id,
        circuits=[{"path": str(deck), "id": deck.stem}],
        variations=variations,
        execution={"wait_s": LIVENESS_S},
        lint="off",
        **extra,
    )
    assert receipt["status"] == "completed", receipt
    return receipt


def _save_omits_meas(build: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    deck = _recorded_run(build, "deck/save_omits_meas", "deck/save_omits_meas", work_dir)
    replaying_simulator(
        monkeypatch, work_dir / "save_omits_meas.raw", work_dir / "save_omits_meas.log"
    )
    return deck


async def _wait(state: SessionState, job_id: str) -> dict[str, Any]:
    return await dispatched(state, "jobs", action="wait", job_id=job_id, wait_s=LIVENESS_S)


def _every_run_failed(reply: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in reply.get("observations", []) if o["code"] == "meas_failed_in_every_run"]


async def _follow(state: SessionState, call: str) -> dict[str, Any]:
    """Run ``call``, a call as a reply writes it, through the server."""
    tool, _, arguments = call.partition("(")
    reply = await dispatched(state, tool, **_arguments(arguments[:-1]).arguments)
    assert "failures" not in reply, (call, reply["failures"])
    assert reply.get("outcome") != "failed", (call, reply)
    assert not reply.get("error"), (call, reply)
    return reply


def _route_calls(hint: str) -> list[str]:
    return [call for call in calls_named(hint) if call.startswith("analyze_results(")]


# ---------------------------------------------------------------------------
# The route to the measurements recipe is said only where it answers
# ---------------------------------------------------------------------------


async def test_no_route_to_the_recipe_where_no_log_printed_a_measurement(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """LTspice 26, ``deck/save_omits_meas``, three cases: the log of every
    run printed an error and no measurement, so the recipe fails in every run.
    No reply names the route to it: not the receipt, a status, a wait, the
    Python API's status and wait, nor the observation of the receipt, of the
    attached analysis or of ``analyze_results``. The hint names the rows'
    ``measurements_not_printed`` and ``diagnostics`` in its place, and the
    rows carry the simulator's message."""
    deck = _save_omits_meas("ltspice26", work_dir, monkeypatch)
    receipt = await _run(
        state_with_sim,
        deck,
        "no-route-26",
        analyze={"recipes": [{"key": "meas", "metric": "measurements"}]},
    )
    job_id = receipt["job_id"]
    api = SyncApi(state_with_sim)
    replies = {
        "run_experiments": receipt,
        "jobs status": await dispatched(state_with_sim, "jobs", action="status", job_id=job_id),
        "jobs wait": await _wait(state_with_sim, job_id),
        "api jobs status": await asyncio.to_thread(
            lambda: api.jobs(action="status", job_id=job_id)
        ),
        "api jobs wait": await asyncio.to_thread(
            lambda: api.jobs(action="wait", job_id=job_id, wait_s=LIVENESS_S)
        ),
    }
    analyzed = await dispatched(
        state_with_sim,
        "analyze_results",
        sources=[{"job_id": job_id}],
        recipes=[{"key": "meas", "metric": "measurements"}],
    )
    # The recipe itself fails in every run: the route would not answer.
    assert analyzed["coverage"]["runs_analyzed"] == 0, analyzed["coverage"]
    assert all("No .MEAS results" in f["message"] for f in analyzed["failures"])
    for route, reply in replies.items():
        hint = reply.get("hint", "")
        assert _route_calls(hint) == [], (route, hint)
        assert "measurements recipe" not in hint, (route, hint)
    for route in ("run_experiments", "jobs status", "api jobs status", "api jobs wait"):
        assert say("measurements_not_printed", job_id=job_id) in replies[route]["hint"], route
    # Every row names it, so the receipt states it once.
    assert receipt["runs"]["every_row"]["measurements_not_printed"] == ["vfinal"]
    for row in rows_as_stated(receipt):
        assert row["measurements_not_printed"] == ["vfinal"]
        assert any("Voltage not found" in d["first_text"] for d in row["diagnostics"]), row
    for where, reply in {"receipt": receipt, "analyze_results": analyzed}.items():
        (observation,) = _every_run_failed(reply)
        assert "measurements recipe" not in observation["detail"], where
        assert observation["detail"].endswith(say("measurements_diagnostics")), where
    # The receipt holds the attached analysis's note whole.
    (said,) = _every_run_failed(receipt)
    assert _every_run_failed(receipt["analysis"]["result"]) == [
        {"code": said["code"], "kind": said["kind"], "in_receipt": True}
    ]


async def test_the_route_is_said_with_a_key_where_the_log_printed_the_failure(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """LTspice XVII, the same deck: every log printed ``vfinal`` FAIL'ed, so
    the recipe reads each run. The receipt routes to it with a call that
    carries ``"key": "meas"``, and the call, run, answers each run's
    ``failed_measurements``."""
    deck = _save_omits_meas("ltspice17", work_dir, monkeypatch)
    receipt = await _run(state_with_sim, deck, "route-xvii")
    (call,) = _route_calls(receipt["hint"])
    assert '"key": "meas"' in call
    assert calls_refused(call) == []
    answered = await _follow(state_with_sim, call)
    rows = answered["results"]["meas"]["values"]
    assert len(rows) == 3
    assert all(row["value"]["failed_measurements"] == ["vfinal"] for row in rows), rows
    (observation,) = _every_run_failed(receipt)
    assert observation["detail"].endswith(say("measurements_recipe_reads"))


def test_the_routes_call_validates_and_a_keyless_or_misspelled_recipe_does_not():
    """The call the route writes validates, recipe items included. A recipe
    with no ``key``, or with a metric the server has not, is refused by the
    check, as ``analyze_results`` refuses it."""
    (call,) = POINTERS["measurements_route"].calls(job_id="exp_d_1")
    assert '"key": "meas"' in call
    assert calls_refused(call) == []
    keyless = (
        'analyze_results(sources=[{"job_id": "exp_d_1"}], recipes=[{"metric": "measurements"}])'
    )
    misspelled = (
        'analyze_results(sources=[{"job_id": "exp_d_1"}], '
        'recipes=[{"key": "m", "metric": "measurment"}])'
    )
    assert "key: Field required" in calls_refused(keyless)[0]
    assert "unsupported recipe metric 'measurment'" in calls_refused(misspelled)[0]


async def test_a_record_written_before_printed_was_kept_names_no_route(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """XVII, ``deck/save_omits_meas``: the same job, its runs' records
    without ``printed`` as one written before the server kept it, does not
    say the recipe reads its logs, nor that they printed nothing, which it does
    not know. The status names no route, and the observation points to the
    rows' diagnostics."""
    deck = _save_omits_meas("ltspice17", work_dir, monkeypatch)
    receipt = await _run(state_with_sim, deck, "record-before-printed")
    job_id = receipt["job_id"]
    assert _route_calls(receipt["hint"])
    for case in state_with_sim.all_jobs[job_id].cases:
        assert case.measurement_facts is not None
        assert case.measurement_facts.pop("printed") is True
    status = await dispatched(state_with_sim, "jobs", action="status", job_id=job_id)
    assert _route_calls(status["hint"]) == []
    assert say("measurements_not_printed", job_id=job_id) not in status.get("hint", "")
    (observation,) = _every_run_failed(status)
    assert observation["detail"].endswith(say("measurements_diagnostics"))


# ---------------------------------------------------------------------------
# Said once: the explanation of notes said before is a session pointer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("build", rec.BUILDS)
async def test_three_waits_send_the_explanation_once(
    build: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Three waits on one job, ``deck/save_omits_meas``. The first wait
    shortens the job's pointer and says once why; the later waits send the
    short form alone (XVII: the route's, 19 tokens) or no hint at all
    (LTspice 26: its pointer has no short form)."""
    deck = _save_omits_meas(build, work_dir, monkeypatch)
    receipt = await _run(state_with_sim, deck, f"three-waits-{build}")
    job_id = receipt["job_id"]
    first, second, third = [await _wait(state_with_sim, job_id) for _ in range(3)]
    if rec.generation(build) == "xvii":
        assert first["hint"] == f"{_SHORT_ROUTE} {_EXPLAINED}"
        assert second["hint"] == third["hint"] == _SHORT_ROUTE
        assert _tokens(second["hint"]) == 19
        assert _tokens(first["hint"]) == 93
    else:
        assert first["hint"] == _EXPLAINED
        assert _tokens(first["hint"]) == 74
        assert "hint" not in second and "hint" not in third


async def test_the_explanation_is_said_once_per_session_across_jobs(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """60 cases of a stepped LTspice 26 run (``ltspice_step_tran`` with the
    log of ``log/meas_step``) whose deck has ``.meas`` cards: the receipt
    routes to the recipe, and three waits shorten the route. The first wait
    says why once; the second and third do not, whose tokens go to run rows. A second job of the same session gets no explanation on
    its waits."""
    deck = work_dir / "meas_step.cir"
    shutil.copyfile(INPUTS / "log/meas_step.cir", deck)
    raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
    log = work_dir / "meas_step.log"
    shutil.copyfile(rec.recorded("ltspice26", "log/meas_step.log"), log)
    replaying_simulator(monkeypatch, raw, log)
    sixty = [{"kind": "assign", "assign": {"R1": [f"{k}k" for k in range(1, 61)]}}]
    first_job = await _run(state_with_sim, deck, "sixty-cases", variations=sixty)
    assert first_job["completeness"]["produced"] == 60
    waits = [await _wait(state_with_sim, first_job["job_id"]) for _ in range(3)]
    # The rows a cut left out are named first (presenter), then the notes.
    assert waits[0]["hint"].endswith(f"{_SHORT_ROUTE} {_EXPLAINED}")
    for later in waits[1:]:
        assert later["hint"].endswith(_SHORT_ROUTE)
        assert _EXPLAINED not in later["hint"]
        # The tokens the explanation took go to run rows under the target.
        assert later["runs"]["returned"] >= waits[0]["runs"]["returned"]
    second_job = await _run(state_with_sim, deck, "sixty-cases-again", variations=sixty)
    for _ in range(2):
        wait = await _wait(state_with_sim, second_job["job_id"])
        assert _EXPLAINED not in wait.get("hint", ""), wait.get("hint")
        assert _SHORT_ROUTE in wait["hint"]


async def test_the_python_api_gets_every_pointer_in_full(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """XVII, ``deck/save_omits_meas``: the Python API's waits carry the route
    in full every time, and never the explanation of notes said before."""
    deck = _save_omits_meas("ltspice17", work_dir, monkeypatch)
    receipt = await _run(state_with_sim, deck, "api-in-full")
    job_id = receipt["job_id"]
    api = SyncApi(state_with_sim)
    full = say("measurements_route", job_id=job_id)
    for _ in range(3):
        reply = await asyncio.to_thread(
            lambda: api.jobs(action="wait", job_id=job_id, wait_s=LIVENESS_S)
        )
        assert full in reply["hint"]
        assert _EXPLAINED not in reply["hint"]


def test_the_python_api_is_asked_about_in_four_places():
    """Whether a call came through the Python API's automatic mode is asked
    at four places; the reply's notes ask it through one helper."""
    import ast

    from tests._source_scan import modules

    calls = [
        path
        for path, tree in modules().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", getattr(node.func, "attr", None)) == "in_automatic_door"
    ]
    assert len(calls) == 4, calls


# ---------------------------------------------------------------------------
# A session pointer holds no fact of the reply
# ---------------------------------------------------------------------------


def test_a_session_pointer_reads_the_same_for_every_job_and_path_spelling():
    """A session pointer's text holds no path and no job id, so one note
    covers every job and sheet, whatever the platform's spelling of a path:
    rendered with a Windows path and a non-ASCII name, or a POSIX one, and
    with two job ids, it reads the same, and its calls validate. A call with
    a Windows path and a non-ASCII name is written with JSON escapes and
    validates too."""
    for pointer in POINTERS.values():
        if pointer.scope != "session":
            continue
        windows = pointer.text(job_id="exp_a", path="D:\\Jürgen\\proj\\a.asc")
        posix = pointer.text(job_id="exp_b", path="/srv/proj/a.asc")
        assert windows == posix, pointer.code
        assert "exp_" not in windows and "a.asc" not in windows, pointer.code
        for call in pointer.calls():
            assert calls_refused(call) == [], (pointer.code, call)
    call = inspect_call("symbols", path="D:\\Jürgen\\proj\\a.asc")
    assert "\\\\" in call
    assert calls_refused(call) == []


# ---------------------------------------------------------------------------
# The guide reminder is the table's session pointer
# ---------------------------------------------------------------------------


async def test_the_guide_reminder_is_the_tables_and_is_said_once(state_no_sim: SessionState):
    """The server's reminder is the session pointer ``guide_reminder``: the
    first reply of the server carries it, the next does not, and the call it
    writes reads the guide."""
    pointer = POINTERS["guide_reminder"]
    assert pointer.scope == "session"
    assert (
        pointer.text()
        == GUIDE_REMINDER
        == (
            "This server has not been asked for the guide since it started. If you have not "
            'read it, read its core first: inspect(queries=[{"kind": "guide"}]), or api.guide() '
            "in Python. Its index names the section for this task."
        )
    )
    assert _tokens(GUIDE_REMINDER) == 55
    first = await dispatched(state_no_sim, "inspect", queries=[{"kind": "reference"}])
    second = await dispatched(state_no_sim, "inspect", queries=[{"kind": "reference"}])
    assert GUIDE_REMINDER in first["hint"]
    assert GUIDE_REMINDER not in second.get("hint", "")


async def test_a_guide_read_inside_run_code_does_not_reach_the_reminder(
    state_no_sim: SessionState,
):
    """``api.guide()`` inside ``run_code`` is not a read the server records:
    the reply that ran it carries the reminder, and the session still has no
    guide read."""
    reply = await dispatched(state_no_sim, "run_code", code="len(api.guide()) > 0")
    assert reply["result"] == "True"
    assert GUIDE_REMINDER in reply["hint"]
    assert not state_no_sim.guide_read


# ---------------------------------------------------------------------------
# Each pointer with a call is followed on a recorded case
# ---------------------------------------------------------------------------


async def _follow_measurements_route(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deck = _save_omits_meas("ltspice17", work_dir, monkeypatch)
    receipt = await _run(state, deck, "follow-route")
    (call,) = _route_calls(receipt["hint"])
    assert call in say("measurements_route", job_id=receipt["job_id"])
    await _follow(state, call)


async def _follow_measurements_cards_route(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deck = _recorded_run(
        "ltspice26", "log/meas_when_threshold_tran", "raw/tran_uncompressed", work_dir
    )
    replaying_simulator(
        monkeypatch,
        work_dir / "meas_when_threshold_tran.raw",
        work_dir / "meas_when_threshold_tran.log",
    )
    receipt = await _run(state, deck, "follow-cards")
    (call,) = _route_calls(receipt["hint"])
    assert call in say("measurements_cards_route", job_id=receipt["job_id"])
    await _follow(state, call)


async def _follow_notes_said_before(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    deck = _save_omits_meas("ltspice17", work_dir, monkeypatch)
    receipt = await _run(state, deck, "follow-explained")
    wait = await _wait(state, receipt["job_id"])
    assert _EXPLAINED in wait["hint"]
    status_call, reference_call = POINTERS["notes_said_before"].calls()
    status = await _follow(
        state, status_call.replace("<the job's id>", json.dumps(receipt["job_id"]))
    )
    assert say("measurements_route", job_id=receipt["job_id"]) in status["hint"]
    # The reference call, filled with a rule's id, gives that rule's remedy.
    rule = "meas-trig-degrees"
    remedy = lint_rules.RULES_BY_ID[rule].remedy
    assert remedy is not None
    (entry,) = (
        await _follow(state, reference_call.replace("<the rule's id>", json.dumps(rule)))
    )["results"]
    (match, *_) = entry["data"]["matches"]
    assert (match["family"], match["name"]) == ("rule", rule)
    assert match["summary"].endswith(remedy)


async def _follow_cancel_call(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job held running with an open pin: the call its receipt writes
    cancels it."""
    held: list = []
    fake_simulator(monkeypatch, delay_s=None, held=held)
    running = SessionState.create(
        dataclasses.replace(state.config, simulator="ngspice"),
        available={"ngspice": NGspiceSimulator},
    )
    install_fixed_exporter(running, _LDO_OPEN_STAND_IN)
    receipt = await dispatched(
        running,
        "run_experiments",
        request_id="follow-cancel",
        circuits=[{"path": str(_sheet(work_dir)), "id": "ldo_open"}],
        execution={"wait_s": 0},
    )
    said = say("cancel_call", job_id=receipt["job_id"], control_token=receipt["control_token"])
    assert said in receipt["hint"]
    (call,) = [c for c in calls_named(said) if 'action="cancel"' in c]
    try:
        await _follow(running, call)
    finally:
        status = await dispatched(running, "jobs", action="status", job_id=receipt["job_id"])
        if status["status"] != "cancelled":
            # Leave no job held running when the followed call did not stop it.
            await dispatched(
                running,
                "jobs",
                action="cancel",
                job_id=receipt["job_id"],
                control_token=receipt["control_token"],
            )
    assert status["status"] == "cancelled"


async def _follow_unresolved_symbol(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The symbols call of the remedy, filled with the sheet's path, lists
    the symbol names the sheet resolves."""
    del monkeypatch
    sheet = _sheet(work_dir)
    (call,) = POINTERS["remedy:unresolved_symbol"].calls()
    (entry,) = (
        await _follow(state, call.replace("<the sheet's path>", json.dumps(str(sheet))))
    )["results"]
    assert entry["ok"], entry
    assert entry["data"]["symbols"], entry


async def _follow_guide_reminder(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del work_dir, monkeypatch
    first = await dispatched(state, "inspect", queries=[{"kind": "reference"}])
    (call,) = [c for c in calls_named(first["hint"]) if c in GUIDE_REMINDER]
    (entry,) = (await _follow(state, call))["results"]
    assert entry["ok"], entry


async def _follow_page_call(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    del monkeypatch
    raw = stage_recorded_fixture(work_dir, "ltspice_step_tran")
    first = await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(raw), "label": "stepped"}],
        recipes=[{"key": "values", "metric": "value", "expr": "V(out)", "at": "900u"}],
        all_steps=True,
        include={"per_run": {"limit": 1}},
    )
    (entry,) = first["cut"].values()
    assert POINTERS["page_call"].text() in first["hint"]
    page = await read_page_entry(state, entry["next"])
    assert page["results"]["values"]["per_run"]["items"]


async def _follow_dialect_not_named(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The read the refusal of a raw whose header names no simulator writes,
    with the simulator filled in, reads the file."""
    del monkeypatch
    from tests.test_refusal_ways_on import _follow_dialect_call, _says_dialect, _unnamed_raw

    raw = _unnamed_raw(work_dir)
    query = [{"kind": "results", "view": "signals", "path": str(raw)}]
    (entry,) = (await dispatched(state, "inspect", queries=query))["results"]
    await _follow_dialect_call(state, _says_dialect(entry["error"]["message"], raw))


def _ngspice_state(work_dir: Path) -> SessionState:
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not on PATH")
    from tests.test_resume_surface import _DECK, _state

    (work_dir / "divider.cir").write_text(_DECK, encoding="utf-8")
    return _state(work_dir)


async def _follow_resume_retry(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume that left a failed case out names retry_failed; the call it
    writes, with a new request id, runs that case again."""
    del state
    from tests.conftest import CONTROLLED_STARTUP_REASON, CONTROLLED_STARTUP_REFUSED
    from tests.test_refusal_ways_on import _resume_calls, _run
    from tests.test_resume_surface import _fail_second_case

    if CONTROLLED_STARTUP_REFUSED:
        # The reply follows a recoverable job, which the server refuses here.
        pytest.skip(CONTROLLED_STARTUP_REASON)
    running = _ngspice_state(work_dir)
    _fail_second_case(monkeypatch)
    job = await _run(running, "follow-retry", recoverable=True)
    try:
        resumed = await dispatched(
            running, "jobs", action="resume", job_id=job["job_id"], resume_request_id="first"
        )
        (call,) = _resume_calls(resumed["hint"])
        followed = await _follow(
            running, call.replace("<a new resume_request_id>", json.dumps("second"))
        )
        assert followed["resumed"] is True, followed
    finally:
        await running.job_registry.drain_pending()


async def _follow_not_recoverable(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The submission the refusal of a resume of a job not submitted as
    recoverable writes, over the caller's request with a new request id, is
    accepted and runs a job a resume reads without refusing. Where the server
    refuses a recoverable ngspice run, the refusal writes no call."""
    del state
    from tests.conftest import CONTROLLED_STARTUP_REFUSED, recorded_fixture_simulator
    from tests.test_refusal_ways_on import _filled, _request

    running = _ngspice_state(work_dir)
    recorded_fixture_simulator(monkeypatch)
    sent = _request(running, "follow-plain")
    try:
        job = await dispatched(running, "run_experiments", **sent)
        refused = await dispatched(
            running, "jobs", action="resume", job_id=job["job_id"], resume_request_id="r"
        )
        assert refused["error"]["code"] == "not_recoverable"
        if CONTROLLED_STARTUP_REFUSED:
            assert refused["hint"] == say("not_recoverable", simulator="NGspiceSimulator")
            assert not calls_named(refused["hint"]), refused["hint"]
            return
        (call,) = [c for c in calls_named(refused["hint"]) if c.startswith("run_experiments(")]
        written = _filled(call, **{"a new request_id": "follow-recoverable"})
        again = await _follow(
            running,
            "run_experiments("
            + ", ".join(
                f"{key}={json.dumps(value)}"
                for key, value in {
                    **sent,
                    **written,
                    "execution": {**sent["execution"], **written["execution"]},
                }.items()
            )
            + ")",
        )
        resumed = await _follow(
            running,
            f'jobs(action="resume", job_id={json.dumps(again["job_id"])}, '
            'resume_request_id="r")',
        )
        assert resumed["resumed"] is False
    finally:
        await running.job_registry.drain_pending()


async def _follow_server_restarted(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The call the reply of a job whose process stopped writes runs the
    stopped case again: a job not submitted as recoverable is submitted again
    under a new request id, and a recoverable job is resumed."""
    from tests.conftest import (
        CONTROLLED_STARTUP_REASON,
        CONTROLLED_STARTUP_REFUSED,
        recorded_fixture_simulator,
    )
    from tests.test_refusal_ways_on import _filled, _resume_calls
    from tests.test_run_end import _stopped_job

    stopped = _stopped_job(work_dir, "exp_stopped_plain", "FakeSim", ["running"])
    experiment_store.save_job(stopped)
    status = await dispatched(state, "jobs", action="status", job_id=stopped.job_id)
    assert not _resume_calls(status["hint"]), status["hint"]
    (call,) = [c for c in calls_named(status["hint"]) if c.startswith("run_experiments(")]
    written = _filled(call, **{"a new request_id": "follow-again"})
    fake_simulator(monkeypatch)
    sent = {"circuits": [{"path": str(work_dir / "deck.cir")}], "lint": "off", **written}
    again = await _follow(
        state,
        "run_experiments(" + ", ".join(f"{k}={json.dumps(v)}" for k, v in sent.items()) + ")",
    )
    assert again["completeness"]["produced"] == 1, again
    await state.settled()
    monkeypatch.undo()

    running = _ngspice_state(work_dir)
    if CONTROLLED_STARTUP_REFUSED:
        # The resume follows a recoverable job, which the server refuses here.
        pytest.skip(CONTROLLED_STARTUP_REASON)
    held = asyncio.Event()
    callbacks = {}

    def held_submission(self, netlist, run_filename, callback, **kwargs):
        callbacks[Path(run_filename).stem] = callback
        self.loop.call_soon_threadsafe(held.set)
        return object()

    async def confirmed_kill(self, token):
        callbacks.pop(token)(RunOutcome("", "", 0, "Stopped by test simulator"))

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", held_submission)
    monkeypatch.setattr(ExperimentRunner, "_kill_case", confirmed_kill)
    try:
        receipt = await dispatched(
            running,
            "run_experiments",
            request_id="follow-stopped",
            circuits=[{"path": "divider.cir"}],
            execution={"recoverable": True, "wait_s": 0},
            lint="off",
        )
        await asyncio.wait_for(held.wait(), LIVENESS_S)
        await running.job_registry.cancel_running(running.runners, running)
        # The resume is refused while the stopped job's coordinator still runs.
        await running.settled()
        status = await dispatched(running, "jobs", action="status", job_id=receipt["job_id"])
        assert status["status"] == "interrupted", status
        (call,) = _resume_calls(status["hint"])
        monkeypatch.undo()
        recorded_fixture_simulator(monkeypatch)
        resumed = await _follow(
            running,
            call.replace("<a new resume_request_id>", json.dumps("again")).replace(
                "<the job's control_token>", json.dumps(receipt["control_token"])
            ),
        )
        assert resumed["resumed"] is True, resumed
    finally:
        await running.job_registry.cancel_running(running.runners, running)
        await running.job_registry.drain_pending()


def _folder(work_dir: Path, name: str) -> Path:
    """A folder of its own under ``work_dir``, for one of a pointer's cases."""
    folder = work_dir / name
    folder.mkdir()
    return folder


async def _follow_chart_ratio_off_ac(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ratio charted on a transient result, by path and by job: the tone
    call it writes reads the source charted."""
    del monkeypatch
    await charts.test_a_ratio_on_a_transient_result_names_the_tone_recipe_and_the_python_route(
        state, _folder(work_dir, "by_path")
    )
    await charts.test_a_ratio_charted_by_job_names_the_job_s_case_in_its_calls(
        state, _folder(work_dir, "by_job")
    )


async def _follow_chart_noise_form(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A form of noise densities, drawn by signals and by panels: the chart
    of the densities it writes draws them."""
    del monkeypatch
    await charts.test_a_form_of_noise_densities_names_the_densities_drawn_as_they_are(
        state, _folder(work_dir, "signals")
    )
    await charts.test_a_form_of_noise_densities_drawn_by_panels_names_the_panels_of_the_densities(
        state, _folder(work_dir, "panels")
    )
    raw = str(charts._stage(_folder(work_dir, "drawn"), "ltspice26", "raw/noise"))
    # The density is drawn already, spelled as the tool's examples write it
    # (LTspice stores v(onoise)): the call names it once.
    await _follow_panels_call(state, raw, [["V(onoise)"], ["-V(onoise)"]], [["V(onoise)"]])
    # Every operand of the form drawn in another panel: the form's panel,
    # left empty, is left out.
    await _follow_panels_call(
        state,
        raw,
        [["V(onoise)", "V(inoise)"], ["V(onoise)/V(inoise)"]],
        [["V(onoise)", "V(inoise)"]],
    )
    # Every form the request names becomes its densities, in its own panel,
    # in one panel, or in signals: the call names no form again and drops
    # no operand.
    await _follow_panels_call(
        state, raw, [["-V(onoise)"], ["-V(inoise)"]], [["v(onoise)"], ["v(inoise)"]]
    )
    await _follow_panels_call(
        state, raw, [["-V(onoise)", "V(inoise)/V(onoise)"]], [["v(onoise)", "v(inoise)"]]
    )
    await _follow_panels_call(
        state, raw, ["-V(onoise)", "V(inoise)/V(onoise)"], ["v(onoise)", "v(inoise)"], by="signals"
    )
    # Panels and signals both: the call sets both, each form replaced by its
    # densities, so the request's signals name no form again.
    for forms, densities in (
        (["-V(onoise)"], ["v(onoise)"]),
        (["-V(onoise)", "-V(inoise)"], ["v(onoise)", "v(inoise)"]),
    ):
        asked = {"path": raw, "panels": [[f] for f in forms], "signals": forms, "open": False}
        said = await charts._refused(state, **asked)
        (call,) = calls_named(said)
        assert f"signals={json.dumps(densities)}" in call, call
        assert f"panels={json.dumps([[d] for d in densities])}" in call, call
        reply = await charts._follow(state, call, asked)
        assert reply["signals"] == densities


async def _follow_panels_call(
    state: SessionState,
    raw: str,
    drawn: list[Any],
    named: list[Any],
    marks: list[dict[str, Any]] | None = None,
    *,
    by: str = "panels",
) -> dict[str, Any]:
    """The refusal of a chart of ``raw`` that draws ``drawn`` by ``panels``
    (or ``signals``): the call it names draws ``named`` the same way, and
    sent as written with the request's other arguments it draws them."""
    asked: dict[str, Any] = {"path": raw, by: drawn, "open": False}
    if marks is not None:
        asked["marks"] = marks
    said = await charts._refused(state, **asked)
    (call,) = calls_named(said)
    assert f"{by}={json.dumps(named)}" in call, call
    return await charts._follow(state, call, asked)


async def _follow_chart_singular_ratio(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ratio with a null where it is drawn: the windowed chart draws it."""
    del monkeypatch
    await charts.test_a_ratio_whose_denominator_is_zero_where_it_is_drawn_is_refused(
        state, work_dir
    )


async def _follow_chart_form_in_ltspice(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """in_ltspice with a form: the chart without it draws the form."""
    del monkeypatch
    await charts.test_in_ltspice_with_a_form_is_refused_and_named_without_it(state, work_dir)


async def _follow_mark_on_operand(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient mark on a negated trace, drawn by signals and by panels:
    the call it writes marks the trace."""
    del monkeypatch
    await charts.test_a_transient_mark_on_a_negated_trace_names_the_mark_on_its_trace(
        state, _folder(work_dir, "signals")
    )
    await charts.test_a_transient_mark_on_a_negated_trace_drawn_by_panels_names_the_panels(
        state, _folder(work_dir, "panels")
    )
    # V(out) drawn already, spelled v(out): the call marks it by that
    # spelling and adds no panel entry.
    raw = str(charts._stage(_folder(work_dir, "drawn"), "ltspice26", "raw/tran"))
    mark = {"key": "tr", "metric": "transient_response", "signal": "-V(out)", "mode": "step"}
    reply = await _follow_panels_call(
        state, raw, [["v(out)"], ["-V(out)"]], [["v(out)"], ["-V(out)"]], [mark]
    )
    (row,) = reply["marks"]
    assert row["value"]["signal"] == "v(out)"
    # Two marks on forms: the call moves both to their operands, drawn once
    # each, by panels and by signals.
    marks = [
        mark,
        {"key": "tri", "metric": "transient_response", "signal": "-V(in)", "mode": "step"},
    ]
    for drawn, named, by in (
        ([["-V(out)"], ["-V(in)"]], [["-V(out)", "V(out)"], ["-V(in)", "V(in)"]], "panels"),
        (["-V(out)", "-V(in)"], ["-V(out)", "-V(in)", "V(out)", "V(in)"], "signals"),
    ):
        reply = await _follow_panels_call(state, raw, drawn, named, marks, by=by)
        assert [row["value"]["signal"] for row in reply["marks"]] == ["V(out)", "V(in)"]
    # Panels and signals both: the call draws the operand and marks it.
    asked = {
        "path": raw,
        "panels": [["-V(out)"]],
        "signals": ["-V(out)"],
        "marks": [mark],
        "open": False,
    }
    (call,) = calls_named(await charts._refused(state, **asked))
    reply = await charts._follow(state, call, asked)
    (row,) = reply["marks"]
    assert row["value"]["signal"] == "V(out)"


async def _follow_job_case_status(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A results file read by its path is a case's its job did not count as
    produced: the status call its observation writes reads that case's
    failure. With the log pairing check off (this module's config) its log is
    not shown to be its run's, so the read says ``case_not_produced``."""
    from tests.test_run_end import _files_of, _stopped_job

    job = _stopped_job(state.working_dir, "exp_case_by_path", "LTspice", ["running"])
    raw, _ = _files_of(
        job,
        job.cases[0],
        rec.recorded("ltspice26", "raw/tran_killed.raw"),
        rec.recorded("ltspice26", "raw/tran_killed.log"),
    )
    experiment_store.save_job(job)
    found = await dispatched(
        state, "inspect", queries=[{"kind": "results", "view": "signals", "path": str(raw)}]
    )
    (entry,) = found["results"]
    (said,) = [item for item in entry["data"]["observations"] if item["code"] == "case_not_produced"]
    (call,) = calls_named(said["detail"])
    tool, _, arguments = call.partition("(")
    status = await dispatched(state, tool, **_arguments(arguments[:-1]).arguments)
    (failure,) = status["failures"]
    assert (failure["case_id"], failure["code"]) == ("case_0", said["evidence"]["reason"])


async def _follow_raw_count_not_written(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal of a killed LTspice AC sweep's raw, whose plot declares no
    point, writes an analyze_results call with the path; that call reads the
    log beside it and says whether the run ended: here not known, for
    ``log_not_paired``, since this module's config turns the log pairing
    check off."""
    del monkeypatch
    raw = work_dir / "x.raw"
    shutil.copyfile(rec.recorded("ltspice26", "raw/ac_killed.raw"), raw)
    shutil.copyfile(rec.recorded("ltspice26", "raw/ac_killed.log"), raw.with_suffix(".log"))
    query = [{"kind": "results", "view": "signals", "path": str(raw)}]
    (entry,) = (await dispatched(state, "inspect", queries=query))["results"]
    (call,) = calls_named(entry["error"]["message"])
    reply = await _follow(state, call)
    said = {item["code"]: item for item in reply.get("observations", [])}
    assert "run_not_ended" not in said, reply
    assert said["run_end_unknown"]["evidence"]["reason"] == "log_not_paired", reply


async def _follow_failed_run_points(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure of a run ngspice 42 stopped part way writes the read of the
    points it left, which gives them."""
    del state, monkeypatch
    from tests.test_failed_run_left import replayed

    ran = await replayed(work_dir, 42, "tranfail")
    said = (await ran.failure())["message"]
    (call,) = [c for c in calls_named(said) if c.startswith("inspect(")]
    (entry,) = (await _follow(ran.state, call))["results"]
    assert entry["ok"], entry
    observed = {item["code"]: item for item in entry["data"]["observations"]}
    assert observed["run_stopped_on_failure"]["evidence"]["points"] == 1037, entry


async def _follow_failed_run_log(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure of a run whose points no read takes writes the read of its
    log, which quotes the line ngspice ended the analysis on."""
    del state, monkeypatch
    from tests.test_failed_run_left import replayed

    ran = await replayed(work_dir, 42, "tranfail", "ascii")
    said = (await ran.failure())["message"]
    (call,) = [c for c in calls_named(said) if c.startswith("analyze_results(")]
    reply = await _follow(ran.state, call)
    assert "run_stopped_on_failure" in {item["code"] for item in reply["observations"]}, reply


async def _follow_sweep_values_log(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The values a sweep has no point at write the read of its log, which
    relays the lines LTspice wrote of them."""
    del monkeypatch
    from tests.test_result_run_end_jobs import _run

    ran, job = await _run(state.config, work_dir, "ltspice26", "log/dc_sweep_fails_part_way")
    read = await dispatched(
        ran, "inspect", queries=[{"kind": "results", "view": "signals", "job_id": job.job_id}]
    )
    (said,) = [
        item["detail"]
        for item in read["results"][0]["data"]["observations"]
        if item["code"] == "sweep_values_missing"
    ]
    (call,) = calls_named(said)
    reply = await _follow(ran, call)
    assert "solve_failure" in {item["code"] for item in reply["observations"]}, reply


async def _follow_blocks_left_out(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A default row that names a block it left out: the call returns it."""
    raw = rec.stage_run("ltspice26", "deck/directive_fourier", work_dir / "read")
    reply = await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(raw)}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (call,) = [c for c in _route_calls(reply["hint"]) if "value." in c]
    (row,) = (await _follow(state, call))["results"]["s"]["values"]
    assert row["value"]["fourier"][0]["signal"] == "V(a)"


#: The follow case of each pointer that writes a call.
_FOLLOWED: dict[str, Callable[[SessionState, Path, pytest.MonkeyPatch], Awaitable[None]]] = {
    "measurements_route": _follow_measurements_route,
    "measurements_cards_route": _follow_measurements_cards_route,
    "notes_said_before": _follow_notes_said_before,
    "cancel_call": _follow_cancel_call,
    "remedy:unresolved_symbol": _follow_unresolved_symbol,
    "guide_reminder": _follow_guide_reminder,
    "page_call": _follow_page_call,
    "dialect_not_named": _follow_dialect_not_named,
    "raw_count_not_written": _follow_raw_count_not_written,
    "failed_run_points": _follow_failed_run_points,
    "failed_run_log": _follow_failed_run_log,
    "sweep_values_log": _follow_sweep_values_log,
    "resume_retry": _follow_resume_retry,
    "not_recoverable": _follow_not_recoverable,
    "server_restarted": _follow_server_restarted,
    "chart_ratio_off_ac": _follow_chart_ratio_off_ac,
    "chart_noise_form": _follow_chart_noise_form,
    "chart_form_in_ltspice": _follow_chart_form_in_ltspice,
    "chart_singular_ratio": _follow_chart_singular_ratio,
    "mark_on_operand": _follow_mark_on_operand,
    "job_case_status": _follow_job_case_status,
    "blocks_left_out": _follow_blocks_left_out,
}


def test_every_pointer_that_writes_a_call_has_a_follow_case():
    """A pointer added with a call and no follow case fails here."""
    writes = {code for code, pointer in POINTERS.items() if pointer.calls(job_id="exp_x")}
    assert writes == set(_FOLLOWED)


@pytest.mark.parametrize("code", sorted(_FOLLOWED))
async def test_a_pointers_call_followed_on_its_case_does_not_fail(
    code: str, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    await _FOLLOWED[code](state_with_sim, work_dir, monkeypatch)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH")
async def test_an_ngspice_run_that_printed_no_measurement_gets_its_lint_finding_and_no_route(
    work_dir: Path,
):
    """ngspice in batch mode skips a ``.meas`` and prints no measurement: the
    run's receipt carries the ``meas-ngspice-batch`` finding with the subject and
    evidence the linter writes for the deck, and its hint names no measurements route."""
    from ltspice_mcp.lib.lint_rules import lint_deck
    from ltspice_mcp.lib.simulator import detect_simulators
    from tests.conftest import terminal_experiment

    deck = "V1 in 0 1\n.meas tran peak MAX V(in)\n.tran 1u 1m\n.end\n"
    (work_dir / "deck.cir").write_text(deck, encoding="utf-8")
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    state = SessionState.create(config, detect_simulators(config))
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "meas-ngspice-batch",
            "circuits": [{"path": "deck.cir", "id": "dut"}],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )

    (expected,) = lint_deck(deck, work_dir / "deck.cir", "ngspice", "NGspiceSimulator")
    carried = [
        finding
        for entry in receipt.get("lint", [])
        for finding in entry["findings"]
        if finding["rule_id"] == "meas-ngspice-batch"
    ]
    assert [(finding["subject"], finding["evidence"]) for finding in carried] == [
        (expected["subject"], expected["evidence"])
    ]
    assert '"metric": "measurements"' not in receipt["hint"]
    assert say("measurements_not_printed", job_id=receipt["job_id"]) in receipt["hint"]


async def test_the_way_on_from_a_killed_ngspice_raw_with_no_writer_named_reads_its_records(
    state_with_sim: SessionState, work_dir: Path
):
    """The refusal of the killed ngspice run's raw, read with no ``dialect``,
    names the read with ``dialect``; followed with ngspice filled in, it
    reads the file's 1280 whole records."""
    from tests.test_refusal_ways_on import _filled, _says_dialect

    raw = work_dir / "x.raw"
    runs = Path(__file__).parent / "fixtures" / "ngspice_runs"
    shutil.copyfile(runs / "tran_killed.raw", raw)
    shutil.copyfile(runs / "tran_killed.log", raw.with_suffix(".log"))
    query = [{"kind": "results", "view": "signals", "path": str(raw)}]
    (entry,) = (await dispatched(state_with_sim, "inspect", queries=query))["results"]
    message = entry["error"]["message"]
    assert "holds 20480 bytes after its header" in message
    (call,) = [c for c in _says_dialect(message, raw) if c.startswith("inspect(")]
    arguments = _filled(call, **{"the simulator that wrote it": "ngspice"})
    (read,) = (await dispatched(state_with_sim, "inspect", **arguments))["results"]
    assert read["ok"], read
    (ended,) = [o for o in read["data"]["observations"] if o["code"] == "run_not_ended"]
    assert ended["evidence"]["points"] == 1280


@pytest.mark.parametrize("chosen", [False, True], ids=["no-plot-chosen", "plot-chosen"])
@pytest.mark.parametrize("code", ["results_log_missing", "log_read_anyway"])
async def test_the_ways_on_from_a_results_file_whose_log_gives_nothing_answer_as_sent(
    state_no_sim: SessionState, work_dir: Path, code: str, chosen: bool
):
    """Two pointers that write no call: a results file with no log beside it,
    and one beside another run's log. The recipe's refusal ends with the
    pointer in the form of the request, with or without ``plot_index``, and
    each way it names is sent: a copy of the log at the name looked for, the
    log by its own path, without the plot where one was chosen."""
    raw, log = work_dir / "x.raw", work_dir / "x.log"
    recipes = [{"key": "m", "metric": "measurements"}]
    plot = {"plot_index": 0} if chosen else {}
    own = rec.recorded("ltspice26", "raw/tran.log")
    shutil.copyfile(rec.recorded("ltspice26", "raw/tran.raw"), raw)
    if code == "log_read_anyway":
        shutil.copyfile(rec.recorded("ltspice26", "raw/step_tran.log"), log)
    # This module turns the pairing check off; here it is on.
    config = dataclasses.replace(state_no_sim.config, check_log_pairing=True)
    paired = SessionState.create(config, available={})

    async def ask(state: SessionState, path: Path, **extra: Any) -> dict[str, Any]:
        sources = [{"path": str(path), "label": "run", **extra}]
        return await dispatched(state, "analyze_results", sources=sources, recipes=recipes)

    (failure,) = (await ask(paired, raw, **plot))["failures"]
    assert failure["message"].endswith(say(code, plot_chosen=chosen)), failure
    if code == "results_log_missing":
        shutil.copyfile(own, log)
        answered = [await ask(paired, raw, **plot), await ask(paired, log)]
    else:
        answered = [await ask(state_no_sim, raw, **plot), await ask(paired, log)]
    for reply in answered:
        assert "failures" not in reply, reply
        assert reply["results"]["m"]["values"], reply
