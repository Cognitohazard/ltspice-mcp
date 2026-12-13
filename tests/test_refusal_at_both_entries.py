"""A refused call is one refusal at the tool call and in the Python API.

Each refusal below is sent through the server's own dispatch
(``server.call_tool``) and through the Python API. The tool call sets
``isError``; the Python API raises ``ApiCallError``. The exception's ``code``,
``hint`` and ``payload`` are the reply's code, hint and ``structuredContent``,
and its message is the reply's message, less the two things only the tool call
adds: the read-the-guide reminder (``server._with_guide_reminder``) and the
sentence that says where a Python snippet runs (``errors.caller_message``).
A hint is the recovery step and never repeats the message; a refusal with no
recovery step carries no hint.

The answers that stay answers are here too: a dry run that reports a failing
op, and a path refused inside one ``inspect`` query.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import json
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest
from mcp import types
from pydantic import BaseModel, ValidationError

from ltspice_mcp.api import ApiCallError, ApiValidationError
from ltspice_mcp.errors import (
    ERROR_HINTS,
    JobNotFoundError,
    PathSecurityError,
    python_route_text,
    reply_error_code,
)
from ltspice_mcp.server import GUIDE_REMINDER
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import experiments, verify
from ltspice_mcp.tools._base import refused_by_its_code
from tests._asc_ops import DIVIDER_DECK, DIVIDER_OPS
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    SyncApi,
    dispatch,
    fake_simulator,
    patch_stub_bootstrap,
)
from tests.test_jobs_tool import _circuit, _experiment, _persist_experiment
from tests.test_unreadable_job_record import held_open

#: An argument refusal's recovery step for ``tool``: its reference lookup.
_ARGUMENT_STEP = (
    'Correct the call and send it again; inspect(queries=[{{"kind": "reference", '
    '"query": "{tool}"}}]) lists every argument {tool} takes.'
)


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _without_reminder(reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` less the read-the-guide reminder the first reply of a session
    carries after its hint."""
    reply = json.loads(json.dumps(reply))
    hint = reply.get("hint")
    if isinstance(hint, str) and GUIDE_REMINDER in hint:
        rest = hint.replace(GUIDE_REMINDER, "").strip()
        if rest:
            reply["hint"] = rest
        else:
            del reply["hint"]
    return reply


def _message(reply: dict[str, Any], state: SessionState) -> str:
    """What the reply says went wrong, less the sentence that says where a
    Python snippet runs."""
    error = reply["error"]
    said = error if isinstance(error, str) else error["message"]
    route = " " + python_route_text(state.tool_dispatch)
    return said[: -len(route)] if said.endswith(route) else said


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value))


def at_tool_call(state: SessionState, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """The refusal ``tool`` answers ``arguments`` with at the tool call."""
    result = asyncio.run(dispatch(state, tool, arguments))
    assert result.is_error, result.structured_content
    assert result.structured_content is not None
    return _without_reminder(result.structured_content)


def in_python(state: SessionState, tool: str, arguments: dict[str, Any]) -> ApiCallError:
    """The ``ApiCallError`` the Python API raises for the same call."""
    with pytest.raises(ApiCallError) as raised:
        getattr(SyncApi(state), tool)(**arguments)
    return raised.value


#: Fields a call mints afresh, so two calls of one refusal differ in them.
_MINTED = ("request_id", "build_id")


def _comparable(reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` less what two calls of one refusal cannot share: the ids each
    call mints."""
    reply = _without_reminder(reply)
    for name in _MINTED:
        if name in reply:
            reply[name] = "minted"
    return reply


def assert_one_refusal(state: SessionState, reply: dict[str, Any], exc: ApiCallError) -> None:
    assert exc.code == reply_error_code(reply)
    assert exc.code is not None
    assert exc.hint == (reply.get("hint") or None)
    assert _comparable(_plain(dict(exc.payload))) == _comparable(reply)
    assert str(exc) == _message(reply, state)
    if exc.hint is not None:
        assert exc.hint in getattr(exc, "__notes__", ())
        assert _message(reply, state) not in exc.hint


@dataclass
class Refusal:
    """One refusal: the state it needs, the call, and the code both give."""

    state: str
    tool: str
    code: str
    arguments: Callable[[SessionState, Path, pytest.MonkeyPatch], dict[str, Any]]
    #: Held around both calls (a record held open, a handler that faults).
    holding: Callable[[SessionState, Path], contextlib.AbstractContextManager[Any]] = field(
        default=lambda _state, _work_dir: contextlib.nullcontext()
    )
    #: Whether the recovery step is a hint, or the message names its way on.
    hinted: bool = True


def _deck(work_dir: Path) -> Path:
    deck = work_dir / "rc.cir"
    deck.write_text("V1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n", encoding="utf-8")
    return deck


def _sheet_sha(work_dir: Path) -> str:
    return sha256_hex((work_dir / "Draft1.asc").read_bytes())


def _faulting_check(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fault(*_args: object, **_kwargs: object) -> Any:
        raise KeyError("PinName")

    monkeypatch.setattr(verify, "evaluate_verify_circuit", fault)


def _stored_job_id(work_dir: Path) -> str:
    job = _experiment(work_dir, _circuit(work_dir), status="completed", case_status="produced")
    _persist_experiment(job, work_dir)
    return job.job_id


def _held_record(state: SessionState, work_dir: Path) -> contextlib.AbstractContextManager[Any]:
    return held_open(state.store.job_record(_RECORDED[work_dir]))


_RECORDED: dict[Path, str] = {}


def _record_then_status(state: SessionState, work_dir: Path, _mp: Any) -> dict[str, Any]:
    _RECORDED[work_dir] = _stored_job_id(work_dir)
    return {"action": "status", "job_id": _RECORDED[work_dir]}


def _conflicting_request(
    state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    fake_simulator(monkeypatch)
    deck = _deck(work_dir)
    first = asyncio.run(
        dispatch(
            state,
            "run_experiments",
            {
                "request_id": "once",
                "circuits": [{"path": str(deck), "id": "a"}],
                "execution": {"wait_s": LIVENESS_S},
            },
        )
    )
    assert not first.is_error
    return {"request_id": "once", "circuits": [{"path": str(deck), "id": "b"}]}


def _unrunnable_recipe(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    fake_simulator(monkeypatch)
    return {
        "circuits": [{"path": str(_deck(work_dir)), "id": "dut"}],
        "analyze": {"recipes": [{"key": "k", "metric": "signal_stats"}]},
        # Not waited on in Python: a block let through is a job to wait for.
        "wait": False,
    }


REFUSALS: dict[str, Refusal] = {
    "a bad argument": Refusal(
        "state_no_sim",
        "analyze_results",
        "invalid_arguments",
        lambda *_: {"sources": [], "recipes": [], "bogus": 1},
    ),
    "a circuit outside the sandbox, run_experiments": Refusal(
        "state_with_sim",
        "run_experiments",
        "path_denied",
        lambda *_: {"circuits": [{"path": "/etc/x.cir"}]},
    ),
    "a sheet outside the sandbox, edit_schematic": Refusal(
        "asc_state", "edit_schematic", "path_denied", lambda *_: {"path": "/etc/x.asc", "ops": []}
    ),
    "a circuit outside the sandbox, verify_circuit": Refusal(
        "state_no_sim", "verify_circuit", "path_denied", lambda *_: {"path": "/etc/x.cir"}
    ),
    "a missing circuit, verify_circuit": Refusal(
        "state_no_sim",
        "verify_circuit",
        "circuit_not_found",
        lambda _s, work_dir, _m: {"path": str(work_dir / "missing.cir")},
        hinted=False,
    ),
    "a file of another kind, verify_circuit": Refusal(
        "state_no_sim",
        "verify_circuit",
        "unsupported_file",
        lambda _s, work_dir, _m: {
            "path": str(_written(work_dir / "notes.txt", "not a circuit\n"))
        },
        hinted=False,
    ),
    "an unknown job": Refusal(
        "state_no_sim", "jobs", "job_not_found", lambda *_: {"action": "status", "job_id": "nope"}
    ),
    "an op that fails": Refusal(
        "asc_state",
        "edit_schematic",
        "op_failed",
        lambda _s, work_dir, _m: {
            "path": "Draft1.asc",
            "expected_sha256": _sheet_sha(work_dir),
            "ops": [{"op": "set_component_value", "reference": "R999", "value": "1k"}],
        },
    ),
    "a stale expected_sha256": Refusal(
        "asc_state",
        "edit_schematic",
        "revision_conflict",
        lambda *_: {
            "path": "Draft1.asc",
            "expected_sha256": "0" * 64,
            "ops": [{"op": "set_component_value", "reference": "R1", "value": "2k"}],
        },
    ),
    "no expected_sha256 for an existing sheet": Refusal(
        "asc_state",
        "edit_schematic",
        "expected_sha256_required",
        lambda *_: {
            "path": "Draft1.asc",
            "ops": [{"op": "set_component_value", "reference": "R1", "value": "2k"}],
        },
    ),
    "a fault inside the operation": Refusal(
        "state_no_sim",
        "verify_circuit",
        "internal_error",
        lambda _s, work_dir, monkeypatch: (
            _faulting_check(monkeypatch) or {"path": str(_deck(work_dir))}
        ),
        hinted=False,
    ),
    "a job record that cannot be read": Refusal(
        "state_no_sim",
        "jobs",
        "job_record_unreadable",
        _record_then_status,
        holding=_held_record,
    ),
    "a cursor no tool minted": Refusal(
        "asc_state",
        "edit_schematic",
        "invalid_cursor",
        lambda *_: {
            "path": "Draft1.asc",
            "ops": [],
            "return_views": ["pin_legend"],
            "view_cursors": {"pin_legend": "garbage"},
            # A page cursor is a control of one handler page.
            "raw_page": True,
        },
    ),
    "a recipe the attached analysis cannot run": Refusal(
        "state_with_sim",
        "run_experiments",
        "recipe_invalid",
        lambda _s, work_dir, monkeypatch: _unrunnable_recipe(work_dir, monkeypatch),
    ),
    "a request_id sent again with other arguments": Refusal(
        "state_with_sim",
        "run_experiments",
        "idempotency_conflict",
        _conflicting_request,
        hinted=False,
    ),
}


def _written(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", list(REFUSALS))
def test_a_refusal_is_the_same_at_the_tool_call_and_in_the_python_api(
    name: str,
    request: pytest.FixtureRequest,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    refusal = REFUSALS[name]
    state: SessionState = request.getfixturevalue(refusal.state)
    arguments = refusal.arguments(state, work_dir, monkeypatch)
    tool_arguments = {
        key: value for key, value in arguments.items() if key not in ("wait", "raw_page")
    }
    with refusal.holding(state, work_dir):
        reply = at_tool_call(state, refusal.tool, tool_arguments)
        exc = in_python(state, refusal.tool, arguments)
    assert reply_error_code(reply) == refusal.code
    assert_one_refusal(state, reply, exc)
    assert bool(reply.get("hint")) is refusal.hinted


def test_an_argument_refusal_is_a_value_error_with_the_reference_lookup(
    state_no_sim: SessionState,
) -> None:
    with pytest.raises(
        ApiValidationError, match=r"^Invalid arguments for analyze_results: "
    ) as raised:
        SyncApi(state_no_sim).analyze_results(sources=[], recipes=[], bogus=1)
    assert isinstance(raised.value, ValueError)
    assert raised.value.code == "invalid_arguments"
    assert raised.value.hint == _ARGUMENT_STEP.format(tool="analyze_results")


def test_an_unknown_job_is_hinted_with_the_step_alone(state_no_sim: SessionState) -> None:
    arguments = {"action": "status", "job_id": "nope"}
    reply = at_tool_call(state_no_sim, "jobs", arguments)
    exc = in_python(state_no_sim, "jobs", arguments)
    assert reply["hint"] == ERROR_HINTS[JobNotFoundError] == exc.hint
    assert exc.hint is not None
    assert "nope" not in exc.hint


@pytest.mark.parametrize("tool", ["edit_schematic", "load_raw"])
def test_a_path_outside_the_sandbox_is_refused_with_the_sandbox_guidance(
    tool: str, asc_state: SessionState
) -> None:
    api = SyncApi(asc_state)
    call = (
        (lambda: api.load_raw("/etc/x.raw"))
        if tool == "load_raw"
        else (lambda: api.edit_schematic(path="/etc/x.asc", ops=[]))
    )
    with pytest.raises(ApiCallError, match="outside allowed directories") as raised:
        call()
    assert raised.value.code == "path_denied"
    assert raised.value.hint == asc_state.sandbox_guidance()
    assert raised.value.hint in raised.value.__notes__
    assert isinstance(raised.value.__cause__, PathSecurityError)


def test_a_fault_inside_an_operation_keeps_the_fault_as_its_cause(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _faulting_check(monkeypatch)
    with pytest.raises(
        ApiCallError, match=r"^Internal error in verify_circuit: KeyError: 'PinName'$"
    ) as raised:
        SyncApi(state_no_sim).verify_circuit(path=str(_deck(work_dir)))
    assert raised.value.code == "internal_error"
    assert isinstance(raised.value.__cause__, KeyError)


def test_a_model_fault_inside_a_result_read_is_an_internal_error_of_the_read(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model a result read validates inside is no argument of the caller's:
    its failure is a fault of the server, raised as one, not an argument
    refusal of an operation that is no tool."""
    from ltspice_mcp.api import _methods

    class _Reply(BaseModel):
        status: str

    async def faulting(**_kwargs: Any) -> Any:
        _Reply.model_validate({})

    monkeypatch.setattr(_methods, "load_raw_result", faulting)
    with pytest.raises(ApiCallError, match=r"^Internal error in load_raw: ") as raised:
        SyncApi(state_no_sim).load_raw(path=str(work_dir / "x.raw"))
    assert raised.value.code == "internal_error"
    assert isinstance(raised.value.__cause__, ValidationError)


def test_a_failed_transaction_is_a_refusal_that_writes_nothing(
    asc_state: SessionState, work_dir: Path
) -> None:
    sheet = work_dir / "Draft1.asc"
    before = sheet.read_bytes()
    arguments = {
        "path": "Draft1.asc",
        "expected_sha256": sha256_hex(before),
        "ops": [{"op": "set_component_value", "reference": "R999", "value": "1k"}],
    }
    reply = at_tool_call(asc_state, "edit_schematic", arguments)
    exc = in_python(asc_state, "edit_schematic", arguments)
    assert reply["error"]["code"] == exc.code == "op_failed"
    assert exc.commit_state == "not_started"
    (failure,) = exc.payload["failures"]
    assert failure["index"] == 0
    assert sheet.read_bytes() == before


def test_revision_conflict_is_a_refusal_at_both_entries(
    asc_state: SessionState, work_dir: Path
) -> None:
    sheet = work_dir / "Draft1.asc"
    before = sheet.read_bytes()
    arguments = REFUSALS["a stale expected_sha256"].arguments(asc_state, work_dir, None)  # type: ignore[arg-type]
    reply = at_tool_call(asc_state, "edit_schematic", arguments)
    exc = in_python(asc_state, "edit_schematic", arguments)
    for error in (reply["error"], exc.payload["error"]):
        assert error["code"] == "revision_conflict"
        assert error["retryable"] is True
    assert exc.payload["sha256"] == reply["sha256"] == sha256_hex(before)
    assert sheet.read_bytes() == before


def test_expected_sha256_required_is_a_refusal_at_both_entries(
    asc_state: SessionState, work_dir: Path
) -> None:
    sheet = work_dir / "Draft1.asc"
    before = sheet.read_bytes()
    arguments = REFUSALS["no expected_sha256 for an existing sheet"].arguments(
        asc_state,
        work_dir,
        None,  # type: ignore[arg-type]
    )
    reply = at_tool_call(asc_state, "edit_schematic", arguments)
    exc = in_python(asc_state, "edit_schematic", arguments)
    assert reply["error"]["code"] == exc.code == "expected_sha256_required"
    assert exc.payload["sha256"] == sha256_hex(before)
    assert sheet.read_bytes() == before


def test_a_dry_run_with_a_failing_op_is_an_answer_at_both_entries(
    asc_state: SessionState, work_dir: Path
) -> None:
    sheet = work_dir / "Draft1.asc"
    arguments = {
        "path": "Draft1.asc",
        "expected_sha256": sha256_hex(sheet.read_bytes()),
        "dry_run": True,
        "ops": [{"op": "set_component_value", "reference": "R999", "value": "1k"}],
    }
    result = asyncio.run(dispatch(asc_state, "edit_schematic", arguments))
    assert not result.is_error
    answered = SyncApi(asc_state).edit_schematic(**arguments)
    for reply in (result.structured_content, answered):
        assert reply is not None
        assert reply["outcome"] == "partial"
        assert "error" not in reply


def test_a_path_refused_inside_a_query_is_an_answer_at_both_entries(
    state_no_sim: SessionState,
) -> None:
    arguments = {"queries": [{"kind": "components", "path": "/etc/x.cir"}]}
    result = asyncio.run(dispatch(state_no_sim, "inspect", arguments))
    assert not result.is_error
    answered = SyncApi(state_no_sim).inspect(queries=arguments["queries"])
    for reply in (result.structured_content, answered):
        assert reply is not None
        assert reply["outcome"] == "partial"
        (entry,) = reply["results"]
        assert entry["error"]["code"] == "path_denied"


def test_a_verify_refusal_keeps_its_path_denied_finding(state_no_sim: SessionState) -> None:
    exc = in_python(state_no_sim, "verify_circuit", {"path": "/etc/x.cir"})
    (finding,) = exc.payload["findings"]
    assert finding["rule_id"] == "path_denied"
    assert exc.payload["error"]["stage"] == "read"
    assert exc.payload["error"]["commit_state"] == "not_started"


def test_a_windows_path_in_a_message_reads_the_same_at_both_entries(
    state_no_sim: SessionState, work_dir: Path
) -> None:
    """Nothing between the operation and either entry reads or rewrites a path
    a message holds: a name written as a Windows path compares equal as text."""
    # Joined at run time, so the source holds no home folder's path.
    windows_path = "\\".join(["C:", "Users", "someone", "x.cir"])
    arguments = {"path": windows_path}
    reply = at_tool_call(state_no_sim, "verify_circuit", arguments)
    exc = in_python(state_no_sim, "verify_circuit", arguments)
    assert windows_path in str(exc)
    assert str(exc) == _message(reply, state_no_sim)


def test_an_argument_refusal_of_wait_names_the_jobs_reference(state_no_sim: SessionState) -> None:
    with pytest.raises(ApiValidationError, match=r"^job_id must be a non-empty string\n") as raised:
        SyncApi(state_no_sim).wait("")
    assert raised.value.code == "invalid_arguments"
    assert raised.value.hint == _ARGUMENT_STEP.format(tool="jobs")


def test_an_argument_refusal_of_a_result_read_carries_no_hint(
    state_no_sim: SessionState, work_dir: Path
) -> None:
    with pytest.raises(
        ApiValidationError, match=r"^plot_index must be a nonnegative integer"
    ) as raised:
        SyncApi(state_no_sim).load_raw(work_dir / "x.raw", plot_index=-1)
    assert raised.value.code == "invalid_arguments"
    assert raised.value.hint is None


@contextlib.contextmanager
def _collection_fails(
    monkeypatch: pytest.MonkeyPatch, cause: BaseException
) -> Iterator[dict[str, Any]]:
    from mcp import types

    from ltspice_mcp.api import _methods as methods_module

    receipt = {
        "job_id": "exp-collector-failed",
        "request_id": "request-collector-failed",
        "control_token": "collector-token",
        "status": "queued",
        "outcome": "in_progress",
        "hint": "Poll the job with jobs(action='status').",
    }

    async def handler(_args: Any, _state: Any) -> types.CallToolResult:
        return types.CallToolResult(content=[], structured_content=dict(receipt))

    async def fail_collection(*_args: object, **_kwargs: object) -> Any:
        raise cause

    monkeypatch.setattr(experiments, "handle_run_experiments", handler)
    monkeypatch.setattr(methods_module, "_complete_run_receipt", fail_collection)
    yield receipt


@pytest.mark.reply_stand_in("the run_experiments handler, with a bare receipt")
@pytest.mark.parametrize(
    ("cause", "code", "hint"),
    [
        (RuntimeError("snapshot failed"), "internal_error", None),
        (
            JobNotFoundError("Job not found: exp-collector-failed"),
            "job_not_found",
            ERROR_HINTS[JobNotFoundError],
        ),
    ],
)
def test_a_collection_that_fails_after_submission_is_coded_by_its_cause(
    state_no_sim: SessionState,
    monkeypatch: pytest.MonkeyPatch,
    cause: BaseException,
    code: str,
    hint: str | None,
) -> None:
    """The failure's code and recovery step, not the receipt's hint, which
    tells how to follow a job that was submitted."""
    with (
        _collection_fails(monkeypatch, cause) as receipt,
        pytest.raises(
            ApiCallError, match=r"^Result collection failed after durable submission: "
        ) as raised,
    ):
        SyncApi(state_no_sim).run_experiments(wait=False, circuits=[{"path": "dut.cir"}])
    assert raised.value.payload == receipt
    assert raised.value.code == code
    assert raised.value.hint == hint
    assert raised.value.commit_state == "committed"
    assert raised.value.job_id == receipt["job_id"]
    assert raised.value.control_token == receipt["control_token"]
    assert raised.value.__cause__ is cause


def test_a_result_object_refuses_as_the_tool_does(
    state_no_sim: SessionState, work_dir: Path
) -> None:
    """A trace name the result does not hold, asked of ``plot_waveform`` and of
    the result ``load_raw`` returns: one code, one hint, one message."""
    raw = work_dir / "rc.raw"
    raw.write_bytes((FIXTURES_DIR / "ltspice_tran_rc.raw").read_bytes())
    reply = at_tool_call(state_no_sim, "plot_waveform", {"path": str(raw), "signals": ["V(outt)"]})
    result = SyncApi(state_no_sim).load_raw(path=raw)
    with pytest.raises(
        ApiCallError, match=r"^Signal 'V\(outt\)' not found\. Did you mean"
    ) as raised:
        result.trace("V(outt)")
    assert raised.value.code == reply["code"] == "result_unreadable"
    assert raised.value.hint == reply.get("hint")
    assert str(raised.value) == _message(reply, state_no_sim)


def _persisting_nothing(state: SessionState) -> SessionState:
    return SessionState.create(dataclasses.replace(state.config, persist_jobs=False), available={})


#: Each refusal of an argument the Python API raises before any handler runs,
#: for ``run_experiments`` and ``jobs``: the operation, whether the session
#: must persist no jobs, and the call.
_CONTROL_REFUSALS: dict[str, tuple[str, bool, Callable[[SyncApi], object]]] = {
    "run_experiments wait not a bool": (
        "run_experiments",
        False,
        lambda api: api.run_experiments(wait=cast(bool, "yes"), circuits=[{"path": "d.cir"}]),
    ),
    "run_experiments detach not a bool": (
        "run_experiments",
        False,
        lambda api: api.run_experiments(
            wait=False, detach=cast(bool, "yes"), circuits=[{"path": "d.cir"}]
        ),
    ),
    "run_experiments detach with wait": (
        "run_experiments",
        False,
        lambda api: api.run_experiments(wait=True, detach=True, circuits=[{"path": "d.cir"}]),
    ),
    "run_experiments detach with raw_page": (
        "run_experiments",
        False,
        lambda api: api.run_experiments(
            wait=False, detach=True, raw_page=True, circuits=[{"path": "d.cir"}]
        ),
    ),
    "run_experiments detach without persisted jobs": (
        "run_experiments",
        True,
        lambda api: api.run_experiments(wait=False, detach=True, circuits=[{"path": "d.cir"}]),
    ),
    "run_experiments detached value the owner cannot be given": (
        "run_experiments",
        False,
        lambda api: api.run_experiments(
            wait=False, detach=True, request_id=cast(str, object()), circuits=[{"path": "d.cir"}]
        ),
    ),
    "jobs detach not a bool": (
        "jobs",
        False,
        lambda api: api.jobs(action="list", detach=cast(bool, "true")),
    ),
    "jobs detach of an action other than resume": (
        "jobs",
        False,
        lambda api: api.jobs(action="status", job_id="exp", detach=True),
    ),
    "jobs detach with raw_page": (
        "jobs",
        False,
        lambda api: api.jobs(action="resume", detach=True, raw_page=True),
    ),
    "jobs detach without persisted jobs": (
        "jobs",
        True,
        lambda api: api.jobs(action="resume", detach=True),
    ),
    "jobs detached value the owner cannot be given": (
        "jobs",
        False,
        lambda api: api.jobs(
            action="resume", detach=True, job_id="exp", resume_request_id=cast(str, object())
        ),
    ),
}


@pytest.mark.parametrize("name", list(_CONTROL_REFUSALS))
def test_an_argument_refusal_of_a_control_carries_its_operation_s_reference(
    state_no_sim: SessionState, name: str
) -> None:
    operation, persisting_nothing, call = _CONTROL_REFUSALS[name]
    state = _persisting_nothing(state_no_sim) if persisting_nothing else state_no_sim
    with pytest.raises(ApiValidationError) as raised:
        call(SyncApi(state))
    assert raised.value.code == "invalid_arguments"
    assert raised.value.hint == _ARGUMENT_STEP.format(tool=operation)


def test_a_refusal_without_a_code_cannot_be_raised() -> None:
    """Checked on every construction, under ``python -O`` too."""
    with pytest.raises(TypeError, match="needs a code"):
        ApiCallError("refused", payload={"error": "refused"})


def test_a_result_marked_an_error_without_a_code_is_an_internal_error() -> None:
    """The error flag is never cleared: a handler that marks its reply an error
    and gives no code is a fault of the handler."""
    marked = types.CallToolResult(content=[], structured_content={"ok": False}, is_error=True)
    result = refused_by_its_code("verify_circuit", marked)
    assert result.is_error
    assert reply_error_code(result.structured_content) == "internal_error"


def test_a_result_marked_an_error_without_a_code_raises_an_internal_error_in_python(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Python API decides as the tool call does: the flag, not only the
    code, makes the refusal."""

    async def marked(_args: Any, _state: Any) -> types.CallToolResult:
        return types.CallToolResult(content=[], structured_content={"ok": False}, is_error=True)

    monkeypatch.setattr(verify, "handle_verify_circuit", marked)
    with pytest.raises(ApiCallError) as raised:
        SyncApi(state_no_sim).verify_circuit(path="rc.cir", raw_page=True)
    assert raised.value.code == "internal_error"


def test_the_owner_reports_a_failure_after_its_submission_with_the_job_s_handles(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's own code in this process, its session the test's state: the
    collection after a real submission fails, and the report the owner writes
    through its handshake carries the failure's code, message and step, the
    receipt, and that the job was recorded."""
    from ltspice_mcp import detached_owner
    from ltspice_mcp.api import _methods as methods_module

    fake_simulator(monkeypatch)
    patch_stub_bootstrap(monkeypatch, state_with_sim)

    async def fail_collection(*_args: object, **_kwargs: object) -> Any:
        raise JobNotFoundError("Job not found: the collected job")

    monkeypatch.setattr(methods_module, "_complete_run_receipt", fail_collection)
    report_file = work_dir / "owner-report.json"
    request = {
        "working_dir": str(work_dir),
        "config_path": None,
        "overrides": {},
        "operation": "run_experiments",
        "arguments": {
            "request_id": "owner-collection-failed",
            "circuits": [{"path": str(_deck(work_dir)), "id": "rc"}],
        },
    }
    status = detached_owner.run(
        request,
        detached_owner._Handshake(report_file),  # pyright: ignore[reportPrivateUsage]
    )

    assert status == 1
    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert report["ok"] is False
    error = report["error"]
    assert error["code"] == "job_not_found"
    assert error["message"] == (
        "Result collection failed after durable submission: Job not found: the collected job"
    )
    assert error["hint"] == ERROR_HINTS[JobNotFoundError]
    assert error["commit_state"] == "committed"
    receipt = error["payload"]
    assert receipt["request_id"] == "owner-collection-failed"
    assert receipt["job_id"] in state_with_sim.all_jobs
    assert isinstance(receipt["control_token"], str)


def test_a_detached_submission_that_fails_after_submitting_keeps_the_job_s_handles(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The owner's process is replaced by one that writes, through the owner's
    own handshake, the report the owner writes when the collection after its
    submission fails; the hand-off reads it as it reads a real owner's. The
    receipt is a real submission's, made in this process."""
    from ltspice_mcp import detached_owner
    from ltspice_mcp.api import _methods as methods_module

    fake_simulator(monkeypatch)
    circuits = [{"path": str(_deck(work_dir)), "id": "rc"}]
    receipt = dict(
        SyncApi(state_with_sim).run_experiments(
            wait=False, request_id="detached-collection-failed", circuits=circuits
        )
    )
    owner_error = methods_module._collector_error(  # pyright: ignore[reportPrivateUsage]
        receipt, JobNotFoundError(f"Job not found: {receipt['job_id']}"), state_with_sim
    )

    class OwnerThatFailsAfterSubmitting:
        pid = 0

        def __init__(self, argv: list[str], **_kwargs: object) -> None:
            request = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
            detached_owner._Handshake(  # pyright: ignore[reportPrivateUsage]
                Path(request["receipt_file"])
            ).failure(
                owner_error.code,
                str(owner_error),
                payload=dict(owner_error.payload),
                hint=owner_error.hint,
                commit_state=owner_error.commit_state,
            )

        def poll(self) -> int:
            return 1

    monkeypatch.setattr(subprocess, "Popen", OwnerThatFailsAfterSubmitting)
    with pytest.raises(ApiCallError) as raised:
        SyncApi(state_with_sim).run_experiments(
            wait=False, detach=True, request_id="detached-collection-failed", circuits=circuits
        )
    assert raised.value.code == "job_not_found"
    assert _plain(dict(raised.value.payload)) == _plain(receipt)
    assert raised.value.job_id == receipt["job_id"]
    assert raised.value.control_token == receipt["control_token"]
    assert raised.value.commit_state == "committed"
    assert raised.value.hint == ERROR_HINTS[JobNotFoundError]


def test_a_failure_after_an_edit_committed_is_a_refusal_naming_the_new_sha256(
    asc_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same edit at the tool call and in the Python API, its reference
    stage failing after the rename: refused, with the commit and the sheet's
    new sha256 in the reply, the exception's payload and the hint."""
    from ltspice_mcp.tools import schematic_edit

    (work_dir / "ref.cir").write_text(DIVIDER_DECK)

    def full_disk(*_args: object, **_kwargs: object) -> Any:
        raise OSError("no space left on device")

    monkeypatch.setattr(schematic_edit, "stage_sheet", full_disk)
    sheet = work_dir / "refboom.asc"
    arguments = {
        "path": "refboom.asc",
        "base": "blank",
        "ops": DIVIDER_OPS,
        "compare": {"reference": "ref.cir"},
    }

    result = asyncio.run(dispatch(asc_state, "edit_schematic", arguments))
    assert result.is_error
    reply = result.structured_content
    assert reply is not None
    on_disk = sha256_hex(sheet.read_bytes())
    assert reply_error_code(reply) == "post_commit_failed"
    assert reply["commit_state"] == "committed"
    assert reply["sha256"] == on_disk
    assert on_disk in reply["hint"]

    sheet.unlink()
    exc = in_python(asc_state, "edit_schematic", arguments)
    on_disk = sha256_hex(sheet.read_bytes())
    assert exc.code == "post_commit_failed"
    assert exc.commit_state == "committed"
    assert exc.payload["sha256"] == on_disk
    assert exc.hint is not None
    assert on_disk in exc.hint
