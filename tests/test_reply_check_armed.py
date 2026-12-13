"""Each point where the suite checks replies is armed.

``tests/reply_check.py`` holds every reply to the reply rules at the points
where a reply leaves the server. Each point wraps a product function from the
test plugin, so a renamed function or a dropped fixture would leave the point
checking nothing while the suite stays green. Each test here fails then.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import cast

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.state import SessionState
from tests import reply_check
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatch,
    make_experiment_job,
    stage_recorded_fixture,
)
from tests.reply_check import check_reply, refused_reply, take_violations

pytest_plugins = ["pytester"]

ROOT = Path(__file__).resolve().parents[1]


async def test_a_broken_reply_the_server_caught_is_kept_for_the_test(
    state_no_sim: SessionState,
):
    """The server turns any exception of a handler into an ``internal_error``
    result, the raise of a broken reply among them. The violation is kept for
    the running test all the same."""
    # jobs' status branch relays a job's recorded failures verbatim, and the
    # schema types each failure's message as a string.
    job = make_experiment_job(state_no_sim, job_id="caught_specimen", status="completed")
    job.failures = [
        {"case_id": "case-0000", "code": "execution_failed", "message": cast("str", [1])}
    ]

    result = await dispatch(state_no_sim, "jobs", {"action": "status", "job_id": job.job_id})

    assert result.is_error
    assert (result.structured_content or {})["code"] == "internal_error"
    (kept,) = take_violations()
    assert "violates its declared output_schema" in kept


_CONFTEST = """
from tests import reply_check


def pytest_configure(config):
    config.pluginmanager.register(reply_check, "reply-check")
"""

_TESTS = """
from tests.reply_check import check_reply


def test_catches_the_raise():
    try:
        check_reply(None, {"warnings": []})
    except AssertionError:
        pass


def test_replies_well():
    check_reply(None, {"warnings": ["said"]})
"""

_WIDER = """
import pytest

from tests.reply_check import check_reply


@pytest.fixture(scope="module")
def built_before_any_test():
    try:
        check_reply(None, {"warnings": []})
    except AssertionError:
        pass


def test_after_it(built_before_any_test):
    pass
"""


def test_a_test_whose_reply_broke_a_rule_fails_though_the_raise_was_caught(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
):
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_inner=_TESTS, test_wider=_WIDER)
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    # The inner suite's failure is intended: keep it out of the annotations a
    # CI run draws for failing tests.
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", timeout=LIVENESS_S)

    # A reply a fixture of wider scope built, broken and caught, fails the
    # first test after it rather than being lost.
    result.assert_outcomes(passed=2, errors=2)
    result.stdout.fnmatch_lines(
        ["*ERROR at teardown of test_catches_the_raise*", "*fields that say nothing (warnings)*"]
    )
    result.stdout.fnmatch_lines(
        ["*ERROR at setup of test_after_it*", "*A reply built before this test broke*"]
    )


def test_a_null_the_reply_says_was_not_a_finite_number_is_kept():
    """A null written for a number that is not finite is the answer when the
    reply's warnings say so, at every point alike: the check reads it from
    the reply, not from what the reply was built from."""
    from ltspice_mcp.tools._base import sanitize_payload

    said = sanitize_payload({"peak_v": float("nan"), "unit": "V"})
    check_reply(None, said)
    with refused_reply(r"fields that say nothing \(peak_v\)"):
        check_reply(None, {"peak_v": None, "unit": "V"})


def test_a_refused_call_is_named_by_where_the_reply_holds_it():
    """A violation of the rule on named calls gives the path of the string
    that names the call, at any depth of the reply."""
    reply = {"runs": {"items": [{"case_id": "c0"}, {"note": "Read it with jobs(status)."}]}}
    with refused_reply(r"the text at runs\.items\.1\.note names a call its tool does not take"):
        check_reply("jobs", reply)


def test_a_code_the_table_lacks_is_refused_wherever_a_reply_carries_it():
    """An error, a failure, an observation and a finding each carry a code;
    one the table of ways on does not classify is refused, by its path."""
    with refused_reply(r"error carries code 'no_such_code'"):
        check_reply(None, {"error": {"code": "no_such_code", "message": "m"}})
    with refused_reply(r"failures\.0 carries code 'no_such_code'"):
        check_reply(None, {"failures": [{"code": "no_such_code", "message": "m"}]})
    with refused_reply(r"analysis\.observations\.0 carries code 'no_such_code'"):
        check_reply(
            None, {"analysis": {"observations": [{"code": "no_such_code", "detail": "d"}]}}
        )
    finding = {"rule_id": "no_such_code", "severity": "warning", "subject": "R1"}
    with refused_reply(r"findings\.0 carries code 'no_such_code'"):
        check_reply(None, {"findings": [{**finding, "at": {"file": "a.cir", "line": 1}}]})
    check_reply(None, {"failures": [{"code": "internal_error", "message": "m"}]})


def test_a_run_code_error_names_its_way_by_an_argument_of_the_api_call():
    """The code of a ``run_code`` error is the code of the Python API call
    that raised inside the snippet, so the argument its text names is one an
    operation takes, not one of ``run_code``'s own; an argument that no
    operation takes is still refused."""
    missing = {
        "type": "ApiCallError",
        "message": "Circuit not found: missing.cir. Correct `path`.",
        "code": "circuit_not_found",
        "traceback_tail": "Traceback (most recent call last):",
    }
    check_reply("run_code", {"status": "error", "error": missing})
    with refused_reply(r"'circuit_not_found', whose text should name its way on"):
        check_reply(
            "run_code",
            {"status": "error", "error": {**missing, "message": "Correct `no_such_argument`."}},
        )


def test_a_code_whose_text_names_its_way_must_name_it():
    """``job_not_terminal`` says its way in its own text; a record of it that
    names no call, no argument of the tool and no field of the reply is
    refused, and a code that waits for its remedy is not held to its text."""
    with refused_reply(r"'job_not_terminal', whose text should name its way on"):
        check_reply("jobs", {"error": {"code": "job_not_terminal", "message": "Not yet."}})
    check_reply(
        "jobs",
        {
            "error": {
                "code": "job_not_terminal",
                "message": 'Wait with jobs(action="wait", job_id="j").',
            }
        },
    )
    check_reply("jobs", {"error": {"code": "job_not_terminal", "message": "Pass `wait_s`."}})
    check_reply(
        "jobs",
        {
            "status": "running",
            "error": {"code": "job_not_terminal", "message": "Read `status` first."},
        },
    )
    # A field of another tool's reply is not this reply's way on.
    with refused_reply(r"'job_not_terminal', whose text should name its way on"):
        check_reply(
            "jobs", {"error": {"code": "job_not_terminal", "message": "Read `outcome` first."}}
        )
    check_reply("jobs", {"error": {"code": "case_not_found", "message": "No such case."}})


def test_every_operation_of_the_python_api_reaches_its_exit(
    asc_state: SessionState, work_dir: Path
):
    """One real call of each catalogued operation, and of ``wait``, is
    checked where the Python API hands it back: a result, or the payload of
    the ``ApiCallError`` it raises."""
    deck = work_dir / "rc.net"
    deck.write_text("* rc\nR1 in out 1k\nC1 out 0 1n\n.end\n", encoding="utf-8")
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    running = make_experiment_job(asc_state, job_id="waited_on", status="running")
    api = SyncApi(asc_state)
    before = Counter(reply_check.counted)

    api.inspect(queries=[{"kind": "guide"}])
    api.jobs(action="list")
    api.verify_circuit(path=str(deck), checks=["syntax"])
    api.analyze_results(
        sources=[{"path": str(raw), "label": "rc"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": "1u"}],
    )
    api.edit_schematic(path=str(work_dir / "blank.asc"), base="blank", ops=[])
    with pytest.raises(ApiCallError):
        api.run_experiments(circuits=[{"path": str(deck)}], request_id="no-simulator")
    # A wait whose timeout ends returns the job's receipt, timed_out set.
    waited = api.wait(running.job_id, wait_s=0)
    assert waited["timed_out"] is True

    checked = Counter(reply_check.counted)
    checked.subtract(before)
    assert {
        tool: checked["api", tool]
        for tool in (
            "inspect",
            "jobs",
            "verify_circuit",
            "analyze_results",
            "edit_schematic",
            "run_experiments",
        )
    } == {
        "inspect": 1,
        # jobs(action="list"), and the receipt the wait reads once its
        # timeout ended.
        "jobs": 2,
        "verify_circuit": 1,
        "analyze_results": 1,
        "edit_schematic": 1,
        "run_experiments": 1,
    }
    assert checked["api.wait", "jobs"] == 1


def test_a_broken_result_of_the_python_api_is_refused(state_no_sim: SessionState):
    """The API builds a jobs receipt without the MCP's response builder, so
    only its exit sees it: a failure whose message is not a string is
    refused there."""
    job = make_experiment_job(state_no_sim, job_id="api_specimen", status="completed")
    job.failures = [
        {"case_id": "case-0000", "code": "execution_failed", "message": cast("str", [1])}
    ]

    with refused_reply("jobs: structuredContent violates its declared output_schema"):
        SyncApi(state_no_sim).jobs(action="status", job_id=job.job_id)


def test_a_result_of_the_python_api_that_is_not_an_object_is_refused(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """An operation's schema declares an object: a result of another type
    fails at the exit, as a broken object does."""
    from ltspice_mcp.api import _result

    make_experiment_job(state_no_sim, job_id="api_listed", status="completed")
    monkeypatch.setattr(_result, "sent_result", lambda value, _tool: list(value))

    with refused_reply(
        r"jobs: structuredContent violates its declared output_schema: .* is not of type 'object'"
    ):
        SyncApi(state_no_sim).jobs(action="status", job_id="api_listed")


async def test_every_tool_reaches_the_mcp_exit(state_no_sim: SessionState):
    """A call of each served tool is checked where ``server.call_tool``
    answers it. Each is refused for its arguments, the first of them with
    the guide reminder added to its hint, and each is held to the shape of a
    failure the server raised."""
    before = Counter(reply_check.counted)

    for tool in state_no_sim.tool_dispatch:
        result = await dispatch(state_no_sim, tool, {"__not_an_argument__": 1})
        assert (result.structured_content or {})["code"] == "invalid_arguments"

    checked = Counter(reply_check.counted)
    checked.subtract(before)
    assert {tool: checked["mcp", tool] for tool in state_no_sim.tool_dispatch} == dict.fromkeys(
        state_no_sim.tool_dispatch, 1
    )


async def test_an_enveloped_failure_is_held_to_its_tools_schema(
    state_no_sim: SessionState, work_dir: Path
):
    """A run_experiments receipt that reports a refusal is a failure in the
    tool's envelope (its ``error`` an object), held to run_experiments'
    schema, not to the closed shape of a failure the server raised."""
    deck = work_dir / "rc.net"
    deck.write_text("* rc\nR1 in out 1k\nC1 out 0 1n\n.end\n", encoding="utf-8")
    before = Counter(reply_check.counted)

    result = await dispatch(state_no_sim, "run_experiments", {"circuits": [{"path": str(deck)}]})

    assert result.is_error
    assert isinstance((result.structured_content or {})["error"], dict)
    assert reply_check.counted["mcp", "run_experiments"] == before["mcp", "run_experiments"] + 1


async def test_a_raised_failure_that_keeps_an_empty_field_is_refused(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """A raised failure built with an empty field, ``suggestions: []``, is
    refused at the MCP exit."""
    from ltspice_mcp import errors

    refusal = errors.refusal
    monkeypatch.setattr(
        errors, "refusal", lambda *args, **kwargs: {**refusal(*args, **kwargs), "suggestions": []}
    )

    with refused_reply(r"fields that say nothing \(suggestions\)"):
        await dispatch(state_no_sim, "plot_waveform", {"path": "missing.raw"})


async def test_a_reply_whose_text_is_not_its_data_is_refused(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """With the serialized text left off, a reply has no text block, which
    the MCP exit refuses."""
    from ltspice_mcp import server

    monkeypatch.setattr(server, "_with_serialized_text", lambda result: result)

    with refused_reply("not its one last content block"):
        await dispatch(state_no_sim, "inspect", {"queries": [{"kind": "guide"}]})
