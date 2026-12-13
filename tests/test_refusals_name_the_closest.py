"""A refusal of a name that names nothing offers the closest name the server
knows, and a missing circuit file is refused with where it was looked for.

Design principle "Refusals say how to fix the request" (``docs/DESIGN.md``).
Each question is put through every path that answers it, at the tool call
(``server.call_tool``) and in the Python API:

* which signal did the caller mean: ``plot_waveform``, a recipe's failure row,
  ``RawResult.trace``, and a read for chosen signals (the parser's refusal);
* which metric or branch did the caller mean: a recipe, a recipe attached to
  ``run_experiments``, a ``plot_waveform`` mark, a ``jobs`` action, an
  ``edit_schematic`` op and an ``inspect`` query kind;
* why was this circuit not staged: the receipt, its wait and its status.

The suggestion is always one of the names the refusal could have taken; none
is offered where none is close.
"""

from __future__ import annotations

import asyncio
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError, ApiValidationError
from ltspice_mcp.errors import ERROR_HINTS, ResultError
from ltspice_mcp.state import SessionState
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    SyncApi,
    dispatch,
    dispatched,
    fake_simulator,
)

#: The traces the recorded RC transient holds (its header, read by hand).
_RC_SIGNALS = "time, V(in), V(out), I(C1), I(R1), I(V1)"

#: The call a missing circuit file's failure writes, as the tool takes it.
_PATH_CALL = 'run_experiments(circuits=[{"path": <an existing circuit file>}])'

#: The hint of the result family, which an unknown signal's refusal does not take.
_RESULT_FAMILY_HINT = ERROR_HINTS[ResultError]


def _rc(work_dir: Path) -> Path:
    raw = work_dir / "rc.raw"
    raw.write_bytes((FIXTURES_DIR / "ltspice_tran_rc.raw").read_bytes())
    return raw


def _stats(raw: Path, signal: str) -> dict[str, Any]:
    return {
        "sources": [{"path": str(raw)}],
        "recipes": [{"key": "s", "metric": "signal_stats", "signal": signal}],
    }


def _failure(reply: dict[str, Any]) -> dict[str, Any]:
    [failure] = reply["failures"]
    return failure


# ---------------------------------------------------------------------------
# Which signal did the caller mean
# ---------------------------------------------------------------------------


async def test_an_unknown_signal_is_refused_with_the_closest_trace_and_no_result_family_hint(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _rc(work_dir)
    said = f"Signal 'V(outt)' not found. Did you mean 'V(out)'? Available signals: {_RC_SIGNALS}."
    plotted = await dispatch(
        state_no_sim, "plot_waveform", {"path": str(raw), "signals": ["V(outt)"]}
    )
    assert plotted.is_error
    data = plotted.structured_content
    assert data is not None
    assert data["error"] == said
    assert data["code"] == "result_unreadable"
    assert _RESULT_FAMILY_HINT not in data.get("hint", "")

    analyzed = await dispatched(state_no_sim, "analyze_results", **_stats(raw, "V(outt)"))
    assert _failure(analyzed)["code"] == "recipe_failed"
    assert _failure(analyzed)["message"] == said

    api = SyncApi(state_no_sim)
    in_python = await asyncio.to_thread(lambda: api.analyze_results(**_stats(raw, "V(outt)")))
    assert _failure(in_python)["message"] == said
    result = await asyncio.to_thread(lambda: api.load_raw(path=raw))
    with pytest.raises(ApiCallError, match=r"Did you mean 'V\(out\)'\?") as refused:
        result.trace("V(outt)")
    assert str(refused.value) == said
    assert refused.value.code == "result_unreadable"
    assert _RESULT_FAMILY_HINT not in (refused.value.hint or "")
    assert isinstance(refused.value.__cause__, ResultError)
    assert refused.value.__cause__.show_hint is False


async def test_a_name_with_no_close_trace_is_refused_without_a_suggestion(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _rc(work_dir)
    said = f"Signal 'Q9' not found. Available signals: {_RC_SIGNALS}."
    analyzed = await dispatched(state_no_sim, "analyze_results", **_stats(raw, "Q9"))
    assert _failure(analyzed)["message"] == said
    result = await asyncio.to_thread(lambda: SyncApi(state_no_sim).load_raw(path=raw))
    with pytest.raises(ApiCallError, match=r"^Signal 'Q9' not found\. Available") as refused:
        result.trace("Q9")
    assert str(refused.value) == said
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)


async def test_a_result_read_for_chosen_signals_suggests_no_closest_trace(
    state_no_sim: SessionState, work_dir: Path
):
    """A result read for chosen signals holds only those traces, so the
    closest of them may not be the closest of the file: it suggests none,
    and says to load again."""
    raw = _rc(work_dir)
    chosen = await asyncio.to_thread(
        lambda: SyncApi(state_no_sim).load_raw(path=raw, signals=["V(out)"])
    )
    with pytest.raises(ApiCallError, match=r"load_raw again with 'V\(outt\)'") as refused:
        chosen.trace("V(outt)")
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)
    assert "Did you mean" not in str(refused.value)


async def test_a_read_for_an_unknown_signal_names_the_closest_trace_of_the_file(
    state_no_sim: SessionState, work_dir: Path
):
    """The parser's refusal of a chosen signal reads the whole file's header,
    so its suggestion is a trace of the file."""
    raw = _rc(work_dir)
    with pytest.raises(
        ApiCallError, match=r"Signal 'V\(outt\)' not found\. Did you mean 'V\(out\)'\?"
    ) as refused:
        await asyncio.to_thread(
            lambda: SyncApi(state_no_sim).load_raw(path=raw, signals=["V(outt)"])
        )
    assert refused.value.code == "result_unreadable"
    assert isinstance(refused.value.__cause__, ResultError)


# ---------------------------------------------------------------------------
# Which metric or branch did the caller mean
# ---------------------------------------------------------------------------

_METRICS = (
    "ac_structure, bode_crossing, bode_filter, bode_point, bode_slope, edges, "
    "measurements, noise_integral, operating_point, periodic, plot, resonance, "
    "return_loss, signal_stats, stability, summary, thd, time_steps, timing, tone, "
    "transient_response, value, waveform"
)


@pytest.mark.parametrize(
    ("metric", "said"),
    [
        (
            "signal_stat",
            "unsupported recipe metric 'signal_stat'. Did you mean 'signal_stats'? "
            f"Supported values: {_METRICS}",
        ),
        ("zzz", f"unsupported recipe metric 'zzz'. Supported values: {_METRICS}"),
    ],
)
async def test_an_unknown_recipe_metric_names_the_closest_metric_where_one_is_close(
    metric: str, said: str, state_no_sim: SessionState, work_dir: Path
):
    raw = _rc(work_dir)
    arguments: dict[str, Any] = {
        "sources": [{"path": str(raw)}],
        "recipes": [{"key": "s", "metric": metric, "signal": "V(out)"}],
    }
    analyzed = await dispatched(state_no_sim, "analyze_results", **arguments)
    assert _failure(analyzed)["code"] == "recipe_invalid"
    assert _failure(analyzed)["message"] == said
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).analyze_results(**arguments))
    assert _failure(in_python)["message"] == said


async def test_an_attached_analysis_with_an_unknown_metric_names_the_closest_metric(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_simulator(monkeypatch)
    deck = work_dir / "op.cir"
    deck.write_text("V1 in 0 1\nR1 in 0 1k\n.op\n.end\n", encoding="utf-8")
    arguments = {
        "circuits": [{"path": str(deck), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
        "analyze": {"recipes": [{"key": "s", "metric": "signal_stat", "signal": "V(in)"}]},
    }
    for reply in (
        await dispatch(state_with_sim, "run_experiments", arguments),
        await asyncio.to_thread(
            lambda: _python_refusal(
                lambda: SyncApi(state_with_sim).run_experiments(**arguments), ApiCallError
            )
        ),
    ):
        text = reply if isinstance(reply, str) else str(reply.structured_content)
        assert "unsupported recipe metric 'signal_stat'. Did you mean 'signal_stats'?" in text


def _python_refusal(call: Any, error: type[Exception] = ApiValidationError) -> str:
    """The text of the Python API's refusal of a call: ``error``, raised."""
    with pytest.raises(error) as refused:
        call()
    return str(refused.value)


@pytest.mark.parametrize(
    ("tool", "arguments", "said"),
    [
        (
            "plot_waveform",
            {"path": "PATH", "signals": ["V(out)"], "marks": [{"metric": "transient_respons"}]},
            "marks.0.metric: must be one of 'stability', 'transient_response', "
            "not transient_respons. Did you mean 'transient_response'?",
        ),
        (
            "jobs",
            {"action": "statu"},
            "action: must be one of 'status', 'wait', 'cancel', 'list', 'runs', 'resume', "
            "'place_beside_sheet', not statu. Did you mean 'status'?",
        ),
        (
            "jobs",
            {"action": "qqqq"},
            "action: must be one of 'status', 'wait', 'cancel', 'list', 'runs', 'resume', "
            "'place_beside_sheet', not qqqq",
        ),
        (
            "edit_schematic",
            {"path": "PATH", "ops": [{"op": "wire_pin"}]},
            "Did you mean 'wire_pins'?",
        ),
        (
            "inspect",
            {"queries": [{"kind": "referenc", "query": "x"}]},
            "Did you mean 'reference'?",
        ),
    ],
)
async def test_an_unknown_branch_name_names_the_closest_branch_where_one_is_close(
    tool: str, arguments: dict[str, Any], said: str, state_no_sim: SessionState, work_dir: Path
):
    raw = _rc(work_dir)
    filled = _fill(arguments, str(raw))
    reply = await dispatch(state_no_sim, tool, filled)
    data = reply.structured_content
    assert data is not None
    text = str(data)
    if "Did you mean" in said:
        assert said in text, text
    else:
        assert said in text and "Did you mean" not in text, text
    if tool == "plot_waveform":
        return  # The Python API has no plot_waveform; its marks are recipes, tested above.
    call = lambda: getattr(SyncApi(state_no_sim), tool)(**filled)  # noqa: E731
    # A query of inspect fails alone, in its reply; every other refusal is raised.
    in_python = await asyncio.to_thread(
        (lambda: str(call())) if tool == "inspect" else (lambda: _python_refusal(call))
    )
    assert said in in_python, in_python


def _fill(value: Any, path: str) -> Any:
    if value == "PATH":
        return path
    if isinstance(value, dict):
        return {key: _fill(item, path) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, path) for item in value]
    return value


# ---------------------------------------------------------------------------
# Why was this circuit not staged
# ---------------------------------------------------------------------------


def _missing(path: str) -> dict[str, Any]:
    return {"circuits": [{"path": path, "id": "gone"}], "execution": {"wait_s": LIVENESS_S}}


@pytest.mark.parametrize("relative", [True, False])
async def test_a_missing_circuit_file_names_where_it_was_looked_for_and_the_argument(
    relative: bool,
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_simulator(monkeypatch)
    base = state_with_sim.relative_base()
    given = "nothere.cir" if relative else str(work_dir / "nothere.cir")
    looked = (base / given).resolve()
    expected = (
        f"Circuit file not found: {looked}, the relative path 'nothere.cir' taken from "
        f"{base}. Correct `circuits[].path`: "
        f"{_PATH_CALL}."
        if relative
        else f"Circuit file not found: {looked}. Correct `circuits[].path`: {_PATH_CALL}."
    )
    receipt = await dispatched(state_with_sim, "run_experiments", **_missing(given))
    api = SyncApi(state_with_sim)
    job_id = receipt["job_id"]
    waited = await dispatched(state_with_sim, "jobs", action="wait", job_id=job_id)
    status = await dispatched(state_with_sim, "jobs", action="status", job_id=job_id)
    in_python = await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id))
    for reply in (receipt, waited, status, in_python):
        failure = _failure(reply)
        assert failure["code"] == "circuit_not_found"
        assert failure["message"] == expected
        assert "Inspect failures before retrying omitted cases." in reply["hint"]
        assert "lint findings" not in reply["hint"]


async def test_a_receipt_with_lint_findings_and_failures_names_both(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_simulator(monkeypatch)
    deck = work_dir / "warn.cir"
    # 1M reads as milli in SPICE: a warning of the lint, which still runs.
    deck.write_text("V1 in 0 1\nR1 in 0 1M\n.op\n.end\n", encoding="utf-8")
    arguments = {
        "circuits": [
            {"path": str(deck), "id": "warn"},
            {"path": str(work_dir / "nothere.cir"), "id": "gone"},
        ],
        "execution": {"wait_s": LIVENESS_S},
        "lint": "warn",
    }
    receipt = await dispatched(state_with_sim, "run_experiments", **arguments)
    assert receipt["lint"] and receipt["failures"]
    status = await asyncio.to_thread(
        lambda: SyncApi(state_with_sim).jobs(action="status", job_id=receipt["job_id"])
    )
    for reply in (receipt, status):
        assert "Inspect failures and lint findings before retrying omitted cases." in reply["hint"]


def test_a_missing_windows_path_with_a_non_ascii_name_is_named_as_windows_spells_it():
    """The failure names the path as the platform spells it. Rendered here
    with Windows paths; a native Windows run is left to the release gate.
    The folder is named only for a path given relative (``base``)."""
    from ltspice_mcp.lib.circuit_file import circuit_not_found_message
    from ltspice_mcp.tools.experiments import CIRCUIT_PATH_TO_CORRECT

    base = PureWindowsPath("D:\\Läufe\\Jürgen")
    looked = base / "ä.cir"
    said = circuit_not_found_message(looked, "ä.cir", base, CIRCUIT_PATH_TO_CORRECT)
    assert said == (
        "Circuit file not found: D:\\Läufe\\Jürgen\\ä.cir, the relative path 'ä.cir' "
        "taken from D:\\Läufe\\Jürgen. Correct `circuits[].path`: "
        f"{_PATH_CALL}."
    )
    absolute = circuit_not_found_message(looked, str(looked), None, CIRCUIT_PATH_TO_CORRECT)
    assert absolute == (
        "Circuit file not found: D:\\Läufe\\Jürgen\\ä.cir. Correct `circuits[].path`: "
        f"{_PATH_CALL}."
    )


# ---------------------------------------------------------------------------
# Which entries does this query match
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "first"),
    [
        ("average", ("analyze_results", "signal_stats")),
        ("group by step", ("analyze_results", "analyze_results")),
        ("time steps", ("analyze_results", "time_steps")),
    ],
)
async def test_the_reference_search_ranks_alike_at_the_tool_call_and_in_python(
    query: str, first: tuple[str, str], state_no_sim: SessionState
):
    asked = {"kind": "reference", "query": query, "limit": 2}
    reply = await dispatched(state_no_sim, "inspect", queries=[asked])
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).inspect(queries=[asked]))
    for answer in (reply, in_python):
        [entry] = answer["results"]
        match = entry["data"]["matches"][0]
        assert (match["tool"], match["name"]) == first, entry
