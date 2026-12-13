"""The ``summary`` of a run whose results file holds no point: what its log says.

LTspice stops some runs before their first solution: XVII then writes a
results file whose plot declares no point (``ltspice17/log/err_timestep``),
and 26 an empty one (``ltspice26/log/err_source_loop`` and the others below).
The question is "what does this run's summary say", answered by
``metrics.summary`` on every route: by path, by job, and through the Python
API. Each gives the errors and conditions the log reader extracts, and says
that the results file holds no point; a run with no log beside it says that
no log was found; a results file with points is read as before.
"""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import ResultHoldsNoSignalError
from ltspice_mcp.lib import log_conditions, wsl
from ltspice_mcp.lib.log_parser import extract_log_diagnostics
from ltspice_mcp.lib.raw_header import RawHoldsNoSignalError, preflight_raw
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._asc_ops import _inspect_item
from tests.conftest import SyncApi, dispatched, terminal_experiment
from tests.test_log_condition_grid import REPORTED, _replaying, _staged

#: The recorded runs whose results file holds no point.
_NO_POINT = [
    ("ltspice17", "log/err_timestep"),
    ("ltspice26", "log/err_source_loop"),
    ("ltspice26", "log/err_inductor_loop"),
    ("ltspice26", "log/err_zero_resistance"),
]

_SUMMARY: dict[str, Any] = {
    "recipes": [{"key": "s", "metric": "summary"}],
    "include": {"per_run": {"limit": 10}, "fields": ["value"]},
}


def _value(reply: dict[str, Any]) -> dict[str, Any]:
    assert "items" in reply["results"]["s"].get("per_run", {}), reply.get("failures")
    (row,) = reply["results"]["s"]["per_run"]["items"]
    return row["value"]


def _state(work_dir: Path, build: str, case_id: str) -> SessionState:
    return SessionState.create(
        ServerConfig(working_dir=work_dir, allowed_paths=[work_dir], simulator="ltspice"),
        available={"ltspice": _replaying(work_dir, build, case_id)},
    )


def _log_says(build: str, log: Path) -> tuple[list[Any], list[str]]:
    """The diagnostics the log reader extracts with the build's own rules,
    and the error lines the log reader finds in it."""
    extracted = extract_log_diagnostics(log)
    producer = Producer("ltspice", REPORTED[build], rec.manifest(build)["executable"]["name"])
    said = log_conditions.run_diagnostics(extracted["conditions"], producer)
    assert said.get("diagnostics"), said
    return said["diagnostics"], extracted["errors"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("build", "case_id"), _NO_POINT, ids=[f"{b}/{c}" for b, c in _NO_POINT])
async def test_a_run_without_points_summarises_its_log_on_every_route(
    build: str, case_id: str, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    _, raw, log = _staged(build, case_id, work_dir / "path")
    assert rec.has(build, f"{case_id}.raw")
    diagnostics, errors = _log_says(build, log)
    assert errors
    state = _state(work_dir, build, case_id)
    api = SyncApi(state)
    by_path = [{"path": str(raw), "label": "p"}]
    routes = {
        "by path": _value(await dispatched(state, "analyze_results", sources=by_path, **_SUMMARY)),
        "api, by path": _value(
            await asyncio.to_thread(lambda: api.analyze_results(sources=by_path, **_SUMMARY))
        ),
    }
    run_deck = work_dir / "run" / Path(rec.CASES.case(case_id).source).name
    run_deck.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rec.INPUTS / rec.CASES.case(case_id).source, run_deck)
    receipt = await terminal_experiment(
        state,
        {
            "request_id": f"no-point-{build}-{Path(case_id).name}",
            "circuits": [{"path": str(run_deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    by_job = [{"job_id": receipt["job_id"], "label": "j"}]
    reply = await dispatched(state, "analyze_results", sources=by_job, **_SUMMARY)
    routes["by job"] = _value(reply)
    routes["api, by job"] = _value(
        await asyncio.to_thread(lambda: api.analyze_results(sources=by_job, **_SUMMARY))
    )
    for route, value in routes.items():
        assert value.get("results_hold_no_point") is True, (route, value)
        assert "log_not_found" not in value, route
        assert value.get("diagnostics") == diagnostics, (route, value)
        assert "diagnostics_coverage" not in value, (route, value)
        # The conditions carry every error line; ``errors`` lists those the
        # simulator wrote the word on.
        assert set(value.get("errors", [])) <= set(errors), (route, value)
        assert "plots" not in value and "signals" not in value, (route, value)


@pytest.mark.asyncio
async def test_a_results_file_without_points_and_no_log_says_no_log_was_found(
    state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "alone.raw"
    shutil.copyfile(rec.recorded("ltspice17", "log/err_timestep.raw"), raw)
    reply = await dispatched(
        state_no_sim, "analyze_results", sources=[{"path": str(raw), "label": "p"}], **_SUMMARY
    )
    value = _value(reply)
    assert value.get("results_hold_no_point") is True, value
    assert value.get("log_not_found") is True, value
    assert "diagnostics" not in value, value


@pytest.mark.asyncio
async def test_a_results_file_with_points_is_summarised_from_its_plots(
    state_no_sim: SessionState, work_dir: Path
):
    _, raw, _ = _staged("ltspice26", "deck/after_end", work_dir)
    value = _value(
        await dispatched(
            state_no_sim, "analyze_results", sources=[{"path": str(raw), "label": "p"}], **_SUMMARY
        )
    )
    assert "results_hold_no_point" not in value and "log_not_found" not in value, value
    assert value.get("point_count", 0) > 0 and value.get("sim_type"), value


_VALUE: dict[str, Any] = {
    "recipes": [{"key": "v", "metric": "value", "expr": "V(n1)"}],
    "include": {"per_run": {"limit": 10}, "fields": ["value"]},
}


@pytest.mark.asyncio
async def test_a_results_file_without_points_fails_every_other_recipe(
    state_no_sim: SessionState, work_dir: Path
):
    raw = work_dir / "alone.raw"
    shutil.copyfile(rec.recorded("ltspice17", "log/err_timestep.raw"), raw)
    reply = await dispatched(
        state_no_sim, "analyze_results", sources=[{"path": str(raw), "label": "p"}], **_VALUE
    )
    assert "items" not in reply["results"].get("v", {}).get("per_run", {}), reply
    (failure,) = reply["failures"]
    assert "declares no point" in failure["message"], failure


@pytest.mark.asyncio
async def test_a_failed_case_read_by_job_is_left_out_of_every_other_recipe(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    build, case_id = "ltspice26", "log/err_source_loop"
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    state = _state(work_dir, build, case_id)
    run_deck = work_dir / "run" / Path(rec.CASES.case(case_id).source).name
    run_deck.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rec.INPUTS / rec.CASES.case(case_id).source, run_deck)
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "no-point-value",
            "circuits": [{"path": str(run_deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    by_job = [{"job_id": receipt["job_id"], "label": "j"}]
    for recipes in (
        _VALUE,
        {**_VALUE, "recipes": [*_VALUE["recipes"], *_SUMMARY["recipes"]]},
    ):
        reply = await dispatched(state, "analyze_results", sources=by_job, **recipes)
        assert "raw_not_produced" in json.dumps(reply.get("coverage", {})), reply


# --------------------------------------------------------------------------
# A results file that holds no signal
# --------------------------------------------------------------------------

#: LTspice 26 writes a results file whose plot declares no variable for a
#: ``.save`` of only a node the circuit lacks, and its log gives no reason.
#: (XVII saves every variable instead and says so in its log.)
_NO_SIGNAL = ("ltspice26", "raw/save_only_missing")


def _says_no_signal(text: str) -> bool:
    return "holds no signal" in text and "corrupt" not in text.lower()


@pytest.mark.asyncio
async def test_a_result_with_no_signal_is_said_to_hold_none_on_every_route(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    build, case_id = _NO_SIGNAL
    monkeypatch.setattr(wsl, "is_wsl", lambda: False)
    assert rec.header_fields(build, case_id)["No. Variables"] == ["0"]
    _, raw, _ = _staged(build, case_id, work_dir / "path")
    state = _state(work_dir, build, case_id)
    api = SyncApi(state)
    with pytest.raises(RawHoldsNoSignalError) as header:
        preflight_raw(raw, limits=rec.RAW_LIMITS)
    assert _says_no_signal(str(header.value))
    with pytest.raises(RawHoldsNoSignalError):
        rec.decode(build, case_id, work_dir / "decoded")
    with pytest.raises(ApiCallError) as loaded:
        await asyncio.to_thread(lambda: api.load_raw(raw))
    assert loaded.value.code == "raw_holds_no_signal"
    assert isinstance(loaded.value.__cause__, ResultHoldsNoSignalError)
    assert _says_no_signal(str(loaded.value))
    for view in ("plots", "signals"):
        listed = await _inspect_item(state, {"kind": "results", "view": view, "path": str(raw)})
        assert listed["error"]["code"] == "raw_holds_no_signal", listed
        assert _says_no_signal(listed["error"]["message"]), listed
    plotted = await dispatched(state, "plot_waveform", path=str(raw), signals=["V(a)"], open=False)
    assert plotted.get("code") == "raw_holds_no_signal", plotted

    run_deck = work_dir / "run" / Path(rec.CASES.case(case_id).source).name
    run_deck.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rec.INPUTS / rec.CASES.case(case_id).source, run_deck)
    receipt = await terminal_experiment(
        state,
        {
            "request_id": "no-signal",
            "circuits": [{"path": str(run_deck), "id": "dut"}],
            "execution": {"wait_s": 30},
            "lint": "off",
        },
    )
    assert "corrupt" not in json.dumps(receipt).lower(), receipt
    sources = {"by path": [{"path": str(raw), "label": "p"}], "by job": [
        {"job_id": receipt["job_id"], "label": "j"}
    ]}
    for route, source in sources.items():
        for call in (
            lambda r=source: dispatched(state, "analyze_results", sources=r, **_SUMMARY),
            lambda r=source: asyncio.to_thread(
                lambda: api.analyze_results(sources=r, **_SUMMARY)
            ),
        ):
            value = _value(await call())
            assert value.get("results_hold_no_signal") is True, (route, value)
            assert "results_hold_no_point" not in value, (route, value)
            assert "plots" not in value and "signals" not in value, (route, value)
        reply = await dispatched(state, "analyze_results", sources=source, **_VALUE)
        text = json.dumps(reply)
        assert "items" not in reply["results"].get("v", {}).get("per_run", {}), (route, reply)
        assert "corrupt" not in text.lower() and "internal_error" not in text, (route, reply)
        assert "holds no signal" in text, (route, reply)
