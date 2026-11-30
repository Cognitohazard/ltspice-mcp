"""A chart of one run of a job says which run it shows.

``plot_waveform`` given a job and no run draws the job's first run. Its reply
names the run it drew (``run_index`` and ``case_id``), and when the job holds
other runs it says so (the ``first_run_read`` observation, on the pattern of
analyze_results' ``first_step_read``), so a caller that reads only the reply
does not take one case's chart for the job's result.

The job is a real ``run_experiments`` job of three cases on the suite's
stand-in simulator, which writes each case an ngspice-shaped results file whose
``v(out)`` ramps to an amplitude of its own, so which case was drawn shows in
the values.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.experiment_runner import ExperimentRunner
from ltspice_mcp.lib.runner_base import RunOutcome
from ltspice_mcp.server import call_tool
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analysis import PlotWaveformInput, handle_plot_waveform
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from tests.conftest import (
    call_tool_params,
    fake_artifact_paths,
    fake_request_context,
    ngspice_binary_raw,
    submit_experiment,
)

#: The final (and largest) value of v(out) each case's results file holds,
#: by case number: v(out) ramps linearly from 0 to it over 1 ms.
_AMPLITUDE = {0: 1.0, 1: 0.5, 2: 0.25}


def _ramping_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for the simulator: each case's run leaves an ngspice-shaped
    transient whose v(out) ramps to the case's own amplitude."""

    def submit(self, _netlist: Path, run_filename: str, callback, **_kwargs):
        raw, log = fake_artifact_paths(self.output_folder, run_filename)
        number = int(re.findall(r"(\d+)", Path(run_filename).stem)[-1])
        peak = _AMPLITUDE[number]
        rows = [(t * 1e-4, peak * t / 10) for t in range(11)]
        body = ngspice_binary_raw(rows, ["time", "v(out)"], declared=len(rows))
        # ngspice names itself in the header, as the parser reads a writer.
        raw.write_bytes(body.replace(b"Plotname:", b"Command: ngspice-42\nPlotname:", 1))
        log.write_text("ok", encoding="utf-8")
        outcome = RunOutcome(str(raw), str(log), raw.stat().st_size, None)
        self.loop.call_soon_threadsafe(callback, outcome)
        return object()

    monkeypatch.setattr(ExperimentRunner, "submit_netlist", submit)


async def _job(state: SessionState, work_dir: Path, values: list[str]) -> dict[str, Any]:
    deck = work_dir / "rc.cir"
    deck.write_text(
        "* rc\nV1 in 0 1\nR1 in out {r}\nC1 out 0 1n\n.param r=1k\n.tran 1m\n.end\n",
        encoding="utf-8",
    )
    failed, data = await submit_experiment(
        state,
        {
            "request_id": f"plot-run-{len(values)}",
            "circuits": [{"path": str(deck), "id": "rc"}],
            "variations": [{"kind": "assign", "assign": {"r": values}}],
            "execution": {"wait_s": 60},
            "lint": "off",
        },
    )
    assert not failed, data
    return data


async def _plot(state: SessionState, **kwargs: Any):
    kwargs.setdefault("open", False)
    kwargs.setdefault("signals", ["v(out)"])
    return await handle_plot_waveform(PlotWaveformInput(**kwargs), state)


def _codes(data: dict[str, Any]) -> list[str]:
    return [item["code"] for item in data.get("observations", [])]


def _case_ids(state: SessionState, job_id: str) -> list[str]:
    return [case.case_id for case in state.all_jobs[job_id].cases]


@pytest.mark.asyncio
class TestPlotNamesItsRun:
    async def test_no_run_named_of_three_names_run_0_and_says_two_others_exist(
        self, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _ramping_simulator(monkeypatch)
        job_id = (await _job(state_with_sim, work_dir, ["1k", "2k", "3k"]))["job_id"]
        result = await _plot(state_with_sim, job_id=job_id)
        data = result.structured_content
        assert data is not None

        assert data["run_index"] == 0
        assert data["case_id"] == _case_ids(state_with_sim, job_id)[0]
        (first,) = [item for item in data["observations"] if item["code"] == "first_run_read"]
        assert first["kind"] == "coverage"
        assert first["evidence"] == {"run_index": 0, "case_id": data["case_id"], "run_count": 3}
        (trace,) = data["traces"]
        assert trace["max"] == pytest.approx(_AMPLITUDE[0])

        # Through the server, a client that reads only the text block sees
        # the same statement, as the text is the serialized data.
        served = await call_tool(
            fake_request_context(state_with_sim),
            call_tool_params(
                "plot_waveform", {"job_id": job_id, "signals": ["v(out)"], "open": False}
            ),
        )
        assert not served.is_error
        sent = served.structured_content
        assert sent is not None
        (text,) = [block for block in served.content if block.type == "text"]
        # JSON has no tuple, so the data is compared as JSON reads it back.
        assert json.loads(text.text) == json.loads(json.dumps(sent))  # type: ignore[union-attr]
        assert (sent["run_index"], sent["case_id"]) == (0, data["case_id"])
        assert "first_run_read" in _codes(sent)

    async def test_one_run_job_names_its_run_and_says_nothing_of_others(
        self, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Guards against the observation being said whenever no run is named,
        when a job of one run has no other run to tell of."""
        _ramping_simulator(monkeypatch)
        job_id = (await _job(state_with_sim, work_dir, ["1k"]))["job_id"]
        data = (await _plot(state_with_sim, job_id=job_id)).structured_content
        assert data is not None

        assert "first_run_read" not in _codes(data)
        assert (data["run_index"], data["case_id"]) == (0, _case_ids(state_with_sim, job_id)[0])

    async def test_run_named_draws_that_run_names_it_and_says_nothing_of_others(
        self, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        _ramping_simulator(monkeypatch)
        job_id = (await _job(state_with_sim, work_dir, ["1k", "2k", "3k"]))["job_id"]
        case_2 = _case_ids(state_with_sim, job_id)[2]
        analyzed = await handle_analyze_results(
            AnalyzeResultsInput.model_validate(
                {
                    "sources": [{"job_id": job_id, "runs": [2]}],
                    "recipes": [{"key": "s", "metric": "signal_stats", "signal": "v(out)"}],
                }
            ),
            state_with_sim,
        )
        assert analyzed.structured_content is not None
        (row,) = analyzed.structured_content["results"]["s"]["values"]
        assert (row["run_index"], row["case_id"]) == (2, case_2)

        for named in ({"run_index": 2}, {"case_id": case_2}, {"runs": [2]}):
            data = (await _plot(state_with_sim, job_id=job_id, **named)).structured_content
            assert data is not None, named
            assert "first_run_read" not in _codes(data), named
            assert (data["run_index"], data["case_id"]) == (2, case_2), named
            (trace,) = data["traces"]
            assert (
                trace["max"] == pytest.approx(_AMPLITUDE[2]) == pytest.approx(row["value"]["max"])
            )

    async def test_a_path_names_no_run(
        self, state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Guards against a chart by path being given a run: a results file
        named by its path belongs to no job, so it has no run to name."""
        _ramping_simulator(monkeypatch)
        job_id = (await _job(state_with_sim, work_dir, ["1k", "2k", "3k"]))["job_id"]
        raw = state_with_sim.all_jobs[job_id].cases[1].raw_file
        assert raw is not None
        data = (await _plot(state_with_sim, path=str(raw))).structured_content
        assert data is not None

        assert "first_run_read" not in _codes(data)
        assert "run_index" not in data and "case_id" not in data
