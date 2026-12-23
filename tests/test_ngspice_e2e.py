"""Real-ngspice end-to-end tests — the CI gate for seam bugs.

Unlike the LTspice integration suite (opt-in + needs a Windows binary, so it
never runs in CI) and the stdio e2e suite (no real simulator), this tier
gates ONLY on ``ngspice`` being on PATH — which it is on Linux CI runners. It
drives the REAL tool handlers against REAL ngspice so the full stack runs:
handler dispatch -> SessionState -> runner -> ngspice -> RawRead (ngspice
dialect) -> log/result parsing. That is exactly the seam hermetic unit tests
cannot reach, where the six live-found defects (and the phantom-measurement bug)
lived. Run shape assertions on REAL ngspice output, not hand-built fixtures.
"""

import asyncio
import dataclasses
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ltspice_mcp.api._primitives import load_raw_result
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.errors import ResultError
from ltspice_mcp.lib import result_kinds, services
from ltspice_mcp.lib.experiment_runner import ExperimentRunner, live_run_progress
from ltspice_mcp.lib.lint_rules import RULES_BY_ID
from ltspice_mcp.lib.native_execution import observe_simulator
from ltspice_mcp.lib.parser_service import load_artifacts_sync
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analysis import PlotWaveformInput, handle_plot_waveform
from ltspice_mcp.tools.analyze import AnalyzeResultsInput, handle_analyze_results
from ltspice_mcp.tools.inspect_tools import InspectInput, handle_inspect
from ltspice_mcp.tools.jobs import (
    JobsInput,
    handle_jobs,
)
from tests.conftest import FIXTURES_DIR, LIVENESS_S, await_until, start_when, terminal_experiment

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice not on PATH"),
]


@pytest.fixture
def ngspice_state(work_dir: Path) -> SessionState:
    config = ServerConfig(
        simulator="ngspice",
        working_dir=work_dir,
        allowed_paths=[work_dir],
        log_level="DEBUG",
    )
    available = detect_simulators(config)
    if "ngspice" not in available:
        # ngspice IS on PATH (the module-level skipif already excused its genuine
        # absence), so a detection miss here is a real contract failure — detecting
        # an on-PATH simulator is part of the stack this tier gates. Fail loudly
        # rather than silently darkening the whole e2e tier with a skip.
        pytest.fail("ngspice is on PATH but detect_simulators did not report it usable")
    return SessionState.create(config, available)


def _write(work_dir: Path, name: str, content: str) -> str:
    (work_dir / name).write_text(content)
    return name


def _analysis(receipt: dict) -> dict:
    """The attached analysis payload from a terminal receipt."""
    stage = receipt["analysis"]
    assert "error" not in stage, stage.get("error")
    assert stage["result"] is not None, stage
    return stage["result"]


async def _run_one(state: SessionState, request_id: str, netlist: str, **analyze) -> dict:
    """Run a single deck to a terminal receipt through the live control plane."""
    payload: dict = {
        "request_id": request_id,
        "circuits": [{"path": netlist, "id": "dut"}],
        "execution": {"wait_s": 90, "simulator": "ngspice"},
    }
    if analyze:
        payload["analyze"] = analyze
    receipt = await terminal_experiment(state, payload)
    assert receipt["status"] == "completed", receipt
    return receipt


async def _analyze(state: SessionState, job_id: str, recipes: list[dict], **kw) -> dict:
    """Run recipes over every run of a completed job."""
    result = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [{"job_id": job_id, "runs": "all", "label": "dut"}],
                "recipes": recipes,
                **kw,
            }
        ),
        state,
    )
    data = result.structured_content
    assert data is not None, result.content
    return data


async def _summary(state: SessionState, job_id: str) -> dict:
    """The per-run summary (sim type, point/step counts, temperatures)."""
    data = await _analyze(state, job_id, [{"key": "sum", "metric": "summary"}])
    return data["results"]["sum"]["values"][0]["value"]


async def _signals(state: SessionState, job_id: str) -> list[str]:
    """Every trace name the job's raw carries, via the discovery include."""
    data = await _analyze(
        state,
        job_id,
        [{"key": "sum", "metric": "summary"}],
        include={"signals_available": True},
    )
    available = data.get("signals_available")
    assert available, data
    return [name for entry in available for name in entry["signals"]]


async def _op(state: SessionState, job_id: str) -> dict:
    """The operating point of a completed .op run."""
    data = await _analyze(state, job_id, [{"key": "op", "metric": "operating_point"}])
    return data["results"]["op"]["values"][0]["value"]


async def test_sweep_full_stack_analytic_values(ngspice_state: SessionState, work_dir: Path):
    # Real parameter sweep through run_experiments -> attached analysis: three
    # ngspice .dc runs of a divider with R2 = 1k/2k/3k. Every assertion is a
    # known analytic value (V(out) at V1=10 is 10*R2/(R1+R2)), read back over
    # the fan-out seam (per-case files, assignment labelling, ngspice dialect)
    # with real simulator artifacts — what hermetic tests cannot reach.
    net = _write(
        work_dir,
        "sweepdiv.cir",
        "* dc divider\nV1 in 0 0\nR1 in out 1k\nR2 out 0 1k\n.dc V1 0 10 5\n.end\n",
    )

    def vout(r2: float) -> float:
        return 10.0 * r2 / (1000.0 + r2)

    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "ng-sweep-divider",
            "circuits": [{"path": net, "id": "div"}],
            "variations": [{"kind": "assign", "assign": {"R2": ["1k", "2k", "3k"]}}],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
            "analyze": {
                "recipes": [
                    {
                        "key": "vout",
                        "metric": "value",
                        "expr": "v(out)",
                        "at": "10",
                        "reduce": ["min", "max", "mean", "p50"],
                    }
                ],
                "include": {"per_run": {"limit": 10}},
            },
        },
    )

    assert receipt["status"] == "completed"
    counts = receipt["completeness"]
    assert counts["expanded"] == counts["produced"] == 3
    assert counts["failed"] == counts["cancelled"] == counts["skipped"] == 0
    assert "failures" not in receipt

    # Reductions across the three real runs, attributed to the case that owns
    # each extreme — the aggregate view of the fan-out.
    entry = _analysis(receipt)["results"]["vout"]
    reduced = {item["stat"]: item for item in entry["reduced"]}
    assert reduced["min"]["value"] == pytest.approx(vout(1000), rel=1e-6)  # 5.0
    assert reduced["max"]["value"] == pytest.approx(vout(3000), rel=1e-6)  # 7.5
    assert reduced["p50"]["value"] == pytest.approx(vout(2000), rel=1e-6)  # 6.667
    assert reduced["mean"]["value"] == pytest.approx(
        (vout(1000) + vout(2000) + vout(3000)) / 3, rel=1e-6
    )
    # The extremes name their own case, not just a number.
    assert reduced["max"]["assignments"]["R2"] == "3k"
    assert reduced["min"]["assignments"]["R2"] == "1k"

    # Per-run rows: each run's value matches the analytic answer for the R2 the
    # expansion recorded on that case (order-independent).
    rows = entry["per_run"]["items"]
    assert len(rows) == 3
    seen = set()
    for row in rows:
        r2 = row["assignments"]["R2"]
        seen.add(r2)
        assert row["value"]["value"] == pytest.approx(vout(float(r2.rstrip("k")) * 1000), rel=1e-6)
    assert seen == {"1k", "2k", "3k"}

    # Addressing ONE case of the job agrees with the fan-out view: the receipt
    # names the case, and a case-scoped re-analysis reads the same number back.
    r2_3k = next(run for run in receipt["runs"]["items"] if run["assignments"]["R2"] == "3k")
    single = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [
                    {
                        "job_id": receipt["job_id"],
                        "runs": {"case_ids": [r2_3k["case_id"]]},
                        "label": "r2_3k",
                    }
                ],
                "recipes": [{"key": "vout", "metric": "value", "expr": "v(out)", "at": "10"}],
            }
        ),
        ngspice_state,
    )
    ssc = single.structured_content
    assert ssc is not None
    assert ssc["coverage"]["runs_analyzed"] == 1
    only = ssc["results"]["vout"]["values"][0]["value"]
    assert only["actual_x"] == pytest.approx(10.0)
    assert only["value"] == pytest.approx(vout(3000), rel=1e-6)


async def test_montecarlo_without_meas_reports_no_measurements(
    ngspice_state: SessionState, work_dir: Path
):
    # A 3-run Monte Carlo on a measurement-less .op deck. ngspice batch mode
    # never evaluates .meas, so the measurements recipe must come back empty
    # with an explanation (not crash, not fabricate entries from the title
    # echo), while signal extraction over the same runs still works and stays
    # inside the analytic tolerance band.
    net = _write(
        work_dir, "mcdiv.cir", "* op divider\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"
    )
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "ng-mc-divider",
            "circuits": [{"path": net, "id": "div"}],
            "variations": [
                {
                    "kind": "random",
                    "runs": 3,
                    "seed": 42,
                    "rules": [
                        {
                            "rule": "component",
                            "target": "R2",
                            "tolerance": 0.05,
                            "distribution": "uniform",
                        }
                    ],
                }
            ],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )
    assert receipt["status"] == "completed"
    assert receipt["completeness"]["produced"] == receipt["completeness"]["expanded"] == 3
    assert receipt["completeness"]["failed"] == 0

    # R2 is uniform +/-5%, so every run's .op point obeys 10*R2'/(1k+R2') for
    # R2' in [950, 1050]. Asking for both metrics in one call also pins that a
    # metric with nothing to report does not take the other one down with it.
    lo = 10.0 * 950.0 / (1000.0 + 950.0)
    hi = 10.0 * 1050.0 / (1000.0 + 1050.0)
    result = await handle_analyze_results(
        AnalyzeResultsInput.model_validate(
            {
                "sources": [{"job_id": receipt["job_id"], "runs": "all", "label": "mc"}],
                "recipes": [
                    {"key": "measured", "metric": "measurements"},
                    {
                        "key": "vout",
                        "metric": "value",
                        "expr": "v(out)",
                        "reduce": ["min", "max"],
                    },
                ],
            }
        ),
        ngspice_state,
    )
    data = result.structured_content
    assert data is not None
    assert data["coverage"]["runs_analyzed"] == 3

    reduced = {item["stat"]: item["value"] for item in data["results"]["vout"]["reduced"]}
    assert lo <= reduced["min"] <= reduced["max"] <= hi

    # Every run's perturbed R2 landed inside the requested +/-5% band.
    for item in data["results"]["vout"]["reduced"]:
        assert 950.0 <= item["assignments"]["random:component:R2"] <= 1050.0

    # Nothing was fabricated for the .meas a batch-mode ngspice never evaluated:
    # no 'measured' rows at all, and one explanatory failure per case — counted
    # on one row where the cases say the same thing.
    measured = data["results"]["measured"]
    assert (
        not measured.get("values")
        and not measured.get("per_run", {}).get("items")
        and any(warning.startswith("No rows:") for warning in measured["warnings"])
    )
    meas_failures = [f for f in data["failures"] if "No .MEAS results" in f["message"]]
    assert sum(f.get("count", 1) for f in meas_failures) == 3, data["failures"]
    assert all(f["code"] == "recipe_failed" for f in meas_failures)


async def test_op_divider_full_stack(ngspice_state: SessionState, work_dir: Path):
    # Whole pipeline on a circuit with a known answer: tool -> ngspice -> parse.
    net = _write(
        work_dir, "div.cir", "* divider\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"
    )
    receipt = await _run_one(ngspice_state, "ng-op-divider", net)
    summary = await _summary(ngspice_state, receipt["job_id"])
    assert "Operating Point" in summary["sim_type"]
    # ngspice lowercases node names; the divider node must be present.
    signals = await _signals(ngspice_state, receipt["job_id"])
    assert any(s.lower() == "v(out)" for s in signals)
    # A clean divider trips no observation checks and no per-case failure.
    assert summary.get("observations", []) == []
    assert "failures" not in receipt


async def test_each_run_records_the_ngspice_build_that_ran_it(
    ngspice_state: SessionState, work_dir: Path
):
    # The build a case records is what the real ngspice printed about itself
    # during the run: the version its own --version names. The capabilities
    # report then names that build for this executable.
    net = _write(
        work_dir, "build.cir", "* divider\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"
    )
    receipt = await _run_one(ngspice_state, "ng-build", net)

    runs = await handle_jobs(
        JobsInput.model_validate({"action": "runs", "job_id": receipt["job_id"]}),
        ngspice_state,
    )
    assert runs.structured_content is not None
    (row,) = runs.structured_content["runs"]["items"]
    # Asked directly, as the native statistics path asks it (-n --version).
    installed = await asyncio.to_thread(
        observe_simulator, ngspice_state.available_simulators["ngspice"]
    )
    assert installed.version is not None
    assert row["simulator_version"] is not None, row
    assert row["simulator_version"].split(",")[0] == installed.version

    caps = await handle_inspect(
        InspectInput.model_validate({"queries": [{"kind": "capabilities"}]}), ngspice_state
    )
    assert caps.structured_content is not None
    ngspice = caps.structured_content["results"][0]["data"]["simulators"]["ngspice"]
    assert ngspice["version"] == row["simulator_version"]
    assert ngspice["executable_sha256"]


async def test_active_npn_switch_op_full_stack(ngspice_state: SessionState, work_dir: Path):
    # An ACTIVE circuit must simulate end to end through the real stack — the
    # capability the removed netlist->asc converter silently lacked (it dropped
    # every active device, so active circuits could not even start). A heavily
    # base-driven NPN saturates, pulling the collector from the 5 V rail down to
    # Vce(sat); an unconducting or floating device would sit near 5 V. The
    # assertion is physical ground truth (saturation), not a model-fit number.
    net = _write(
        work_dir,
        "npnsw.cir",
        "* npn saturated switch\n"
        "Vcc vcc 0 5\n"
        "Vb vb 0 5\n"
        "Rb vb b 10k\n"
        "Rc vcc c 1k\n"
        "Q1 c b 0 QMOD\n"
        ".model QMOD NPN(BF=100)\n"
        ".op\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-npn-switch", net)
    voltages = (await _op(ngspice_state, receipt["job_id"]))["voltages"]
    vc = next(v for k, v in voltages.items() if k.lower() == "v(c)")
    # Saturated switch: collector pulled well below the 5 V rail, proving the
    # transistor is actually conducting (active), not floating or cut off.
    assert 0.0 < vc < 1.0, voltages


async def test_subckt_macromodel_op_full_stack(ngspice_state: SessionState, work_dir: Path):
    # A .subckt X-instance must simulate end to end. The macromodel is its own
    # parse/expansion path (X-card, port-order binding, internal nodes) — the
    # form every real opamp/regulator ships in, and exactly the multi-terminal
    # construct a converter that "only understood 2-terminal devices" would
    # mishandle. An ideal-opamp .subckt wired as a unity buffer must drive the
    # output to the input: ground truth is V(out) == Vin, not a model-fit number.
    net = _write(
        work_dir,
        "buffer.cir",
        "* opamp subckt unity buffer\n"
        ".subckt opamp inp inn out\n"
        "Eop out 0 inp inn 100k\n"
        ".ends\n"
        "Vin inp 0 2\n"
        "Xop inp out out opamp\n"
        "Rl out 0 1k\n"
        ".op\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-subckt-buffer", net)
    voltages = (await _op(ngspice_state, receipt["job_id"]))["voltages"]
    vout = next(v for k, v in voltages.items() if k.lower() == "v(out)")
    # Unity buffer of a 2 V input: the subckt expanded and its feedback closed.
    assert vout == pytest.approx(2.0, abs=1e-2), voltages


async def test_a_multiplier_builds_parallel_copies(ngspice_state: SessionState, work_dir: Path):
    # Mismatch sampling draws one shift for a card with m and gives it sigma/sqrt(m),
    # because ngspice builds m parallel devices from that card: m on the device, m on
    # the X line above it, and m={mult} set from the X line each give m times the
    # current of one copy. Each drain sits behind 1 ohm, so its drop is its current.
    net = _write(
        work_dir,
        "multiplier.cir",
        "* device multiplier\n"
        "Vdd vdd 0 1.8\n"
        "Vg g 0 1.5\n"
        "R1 vdd d1 1\n"
        "M1 d1 g 0 0 NM W=10u L=1u\n"
        "R4 vdd d4 1\n"
        "M4 d4 g 0 0 NM W=10u L=1u m=4\n"
        "RX vdd dx 1\n"
        "X1 dx g 0 cell m=4\n"
        "RP vdd dp 1\n"
        "X2 dp g 0 pcell mult=4\n"
        ".subckt cell d g s\n"
        "M0 d g s s NM W=10u L=1u\n"
        ".ends\n"
        ".subckt pcell d g s mult=1\n"
        "M0 d g s s NM W=10u L=1u m={mult}\n"
        ".ends\n"
        ".model NM NMOS(LEVEL=1 VTO=0.7 KP=100u)\n"
        ".op\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-multiplier", net)
    op = await _op(ngspice_state, receipt["job_id"])
    voltages = {name.lower(): value for name, value in op["voltages"].items()}
    single = 1.8 - voltages["v(d1)"]
    assert single > 0, voltages
    for node in ("v(d4)", "v(dx)", "v(dp)"):
        assert 1.8 - voltages[node] == pytest.approx(4 * single, rel=1e-6), node


async def test_mosfet_op_surfaces_device_op_points(ngspice_state: SessionState, work_dir: Path):
    # The absence test for the dropped/mislabeled device internals. A MOSFET in
    # saturation with .save @m1[...] must surface gm/gds/id/vth in the
    # device_op_points bucket — NOT dropped, and vth NOT mislabeled as a node
    # voltage. Runs the full real stack so it would have caught the original bug.
    net = _write(
        work_dir,
        "mosop.cir",
        "* nmos operating point\n"
        "Vd d 0 1.8\n"
        "Vg g 0 1.2\n"
        "M1 d g 0 0 NM L=1u W=10u\n"
        ".model NM NMOS (LEVEL=1 VTO=0.5 KP=120u)\n"
        ".save @m1[id] @m1[gm] @m1[gds] @m1[vth]\n"
        ".op\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-mosfet-op", net)
    op = await _op(ngspice_state, receipt["job_id"])
    internals = op["device_op_points"]
    # Internals are present (not dropped) and keyed by their @-name.
    assert any("[gm]" in k.lower() for k in internals), internals
    assert any("[id]" in k.lower() for k in internals), internals
    gm = next(v for k, v in internals.items() if "[gm]" in k.lower())
    idd = next(v for k, v in internals.items() if "[id]" in k.lower())
    # Saturated NMOS: positive transconductance and drain current (ground truth).
    assert gm > 0, internals
    assert idd > 0, internals
    # vth is a parameter, never a node voltage — it must NOT be in voltages.
    assert not any("@" in k for k in op["voltages"]), op["voltages"]


async def test_a_device_parameter_does_not_vouch_for_a_transient_op_bias_point(
    ngspice_state: SessionState, work_dir: Path
):
    # A floating gate: ngspice's gmin and source stepping fail and it takes
    # its transient op's last point for the bias point, saying "Transient op
    # finished successfully", which it says of a circuit with no DC solution
    # too, so the stepping failures stand as errors unless the raw holds a
    # finite node voltage. The deck saves device parameters and no node:
    # ngspice writes @m1[vth] as v(@m1[vth]), typed voltage, which is the
    # device's parameter and vouches for no bias point.
    deck = FIXTURES_DIR / "ngspice_runs" / "op_device_params.cir"
    shutil.copy(deck, work_dir / deck.name)
    receipt = await _run_one(ngspice_state, "ng-device-params-op", deck.name)
    data = await _analyze(ngspice_state, receipt["job_id"], [{"key": "sum", "metric": "summary"}])
    warnings = data["results"]["sum"].get("warnings", [])
    assert not any("finite node data" in w for w in warnings), warnings
    relayed = [o["evidence"]["log"] for o in data["observations"] if o["code"] == "solve_failure"]
    assert "Warning: Dynamic gmin stepping failed" in relayed, data["observations"]
    op = await _op(ngspice_state, receipt["job_id"])
    assert not op.get("voltages"), op
    assert set(op["device_op_points"]) == {"v(@m1[vth])", "@m1[gm]", "i(@m1[id])"}


async def test_a_bias_point_source_stepping_finds_is_no_failure(
    ngspice_state: SessionState, work_dir: Path
):
    # A high-gain latch: ngspice's gmin stepping fails, and its source stepping
    # finds the bias point, saying "Source stepping completed". The failed
    # rungs are no failure of the run, though the deck saves no node voltage
    # to vouch for it.
    deck = FIXTURES_DIR / "ngspice_runs" / "op_source_stepping.cir"
    shutil.copy(deck, work_dir / deck.name)
    receipt = await _run_one(ngspice_state, "ng-source-stepping-op", deck.name)
    data = await _analyze(ngspice_state, receipt["job_id"], [{"key": "sum", "metric": "summary"}])
    relayed = [o for o in data.get("observations", []) if o["code"] == "solve_failure"]
    assert relayed == [], relayed


def _raw_formats(reason: str) -> list[Any]:
    """The raw format ngspice writes as installed, and its ASCII format, with an
    ASCII file an expected failure for ``reason``. The official Windows
    build's spinit makes raw files ASCII, so there the installed one is too."""
    ascii_fails = pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)
    return [
        pytest.param("installed", marks=ascii_fails if sys.platform == "win32" else ()),
        pytest.param("ascii", marks=ascii_fails),
    ]


def _write_raw_as(raw_format: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if raw_format == "ascii":
        # ngspice writes its raw files as ASCII while this is set.
        monkeypatch.setenv("SPICE_ASCIIRAWFILE", "1")


@pytest.mark.parametrize("raw_format", ["installed", "ascii"])
async def test_an_ac_summary_defaults_to_no_device_parameter(
    ngspice_state: SessionState, work_dir: Path, raw_format: str, monkeypatch: pytest.MonkeyPatch
):
    _write_raw_as(raw_format, monkeypatch)
    # With no signal named, an AC summary computes its bandwidth on the first
    # node voltage. The deck saves a branch current and @m1[vth], which
    # ngspice writes after it as v(@m1[vth]), typed voltage: a parameter of
    # the device, so there is no node voltage to default to, and no
    # bandwidth of a device parameter; the summary says why it has none.
    net = _write(
        work_dir,
        "acvth.cir",
        "* common-source stage\n"
        "Vd vdd 0 1.8\n"
        "Vg g 0 0.9 AC 1\n"
        "Rd vdd out 10k\n"
        "M1 out g 0 0 NM L=1u W=10u AD=10p AS=10p PD=22u PS=22u\n"
        ".model NM NMOS (LEVEL=49 VERSION=3.3)\n"
        ".save @m1[vth] i(vd)\n"
        ".ac dec 10 1k 1G\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-ac-device-param", net)
    signals = await _signals(ngspice_state, receipt["job_id"])
    assert signals == ["frequency", "i(vd)", "v(@m1[vth])"]
    summary = await _summary(ngspice_state, receipt["job_id"])
    assert "ac_signal_used" not in summary, summary
    assert "ac_bandwidth_metrics" not in summary, summary
    # Said, not left out unexplained.
    data = await _analyze(ngspice_state, receipt["job_id"], [{"key": "sum", "metric": "summary"}])
    warnings = data["results"]["sum"].get("warnings", [])
    assert any("holds no node voltage to default to" in w for w in warnings), data


_AC_DEVICE_PARAMETER_DECK = (
    "* common-source stage\n"
    "Vd vdd 0 1.8\n"
    "Vg g 0 0.9 AC 1\n"
    "Rd vdd out 10k\n"
    "M1 out g 0 0 NM L=1u W=10u AD=10p AS=10p PD=22u PS=22u\n"
    ".model NM NMOS (LEVEL=49 VERSION=3.3)\n"
    ".save @m1[vth] i(vd)\n"
    ".ac dec 10 1k 1G\n"
    ".end\n"
)


def _first_point_lines(raw: Path) -> list[str] | None:
    """The value lines of the first point of an ngspice raw file, or None for a
    binary one: what the file itself holds, read without the server."""
    data = raw.read_bytes()
    marker = data.find(b"Values:")
    if marker < 0:
        return None
    lines = data[marker:].decode("ascii").splitlines()[1:]
    return [line.strip() for line in lines[:3]]


async def _ac_readings(state: SessionState, work_dir: Path, raw_format: str) -> dict[str, Any]:
    """Run the AC deck with ngspice writing ``raw_format`` and read its results
    through every path that reads them: the parser subprocess (whole file and
    chosen traces), the Python API, analyze_results, inspect and plot_waveform."""
    net = _write(work_dir, f"acvth_{raw_format}.cir", _AC_DEVICE_PARAMETER_DECK)
    receipt = await _run_one(state, f"ng-ac-real-{raw_format}", net)
    job_id = receipt["job_id"]
    [row] = receipt["runs"]["items"]
    raw = Path(row["raw"])
    if not raw.is_absolute():
        raw = work_dir / raw
    vth = "v(@m1[vth])"

    def parse(signals: tuple[str, ...] | None) -> Any:
        source = services.source_for_raw_path(raw, state, dialect="ngspice")
        if signals is not None:
            source = dataclasses.replace(source, signals=signals)
        artifacts = load_artifacts_sync(
            source, state, deadline=time.monotonic() + LIVENESS_S, require_raw=True
        )
        assert artifacts.raw is not None
        return artifacts.raw

    whole = await asyncio.to_thread(parse, None)
    chosen = await asyncio.to_thread(parse, (vth,))
    loaded = await load_raw_result(
        state=state, raw_path=None, job_id=job_id, run_index=0, case_id=None
    )
    analyzed = await _analyze(
        state, job_id, [{"key": "vth", "metric": "value", "expr": vth, "at": "1k"}]
    )
    inspected = await handle_inspect(
        InspectInput.model_validate(
            {"queries": [{"kind": "results", "view": "signals", "job_id": job_id}]}
        ),
        state,
    )
    assert inspected.structured_content is not None
    [signals] = inspected.structured_content["results"]
    try:
        reply = await handle_plot_waveform(
            PlotWaveformInput.model_validate({"job_id": job_id, "signals": [vth], "open": False}),
            state,
        )
    except ResultError as refused:
        plotted: dict[str, Any] = {"refused": str(refused)}
    else:
        assert reply.structured_content is not None
        plotted = {"traces": reply.structured_content["traces"]}
    return {
        "file": _first_point_lines(raw),
        "parsed": [np.asarray(whole.get_wave(vth)), np.asarray(chosen.get_wave(vth))],
        "current": np.asarray(whole.get_wave("i(vd)")),
        "api": loaded.trace(vth),
        "analyzed": analyzed["results"]["vth"],
        "signals": signals,
        "plotted": plotted,
    }


async def test_a_real_variable_of_a_complex_plot_reads_as_each_file_holds_it(
    ngspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """ngspice writes a device parameter saved in an AC run, @m1[vth], as one
    real number a point in an ASCII raw file, and as a complex number with a
    zero imaginary part in a binary one. Every reader of the run's results
    returns the values the file holds: real from the ASCII file, with no
    imaginary part made up, and complex from the binary file, as before. The
    numbers are the same; only what the file says of their kind differs."""
    if sys.platform == "win32":
        pytest.skip("the official Windows build's spinit writes every raw file as ASCII")
    monkeypatch.delenv("SPICE_ASCIIRAWFILE", raising=False)
    binary = await _ac_readings(ngspice_state, work_dir, "binary")
    if binary["file"] is not None:
        pytest.skip("the installed ngspice's spinit writes every raw file as ASCII")
    monkeypatch.setenv("SPICE_ASCIIRAWFILE", "1")
    text = await _ac_readings(ngspice_state, work_dir, "ascii")

    # What each file holds: the parameter is one number in the ASCII file.
    first, current, parameter = text["file"]
    assert first.split("\t")[-1].count(",") == 1, text["file"]
    assert current.count(",") == 1, text["file"]
    assert parameter.count(",") == 0, text["file"]

    vth = pytest.approx(1.815172031040211, rel=1e-12)
    for wave in [*binary["parsed"], binary["api"]]:
        assert np.iscomplexobj(wave), wave.dtype
        assert np.all(np.imag(wave) == 0)
    for wave in [*text["parsed"], text["api"]]:
        assert not np.iscomplexobj(wave), wave.dtype
    for wave in [*binary["parsed"], binary["api"], *text["parsed"], text["api"]]:
        assert len(wave) == 61
        assert list(np.real(wave)) == [vth] * 61
    for reading in (binary, text):
        assert np.iscomplexobj(reading["current"])
        assert np.any(np.imag(reading["current"]) != 0)
    # The ASCII file prints 16 significant digits of each double.
    assert np.allclose(binary["current"], text["current"], rtol=1e-14, atol=0)

    # analyze_results reads each as the file holds it: the binary file's
    # complex value as a magnitude and phase, the ASCII file's real value as
    # itself. Nothing else in the reading differs.
    binary_value = binary["analyzed"]["values"][0].pop("value")
    text_value = text["analyzed"]["values"][0].pop("value")
    assert text["analyzed"] == binary["analyzed"]
    assert binary_value.pop("magnitude_linear") == vth
    assert binary_value.pop("phase_deg") == 0
    assert binary_value.pop("magnitude_db") == pytest.approx(20 * math.log10(1.815172031040211))
    assert text_value.pop("value") == vth
    assert text_value == binary_value
    assert text_value["actual_x"] == pytest.approx(1e3)

    assert text["signals"]["ok"], text["signals"]
    # inspect says the same of each: real in the ASCII file, complex in the binary.
    text_signals = text["signals"]["data"]["signals"]
    binary_signals = binary["signals"]["data"]["signals"]
    assert [s.pop("representation") for s in text_signals] == ["complex", "complex", "real"]
    assert [s.pop("representation") for s in binary_signals] == ["complex"] * 3
    assert text_signals == binary_signals

    # plot_waveform draws the parameter from both files, as each holds it: the
    # ASCII file's real values in volts, the binary file's complex ones as a
    # magnitude in dB. The frequency ngspice 42 writes with a subnormal
    # imaginary part is read as its real part (result_kinds.axis_coordinates).
    for reading in (binary, text):
        assert "refused" not in reading["plotted"], reading["plotted"]
    [drawn] = text["plotted"]["traces"]
    assert (drawn["unit"], drawn["max"]) == ("V", vth), drawn
    [drawn] = binary["plotted"]["traces"]
    assert drawn["unit"] == "dB", drawn
    assert drawn["max"] == pytest.approx(20 * math.log10(1.815172031040211)), drawn


_AC_DECKS = {
    "rc_by_decade": (
        "* rc low-pass\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 1u\n.ac dec 10 1 1meg\n.end\n"
    ),
    "rlc_linear": (
        "* series rlc\nV1 in 0 DC 0 AC 1\nR1 in a 10\nL1 a out 1m\nC1 out 0 1n\n"
        ".ac lin 50 100k 300k\n.end\n"
    ),
}


@pytest.mark.parametrize("raw_format", ["installed", "ascii"])
@pytest.mark.parametrize("deck", sorted(_AC_DECKS))
async def test_every_reader_of_an_ac_run_reads_its_frequency_axis(
    ngspice_state: SessionState,
    work_dir: Path,
    raw_format: str,
    deck: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Whatever imaginary part the installed ngspice writes for an AC plot's
    frequency (ngspice 42 a subnormal number at every point, in binary and in
    ASCII files), it is one no simulator computed as a coordinate, so
    plot_waveform draws the run, and analyze_results, inspect and the Python
    API read its axis as the frequencies swept."""
    _write_raw_as(raw_format, monkeypatch)
    net = _write(work_dir, f"{deck}_{raw_format}.cir", _AC_DECKS[deck])
    receipt = await _run_one(ngspice_state, f"ng-ac-axis-{deck}-{raw_format}", net)
    job_id = receipt["job_id"]
    loaded = await load_raw_result(
        state=ngspice_state, raw_path=None, job_id=job_id, run_index=0, case_id=None
    )
    stored = np.asarray(loaded._raw.get_axis(step=0))
    # What this build wrote: a complex frequency whose imaginary part is no
    # coordinate. A build that writes another will fail here, not further on.
    assert np.iscomplexobj(stored)
    assert result_kinds.imaginary_not_data(np.imag(stored)), np.imag(stored)[:3]
    axis = loaded.axis()
    np.testing.assert_array_equal(axis, np.real(stored))
    assert np.all(np.diff(axis) > 0)

    reply = await handle_plot_waveform(
        PlotWaveformInput.model_validate({"job_id": job_id, "signals": ["v(out)"], "open": False}),
        ngspice_state,
    )
    assert reply.structured_content is not None
    [drawn] = reply.structured_content["traces"]
    assert drawn["signal"] == "v(out)"

    data = await _analyze(
        ngspice_state,
        job_id,
        [
            {"key": "filter", "metric": "bode_filter", "signal": "v(out)"},
            {"key": "at", "metric": "value", "expr": "v(out)", "at": str(float(axis[1]))},
        ],
    )
    assert "failures" not in data, data["failures"]
    [at] = data["results"]["at"]["values"]
    assert at["value"]["actual_x"] == pytest.approx(axis[1])

    inspected = await handle_inspect(
        InspectInput.model_validate(
            {"queries": [{"kind": "results", "view": "signals", "job_id": job_id}]}
        ),
        ngspice_state,
    )
    assert inspected.structured_content is not None
    [signals] = inspected.structured_content["results"]
    assert signals["ok"], signals


async def test_mosfet_dc_sweep_internal_reachable_by_shorthand(
    ngspice_state: SessionState, work_dir: Path
):
    # The headline idiom, end to end: a .dc sweep with .save @m1[gm] makes gm a
    # trace with an axis, reachable by the 'dev.param' shorthand through the
    # value recipe — the gm/ID-style read the tool supports first-class.
    net = _write(
        work_dir,
        "mosdc.cir",
        "* nmos gm vs vgs\n"
        "Vd d 0 1.8\n"
        "Vg g 0 0\n"
        "M1 d g 0 0 NM L=1u W=10u\n"
        ".model NM NMOS (LEVEL=1 VTO=0.5 KP=120u)\n"
        ".save @m1[gm]\n"
        ".dc Vg 0 1.8 0.01\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-mosfet-dc", net)
    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "gm", "metric": "value", "expr": "m1.gm", "at": "1.2"}],
    )
    value = data["results"]["gm"]["values"][0]["value"]
    # Above threshold (VTO=0.5), gm at Vgs=1.2 is strictly positive.
    assert value["value"] > 0, value


async def test_no_phantom_circuit_measurement(ngspice_state: SessionState, work_dir: Path):
    # A deck with NO .meas must not yield a fabricated 'circuit' measurement
    # scraped from ngspice's 'Circuit: <title>' echo line. Locks the fix
    # end-to-end against the real ngspice log format (not a recorded fixture).
    net = _write(
        work_dir,
        "rc.cir",
        "* rc lpf fc=1591 hz\nV1 in 0 AC 1\nR1 in out 1k\nC1 out 0 100n\n.ac dec 50 1 1Meg\n.end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-no-phantom-meas", net)
    summary = await _summary(ngspice_state, receipt["job_id"])
    assert "AC Analysis" in summary["sim_type"]
    measurements = summary.get("measurements") or {}
    assert not any(k.lower() == "circuit" for k in measurements), (
        f"phantom 'circuit' measurement scraped from the title echo: {measurements}"
    )


async def test_transient_runs_and_parses(ngspice_state: SessionState, work_dir: Path):
    net = _write(
        work_dir,
        "step.cir",
        "* rc step\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n.tran 1u 5m\n.end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-transient", net)
    summary = await _summary(ngspice_state, receipt["job_id"])
    assert "Transient" in summary["sim_type"]

    # A 1 V step into a 1k/1uF RC (tau = 1 ms) charges as 1 - exp(-t/tau).
    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [
            {"key": f"at_{at}", "metric": "value", "expr": "v(out)", "at": at}
            for at in ("1m", "3m")
        ],
    )
    for at, tau_count in (("1m", 1), ("3m", 3)):
        value = data["results"][f"at_{at}"]["values"][0]["value"]["value"]
        assert value == pytest.approx(1 - math.exp(-tau_count), rel=1e-2), at


async def test_control_script_deck_produces_readable_raw(
    ngspice_state: SessionState, work_dir: Path
):
    # A `.control` block replaces ngspice's default raw output; without the
    # server's injected `write` this deck (which never writes its own
    # output) would leave nothing for the analysis tools to read even though
    # the run completes cleanly. See inject_ngspice_control_write.
    net = _write(
        work_dir,
        "ctrl_step.cir",
        "* rc step via control script\n"
        "V1 in 0 PULSE(0 1 0 1n 1n 1 2)\n"
        "R1 in out 1k\n"
        "C1 out 0 1u\n"
        ".tran 1u 5m\n"
        ".control\n"
        "run\n"
        ".endc\n"
        ".end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-control-script", net)
    signals = await _signals(ngspice_state, receipt["job_id"])
    assert any(s.lower() == "v(out)" for s in signals)

    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "vout", "metric": "value", "expr": "v(out)", "at": "5m"}],
    )
    # 5 RC of a 1k/1uF step response: nearly fully charged.
    assert data["results"]["vout"]["values"][0]["value"]["value"] > 0.9


async def test_a_gnd_node_is_ground(ngspice_state: SessionState, work_dir: Path):
    # The guide says ngspice converts a node named gnd to node 0 by default
    # (`set no_auto_gnd` turns it off); a skill once said the opposite, that
    # gnd floats unless declared global. A divider referenced only to gnd
    # settles at half the supply only if gnd is ground; a floating gnd leaves
    # the circuit with no DC path to node 0.
    net = _write(
        work_dir,
        "gnddiv.cir",
        "* divider referenced to gnd\nV1 in gnd 10\nR1 in out 1k\nR2 out gnd 1k\n.op\n.end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-gnd-is-ground", net)
    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "vout", "metric": "value", "expr": "v(out)"}],
    )
    assert data["results"]["vout"]["values"][0]["value"]["value"] == pytest.approx(5.0, rel=1e-6)


async def test_dc_sweep_endpoint_value(ngspice_state: SessionState, work_dir: Path):
    # .dc sweep of a 1k/1k divider: at V1=5 the output must be exactly half.
    # Exercises the DC branch of sim-type detection AND a real numeric value
    # read back from the ngspice-dialect raw.
    net = _write(
        work_dir,
        "dcdiv.cir",
        "* dc divider\nV1 in 0 0\nR1 in out 1k\nR2 out 0 1k\n.dc V1 0 5 0.5\n.end\n",
    )
    receipt = await _run_one(ngspice_state, "ng-dc-endpoint", net)
    summary = await _summary(ngspice_state, receipt["job_id"])
    assert "dc" in summary["sim_type"].lower()
    signals = await _signals(ngspice_state, receipt["job_id"])
    assert any(s.lower() == "v(out)" for s in signals)

    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "vout", "metric": "value", "expr": "v(out)", "at": "5"}],
    )
    value = data["results"]["vout"]["values"][0]["value"]
    assert value["actual_x"] == pytest.approx(5.0)
    assert value["value"] == pytest.approx(2.5, rel=1e-6)


async def test_job_status_reports_result_files_that_exist(
    ngspice_state: SessionState, work_dir: Path
):
    # After a run, jobs(status) must report the run's artifacts from what really
    # exists on disk — the dialect-sensitive re-parse path listing-only tests
    # never touch.
    net = _write(
        work_dir, "chk.cir", "* divider\nV1 in 0 10\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n"
    )
    receipt = await _run_one(ngspice_state, "ng-job-status", net)
    status = await handle_jobs(
        JobsInput.model_validate({"action": "status", "job_id": receipt["job_id"]}), ngspice_state
    )
    data = status.structured_content
    assert data is not None
    assert data["job_id"] == receipt["job_id"]
    assert data["status"] == "completed"
    assert data["completeness"]["produced"] == 1

    row = data["runs"]["items"][0]
    assert row["status"] == "produced"

    # The artifacts the run really wrote, reported through the provenance
    # include — the dialect-sensitive re-parse path a listing never touches.
    analysis = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "sum", "metric": "summary"}],
        include={"provenance": True},
    )
    (hashes,) = analysis["source_hashes"]
    assert Path(hashes["raw"]).exists()  # noqa: ASYNC240
    assert Path(hashes["log"]).exists()  # noqa: ASYNC240
    assert hashes["raw_sha256"]


async def test_a_four_in_batch_mode_is_reported_skipped_where_ngspice_says_so(
    ngspice_state: SessionState, work_dir: Path
):
    """ngspice run with a raw output does not evaluate ``.four``. The reply
    reports the ``.four`` as skipped in batch mode exactly when the run's
    diagnostics hold ngspice's notice of it (``fourier_skipped_batch``), and as
    missing otherwise; it asserts nothing about which wording a version
    writes, and no Fourier values are made up."""
    net = _write(
        work_dir,
        "four.cir",
        "* rc four\n"
        "V1 in 0 SIN(0 1 1k)\n"
        "R1 in out 1k\n"
        "C1 out 0 100n\n"
        ".tran 10u 5m\n"
        ".four 1k V(out)\n"
        ".end\n",
    )
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "ng-four-batch-skip",
            "circuits": [{"path": net, "id": "dut"}],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
            "lint": "off",
        },
    )
    assert receipt["completeness"]["produced"] == 1, receipt
    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "sum", "metric": "summary"}],
        include={"provenance": True},
    )
    (value,) = [v["value"] for v in data["results"]["sum"]["values"]]
    assert not value.get("fourier"), value
    (row,) = receipt["runs"]["items"]
    noticed = any(d["code"] == "fourier_skipped_batch" for d in row.get("diagnostics", []))
    # Whatever a version writes, a line it starts with ".fourier" is the
    # notice and must be read as one.
    (hashes,) = data["source_hashes"]
    log = Path(hashes["log"])
    written = "".join(
        p.read_text(errors="replace")
        for p in (log, log.with_suffix(".exe.log"))
        if p.exists()
    )
    if any(line.strip().startswith(".fourier") for line in written.splitlines()):
        assert noticed, (written, row)
    reasons = [
        o["evidence"]["reason"]
        for o in data.get("observations", [])
        if o["code"] == "unmet_request" and o["evidence"].get("request_kind") == "four"
    ]
    assert reasons == ["skipped_in_batch_mode" if noticed else "missing"], (reasons, row)


async def test_tran_meas_in_batch_mode_runs_and_reports_the_skip(
    ngspice_state: SessionState, work_dir: Path
):
    # Verified against real ngspice-42: batch mode (-b with -r rawfile) does
    # NOT evaluate .meas at all ("No .measure possible in batch mode"), but it
    # does run the deck. The lint warns before submission and the run goes
    # ahead; reading the result relays ngspice's own notice of the skip, no
    # 'vfinal' entry is fabricated, and the waveform is there to measure.
    net = _write(
        work_dir,
        "meas.cir",
        "* rc meas\n"
        "V1 in 0 PULSE(0 1 0 1n 1n 1 2)\n"
        "R1 in out 1k\n"
        "C1 out 0 1u\n"
        ".tran 10u 5m\n"
        ".meas tran vfinal FIND v(out) AT=4m\n"
        ".end\n",
    )
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "ng-meas-batch-skip",
            "circuits": [{"path": net, "id": "dut"}],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )
    assert receipt["status"] == "completed"
    assert receipt["completeness"]["produced"] == 1
    assert "failures" not in receipt

    (finding,) = receipt["lint"][0]["findings"]
    assert finding["rule_id"] == "meas-ngspice-batch"
    assert finding["severity"] == "warning"
    assert finding["subject"] == "vfinal"
    assert "reason" not in finding["evidence"]
    assert receipt["hint"].count(f"meas-ngspice-batch: {RULES_BY_ID['meas-ngspice-batch'].remedy}") == 1

    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [
            {"key": "sum", "metric": "summary"},
            {"key": "measured", "metric": "measurements"},
            {"key": "vout", "metric": "signal_stats", "signal": "V(out)"},
        ],
    )
    # ngspice writes "No .measure possible in batch mode" with no severity
    # word, so it is in the summary's diagnostics, not its warnings
    # (log_conditions.said_as), and the .meas is reported skipped for it.
    assert any(
        o["code"] == "unmet_request"
        and o.get("evidence", {}).get("reason") == "skipped_in_batch_mode"
        for o in data.get("observations", [])
    ), data.get("observations")

    measured = data["results"]["measured"]
    assert (
        not measured.get("values")
        and not measured.get("per_run", {}).get("items")
        and any(warning.startswith("No rows:") for warning in measured["warnings"])
    )
    assert [f["code"] for f in data["failures"] if "No .MEAS results" in f["message"]] == [
        "recipe_failed"
    ]
    assert data["results"]["vout"]["values"]


#: 10^8 steps of an RC under a sine: still solving seconds after launch, so a
#: test can stop it, or read its raw, part way through.
_SLOW_RC_DECK = (
    "* slow rc\nV1 in 0 SIN(0 1 1k)\nR1 in out 1k\nC1 out 0 1u\n.tran 10n 1 0 10n\n.end\n"
)


async def test_run_timeout_reports_the_killed_runs_diagnostics_and_progress(
    ngspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A real ngspice run stopped at its run timeout says what it left behind.

    The deck asks for 10^8 steps, so it is still solving when the run timeout
    kills it. The killed process leaves a raw whose ``No. Points`` is still 0
    and a log with no progress in it, so the only record of how far it got is
    the raw's own length, read before cleanup deletes it.

    The timeout counts from once ngspice has written points, read the way a
    status call reads a running case, so there is progress to report however
    slowly ngspice started.
    """

    async def progressing(_runner: ExperimentRunner, execution: Any, _future: Any) -> bool:
        live = await live_run_progress(execution.job)
        return any((item["evidence"]["points"] or 0) > 0 for item in live.values())

    start_when(
        monkeypatch,
        ExperimentRunner,
        "_await_case",
        progressing,
        what="ngspice to write its first points",
    )
    net = _write(
        work_dir,
        "slow.cir",
        _SLOW_RC_DECK,
    )
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "ng-run-timeout",
            "circuits": [{"path": net, "id": "dut"}],
            # timing: the run timeout under test; it starts once there are points, and
            # the deck solves far past it
            "execution": {"wait_s": 90, "simulator": "ngspice", "run_timeout_s": 0.2},
        },
    )

    assert receipt["status"] == "completed_with_failures", receipt
    [failure] = receipt["failures"]
    assert failure["code"] == "run_timeout"
    assert failure["hint"]
    evidence = failure["evidence"]
    assert evidence["run_timeout_s"] == 0.2
    assert evidence["run_timeout_source"] == "request"
    assert evidence["exit_code"] != 0
    assert "Circuit" in evidence["log_excerpt"]

    [progress] = [item for item in receipt["observations"] if item["code"] == "partial_progress"]
    reached = progress["evidence"]
    assert (reached["plot"], reached["axis"]) == ("Transient Analysis", "time")
    assert reached["points"] > 0
    assert 0 < reached["last_axis_value"] < 1
    leftovers = await asyncio.to_thread(lambda: list(work_dir.rglob("*.raw")))
    assert not leftovers, "the killed run's raw was left on disk"


@pytest.mark.parametrize(
    "raw_format",
    _raw_formats(
        "the server keeps no partial raw of a stopped run whose raw file is ASCII: the "
        "run_timeout failure carries no partial_raw"
    ),
)
async def test_a_kept_partial_raw_is_read_to_where_the_run_was_stopped(
    ngspice_state: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch, raw_format: str
):
    """With keep_partial_raw, a real ngspice run killed at its run timeout
    keeps its raw, cut to its whole points, and analyze_results and inspect
    read it, each saying that its values end where the run was stopped."""
    _write_raw_as(raw_format, monkeypatch)

    async def progressing(_runner: ExperimentRunner, execution: Any, _future: Any) -> bool:
        live = await live_run_progress(execution.job)
        return any((item["evidence"]["points"] or 0) > 0 for item in live.values())

    start_when(
        monkeypatch,
        ExperimentRunner,
        "_await_case",
        progressing,
        what="ngspice to write its first points",
    )
    net = _write(work_dir, "slow.cir", _SLOW_RC_DECK)
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "ng-keep-partial",
            "circuits": [{"path": net, "id": "dut"}],
            # timing: the run timeout under test; it starts once there are points, and
            # the deck solves far past it
            "execution": {
                "wait_s": 90,
                "simulator": "ngspice",
                "run_timeout_s": 0.2,
                "keep_partial_raw": True,
            },
        },
    )

    [failure] = receipt["failures"]
    assert failure["code"] == "run_timeout"
    assert "partial_raw" in failure["evidence"], receipt
    held = failure["evidence"]["partial_raw"]
    [row] = receipt["runs"]["items"]
    assert row["status"] == "failed"
    assert row["raw"]
    [progress] = [item for item in receipt["observations"] if item["code"] == "partial_progress"]
    assert progress["evidence"]["raw_kept"] is True
    # ngspice's count stays 0 until a plot ends: every whole point is kept.
    assert held["points"] == progress["evidence"]["points"] > 0
    last = held["last_axis_value"]

    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [{"key": "vout", "metric": "value", "expr": "v(out)", "at": repr(last)}],
    )
    assert data["coverage"]["runs_analyzed"] == 1
    value = data["results"]["vout"]["values"][0]["value"]
    assert value["actual_x"] == pytest.approx(last)
    assert math.isfinite(value["value"])
    [partial] = [item for item in data["observations"] if item["code"] == "partial_raw"]
    assert partial["evidence"]["points"] == held["points"]

    reply = await handle_inspect(
        InspectInput.model_validate(
            {"queries": [{"kind": "results", "view": "signals", "job_id": receipt["job_id"]}]}
        ),
        ngspice_state,
    )
    assert reply.structured_content is not None
    [result] = reply.structured_content["results"]
    assert result["ok"], result
    assert "v(out)" in {signal["name"] for signal in result["data"]["signals"]}
    assert [item["code"] for item in result["data"]["observations"]] == ["partial_raw"]

    loaded = await load_raw_result(
        state=ngspice_state, raw_path=None, job_id=receipt["job_id"], run_index=0, case_id=None
    )
    assert len(loaded.axis()) == held["points"]
    assert [item["code"] for item in loaded.observations] == ["partial_raw"]


async def test_an_unbounded_case_reports_progress_while_it_runs(
    ngspice_state: SessionState, work_dir: Path
):
    """No run timeout is set, so the case runs on; every look says how far it got.

    The progress comes from the raw ngspice is writing at that moment, read
    both at the end of the submission's dwell and by a later status call.
    """
    from ltspice_mcp.tools.experiments import RunExperimentsInput, handle_run_experiments

    net = _write(
        work_dir,
        "slow.cir",
        _SLOW_RC_DECK,
    )
    submitted = await handle_run_experiments(
        RunExperimentsInput.model_validate(
            {
                "request_id": "ng-live-progress",
                "circuits": [{"path": net, "id": "dut"}],
                "execution": {
                    # timing: the receipt must come back while the case still runs
                    "wait_s": 2,
                    "simulator": "ngspice",
                },
            }
        ),
        ngspice_state,
    )
    first = submitted.structured_content
    assert first is not None
    assert first["outcome"] == "in_progress", first
    assert [item for item in first["observations"] if item["code"] == "run_progress"]

    async def live_progress() -> dict[str, Any] | None:
        status = await handle_jobs(
            JobsInput.model_validate({"action": "status", "job_id": first["job_id"]}),
            ngspice_state,
        )
        data = status.structured_content
        assert data is not None
        [live] = [item for item in data["observations"] if item["code"] == "run_progress"]
        return live["evidence"] if (live["evidence"]["points"] or 0) > 0 else None

    # ngspice writes its first points on its own schedule: wait for them.
    reached = await await_until(live_progress, what="ngspice to write its first points")
    assert (reached["plot"], reached["axis"]) == ("Transient Analysis", "time")
    assert reached["points"] > 0
    assert 0 < reached["last_axis_value"] < 1
    assert reached["running_s"] > 0

    await handle_jobs(
        JobsInput.model_validate(
            {
                "action": "cancel",
                "job_id": first["job_id"],
                "control_token": first["control_token"],
            }
        ),
        ngspice_state,
    )
    waited = await handle_jobs(
        JobsInput.model_validate({"action": "wait", "job_id": first["job_id"], "wait_s": 60}),
        ngspice_state,
    )
    final = waited.structured_content
    assert final is not None
    assert final["status"] == "cancelled", final
    codes = [item["code"] for item in final["observations"]]
    assert "run_progress" not in codes
    [stopped] = [item for item in final["observations"] if item["code"] == "partial_progress"]
    assert stopped["evidence"]["points"] >= reached["points"]


async def test_samples_are_compared_by_what_ngspice_computed(
    ngspice_state: SessionState, work_dir: Path
):
    """A random tolerance on R2 moves V(out), so each sample of a deck that
    saves it computes its own numbers and the receipt reports nothing. Saving
    only V(in), which R2 cannot move, makes every sample compute the same
    numbers, and the receipt says the draws changed nothing it saved."""
    body = "* divider\nV1 in 0 1\nR1 in out 1k\nR2 out 0 1k\n{save}.op\n.end\n"
    variations = [
        {
            "kind": "random",
            "runs": 3,
            "seed": 4,
            "rules": [{"rule": "component", "target": "R2", "tolerance": 0.1}],
        }
    ]

    async def observations(name: str, save: str) -> list[dict]:
        netlist = _write(work_dir, f"{name}.cir", body.format(save=save))
        receipt = await terminal_experiment(
            ngspice_state,
            {
                "request_id": name,
                "circuits": [{"path": netlist, "id": "dut"}],
                "variations": variations,
                "execution": {"wait_s": 90, "simulator": "ngspice"},
            },
        )
        assert receipt["status"] == "completed", receipt
        return receipt.get("observations", [])

    differing = await observations("saves-out", "")
    unmoved = await observations("saves-in", ".save v(in)\n")

    assert not any(o["code"] in {"identical_samples", "samples_not_compared"} for o in differing)
    (observation,) = [o for o in unmoved if o["code"] == "identical_samples"]
    assert observation["evidence"]["groups"] == [{"circuit": "dut", "samples": 3}]


async def test_samples_are_compared_one_assign_point_at_a_time(
    ngspice_state: SessionState, work_dir: Path
):
    """At vin = 0 no resistor draw moves the divider's output, so the three
    samples there compute the same numbers, while at vin = 1 they differ. The
    receipt names that point and does not say the draws changed nothing."""
    netlist = _write(
        work_dir,
        "corners.cir",
        "* divider\nV1 in 0 {vin}\n.param vin=1\nR1 in out 1k\nR2 out 0 1k\n.op\n.end\n",
    )
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "corners",
            "circuits": [{"path": netlist, "id": "dut"}],
            "variations": [
                {"kind": "assign", "assign": {"vin": ["0", "1"]}},
                {
                    "kind": "random",
                    "runs": 3,
                    "seed": 4,
                    "rules": [{"rule": "component", "target": "R2", "tolerance": 0.1}],
                },
            ],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )
    assert receipt["status"] == "completed", receipt

    (observation,) = [o for o in receipt["observations"] if o["code"] == "identical_samples"]
    assert not observation["detail"].startswith("All samples")
    (group,) = observation["evidence"]["groups"]
    assert group == {"circuit": "dut", "assigned": {"vin": "0"}, "samples": 3}


async def test_samples_with_a_few_distinct_results_are_not_reported(
    ngspice_state: SessionState, work_dir: Path
):
    """A comparator saves 1 where R2 lifts the divider above 0.5 V and 0 where
    it does not, so eight samples save two distinct results: the draws did
    change what was saved, and the receipt reports nothing."""
    netlist = _write(
        work_dir,
        "comparator.cir",
        "* comparator\nV1 in 0 1\nR1 in b 1k\nR2 b 0 1k\n"
        "B1 out 0 V = V(b) > 0.5 ? 1 : 0\nR3 out 0 1k\n.save v(out)\n.op\n.end\n",
    )
    receipt = await terminal_experiment(
        ngspice_state,
        {
            "request_id": "comparator",
            "circuits": [{"path": netlist, "id": "dut"}],
            "variations": [
                {
                    "kind": "random",
                    "runs": 8,
                    "seed": 3,
                    "rules": [{"rule": "component", "target": "R2", "tolerance": 0.1}],
                }
            ],
            "execution": {"wait_s": 90, "simulator": "ngspice"},
        },
    )
    assert receipt["status"] == "completed", receipt

    draws = [run["assignments"]["random:component:R2"] for run in receipt["runs"]["items"]]
    assert min(draws) < 1000 < max(draws), draws
    assert not any(o["code"] == "identical_samples" for o in receipt.get("observations", []))


async def test_simulator_draws_give_each_sample_ngspice_draws_of_its_own(
    ngspice_state: SessionState, work_dir: Path
):
    """R1 is agauss(1k, 100, 1), which ngspice draws, and the entry draws
    nothing itself. With simulator_draws each sample runs with its own seed:
    three samples compute three voltages, both corners of one sample draw the
    same R1 (the voltage doubles with the current), and sample 1 replayed
    alone computes sample 1's voltage again."""
    netlist = _write(
        work_dir,
        "drawn.cir",
        "* drawn\n.param rv=agauss(1k, 100, 1)\n.param i=1m\nI1 0 n1 {i}\nR1 n1 0 {rv}\n"
        ".op\n.end\n",
    )

    async def voltages(name: str, corners: list[str], **sampled: int) -> dict:
        receipt = await terminal_experiment(
            ngspice_state,
            {
                "request_id": name,
                "circuits": [{"path": netlist, "id": "dut"}],
                "variations": [
                    {"kind": "assign", "assign": {"i": corners}},
                    {"kind": "random", "seed": 5, "simulator_draws": True, **sampled},
                ],
                "execution": {"wait_s": 90, "simulator": "ngspice"},
            },
        )
        assert receipt["status"] == "completed", receipt
        assert not any(o["code"] == "identical_samples" for o in receipt.get("observations", []))
        data = await _analyze(
            ngspice_state,
            receipt["job_id"],
            [{"key": "v", "metric": "value", "expr": "v(n1)"}],
            include={"per_run": True},
        )
        page = data["results"]["v"]["per_run"]
        assert page["returned"] == page["total"], page
        return {
            (item["assignments"]["i"], item["assignments"]["_random_run"]): (
                item["value"]["value"],
                item["assignments"]["_random_simulator_seed"],
            )
            for item in page["items"]
        }

    every = await voltages("drawn-every", ["1m", "2m"], runs=3)
    alone = await voltages("drawn-alone", ["1m"], runs=1, sample_start=1)

    # 1 mA through R1 drawn around 1k with sigma 100.
    at_1m = [every["1m", sample][0] for sample in range(3)]
    assert len(set(at_1m)) == 3, at_1m
    assert all(0.5 < value < 1.5 for value in at_1m), at_1m
    for sample in range(3):
        assert every["2m", sample][0] == pytest.approx(2 * every["1m", sample][0], rel=1e-9)
        assert every["2m", sample][1] == every["1m", sample][1]
    assert alone == {("1m", 1): every["1m", 1]}


#: A 1.8 V regulator whose load steps from 1 mA to 100 mA in 1 us at 100 us.
#: VSENSE carries the load current, as ngspice saves no current-source current.
_LDO_LOAD_STEP = """* LDO 3.3 V in, 1.8 V out, 2.2 uF output, 22 pF feed-forward, load step
.param COUT=2.2u RESR=10m
.param R1=100k R2=100k CFF=22p
VIN in 0 DC 3.3 AC 0
VREF ref 0 DC 0.9
EEA ea 0 ref fbi 100
REA ea eaf 1k
CEA eaf 0 159.15p
BG gx 0 V = max(0, min(V(in), V(in) - 1.25 - V(eaf)))
RO gx gate 1k
CG gate 0 79.6p
MP out gate in in PPASS W=20000u L=10u
.model PPASS PMOS LEVEL=1 VTO=-0.7 KP=100u LAMBDA=0.05
R1 out fb {R1}
CFF out fb {CFF}
R2 fb 0 {R2}
VINJ fbi fb DC 0
COUT out esr {COUT}
RESR esr 0 {RESR}
VSENSE out ld DC 0
ILOAD ld 0 PULSE(1m 100m 100u 1u 1u 1 2)
.tran 10n 300u 0 10n
.end
"""


async def test_a_load_step_is_read_from_the_level_before_it(
    ngspice_state: SessionState, work_dir: Path
):
    """The regulator's output, read through the load current: the values were
    read off ngspice's raw record independently of the server. The output
    rests 17.35 mV low after the step, more than the band around its level
    before, so it does not recover to that level."""
    net = _write(work_dir, "ldo_load_step.cir", _LDO_LOAD_STEP)
    receipt = await _run_one(ngspice_state, "ng-ldo-load-step", net)
    disturbance = {
        "metric": "transient_response",
        "signal": "V(out)",
        "mode": "disturbance",
        "input": "I(VSENSE)",
    }
    step = {"metric": "transient_response", "signal": "V(out)", "mode": "step"}
    data = await _analyze(
        ngspice_state,
        receipt["job_id"],
        [
            {"key": "dip", **disturbance},
            {"key": "from_50u", **disturbance, "window": {"start": "50u"}},
            {"key": "short", **disturbance, "window": {"end": "101u"}},
            {"key": "of_final", **disturbance, "band_pct": 1, "band_of": "final_value"},
            {"key": "step", **step, "input": "I(VSENSE)", "window": {"start": "50u"}},
        ],
        include={"fields": ["value"]},
    )
    assert "failures" not in data, data["failures"]
    rows = {key: entry["values"][0]["value"] for key, entry in data["results"].items()}
    for key in ("dip", "from_50u"):
        row = rows[key]
        assert row["event_time"] == pytest.approx(100.0e-6, abs=0.02e-6)
        assert row["level_before"] == pytest.approx(1.80906, abs=1e-5)
        assert row["final_value"] == pytest.approx(1.79171, abs=1e-5)
        assert row["deviation"] == pytest.approx(17.35e-3, abs=0.01e-3)
        assert row["undershoot"] == row["deviation"]
        assert row["band"] == pytest.approx(0.347e-3, abs=0.001e-3)
        assert row["settling_time"] == pytest.approx(7.9e-6, abs=0.1e-6)
        assert row["recovery_time"] is None
        assert "not_in_band_at_end" in row["quality"]
    # Cut 1 us after the step: the dip in the window is 11.66 mV below the
    # level before, and the output enters the band too near the end of the
    # window for its final level to support a settling time.
    short = rows["short"]
    assert short["deviation"] == pytest.approx(11.66e-3, abs=0.01e-3)
    assert short["settling_time"] is None
    assert "settling_dwell_near_window_end" in short["quality"]
    of_final = rows["of_final"]
    assert of_final["band"] == pytest.approx(17.92e-3, abs=0.01e-3)
    assert of_final["settling_time"] is None and of_final["recovery_time"] is None
    assert "deviation_inside_band" in of_final["quality"]
    assert rows["step"]["event_from"] == "input"
    assert rows["step"]["settling_time"] == pytest.approx(7.89e-6, abs=0.05e-6)
