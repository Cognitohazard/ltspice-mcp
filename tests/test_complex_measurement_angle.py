"""A complex ``.meas`` result carries its angle on every route that gives it.

LTspice prints an AC ``.meas`` of a phasor as a magnitude and an angle, or as
real and imaginary parts, and every reply gave the magnitude alone, which reads
as a real result (``FIND db(V(out))`` as 7.46 where the gain is -3.01 dB). The
value stays the magnitude; ``angle_deg`` beside it says it is one. The logs are
LTspice 26's and XVII's recordings. No recording holds a stepped table with a
complex result, so the stepped cases put the cell LTspice printed in
``log/meas_ac`` into a recorded table.
"""

from __future__ import annotations

import ast
import asyncio
import cmath
import math
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.log_parser import parse_measurements
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._source_scan import modules, scopes
from tests.conftest import (
    LIVENESS_S,
    FakeSim,
    SyncApi,
    dispatched,
    replaying_simulator,
)
from tests.ltspice_recorder import INPUTS

_PHASOR = "(-3.01029995413dB,-44.9999999835°)"


def _staged(build: str, case: str, directory: Path) -> Path:
    log = directory / f"{Path(case).name}.log"
    shutil.copyfile(rec.recorded(build, f"{case}.log"), log)
    return log


def _stepped(directory: Path) -> Path:
    """The recorded table of ``find_v`` over two steps, its second cell the
    phasor of ``log/meas_ac``."""
    log = _staged("ltspice26", "log/meas_grid_ac_step_find", directory)
    text = log.read_bytes().decode("utf-8")
    cell = "     2\t(-0.000434272768124dB,0°)\t10"
    assert text.count(cell) == 1
    log.write_bytes(text.replace(cell, f"     2\t{_PHASOR}\t10").encode())
    return log


async def _recipe(
    state: SessionState, log: Path, metric: str = "measurements", **extra: Any
) -> dict[str, Any]:
    include = extra.pop("include", None)
    call = {"include": include} if include else {}
    if "all_steps" in extra:
        call["all_steps"] = extra.pop("all_steps")
    reply = await dispatched(
        state,
        "analyze_results",
        sources=[{"path": str(log)}],
        recipes=[{"key": "m", "metric": metric, **extra}],
        **call,
    )
    assert "failures" not in reply, reply["failures"]
    return reply["results"]["m"]


# name -> (value, angle or None), read off the line each build printed. The
# values are the ones the server gave before: 10^(dB/20), or the length of the
# printed pair.
_PRINTED = {
    ("ltspice26", "log/meas_ac"): {"g1k": (10 ** (-3.01029995413 / 20), -44.9999999835)},
    ("ltspice17", "log/meas_ac"): {"g1k": (0.707106777656652, -45.0)},
    ("ltspice26", "log/meas_db"): {
        "g_db": (10 ** (17.4507460922 / 20), -113.810486667),
        "g_db_mag": (-(10 ** (9.57219543968 / 20)), None),
        "g_mag": (10 ** (-3.01029995413 / 20), None),
    },
    ("ltspice17", "log/meas_db"): {
        "g_db": (7.456499618934532, -113.81),
        "g_db_mag": (-3.0103015346197597, None),
    },
    ("ltspice26", "log/meas_cplxfmt_polar"): {
        "g": (0.707106781391, -44.9999999835),
        "g_neg": (-0.707106781391, None),
    },
    ("ltspice17", "log/meas_cplxfmt_polar"): {"g": (0.707107, -45.0), "g_neg": (-0.707107, None)},
    ("ltspice26", "log/meas_cplxfmt_cartesian"): {
        "g": (
            math.hypot(0.500000000289, 0.5),
            math.degrees(math.atan2(-0.5, 0.500000000289)),
        ),
        "g_neg": (-0.707106781391, None),
    },
    ("ltspice17", "log/meas_cplxfmt_cartesian"): {
        "g": (math.hypot(0.5, 0.5), -45.0),
        "g_neg": (-0.707107, None),
    },
}


@pytest.mark.parametrize(("build", "case"), _PRINTED)
async def test_each_printed_form_gives_the_magnitude_and_its_angle_on_every_route(
    state_no_sim: SessionState, work_dir: Path, build: str, case: str
):
    log = _staged(build, case, work_dir)
    row = (await _recipe(state_no_sim, log))["values"][0]["value"]
    summary = (await _recipe(state_no_sim, log, "summary", include={"fields": ["value"]}))[
        "values"
    ][0]["value"]["measurements"]
    query = {"kind": "results", "path": str(log), "view": "measurements"}
    (viewed,) = (await dispatched(state_no_sim, "inspect", queries=[query]))["results"]
    rows = {item["measurement"]: item for item in viewed["data"]["measurements"]}
    decoded = parse_measurements(log)["measurements"]
    for name, (value, angle) in _PRINTED[(build, case)].items():
        assert row["measured"][name] == pytest.approx(value, rel=1e-12), name
        assert rows[name]["value"] == pytest.approx(value, rel=1e-12), name
        near = None if angle is None else pytest.approx(angle, abs=1e-9)
        listed = None if angle is None else [near]
        assert row.get("angle_deg", {}).get(name) == near, name
        assert summary[name].get("angle_deg") == listed, name
        assert rows[name].get("angle_deg") == near, name
        assert decoded[name].get("angle_deg") == listed, name


@pytest.mark.parametrize("build", rec.BUILDS)
def test_the_python_api_gives_the_angle(state_no_sim: SessionState, work_dir: Path, build: str):
    log = _staged(build, "log/meas_db", work_dir)
    entries = SyncApi(state_no_sim).measurements(log)["measurements"]
    assert entries["g_db"]["angle_deg"] == [
        pytest.approx(_PRINTED[(build, "log/meas_db")]["g_db"][1])
    ]
    assert not [name for name in entries if name != "g_db" and "angle_deg" in entries[name]]


async def test_a_stepped_table_gives_one_angle_per_step_and_null_where_real(
    state_no_sim: SessionState, work_dir: Path
):
    log = _stepped(work_dir)
    angles = [None, pytest.approx(-44.9999999835)]
    whole = await _recipe(state_no_sim, log)
    stats = whole["values"][0]["value"]["stats"]
    assert stats["find_v"]["angle_deg"] == angles
    assert "angle_deg" not in stats["find_sz"]
    summary = await _recipe(state_no_sim, log, "summary", include={"fields": ["value"]})
    entry = summary["values"][0]["value"]["measurements"]["find_v"]
    assert entry["angle_deg"] == angles
    assert entry["values"] == pytest.approx([0.99995, 0.7071067814], rel=1e-7)
    query = {"kind": "results", "path": str(log), "view": "measurements"}
    (viewed,) = (await dispatched(state_no_sim, "inspect", queries=[query]))["results"]
    of = [r for r in viewed["data"]["measurements"] if r["measurement"] == "find_v"]
    assert [r.get("angle_deg") for r in of] == angles
    # One step at a time, only the complex step has an angle.
    each = (await _recipe(state_no_sim, log, all_steps=True))["values"]
    assert [r["value"].get("angle_deg") for r in each] == [None, {"find_v": angles[1]}]


async def test_a_spec_and_a_reduction_say_the_angle_of_what_they_read(
    state_no_sim: SessionState, work_dir: Path
):
    """The limits meet the magnitude, as before: 7.46 fails a max of 0 where
    the gain in dB, -3.01, would have passed."""
    log = _staged("ltspice26", "log/meas_db", work_dir)
    angle = pytest.approx(-113.810486667)
    entry = await _recipe(
        state_no_sim,
        log,
        field="g_db",
        spec={"max": 0},
        reduce=["min", "mean"],
        include={"outliers": True},
    )
    spec = entry["spec"]
    assert (spec["verdict"], spec["angle_deg"]) == ("fail", [angle])
    failed = spec["fail_cases"]["items"][0]
    assert (failed["value"], failed["angle_deg"]) == (pytest.approx(7.4565391874), [angle])
    assert spec["outliers"][0]["angle_deg"] == [angle]
    least, mean = entry["reduced"]
    assert (least["stat"], least["angle_deg"]) == ("min", [angle])
    assert "angle_deg" not in mean
    assert [w for w in entry["warnings"] if "complex results for g_db" in w]

    real = await _recipe(state_no_sim, log, field="g_db_mag", spec={"max": 0}, reduce=["min"])
    assert real["spec"]["verdict"] == "pass"
    assert "angle_deg" not in real["spec"] and "angle_deg" not in real["reduced"][0]
    assert not [w for w in real.get("warnings", []) if "complex" in w]


async def test_a_spec_over_steps_places_each_angle_at_its_step(
    state_no_sim: SessionState, work_dir: Path
):
    log = _stepped(work_dir)
    entry = await _recipe(state_no_sim, log, all_steps=True, field="find_v", spec={"min": 0.9})
    assert entry["spec"]["angle_deg"] == [None, pytest.approx(-44.9999999835)]
    (failed,) = entry["spec"]["fail_cases"]["items"]
    assert (failed["step_index"], failed["angle_deg"]) == (1, [pytest.approx(-44.9999999835)])


def _as_version_2_stored_it(value: Any) -> Any:
    """``value`` without the angles, which that version did not store."""
    if isinstance(value, dict):
        return {k: _as_version_2_stored_it(v) for k, v in value.items() if k != "angle_deg"}
    if isinstance(value, list):
        return [_as_version_2_stored_it(item) for item in value]
    return value


async def test_an_analysis_stored_without_angles_is_refused_and_computed_again(
    unpaired_state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """An attached analysis stored at version 2 holds a complex result with no
    ``angle_deg``, which now says that a result is real. A session that opens
    its job says that an earlier release stored it, on every route, and
    ``analyze_results`` over the job with the same recipes gives the angle."""
    state = unpaired_state_with_sim
    raw = rec.stage_run("ltspice26", "raw/ac", work_dir / "recorded")
    replaying_simulator(monkeypatch, raw, raw.with_suffix(".log"))
    deck = work_dir / "ac.cir"
    shutil.copyfile(INPUTS / "raw/ac.cir", deck)
    recipes = [
        {
            "key": "m",
            "metric": "measurements",
            "field": "gain1k",
            "spec": {"max": 0.5},
            "reduce": ["min"],
        }
    ]
    run = {
        "request_id": "stored-without-angles",
        "circuits": [{"path": str(deck), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
        "lint": "off",
        "analyze": {"recipes": recipes, "include": {"per_run": True}},
    }
    receipt = await dispatched(state, "run_experiments", **run)
    assert receipt["status"] == "completed", receipt
    job_id = receipt["job_id"]
    job = state.job_registry.get_or_load(job_id)
    assert job is not None and job.analysis is not None
    job.analysis.result = {**_as_version_2_stored_it(job.analysis.result), "answer_version": 2}
    await state.settled()
    await asyncio.to_thread(experiment_store.save_job, job)

    later = SessionState.create(state.config, available={"fake": FakeSim})
    api = SyncApi(later)
    replies = {
        "status": await dispatched(later, "jobs", action="status", job_id=job_id),
        "wait": await dispatched(later, "jobs", action="wait", job_id=job_id, wait_s=LIVENESS_S),
        "receipt": await dispatched(later, "run_experiments", **run),
        "python": await asyncio.to_thread(lambda: api.jobs(action="status", job_id=job_id)),
    }
    for route, reply in replies.items():
        analysis = reply["analysis"]
        assert "result" not in analysis or not analysis["result"], route
        assert "was stored by an earlier release" in analysis["error"], route
        assert "Run analyze_results over the job with the same recipes" in analysis["error"], route

    again = await dispatched(
        later,
        "analyze_results",
        sources=[{"job_id": job_id}],
        recipes=recipes,
        include={"per_run": True},
    )
    entry = again["results"]["m"]
    angle = pytest.approx(-44.9999999835)
    (row,) = entry["per_run"]["items"]
    assert row["value"]["measured"]["gain1k"] == pytest.approx(10 ** (-3.01029995413 / 20))
    assert row["value"]["angle_deg"] == {"gain1k": angle}
    assert entry["spec"]["angle_deg"] == [angle]
    assert entry["spec"]["fail_cases"]["items"][0]["angle_deg"] == [angle]
    assert entry["reduced"][0]["angle_deg"] == [angle]


# A result line of a run with no .step, printed as dB and angle.
_LINE = re.compile(
    r"^(?P<name>[^\s:=]+)(?::[^\r\n]*)?=\((?P<db>[-+.\deE]+)dB,(?P<angle>[-+.\deE]+)°\)", re.M
)


@pytest.mark.parametrize("build", rec.BUILDS)
def test_every_recorded_phasor_keeps_its_value_and_only_a_complex_one_has_an_angle(
    build: str,
):
    """Every log of a build is read, and each result it printed as dB and
    angle compared with the text: at 0 or 180 degrees the signed number and no
    angle, at any other the magnitude and the printed angle."""
    seen = {"real": 0, "complex": 0}
    for log in sorted((rec.FIXTURES / build).rglob("*.log")):
        text = read_spice_text(log)
        printed = list(_LINE.finditer(text))
        if not printed:
            continue
        entries = {
            name.lower(): entry for name, entry in parse_measurements(log)["measurements"].items()
        }
        for line in printed:
            entry = entries[line["name"].lower()]
            magnitude, angle = 10 ** (float(line["db"]) / 20), float(line["angle"])
            where = (log.name, line[0])
            (value,) = entry["values"]
            if angle % 180 == 0:
                seen["real"] += 1
                sign = 1 if angle % 360 == 0 else -1
                assert value == pytest.approx(sign * magnitude, rel=1e-12), where
                assert "angle_deg" not in entry, where
            else:
                seen["complex"] += 1
                assert value == pytest.approx(magnitude, rel=1e-12), where
                (given,) = entry.get("angle_deg") or [None]
                assert given is not None, where
                turned = cmath.rect(1, math.radians(given - angle))
                assert turned == pytest.approx(1, abs=1e-9), where
    assert seen["real"] > 10 and seen["complex"] > 5, seen


def test_one_function_tells_a_complex_result_from_a_real_one():
    """A second reading of the printed pair could give the value one rule and
    the angle another."""
    users = {
        module
        for module, tree in modules().items()
        for node in ast.walk(tree)
        if (isinstance(node, ast.Name) and node.id == "_complex_measurement")
        or (isinstance(node, ast.Attribute) and node.attr == "_complex_measurement")
        or (isinstance(node, ast.alias) and node.name == "_complex_measurement")
    }
    assert users == {"lib/log_parser.py"}
    writers = {
        (module, scope)
        for module, tree in modules().items()
        for scope, nodes in scopes(tree)
        for node in nodes
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.slice, ast.Constant)
            and node.slice.value == "angle_deg"
        )
        or (
            isinstance(node, ast.Call)
            and any(keyword.arg == "angle_deg" for keyword in node.keywords)
        )
        or (
            isinstance(node, ast.Dict)
            and scope != "<module>"
            and any(
                isinstance(key, ast.Constant) and key.value == "angle_deg" for key in node.keys
            )
        )
    }
    # The parser gives the angle; every other place passes on the one its
    # entry holds, into the row of its own reply.
    assert writers == {
        ("lib/log_parser.py", "parse_measurements"),
        ("lib/metrics.py", "measurements_at_step"),
        ("lib/metrics.py", "measurement_rows"),
        ("tools/analyze.py", "_measurements_compact"),
        ("tools/analyze.py", "_angles_read"),
        ("tools/inspect_tools.py", "_LogRows.__getitem__"),
    }
