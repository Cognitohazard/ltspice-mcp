"""A fact every run row of a job holds with one value is stated once per reply.

A reply about a job that is presented (the tool call, or the Python API with
``raw_page=True``) states a run-row field whose value is the same on every row
of the job's whole table once, under ``runs.every_row``, and leaves it out of
each row it sends; ``runs_not_shown`` does not count a kind ``runs.every_row``
states. It holds on every delivery: a run receipt, its replay, a wait, a
status. The Python API's automatic mode, ``jobs(action="runs")`` and the page
call send whole rows. A receipt's lint entry states ``at.file`` once, as its
``file``, when every finding of the entry has the same one; the attached
analysis sends an observation equal to one of the receipt's by
``in_receipt``, and its stored copy keeps it whole.

The finished job is the LTspice XVII recording ``log/meas_grid_tran_failed``
(13 ``.meas``, each printed ``FAIL'ed``) beside the raw of
``raw/tran_uncompressed``, replayed for every case by the recorded-run
stand-in (``replaying_simulator``).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import presenter
from ltspice_mcp.lib.continuation import PAGE_CALL
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.lib.presenter import Answer, present_many
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    make_experiment_job,
    needs_controlled_startup,
    read_page_entry,
    recorded_fixture_simulator,
    replaying_simulator,
    rows_as_stated,
)
from tests.test_job_facts_said_once import _meas_grid_deck, _replay_meas_grid
from tests.test_resume_surface import _DECK, _LIVE, _submit
from tests.test_resume_surface import _state as _resume_state


@pytest.fixture
def config(config: ServerConfig) -> ServerConfig:
    """The recorded log is replayed beside the raw of another recording, so
    the pairing check (``tests/test_log_pairing.py``) is off here."""
    return dataclasses.replace(config, check_log_pairing=False)


#: The 13 ``.meas`` of ``inputs/log/meas_grid_tran_failed.cir``, each printed
#: ``FAIL'ed`` by the LTspice XVII recording, in the deck's order.
_FAILED = [
    "max_f",
    "min_f",
    "pp_f",
    "avg_f",
    "rms_f",
    "integ_f",
    "find_at_f",
    "find_when_f",
    "when_f",
    "deriv_at_f",
    "deriv_when_f",
    "trig_targ_f",
    "param_f",
]

#: What every row of the recorded job holds, read from the recording: its
#: build's banner, the one diagnostic of the 13 failures, and the names.
_EVERY_ROW = {
    "simulator_version": "Linear Technology Corporation LTspice XVII",
    "diagnostics": [
        {
            "code": "measurement_failed",
            "count": 13,
            "first_text": 'Measurement "max_f" FAIL\'ed',
            "channel": "log",
        }
    ],
    "diagnostics_coverage": "producer_unknown",
    "failed_measurements": _FAILED,
}

_MEASUREMENTS = {"recipes": [{"key": "m", "metric": "measurements"}]}
_EVERY_RUN = "meas_failed_in_every_run"


def _cases(count: int) -> list[dict[str, Any]]:
    return [{"kind": "assign", "assign": {"R1": [f"{k}k" for k in range(1, count + 1)]}}]


async def _run(
    state: SessionState, decks: list[Path], request_id: str, count: int = 12, **extra: Any
) -> dict[str, Any]:
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id=request_id,
        circuits=[{"path": str(deck), "id": deck.stem} for deck in decks],
        variations=_cases(count),
        execution={"wait_s": LIVENESS_S},
        lint="off",
        **extra,
    )
    assert receipt["status"] == "completed", receipt
    return receipt


def _observation(data: dict[str, Any], code: str) -> dict[str, Any]:
    (found,) = [item for item in data.get("observations", []) if item["code"] == code]
    return found


@pytest.fixture
def recorded(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    _replay_meas_grid(monkeypatch, work_dir)
    return _meas_grid_deck(work_dir)


# ---------------------------------------------------------------------------
# Run rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [600, None])
async def test_every_delivery_states_the_facts_every_row_holds_once(
    state_with_sim: SessionState, recorded: Path, budget: int | None
):
    """The run receipt, two waits, a status and a replay each state the four
    facts once and leave them out of every row they send; a row read as the
    reply states it is the row ``jobs(action="runs")`` sends whole."""
    extra = {} if budget is None else {"budget": budget}
    receipt = await _run(state_with_sim, [recorded], f"every-row-{budget}", **extra)
    job_id = receipt["job_id"]
    deliveries = [receipt]
    for _ in range(2):
        deliveries.append(
            await dispatched(
                state_with_sim, "jobs", action="wait", job_id=job_id, wait_s=0, **extra
            )
        )
    deliveries.append(
        await dispatched(state_with_sim, "jobs", action="status", job_id=job_id, **extra)
    )
    deliveries.append(await _run(state_with_sim, [recorded], f"every-row-{budget}", **extra))
    page = await dispatched(state_with_sim, "jobs", action="runs", job_id=job_id)
    whole_rows = page["runs"]["items"]
    assert len(whole_rows) == 12
    for data in deliveries:
        assert data["runs"]["every_row"] == _EVERY_ROW
        for row in data["runs"]["items"]:
            assert not set(_EVERY_ROW) & set(row), row
        assert rows_as_stated(data) == whole_rows[: len(data["runs"]["items"])]
        # Every kind the rows left out carry is stated, so nothing is counted.
        assert "runs_not_shown" not in data
    if budget is not None:
        for data in deliveries:
            entry = data["cut"]["/runs/items"]
            assert (entry["total"], entry["returned"]) == (12, 1) and entry["next"]


async def test_the_ltspice_26_recording_states_its_facts_once(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """The same deck as LTspice 26 ran it (``log/meas_grid_tran_failed``): a
    wait with no target states the build, the diagnostics, their coverage and
    the failed names once, each the value every whole row holds."""
    log = work_dir / "recorded.log"
    raw = work_dir / "recorded.raw"
    shutil.copyfile(rec.recorded("ltspice26", "log/meas_grid_tran_failed.log"), log)
    shutil.copyfile(rec.recorded("ltspice26", "raw/tran_uncompressed.raw"), raw)
    replaying_simulator(monkeypatch, raw, log)
    receipt = await _run(state_with_sim, [_meas_grid_deck(work_dir)], "every-row-26")
    waited = await dispatched(
        state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0
    )
    whole = (await dispatched(state_with_sim, "jobs", action="runs", job_id=receipt["job_id"]))[
        "runs"
    ]["items"]
    every_row = waited["runs"]["every_row"]
    assert set(every_row) == set(_EVERY_ROW)
    assert every_row["simulator_version"] != _EVERY_ROW["simulator_version"]
    assert all({**row, **every_row} == row for row in whole)
    assert rows_as_stated(waited) == whole


async def test_the_python_api_returns_whole_rows_and_raw_page_the_reply_as_sent(
    state_with_sim: SessionState, recorded: Path
):
    """The automatic mode presents nothing: every row whole, no
    ``every_row``. ``raw_page=True`` returns the reply the tool call sends."""
    receipt = await _run(state_with_sim, [recorded], "every-row-api")
    job_id = receipt["job_id"]
    api = SyncApi(state_with_sim)
    for action in ("wait", "status"):
        data = await asyncio.to_thread(
            lambda action=action: api.jobs(action=action, job_id=job_id)
        )
        assert "every_row" not in data["runs"]
        assert len(data["runs"]["items"]) == 12
        assert all({**row, **_EVERY_ROW} == row for row in data["runs"]["items"])
    raw = await asyncio.to_thread(
        lambda: api.jobs(action="wait", job_id=job_id, wait_s=0, raw_page=True)
    )
    assert raw["runs"]["every_row"] == _EVERY_ROW
    assert all(not set(_EVERY_ROW) & set(row) for row in raw["runs"]["items"])


async def test_the_runs_page_and_the_page_call_send_whole_rows(
    state_with_sim: SessionState, recorded: Path
):
    """A row read from a page has no ``every_row`` beside it: it stays whole,
    at the tool call and in the Python API."""
    receipt = await _run(state_with_sim, [recorded], "every-row-pages", budget=600)
    job_id = receipt["job_id"]
    cursor = receipt["cut"]["/runs/items"]["next"]
    page = await read_page_entry(state_with_sim, cursor)
    rows = page["runs"]["items"]
    assert rows and all({**row, **_EVERY_ROW} == row for row in rows)
    assert "every_row" not in page["runs"]
    runs = await dispatched(state_with_sim, "jobs", action="runs", job_id=job_id, budget=600)
    assert "every_row" not in runs["runs"]
    assert all({**row, **_EVERY_ROW} == row for row in runs["runs"]["items"])
    api = SyncApi(state_with_sim)
    listed = await asyncio.to_thread(lambda: api.jobs(action="runs", job_id=job_id))
    assert "every_row" not in listed["runs"]
    assert all({**row, **_EVERY_ROW} == row for row in listed["runs"]["items"])


def _drop_one_name(state: SessionState, job_id: str, cases: list[int]) -> None:
    """The named cases' runs gave one name fewer than the recording's 13."""
    job = state.all_jobs[job_id]
    for index in cases:
        facts = dict(job.cases[index].measurement_facts or {})
        facts["failed"] = _FAILED[:-1]
        job.cases[index].measurement_facts = facts


async def test_a_field_one_row_holds_otherwise_stays_in_every_row(
    state_with_sim: SessionState, recorded: Path
):
    """One run's ``failed_measurements`` is one name shorter: the field is not
    one value on every row, so each row keeps its own, and the rows left out
    are counted for it; the three facts that are on every row are stated."""
    receipt = await _run(state_with_sim, [recorded], "every-row-one-differs", budget=600)
    _drop_one_name(state_with_sim, receipt["job_id"], [3])
    waited = await dispatched(
        state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0, budget=600
    )
    every_row = {
        name: value for name, value in _EVERY_ROW.items() if name != "failed_measurements"
    }
    assert waited["runs"]["every_row"] == every_row
    assert waited["runs"]["items"][0]["failed_measurements"] == _FAILED
    assert waited["runs_not_shown"]["counts"] == {"failed_measurements": 11}


async def test_rows_of_two_circuits_that_differ_by_circuit_state_only_what_both_hold(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Every run of the second circuit gave one name fewer: equal on each
    circuit's rows is not equal on every row of the table."""
    _replay_meas_grid(monkeypatch, work_dir)
    decks = [_meas_grid_deck(work_dir, "first"), _meas_grid_deck(work_dir, "second")]
    receipt = await _run(state_with_sim, decks, "every-row-two-circuits", count=2)
    job = state_with_sim.all_jobs[receipt["job_id"]]
    second = [index for index, case in enumerate(job.cases) if case.circuit == "second"]
    assert len(second) == 2
    _drop_one_name(state_with_sim, receipt["job_id"], second)
    waited = await dispatched(
        state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0
    )
    assert "failed_measurements" not in waited["runs"]["every_row"]
    assert [len(row["failed_measurements"]) for row in waited["runs"]["items"]] == [
        13 if row["circuit"] == "first" else 12 for row in waited["runs"]["items"]
    ]


async def test_a_running_jobs_queued_rows_hold_no_fact_so_nothing_is_stated(
    state_no_sim: SessionState,
):
    """Two runs ended with the same build and diagnostics; the third is
    queued and carries neither, so no field is one value on every row: the
    rows that ended keep their own (a subset of the rows is not the table)."""
    job = make_experiment_job(state_no_sim, job_id="exp_running_rows", count=3, status="running")
    for case in job.cases[:2]:
        case.status = "produced"
        case.simulator_version = "LTspice 26"
    waited = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    assert "every_row" not in waited["runs"]
    assert [row.get("simulator_version") for row in waited["runs"]["items"]] == [
        "LTspice 26",
        "LTspice 26",
        None,
    ]


async def test_a_job_of_one_row_states_nothing_once(state_with_sim: SessionState, recorded: Path):
    """One row has nothing to repeat: it is sent whole."""
    receipt = await _run(state_with_sim, [recorded], "every-row-one", count=1)
    (row,) = receipt["runs"]["items"]
    assert "every_row" not in receipt["runs"]
    assert {**row, **_EVERY_ROW} == row


async def test_a_projection_states_only_the_fields_it_keeps(
    state_with_sim: SessionState, recorded: Path
):
    projected = ["case_id", "failed_measurements"]
    receipt = await _run(state_with_sim, [recorded], "every-row-projected", run_fields=projected)
    assert receipt["runs"]["every_row"] == {"failed_measurements": _FAILED}
    assert {tuple(row) for row in receipt["runs"]["items"]} == {("case_id",)}


async def test_runs_not_shown_still_names_a_kind_not_every_row_holds(
    state_with_sim: SessionState, recorded: Path
):
    """A diagnostic on one run only is left out with its row and counted,
    with the run that carries it named and its cursor; the kinds every row
    holds are stated and not counted."""
    receipt = await _run(state_with_sim, [recorded], "every-row-one-diagnostic", budget=600)
    job = state_with_sim.all_jobs[receipt["job_id"]]
    diagnostics = dict(job.cases[7].log_diagnostics or {})
    diagnostics["diagnostics"] = [
        *diagnostics.get("diagnostics", ()),
        {
            "code": "timestep_too_small",
            "count": 1,
            "first_text": "Timestep too small",
            "channel": "log",
        },
    ]
    job.cases[7].log_diagnostics = diagnostics
    waited = await dispatched(
        state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0, budget=600
    )
    every_row = {name: value for name, value in _EVERY_ROW.items() if name != "diagnostics"}
    assert waited["runs"]["every_row"] == every_row
    left_out = waited["runs_not_shown"]
    assert left_out["counts"] == {
        "diagnostics.measurement_failed": 11,
        "diagnostics.timestep_too_small": 1,
    }
    (named,) = [
        run for run in left_out["runs"] if "diagnostics.timestep_too_small" in run["kinds"]
    ]
    assert named["run_index"] == 7
    page = await read_page_entry(state_with_sim, named["cursor"])
    assert page["runs"]["items"][0]["run_index"] == 7


async def test_the_first_reply_that_states_facts_once_says_so_once_per_session(
    state_with_sim: SessionState, recorded: Path
):
    """The sentence is said by the session's first reply that carries
    ``every_row`` and left out of a later wait; a status and a replay say it
    again."""
    sentence = say("rows_state_every_row")
    receipt = await _run(state_with_sim, [recorded], "every-row-said")
    assert sentence in receipt["hint"]
    waited = await dispatched(
        state_with_sim, "jobs", action="wait", job_id=receipt["job_id"], wait_s=0
    )
    assert "every_row" in waited["runs"]
    assert sentence not in waited.get("hint", "")
    status = await dispatched(state_with_sim, "jobs", action="status", job_id=receipt["job_id"])
    assert sentence in status["hint"]
    replay = await _run(state_with_sim, [recorded], "every-row-said")
    assert sentence in replay["hint"]


# ---------------------------------------------------------------------------
# Lint entries
# ---------------------------------------------------------------------------


async def test_a_lint_entry_states_its_findings_file_once(
    state_with_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Five ``.meas`` that read an angle in degrees (rule ``meas-trig-degrees``,
    which blocks the run) are found in the one staged deck: the entry names
    the file once, each finding keeps its line."""
    _replay_meas_grid(monkeypatch, work_dir)
    deck = work_dir / "trig.cir"
    lines = ["* trig", "V1 in 0 SIN(0 1 1k)", "R1 in out 1k", "C1 out 0 1u", ".tran 2m"]
    lines += [f".meas tran a{index:02d} find cos(V(out)) at={index}u" for index in range(1, 6)]
    deck.write_text("\n".join([*lines, ".end", ""]), encoding="utf-8")
    receipt = await dispatched(
        state_with_sim,
        "run_experiments",
        request_id="lint-file-once",
        circuits=[{"path": str(deck), "id": "trig"}],
        execution={"wait_s": LIVENESS_S},
    )
    # Five findings of one rule: the hint gives its remedy once.
    assert receipt["hint"].count("meas-trig-degrees:") == 1
    (entry,) = receipt["lint"]
    staged = state_with_sim.all_jobs[receipt["job_id"]].sources[0].staged_deck
    assert Path(entry["file"]) == Path(staged)
    assert [finding["at"] for finding in entry["findings"]] == [
        {"line": line} for line in range(6, 11)
    ]
    assert {finding["rule_id"] for finding in entry["findings"]} == {"meas-trig-degrees"}
    api = SyncApi(state_with_sim)
    automatic = await asyncio.to_thread(
        lambda: api.jobs(action="status", job_id=receipt["job_id"])
    )
    (whole,) = automatic["lint"]
    assert "file" not in whole
    assert {Path(finding["at"]["file"]) for finding in whole["findings"]} == {Path(staged)}


async def test_a_lint_entry_whose_findings_name_two_files_keeps_each_file(
    state_no_sim: SessionState,
):
    """One finding is in an included file: no file is the entry's, so each
    finding keeps its own."""
    job = make_experiment_job(state_no_sim, job_id="exp_lint_two_files", count=2)
    staged = str(job.sources[0].staged_deck)
    included = str(Path(staged).with_name("models.lib"))

    def finding(file: str, line: int) -> dict[str, Any]:
        return {
            "rule_id": "meas-trig-degrees",
            "severity": "error",
            "ok": False,
            "evidence": {"functions": ["cos"]},
            "at": {"file": file, "line": line},
            "subject": f"a{line}",
        }

    job.sources[0].lint_findings = [finding(staged, 3), finding(included, 4)]
    waited = await dispatched(state_no_sim, "jobs", action="status", job_id=job.job_id)
    (entry,) = waited["lint"]
    assert "file" not in entry
    assert [Path(one["at"]["file"]) for one in entry["findings"]] == [
        Path(staged),
        Path(included),
    ]


# ---------------------------------------------------------------------------
# The attached analysis
# ---------------------------------------------------------------------------


def _stored(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


async def test_the_attached_analysis_sends_the_receipts_observation_by_in_receipt(
    state_with_sim: SessionState, recorded: Path
):
    """Every delivery of the cut receipt (the receipt, two waits, a status, a
    replay, and the Python API with ``raw_page=True``) sends the analysis's
    copy of ``meas_failed_in_every_run`` by ``in_receipt``, and names the page
    call once, in the receipt's hint. The stored copy is the analysis whole:
    the reply's analysis with the receipt's observation in place of
    ``in_receipt``, under the id of that answer and its snapshot."""
    receipt = await _run(
        state_with_sim, [recorded], "in-receipt", analyze=_MEASUREMENTS, budget=600
    )
    built = _observation(receipt, _EVERY_RUN)
    job_id = receipt["job_id"]
    api = SyncApi(state_with_sim)
    deliveries = [receipt]
    for _ in range(2):
        deliveries.append(
            await dispatched(
                state_with_sim, "jobs", action="wait", job_id=job_id, wait_s=0, budget=600
            )
        )
    deliveries.append(
        await dispatched(state_with_sim, "jobs", action="status", job_id=job_id, budget=600)
    )
    deliveries.append(
        await _run(state_with_sim, [recorded], "in-receipt", analyze=_MEASUREMENTS, budget=600)
    )
    deliveries.append(
        await asyncio.to_thread(
            lambda: api.jobs(action="wait", job_id=job_id, wait_s=0, budget=600, raw_page=True)
        )
    )
    for data in deliveries:
        result = data["analysis"]["result"]
        assert _observation(result, _EVERY_RUN) == {
            "code": _EVERY_RUN,
            "kind": "reconciliation",
            "in_receipt": True,
        }
        assert PAGE_CALL in data["hint"]
        assert PAGE_CALL not in result.get("hint", "")
        stored = _stored(result["stored_answer"]["path"])
        complete = {
            **result,
            "observations": [
                built if item.get("in_receipt") else item for item in result["observations"]
            ],
        }
        for delivered in ("cut", "stored_answer", "rows_not_shown", "hint"):
            complete.pop(delivered, None)
            stored["answer"].pop(delivered, None)
        assert stored["answer"]["observations"] == complete["observations"]
        assert "in_receipt" not in json.dumps(stored["answer"])
        # The id is the id of what is stored, the answer before the cut with
        # the receipt's observation, not of the reply's in_receipt copy.
        assert stored["id"] == presenter._answer_id(
            stored["tool"], _stored(result["stored_answer"]["path"])["answer"], stored["snapshot"]
        )
    # One answer, so one stored id, whichever delivery sent it.
    assert len({data["analysis"]["result"]["stored_answer"]["id"] for data in deliveries}) == 1
    automatic = await asyncio.to_thread(lambda: api.jobs(action="wait", job_id=job_id))
    assert _observation(automatic["analysis"]["result"], _EVERY_RUN) == built


async def test_the_stored_attached_analysis_is_the_answer_the_reply_cut(
    state_with_sim: SessionState, recorded: Path
):
    """The stored file's answer equals the reply's analysis before the cut,
    with each ``in_receipt`` entry replaced by the receipt's observation: the
    lists the reply holds are the first entries of the stored ones, and every
    other field is the same."""
    receipt = await _run(
        state_with_sim, [recorded], "stored-whole", analyze=_MEASUREMENTS, budget=600
    )
    built = _observation(receipt, _EVERY_RUN)
    result = receipt["analysis"]["result"]
    stored = _stored(result["stored_answer"]["path"])["answer"]
    assert _observation(stored, _EVERY_RUN) == built
    for pointer, entry in result["cut"].items():
        whole = presenter.resolve_pointer(stored, pointer)
        assert len(whole) == entry["total"]
        assert presenter.resolve_pointer(result, pointer) == whole[: entry["returned"]]
    left = {
        key: value
        for key, value in result.items()
        if key
        not in (
            "cut",
            "stored_answer",
            "rows_not_shown",
            "hint",
            "observations",
            "results",
            "source_hashes",
        )
    }
    assert {key: stored[key] for key in left} == left


async def test_the_analysis_keeps_its_page_call_when_the_receipts_rows_are_whole(
    state_with_sim: SessionState, recorded: Path
):
    """The rows projected to their case fit whole beside a cut analysis: the
    receipt's hint names no page call, so the analysis's hint names it."""
    receipt = await _run(
        state_with_sim,
        [recorded],
        "page-call-kept",
        analyze=_MEASUREMENTS,
        budget=1800,
        run_fields=["case_id"],
    )
    assert "/runs/items" not in receipt.get("cut", {})
    result = receipt["analysis"]["result"]
    assert result["cut"]
    assert PAGE_CALL not in receipt.get("hint", "")
    assert PAGE_CALL in result["hint"]


def test_the_presenter_calls_the_outer_answers_annotation_before_the_inner_ones(
    tmp_path: Path,
):
    """The receipt's annotation tells the attached analysis's whether the
    reply's hint already names the page call, so it must run first, on every
    reply the fit builds, whatever order the answers are given in."""
    order: list[str] = []
    rows = {"type": "array", "items": {"type": "integer"}, CUT: ITEMS}
    inner_schema = {"type": "object", "properties": {"rows": rows}}
    schema = {"type": "object", "properties": {"rows": rows, "inner": inner_schema}}

    def note(name: str) -> Any:
        def annotate(_reply: dict[str, Any], _cut: Any, _stored: Any, _paged: Any) -> None:
            order.append(name)

        return annotate

    present_many(
        {"rows": list(range(40)), "inner": {"rows": list(range(40))}},
        [
            Answer("/inner", inner_schema, "inner_tool", {}, annotate=note("inner")),
            Answer("", schema, "outer_tool", {}, annotate=note("outer")),
        ],
        target=60,
        store=Store(tmp_path),
        ttl_hours=1,
    )
    assert len(order) >= 2
    assert order == ["outer", "inner"] * (len(order) // 2)


@_LIVE
@needs_controlled_startup
async def test_a_resume_states_the_facts_every_row_holds_once(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A resume of a finished job (a no-op) is a delivery of the job's answer:
    it states what every row holds once, and its rows read as stated are the
    rows ``jobs(action="runs")`` sends whole."""
    (work_dir / "divider.cir").write_text(_DECK)
    state = _resume_state(work_dir)
    recorded_fixture_simulator(monkeypatch)
    root = await _submit(state, variations=_cases(3))
    assert root["status"] == "completed", root
    resumed = await dispatched(
        state,
        "jobs",
        action="resume",
        job_id=root["job_id"],
        resume_request_id="no-op",
        control_token=root["control_token"],
    )
    whole = (await dispatched(state, "jobs", action="runs", job_id=root["job_id"]))["runs"][
        "items"
    ]
    assert len(whole) == 3
    assert resumed["runs"]["every_row"]
    assert rows_as_stated(resumed) == whole
    await state.job_registry.drain_pending()
