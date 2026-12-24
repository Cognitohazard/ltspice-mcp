"""A DC sweep that ended with no point for some of the values it asked for
says so, with the values where they are known.

LTspice goes on past a value of a ``.dc`` sweep it finds no operating point
for: ``log/dc_sweep_fails_part_way`` sweeps ``V1`` from 0 to 1 by 0.1 and no
value above 0.5 has a solution. Both builds write the six points they found,
the end line, and exit 0, so nothing in the results says that five are
missing. ``services.sweep_values_without_a_point`` answers it for every read:
``analyze_results``, ``inspect``, ``plot_waveform`` and the Python API, by the
job, at the path of the job's file, and of a copy whose deck is not known.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store, services
from ltspice_mcp.lib.encoding import read_spice_text
from ltspice_mcp.lib.parser_service import select_raw
from ltspice_mcp.lib.result_observations import (
    SweepValuesMissing,
    dc_sweep,
    sweep_values_missing,
    sweep_values_missing_observation,
)
from ltspice_mcp.lib.services import (
    AnalysisSource,
    RunEndRead,
    load_artifacts,
    load_logs,
    read_observations,
    sweep_values_without_a_point,
)
from ltspice_mcp.lib.simulator_build import Producer
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._source_scan import string_literals
from tests.call_check import calls_named
from tests.conftest import LIVENESS_S, dispatched
from tests.ltspice_recorder import INPUTS
from tests.test_pointers_followed import _follow
from tests.test_result_run_end import _api, _routes, _stage
from tests.test_result_run_end_jobs import _owner_died, _replaying, _run

LT26, XVII = "ltspice26", "ltspice17"
_BUILDS = (LT26, XVII)
_FAILS = "log/dc_sweep_fails_part_way"
_CODE = "sweep_values_missing"
_CARD = ".dc V1 0 1 0.1"
_LACKING = {"values": [0.6, 0.7, 0.8, 0.9, 1.0], "total": 5}
_WHICH = (
    f"The sweep `{_CARD}` asks for 11 values, and the results hold no point at 5 of them: "
    "0.6, 0.7, 0.8, 0.9, 1."
)
_ROUTES = ("analyze_results", "inspect", "plot_waveform", "load_raw")

#: The DC sweeps whose raws hold a point at every value: one with values LTspice
#: solved only by a fallback, a plain one and a stepped one.
_COMPLETE = {
    "log/cond_grid_dc_fallback_later": "V(a)",
    "raw/dc": "V(out)",
    "raw/step_dc": "V(out)",
}


def _how_many(count: int, why: str) -> str:
    return (
        f"LTspice found no operating point for {count} values of this DC sweep, and the results "
        f"hold no point there. Which values is not known, because {why}. Compare the points "
        "with the deck's .dc card."
    )


def _given_up_lines(build: str) -> list[str]:
    """The line ``build`` wrote of each of the five values it gave up on."""
    last_rung = {LT26: "Pseudo Transient level 2 failed", XVII: "Pseudo Transient failed"}[build]
    failed = read_spice_text(rec.recorded(build, f"{_FAILS}.log")).splitlines()
    lines = [line for line in failed if line.startswith(last_rung)]
    assert len(lines) == 5
    return lines


def _missing(observations: Any) -> list[dict[str, Any]]:
    assert isinstance(observations, list), observations
    return [item for item in observations if item["code"] == _CODE]


async def _said(state: SessionState, signal: str, **where: Any) -> dict[str, list[dict[str, Any]]]:
    """What each route says of the values with no point."""
    found = await _routes(state, signal, **where)
    assert set(found) == set(_ROUTES)
    return {route: _missing(said) for route, said in found.items()}


async def _case_of(config: ServerConfig, work_dir: Path, build: str, case: str):
    """A session, a job that replays ``case``, its one case and its raw."""
    state, job = await _run(config, work_dir, build, case)
    (run,) = job.cases
    assert run.status == "produced"
    return state, job, run, experiment_store.case_raw_path(job, run)


@pytest.mark.parametrize("by", ["job", "path"])
@pytest.mark.parametrize("build", _BUILDS)
async def test_a_jobs_sweep_names_the_values_with_no_point_on_every_route(
    config: ServerConfig, work_dir: Path, build: str, by: str
):
    """The deck is the case's own, also for a read by the file's path."""
    state, job, run, raw = await _case_of(config, work_dir, build, _FAILS)
    where = {"job_id": job.job_id, "case_id": run.case_id} if by == "job" else {"path": raw}
    source = {"job_id": job.job_id} if by == "job" else {"path": str(raw)}
    said = await _said(state, "V(a)", **where)

    evidence = {"card": _CARD, "asked": 11, "missing": _LACKING}
    (analyzed,) = said.pop("analyze_results")
    assert analyzed == {
        "code": _CODE,
        "kind": "coverage",
        "detail": _WHICH,
        "evidence": {**evidence, "runs": ["run"], "run_count": 1},
    }
    for route, (entry,) in said.items():
        assert (entry["kind"], entry["evidence"]) == ("coverage", evidence), route
        assert entry["detail"].startswith(f"{_WHICH} What the log says of them: "), route
        # The call it names is sent as it is written, and answers with the lines.
        (call,) = calls_named(entry["detail"])
        assert json.dumps(source["job_id"] if by == "job" else source["path"]) in call
        reply = await _follow(state, call)
        relayed = [o for o in reply["observations"] if o["code"] == "solve_failure"]
        assert len(relayed) == 2, reply


@pytest.mark.parametrize("build", _BUILDS)
async def test_a_copy_of_the_sweep_says_how_many_values_have_no_point(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """Nothing beside the copy says which deck ran, so the values are not
    named; the log says how many were given up on."""
    said = await _said(state_no_sim, "V(a)", path=_stage(work_dir, build, _FAILS))
    for route, (entry,) in said.items():
        runs = {"runs": ["run"], "run_count": 1} if route == "analyze_results" else {}
        assert entry["detail"] == _how_many(5, "the deck is not known here"), route
        assert entry["evidence"] == {"total": 5, "reason": "deck_not_known", **runs}, route


@pytest.mark.parametrize("case", sorted(_COMPLETE))
@pytest.mark.parametrize("build", _BUILDS)
async def test_a_sweep_with_a_point_at_every_value_says_nothing(
    config: ServerConfig, work_dir: Path, build: str, case: str
):
    """By its job, at the job's path and as a copy. The check that speaks on
    ``log/dc_sweep_fails_part_way`` ran here too: each read answered."""
    state, job, run, raw = await _case_of(config, work_dir, build, case)
    signal = _COMPLETE[case]
    for where in (
        {"job_id": job.job_id, "case_id": run.case_id},
        {"path": raw},
        {"path": _stage(work_dir, build, case)},
    ):
        said = await _said(state, signal, **where)
        assert said == {route: [] for route in _ROUTES}, where


@pytest.mark.parametrize("build", _BUILDS)
async def test_a_read_of_a_cases_log_alone_says_how_many(
    config: ServerConfig, work_dir: Path, build: str
):
    """``measurements`` reads no point: it knows the count and not the values.
    A log with neither results nor a deck beside it does not say that its run
    was a sweep, and gets no answer."""
    state, job, run, raw = await _case_of(config, work_dir, build, _FAILS)
    by_job = await _api(state, "measurements", job_id=job.job_id, case_id=run.case_id)
    by_path = await _api(state, "measurements", str(raw))
    for read in (by_job, by_path):
        (entry,) = _missing(read.observations)
        assert entry["detail"] == _how_many(5, "this read did not read the results file")
        assert entry["evidence"] == {"total": 5, "reason": "results_not_read"}
    alone = work_dir / "alone.log"
    shutil.copyfile(rec.recorded(build, f"{_FAILS}.log"), alone)
    assert _missing((await _api(state, "measurements", str(alone))).observations) == []


async def _measured(state: SessionState, **where: Any) -> dict[str, list[dict[str, Any]]]:
    """What each reader of a log says of the values with no point."""
    analyzed = await dispatched(
        state,
        "analyze_results",
        sources=[{**where, "label": "run"}],
        recipes=[{"key": "m", "metric": "measurements"}],
    )
    inspected = await dispatched(
        state, "inspect", queries=[{"kind": "results", "view": "measurements", **where}]
    )
    (entry,) = inspected["results"]
    path = where.get("path")
    read = await _api(state, "measurements", *([path] if path else []), job_id=where.get("job_id"))
    return {
        "analyze_results": _missing(analyzed.get("observations", [])),
        "inspect": _missing(entry["data"].get("observations", [])),
        "measurements": _missing(read.observations),
    }


@pytest.mark.parametrize("results", ["present", "deleted", "unreadable"])
@pytest.mark.parametrize("build", _BUILDS)
async def test_every_reader_of_a_cases_log_says_how_many(
    config: ServerConfig, work_dir: Path, build: str, results: str
):
    """``analyze_results``' measurements recipe reads the log, as ``inspect``
    and the Python API do, and says what they say, whatever became of the
    results file: the case's deck says its run was a sweep."""
    state, job, _, raw = await _case_of(config, work_dir, build, _FAILS)
    assert raw is not None
    if results == "deleted":
        raw.unlink()
    elif results == "unreadable":
        raw.write_bytes(b"not a results file")
    for route, (entry,) in (await _measured(state, job_id=job.job_id)).items():
        assert entry["detail"] == _how_many(5, "this read did not read the results file"), route
        assert entry["evidence"]["total"] == 5, route
        assert entry["evidence"]["reason"] == "results_not_read", route


@pytest.mark.parametrize("by", ["job", "path"])
@pytest.mark.parametrize("build", _BUILDS)
async def test_a_log_recipe_says_the_same_after_the_session_read_the_raw(
    config: ServerConfig, work_dir: Path, build: str, by: str
):
    """The session keeps a raw it read, and a later read of the log is handed
    it: the measurements recipe did not ask for it, and gives the count."""
    state, job, _, raw = await _case_of(config, work_dir, build, _FAILS)
    where = {"job_id": job.job_id} if by == "job" else {"path": str(raw)}

    async def after(recipe: dict[str, Any] | None) -> dict[str, list[dict[str, Any]]]:
        if recipe is not None:
            read = await dispatched(state, "analyze_results", sources=[where], recipes=[recipe])
            (entry,) = _missing(read["observations"])
            assert entry["detail"] == _WHICH
        return await _measured(state, **where)

    fresh = await after(None)
    summarized = await after({"key": "s", "metric": "summary"})
    charted = await after({"key": "p", "metric": "plot", "signals": ["V(a)"]})
    assert fresh == summarized == charted
    for route, (entry,) in fresh.items():
        assert entry["detail"] == _how_many(5, "this read did not read the results file"), route


@pytest.mark.parametrize("case", ["raw/dc", _FAILS])
@pytest.mark.parametrize("build", _BUILDS)
async def test_no_results_file_is_read_for_the_statement_alone(
    state_no_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    build: str,
    case: str,
):
    """A measurements recipe reads a sweep's log and no raw: to capture it, to
    check it before and after the recipe, and to evaluate it. A call that says
    nothing of missing values makes the same four."""
    reads: list[bool] = []
    parse = services._parse_artifacts_sync

    def counted(source: Any, state: Any, *, require_raw: bool, **more: Any) -> Any:
        reads.append(require_raw)
        return parse(source, state, require_raw=require_raw, **more)

    monkeypatch.setattr(services, "_parse_artifacts_sync", counted)
    analyzed = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(_stage(work_dir, build, case))}],
        recipes=[{"key": "m", "metric": "measurements"}],
    )
    assert len(_missing(analyzed.get("observations", []))) == (case == _FAILS)
    assert reads == [False] * 4


async def test_a_call_that_reads_a_log_and_a_raw_says_it_once_with_the_values(
    config: ServerConfig, work_dir: Path
):
    """The measurements recipe can give only the count, and the summary the
    values: the run is said once, by the read that knows more."""
    state, job, _, _ = await _case_of(config, work_dir, LT26, _FAILS)
    analyzed = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": job.job_id}],
        recipes=[{"key": "m", "metric": "measurements"}, {"key": "s", "metric": "summary"}],
    )
    (entry,) = _missing(analyzed["observations"])
    assert entry["detail"] == _WHICH


@pytest.mark.parametrize("build", _BUILDS)
async def test_a_transient_that_ended_says_nothing_of_a_sweep_on_any_route(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """A finished transient's own log with two of the lines the sweep's log
    holds of a value given up on: the plot is no sweep, by the decoded raw
    and, for a read of the log, by the file's header."""
    raw = _stage(work_dir, build, "raw/tran")
    log = raw.with_suffix(".log")
    text = "\n".join([*_given_up_lines(build)[:2], read_spice_text(log)])
    log.write_text(text, encoding="utf-8")
    assert await _said(state_no_sim, "V(out)", path=raw) == {route: [] for route in _ROUTES}
    assert set(map(len, (await _measured(state_no_sim, path=str(raw))).values())) == {0}


@pytest.mark.parametrize("build", _BUILDS)
async def test_a_transient_whose_log_names_failed_operating_points_says_nothing(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """``log/err_timestep`` prints the same line of its one operating point,
    and is no sweep."""
    raw = _stage(work_dir, build, "log/err_timestep")
    assert "Pseudo Transient" in read_spice_text(raw.with_suffix(".log"))
    source = AnalysisSource(
        raw=raw,
        log=raw.with_suffix(".log"),
        netlist=None,
        dialect=None,
        identity=None,
        trusted_job_artifact=False,
    )
    logs = await load_logs(source, state_no_sim)
    # Asked as of a run that ended: only the plot says it is no sweep.
    ended = RunEndRead("ended")
    assert await sweep_values_without_a_point(source, logs, state_no_sim, ended) is None


@pytest.mark.parametrize(
    "producer", [Producer("ngspice", "42", None), Producer("ltspice", "LTspice 24.0.12", None)]
)
def test_the_count_is_read_only_for_a_build_that_has_a_recording(
    work_dir: Path, producer: Producer
):
    run = rec.decode(LT26, _FAILS, work_dir)
    assert sweep_values_missing(run.raw, None, run.logs, rec.producer(LT26)) is not None
    assert sweep_values_missing(run.raw, None, run.logs, producer) is None


def test_an_ngspice_sweep_is_not_held_to_its_decks_card(work_dir: Path):
    """Its ``.control`` script can sweep otherwise than the card."""
    run = rec.decode(LT26, _FAILS, work_dir)
    deck = INPUTS / f"{_FAILS}.cir"
    producer = Producer("ngspice", "42", None)
    assert sweep_values_missing(run.raw, deck, run.logs, producer) is None


async def test_a_case_its_process_left_names_the_values_on_every_route(state_no_sim: SessionState):
    """The process that ran the job died after its run ended: the case did not
    count as produced, and its files hold the whole sweep LTspice wrote."""
    job, raw = _owner_died(state_no_sim, "exp_left_sweep", _FAILS)
    deck = job.cases[0].staged_deck
    assert deck is not None
    deck.parent.mkdir(parents=True, exist_ok=True)
    deck.write_text(_swept(_CARD), encoding="utf-8")
    for route, (entry,) in (await _said(state_no_sim, "V(a)", path=raw)).items():
        assert entry["detail"].startswith(_WHICH), route


async def test_with_no_log_the_values_are_named_and_no_call_to_read_it(
    config: ServerConfig, work_dir: Path
):
    state, job, run, raw = await _case_of(config, work_dir, LT26, _FAILS)
    assert raw is not None
    raw.with_suffix(".log").unlink()
    for route, (entry,) in (
        await _said(state, "V(a)", job_id=job.job_id, case_id=run.case_id)
    ).items():
        assert entry["detail"] == _WHICH, route


async def test_a_deck_that_is_gone_is_not_known(config: ServerConfig, work_dir: Path):
    state, _, run, raw = await _case_of(config, work_dir, LT26, _FAILS)
    assert run.staged_deck is not None
    run.staged_deck.unlink()
    for route, (entry,) in (await _said(state, "V(a)", path=raw)).items():
        assert entry["detail"] == _how_many(5, "the deck is not known here"), route


# --- the deck's card ----------------------------------------------------------


@pytest.mark.parametrize(
    ("card", "asked"),
    [
        (".dc V1 0 1 0.1", 11),
        (".DC V1 0 1 100m", 11),
        (".dc I1 -1m 1m 0.5m", 5),
        # A step so small that 1e-10 of it is below the last digit of the stop.
        (".dc V1 300 301 1u", 1_000_001),
    ],
)
def test_the_recorded_form_of_a_card_asks_for_its_grid(card: str, asked: int):
    sweep = dc_sweep(f"* a sweep\n{card}\n.end\n")
    assert sweep is not None
    assert sweep.asked == asked


@pytest.mark.parametrize(
    "card",
    [
        ".dc V1 1 0 -0.1",
        ".dc V1 1 1 0.1",
        ".dc V1 0 1 0.3",
        ".dc V1 list 0 1 2",
        ".dc dec V1 1 10 5",
        ".dc V1 0 1 0.1 V2 0 1 0.5",
        ".dc temp 0 100 10",
        ".dc V1 0 {top} 0.1",
        ".dc V1 0 1 0",
    ],
)
def test_a_card_of_a_form_with_no_recording_has_no_values(card: str):
    sweep = dc_sweep(f"* a sweep\n{card}\n.end\n")
    assert sweep is not None
    assert sweep.asked is None


def test_a_deck_with_two_sweeps_or_none_has_no_card():
    assert dc_sweep("* two\n.dc V1 0 1 0.1\n.dc V1 0 2 0.1\n.end\n") is None
    assert dc_sweep("* none\n.op\n.end\n") is None


# --- which values, on the recorded points -------------------------------------


async def _with_deck(
    state: SessionState, work_dir: Path, build: str, deck: str, **more: Any
) -> list[dict[str, Any]]:
    """What a read of the sweep's results says where its job's deck is ``deck``."""
    return await _read_with_deck(state, _stage(work_dir, build, _FAILS), build, deck, **more)


async def _read_with_deck(
    state: SessionState, raw: Path, build: str, deck: str, **more: Any
) -> list[dict[str, Any]]:
    netlist = raw.with_suffix(".cir")
    netlist.write_text(deck, encoding="utf-8")
    source = AnalysisSource(
        raw=raw,
        log=raw.with_suffix(".log"),
        netlist=netlist,
        dialect="ltspice",
        identity=None,
        trusted_job_artifact=True,
        simulator_version=rec.producer(build).build,
        **more,
    )
    decoded = select_raw(await load_artifacts(source, state, require_raw=True), 0)
    return _missing(list(await read_observations(source, decoded, state)))


def _swept(card: str, *more: str) -> str:
    text = (INPUTS / f"{_FAILS}.cir").read_text(encoding="utf-8")
    assert text.count(f"{_CARD}\n") == 1
    return text.replace(f"{_CARD}\n", "\n".join([card, *more, ""]))


@pytest.mark.parametrize("build", _BUILDS)
@pytest.mark.parametrize(
    ("card", "reason", "why"),
    [
        (".dc V1 list 0 1", "form_not_recorded", "this form of .dc has no recording"),
        (
            # The stored 0.1 is 0.4 of a step from the card's nearest value.
            ".dc V1 0 1 0.25",
            "values_not_of_card",
            "the results hold values the deck's .dc card does not ask for",
        ),
        (
            # The six points are more than the four it asks for.
            ".dc V1 0 0.3 0.1",
            "values_not_of_card",
            "the results hold values the deck's .dc card does not ask for",
        ),
        (
            ".include sweep.inc",
            "card_not_in_deck",
            "the deck's own text holds no single .dc card",
        ),
        (
            ".dc V2 0 1 0.1",
            "values_not_of_card",
            "the results hold values the deck's .dc card does not ask for",
        ),
    ],
)
async def test_points_that_are_not_the_cards_are_counted_and_not_named(
    state_no_sim: SessionState, work_dir: Path, build: str, card: str, reason: str, why: str
):
    (entry,) = await _with_deck(state_no_sim, work_dir, build, _swept(card))
    assert entry["detail"] == _how_many(5, why)
    assert entry["evidence"] == {"total": 5, "reason": reason}


@pytest.mark.parametrize("build", _BUILDS)
@pytest.mark.parametrize(
    ("card", "missing"),
    [
        (_CARD, _LACKING),
        # -0.1 + 3 * 0.1 is 0.20000000000000004 as doubles add up, where the
        # file holds 0.2.
        (".dc V1 -0.1 1 0.1", {"values": [-0.1, 0.6, 0.7, 0.8, 0.9, 1.0], "total": 6}),
    ],
)
async def test_a_stored_value_off_in_its_last_digits_is_the_cards_value(
    state_no_sim: SessionState,
    work_dir: Path,
    build: str,
    card: str,
    missing: dict[str, Any],
):
    """LTspice stores 0.30000000000000004 for the card's 0.3: it is not named
    as missing, and neither are the values beside it."""
    decoded = rec.decode(build, _FAILS, work_dir)
    axis = [float(value) for value in decoded.raw.get_axis(0)]
    assert axis == [0.0, 0.1, 0.2, 0.30000000000000004, 0.4, 0.5]
    (entry,) = await _with_deck(state_no_sim, work_dir, build, _swept(card))
    assert entry["evidence"]["missing"] == missing


async def test_a_long_list_of_values_is_cut_with_its_total(
    state_no_sim: SessionState, work_dir: Path
):
    """The same six points under a card that asks for 101."""
    (entry,) = await _with_deck(state_no_sim, work_dir, LT26, _swept(".dc V1 0 10 0.1"))
    assert entry["evidence"]["asked"] == 101
    missing = entry["evidence"]["missing"]
    assert missing["total"] == 95
    assert missing["values"] == [round(0.6 + 0.1 * n, 1) for n in range(20)]
    assert "at 95 of them: 0.6, 0.7, " in entry["detail"]
    assert ", 2.4, 2.5 and 75 more. " in entry["detail"]


async def test_a_run_stopped_with_its_raw_kept_is_said_by_partial_raw_alone(
    state_no_sim: SessionState, work_dir: Path
):
    """Its points end where the job stopped it, which ``partial_raw`` says."""
    partial = {"code": "partial_raw", "kind": "coverage", "detail": "stopped"}
    assert (
        await _with_deck(state_no_sim, work_dir, LT26, _swept(_CARD), observations=(partial,)) == []
    )


@pytest.mark.parametrize("build", _BUILDS)
async def test_a_window_of_a_sweep_does_not_name_the_values_outside_it(
    config: ServerConfig, work_dir: Path, build: str
):
    """The deck is known, and the read holds only 0.2 to 0.4 of its sweep."""
    state, job, run, _ = await _case_of(config, work_dir, build, _FAILS)
    loaded = await _api(
        state, "load_raw", job_id=job.job_id, case_id=run.case_id, window=(0.2, 0.4)
    )
    (entry,) = _missing(loaded.observations)
    assert entry["detail"] == _how_many(5, "this read holds part of the sweep's axis")
    assert entry["evidence"] == {"total": 5, "reason": "part_read"}


@pytest.mark.parametrize("given_up", [0, 2])
@pytest.mark.parametrize("build", _BUILDS)
async def test_a_stepped_sweep_that_lacks_values_does_not_name_them(
    state_no_sim: SessionState, work_dir: Path, build: str, given_up: int
):
    """No recording shows a stepped sweep that lacks a value, so the recorded
    one is read under a card that asks for more values than it holds. What its
    log says is counted: nothing is claimed where it holds no line of a value
    given up on, and with two of the lines the sweep with no step left in its
    own log, two."""
    deck = (INPUTS / "raw/step_dc.cir").read_text(encoding="utf-8")
    assert deck.count(".dc V1 0 4 1\n") == 1
    raw = _stage(work_dir, build, "raw/step_dc")
    lines = _given_up_lines(build)
    log = raw.with_suffix(".log")
    text = read_spice_text(log)
    log.write_text("\n".join([*lines[:given_up], text]), encoding="utf-8")
    said = await _read_with_deck(state_no_sim, raw, build, deck.replace("0 4 1", "0 8 1"))
    if not given_up:
        assert said == []
        return
    (entry,) = said
    assert entry["detail"] == _how_many(2, "the run is stepped")
    assert entry["evidence"] == {"total": 2, "reason": "stepped"}


def test_every_other_recorded_sweep_has_a_point_at_every_value(work_dir: Path):
    """Each recorded run of a deck whose ``.dc`` card is of the recorded form
    and whose raw the server reads: only ``log/dc_sweep_fails_part_way`` lacks
    a value, so a rule that miscounts a whole sweep, stepped or not, or as a
    build stores its axis, names it here."""
    lacking: list[tuple[str, str]] = []
    read = 0
    for build in _BUILDS:
        for case in rec.manifest(build)["cases"]:
            deck = INPUTS / f"{case}.cir"
            if not (deck.is_file() and rec.has(build, f"{case}.raw")):
                continue
            sweep = dc_sweep(read_spice_text(deck))
            if sweep is None or sweep.asked is None or case in rec.refused_raws(build):
                continue
            run = rec.decode(build, case, work_dir)
            if run.raw.descriptor.analysis != "dc":
                continue
            read += 1
            if sweep_values_missing(run.raw, deck, run.logs, rec.producer(build)) is not None:
                lacking.append((build, case))
    assert lacking == [(LT26, _FAILS), (XVII, _FAILS)]
    assert read >= 22


# --- analyze_results over several runs ----------------------------------------


@pytest.mark.parametrize("build", _BUILDS)
async def test_runs_that_lack_the_same_values_share_one_entry(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    sources = [
        {"path": str(_stage(work_dir, build, _FAILS, name=name)), "label": name}
        for name in ("a", "b")
    ]
    analyzed = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=sources,
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (entry,) = _missing(analyzed["observations"])
    assert entry["evidence"] == {
        "total": 5,
        "reason": "deck_not_known",
        "runs": ["a", "b"],
        "run_count": 2,
    }
    assert entry["detail"].startswith(
        "LTspice found no operating point for 5 values of the DC sweep of each of these 2 runs, "
    )


async def test_the_cases_of_a_job_that_lack_different_values_are_told_apart(
    config: ServerConfig, work_dir: Path
):
    """A job's runs share its label, so each is named by its case. The second
    run's raw is cut to its first four points."""
    state = SessionState.create(config, available={"ltspice": _replaying(LT26, _FAILS)})
    deck = work_dir / "sweep.cir"
    shutil.copyfile(INPUTS / f"{_FAILS}.cir", deck)
    receipt = await dispatched(
        state,
        "run_experiments",
        request_id="two-cases",
        circuits=[{"path": str(deck), "id": "sweep"}],
        variations=[{"kind": "assign", "assign": {"R1": ["1k", "2k"]}}],
        execution={"wait_s": LIVENESS_S},
        lint="off",
    )
    job = state.all_jobs[receipt["job_id"]]
    first, second = job.cases
    raw = experiment_store.case_raw_path(job, second)
    assert raw is not None
    marker = "Binary:\n".encode("utf-16-le")
    header, _, data = raw.read_bytes().partition(marker)
    text = header.decode("utf-16-le")
    line = next(line for line in text.splitlines() if line.startswith("No. Points:"))
    assert line.split()[-1] == "6"
    cut = text.replace(line, line.replace("6", "4")).encode("utf-16-le")
    raw.write_bytes(cut + marker + data[: len(data) // 6 * 4])

    analyzed = await dispatched(
        state,
        "analyze_results",
        sources=[{"job_id": job.job_id}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    (entry,) = _missing(analyzed["observations"])
    assert [(run["case_id"], run["missing"]["total"]) for run in entry["evidence"]["held"]] == [
        (first.case_id, 5),
        (second.case_id, 7),
    ]


def test_runs_that_lack_different_values_of_a_card_give_each_runs():
    sweep = dc_sweep(f"* a sweep\n{_CARD}\n.end\n")
    runs = [
        ({"run": "a", "case_id": "c1"}, SweepValuesMissing(1, sweep, (1.0,))),
        ({"run": "b", "case_id": "c2"}, SweepValuesMissing(2, sweep, (0.9, 1.0))),
    ]
    entry = sweep_values_missing_observation(runs, run_cap=1)
    assert entry.get("detail") == (
        f"The sweep `{_CARD}` asks for 11 values, and the results of each of these 2 runs hold "
        "no point at some of them; each run's are in evidence.held."
    )
    assert entry.get("evidence") == {
        "card": _CARD,
        "asked": 11,
        "runs": ["a"],
        "run_count": 2,
        "held": [{"run": "a", "case_id": "c1", "missing": {"values": [1.0], "total": 1}}],
    }


@pytest.mark.parametrize("build", _BUILDS)
async def test_a_relayed_solve_failure_does_not_claim_every_value(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """The six points of the sweep are solved: a failed solve at the other
    values does not change what is read from them."""
    analyzed = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": str(_stage(work_dir, build, _FAILS))}],
        recipes=[{"key": "s", "metric": "summary"}],
    )
    relayed = [item for item in analyzed["observations"] if item["code"] == "solve_failure"]
    assert len(relayed) == 2
    for item in relayed:
        assert item["detail"] == (
            "The simulator reported a failed solve on 1 run(s). "
            f"Simulator line: {item['evidence']['log']}"
        )


def test_one_module_writes_the_observation():
    """A second place that answers which values have no point would write the
    code (``string_literals`` leaves out the table of ways on)."""
    writers = [path for path, literal in string_literals() if literal.value == _CODE]
    assert writers == ["lib/result_observations.py"]
