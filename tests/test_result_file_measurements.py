"""Which log holds the measurements of a file named by its path.

A path that ends in ``.log`` or ``.fail`` is a log, read alone; any other path
is a results file, read with the log of its run (``services.source_for_path``).
Every route that answers from a log takes a path by that rule: ``inspect``'s
views ``measurements`` and ``native_tables``, ``api.measurements``,
``api.device_op_points`` and ``analyze_results``' ``measurements`` recipe. Each
case here is staged from a recording and read through all of them, so one file
has one answer.
"""

from __future__ import annotations

import ast
import dataclasses
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiCallError
from ltspice_mcp.lib import services
from ltspice_mcp.lib.log_pairing import LogPairing
from ltspice_mcp.lib.pointers import say
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests._source_scan import modules, scopes
from tests.conftest import FIXTURES_DIR, dispatched, make_experiment_job, symlink_or_skip
from tests.ltspice_recorder import INPUTS
from tests.test_killed_result_files import _stage
from tests.test_result_run_end import _api

LT26, XVII = "ltspice26", "ltspice17"
BUILDS = (LT26, XVII)

#: The readers of a log, and the recipe that already read a results file's log.
_VIEWS = ("measurements", "native_tables")
_CALLS = ("api.measurements", "api.device_op_points")
_LOG_READERS = (*_VIEWS, *_CALLS)
_ROUTES = (*_LOG_READERS, "recipe")
#: The routes that answer with measurements.
_MEASURING = ("measurements", "api.measurements", "recipe")


@dataclass
class _Answer:
    """What a route said: its answer and observations, or its refusal."""

    data: Any = None
    observations: list[dict[str, Any]] = field(default_factory=list)
    refusal: str | None = None
    code: str | None = None
    hint: str | None = None

    def said(self) -> dict[str, str | None]:
        """Each observation's code with its reason."""
        return {
            item["code"]: item.get("evidence", {}).get("reason")
            for item in self.observations
            if item["code"] != "path_without_deck_provenance"
        }


async def _read(state: SessionState, route: str, **where: Any) -> _Answer:
    """``route`` on the file or job case ``where`` names, with any selector
    beside it (``plot_index``, for the recipe)."""
    if route in _VIEWS:
        reply = await dispatched(
            state, "inspect", queries=[{"kind": "results", "view": route, **where}]
        )
        (entry,) = reply["results"]
        if "error" in entry:
            error = entry["error"]
            return _Answer(
                refusal=error["message"],
                code=error["code"],
                hint=entry.get("hint", error.get("hint")),
            )
        data = entry["data"]
        return _Answer(data, data.get("observations", []))
    if route in _CALLS:
        try:
            found = await _api(state, route.removeprefix("api."), **where)
        except ApiCallError as exc:
            return _Answer(refusal=str(exc), code=exc.code, hint=getattr(exc, "hint", None))
        return _Answer(dict(found), found.observations)
    reply = await dispatched(
        state,
        "analyze_results",
        sources=[{**where, "label": "run"}],
        recipes=[{"key": "m", "metric": "measurements"}],
    )
    observations = reply.get("observations", [])
    if failures := reply.get("failures"):
        (failure,) = failures
        return _Answer(None, observations, failure["message"], failure["code"], failure.get("hint"))
    if missing := reply["coverage"]["missing_cases"].get("items"):
        (row,) = missing
        return _Answer(None, observations, row["detail"], row["code"], row.get("hint"))
    return _Answer(reply["results"]["m"]["values"][0]["value"], observations)


async def _each(state: SessionState, **where: Any) -> dict[str, _Answer]:
    return {route: await _read(state, route, **where) for route in _ROUTES}


def _rows(answer: _Answer) -> list[tuple[str, Any]]:
    """An ``inspect`` measurements page as name and value rows."""
    return [(row["measurement"], row["value"]) for row in answer.data.get("measurements", [])]


#: The values each build's log prints for ``raw/tran``.
_TRAN = {
    LT26: {"vfinal": 0.999879329059, "vmax": 0.999955832958},
    XVII: {"vfinal": 0.999878, "vmax": 0.999956},
}


@pytest.mark.parametrize("name", ["x.raw", "X.RAW"])
@pytest.mark.parametrize("build", BUILDS)
async def test_a_results_file_gives_the_measurements_of_its_runs_log_on_every_route(
    state_no_sim: SessionState, work_dir: Path, build: str, name: str
):
    """The rows a read of ``x.log`` gives, value for value, from the results
    file's path; nothing more is said, since the log is its run's."""
    raw = _stage(work_dir, build, "raw/tran")
    if name != raw.name:
        raw = raw.rename(raw.with_name(name))
        raw.with_name("x.log").rename(raw.with_name("X.log"))
    log = raw.with_suffix(".log")
    by_raw = await _each(state_no_sim, path=str(raw))
    by_log = await _each(state_no_sim, path=str(log))
    for route, answer in by_raw.items():
        assert answer.refusal is None, (route, answer.refusal)
        # A log finds the raw that names its build as ``X.raw``, which a
        # case-sensitive file system does not hold beside ``X.RAW``.
        if name == "x.raw":
            assert answer.said() == by_log[route].said(), route
    expected = _TRAN[build]
    assert dict(_rows(by_raw["measurements"])) == expected
    assert _rows(by_raw["measurements"]) == _rows(by_log["measurements"])
    assert by_raw["measurements"].data["section"]["status"] == "parsed"
    assert by_raw["measurements"].said() == by_raw["api.measurements"].said() == {}
    assert by_raw["api.measurements"].data == by_log["api.measurements"].data
    assert {
        key: entry["values"] for key, entry in by_raw["api.measurements"].data["measurements"].items()
    } == {key: [value] for key, value in expected.items()}
    assert by_raw["recipe"].data == by_log["recipe"].data
    assert by_raw["native_tables"].data["section"]["status"] == "absent"
    assert "native_tables" not in by_raw["native_tables"].data


@pytest.mark.parametrize(
    ("build", "low", "high"), [(LT26, 0.894504167137, 0.999879329059), (XVII, 0.894321, 0.999878)]
)
async def test_a_stepped_results_file_gives_one_measurement_row_a_step(
    state_no_sim: SessionState, work_dir: Path, build: str, low: float, high: float
):
    raw = _stage(work_dir, build, "raw/step_tran")
    by_raw = await _each(state_no_sim, path=str(raw))
    rows = [value for name, value in _rows(by_raw["measurements"]) if name == "vfinal"]
    assert (len(rows), min(rows), max(rows)) == (3, low, high)
    assert by_raw["api.measurements"].data["measurements"]["vfinal"]["values"] == rows
    by_log = await _each(state_no_sim, path=str(raw.with_suffix(".log")))
    assert _rows(by_raw["measurements"]) == _rows(by_log["measurements"])
    assert by_raw["recipe"].data == by_log["recipe"].data


@pytest.mark.parametrize("build", BUILDS)
async def test_device_points_of_a_results_file_are_those_of_its_runs_log(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """XVII prints the table for ``log/device_op_numdgt_off``; LTspice 26 does
    not, and says that an empty table is not evidence of no devices."""
    raw = _stage(work_dir, build, "log/device_op_numdgt_off")
    by_raw = await _read(state_no_sim, "api.device_op_points", path=str(raw))
    by_log = await _read(state_no_sim, "api.device_op_points", path=str(raw.with_suffix(".log")))
    assert by_raw.refusal is None, by_raw.refusal
    assert bool(by_raw.data) is (build == XVII)
    assert by_raw.data == by_log.data
    assert by_raw.said() == by_log.said()
    assert ("device_table_request_unknown" in by_raw.said()) is (build == LT26)


@pytest.mark.parametrize("suffix", [".fail", ".FAIL"])
@pytest.mark.parametrize("build", BUILDS)
async def test_the_log_a_failed_run_leaves_as_fail_is_read_alone_on_every_route(
    state_no_sim: SessionState, work_dir: Path, build: str, suffix: str
):
    """A job's case names a ``.fail`` as its log. Read by that path it says
    what the same log says as ``.log``, that its run was stopped included, and
    no results file beside it is read or looked for."""
    log = _alone(work_dir / "alone", "x.log", rec.recorded(build, "log/timestep_collapse_mid.log"))
    fail = shutil.copyfile(log, log.with_name(f"y{suffix}"))
    by_log = await _each(state_no_sim, path=str(log))
    by_fail = await _each(state_no_sim, path=str(fail))
    for route in _LOG_READERS:
        assert by_fail[route].refusal is None, (route, by_fail[route].refusal)
        assert by_fail[route].said() == by_log[route].said(), route
        if build == LT26:
            assert "run_stopped_on_failure" in by_fail[route].said(), route
    # This log holds no measurement, so the recipe has nothing to give.
    assert (by_fail["recipe"].refusal or "").startswith("No .MEAS results in log:")
    assert by_fail["recipe"].said() == by_log["recipe"].said()
    # A log that does: every value, on every route.
    whole = shutil.copyfile(rec.recorded(build, "raw/tran.log"), fail.with_stem("z"))
    given = await _each(state_no_sim, path=str(whole))
    assert all(answer.refusal is None for answer in given.values()), given
    assert dict(_rows(given["measurements"])) == _TRAN[build]


async def test_a_link_named_log_is_read_as_a_log_whatever_its_target_is_named(
    state_no_sim: SessionState, work_dir: Path
):
    """The suffix is that of the path the caller gave, not of the file a link
    leads to, on every route."""
    stored = _alone(work_dir / "store", "blob", rec.recorded(LT26, "raw/tran.log"))
    link = work_dir / "x.log"
    symlink_or_skip(link, stored)
    found = await _each(state_no_sim, path=str(link))
    assert all(answer.refusal is None for answer in found.values()), found
    assert dict(_rows(found["measurements"])) == _TRAN[LT26]


# --------------------------------------------------------------------------
# The log beside the results file is another run's
# --------------------------------------------------------------------------


def _pairing(build: str, reason: Any) -> LogPairing:
    """The pairing of the recorded rerun, its names read from its files."""
    title = rec.header_fields(build, "raw/rerun_refused")["Title"][0]
    text = rec.recorded(build, "raw/rerun_refused.log").read_bytes()
    decoded = text.decode("utf-16-le" if text[1:2] == b"\x00" else "utf-8", errors="replace")
    (circuit,) = [
        line.removeprefix("Circuit:").strip()
        for line in decoded.splitlines()
        if line.startswith("Circuit:")
    ]
    return LogPairing("other_run", reason, raw_names=title, log_names=circuit)


def _assert_refused_as_another_runs(
    found: dict[str, _Answer], pairing: LogPairing, *, by_path: bool
) -> None:
    for route, answer in found.items():
        assert answer.refusal is not None, route
        assert pairing.other_run_facts() in answer.refusal, (route, answer.refusal)
        assert pairing.other_run_way_on() in answer.refusal, (route, answer.refusal)
        assert answer.refusal.endswith(say("log_read_anyway")), (route, answer.refusal)
        assert ("(log_of_another_run)" in answer.refusal) is (route in _MEASURING), route
        if by_path:
            assert answer.hint is None, (route, answer.hint)
            assert "job" not in answer.refusal, (route, answer.refusal)
        if route != "recipe":
            assert answer.code == "result_unreadable", route


_REASONS = {LT26: "log_run_wrote_no_results", XVII: "names_differ"}


@pytest.mark.parametrize("build", BUILDS)
async def test_a_results_file_beside_another_runs_log_is_refused_with_why_and_the_same_ways_on(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    raw = _stage(work_dir, build, "raw/rerun_refused")
    found = await _each(state_no_sim, path=str(raw))
    _assert_refused_as_another_runs(found, _pairing(build, _REASONS[build]), by_path=True)
    assert found["recipe"].said()["log_of_another_run"] == _REASONS[build]
    # The log it names, read on its own, is the refused run's, which did not end.
    alone = await _each(state_no_sim, path=str(raw.with_suffix(".log")))
    for route in _LOG_READERS:
        assert alone[route].refusal is None, (route, alone[route].refusal)
        assert alone[route].said()["run_not_ended"] == "log_has_no_end", route


async def test_an_xvii_rerun_with_the_same_first_line_built_not_recorded_is_refused_as_another_runs(
    state_no_sim: SessionState, work_dir: Path
):
    """Built from the recorded files, not recorded: the refused run's log with
    its ``Circuit:`` line set to the raw's title, as a rerun of a deck that
    keeps its first line would leave it."""
    raw = _stage(work_dir, XVII, "raw/rerun_refused")
    log = raw.with_suffix(".log")
    title = rec.header_fields(XVII, "raw/rerun_refused")["Title"][0]
    data = log.read_bytes()
    codec = "utf-16-le" if data[1:2] == b"\x00" else "cp1252"
    lines = data.decode(codec).splitlines(keepends=True)
    log.write_bytes(
        "".join(
            f"Circuit: {title}\r\n" if line.startswith("Circuit:") else line for line in lines
        ).encode(codec)
    )
    pairing = LogPairing(
        "other_run", "log_run_wrote_no_results", raw_names=title, log_names=title
    )
    _assert_refused_as_another_runs(
        await _each(state_no_sim, path=str(raw)), pairing, by_path=True
    )


@pytest.mark.parametrize("build", BUILDS)
async def test_a_jobs_case_answers_as_before_and_keeps_its_hint(
    state_no_sim: SessionState, work_dir: Path, build: str
):
    """By job, the finished run gives its values. The rerun is refused with the
    facts and ways on of a read by path, and with the job's hint."""
    make_experiment_job(state_no_sim, job_id="exp_ok", raw=_stage(work_dir, build, "raw/tran"))
    rerun = _stage(work_dir, build, "raw/rerun_refused")
    make_experiment_job(state_no_sim, job_id="exp_rerun", raw=rerun)
    whole = await _each(state_no_sim, job_id="exp_ok")
    assert all(answer.refusal is None for answer in whole.values()), whole
    assert dict(_rows(whole["measurements"])) == _TRAN[build]
    found = await _each(state_no_sim, job_id="exp_rerun")
    _assert_refused_as_another_runs(found, _pairing(build, _REASONS[build]), by_path=False)
    for route in _VIEWS:
        assert 'jobs(action="status"' in (found[route].hint or ""), route


async def test_with_the_pairing_check_off_the_refused_runs_log_is_read_and_said_unchecked(
    unpaired_state_no_sim: SessionState, work_dir: Path
):
    """The way on a refusal names, sent: the log is read, it holds no
    measurement, and each log reader says that whose log it is was not
    checked, so the switch is never silent."""
    raw = _stage(work_dir, LT26, "raw/rerun_refused")
    found = await _each(unpaired_state_no_sim, path=str(raw))
    for route in _LOG_READERS:
        answer = found[route]
        assert answer.refusal is None, (route, answer.refusal)
        said = answer.said()
        assert said["log_pairing_not_checked"] == "check_off", (route, said)
        assert said["run_end_unknown"] == "log_not_paired", (route, said)
    assert _rows(found["measurements"]) == []
    # The recipe takes no value from this log, and fails; it says the same.
    assert (found["recipe"].refusal or "").startswith("No .MEAS results in log:")
    assert found["recipe"].said() == found["measurements"].said()
    # Where the log gives values, every route says so beside them.
    whole = await _each(unpaired_state_no_sim, path=str(_stage(work_dir, LT26, "raw/tran")))
    for route, answer in whole.items():
        assert answer.refusal is None, (route, answer.refusal)
        assert answer.said()["log_pairing_not_checked"] == "check_off", (route, answer.said())


async def test_with_the_pairing_check_off_a_jobs_case_read_from_another_runs_log_says_it_was_not_checked(
    unpaired_state_no_sim: SessionState, work_dir: Path
):
    """The switch is no more silent by job than by path: a log of another run
    in the place of a case's own gives its values, with what was not checked."""
    raw = _stage(work_dir, LT26, "raw/rerun_refused")
    shutil.copyfile(rec.recorded(LT26, "raw/step_tran.log"), raw.with_suffix(".log"))
    make_experiment_job(unpaired_state_no_sim, job_id="exp_off", raw=raw)
    by_job = await _each(unpaired_state_no_sim, job_id="exp_off")
    by_path = await _each(unpaired_state_no_sim, path=str(raw))
    for route in _ROUTES:
        for answer in (by_job[route], by_path[route]):
            assert answer.refusal is None, (route, answer.refusal)
            assert answer.said()["log_pairing_not_checked"] == "check_off", route
    assert _rows(by_job["measurements"]) == _rows(by_path["measurements"]) != []


async def test_with_the_pairing_check_off_an_analysis_of_many_runs_says_so_once(
    unpaired_state_no_sim: SessionState, work_dir: Path
):
    """Every run's log has a name of its own; the statement is about them all."""
    first = _stage(work_dir, LT26, "raw/tran")
    second = first.with_name("y.raw")
    for suffix in (".raw", ".log"):
        shutil.copyfile(first.with_suffix(suffix), second.with_suffix(suffix))
    for job_id, raw in (("exp_one", first), ("exp_two", second)):
        make_experiment_job(unpaired_state_no_sim, job_id=job_id, raw=raw)
    reply = await dispatched(
        unpaired_state_no_sim,
        "analyze_results",
        sources=[{"job_id": "exp_one"}, {"job_id": "exp_two"}],
        recipes=[{"key": "m", "metric": "measurements"}],
    )
    assert len(reply["results"]["m"]["values"]) == 2
    codes = [entry["code"] for entry in reply["observations"]]
    assert codes.count("log_pairing_not_checked") == 1, reply["observations"]


# --------------------------------------------------------------------------
# A results file that does not name its simulator
# --------------------------------------------------------------------------

#: The way on, as the observation words it, in the form each route takes it.
_GIVE_DIALECT = "give dialect to have the pairing checked"


@pytest.mark.parametrize("name", ["op_device_params", "tran_killed"])
async def test_the_dialect_the_observation_asks_for_has_the_pairing_checked_on_every_route(
    state_no_sim: SessionState, work_dir: Path, name: str
):
    """An ngspice raw names no simulator. Each reader's advice is followed on
    that reader: with its own log beside it, nothing is left unchecked; with
    another run's, that log is refused, where without ``dialect`` its values
    are given."""
    raw = _alone(work_dir / "ng", f"{name}.raw", FIXTURES_DIR / f"ngspice_runs/{name}.raw")
    log = raw.with_suffix(".log")
    shutil.copyfile(FIXTURES_DIR / f"ngspice_runs/{name}.log", log)
    for route, answer in (await _each(state_no_sim, path=str(raw))).items():
        (said,) = [o for o in answer.observations if o["code"] == "log_pairing_not_checked"]
        assert _GIVE_DIALECT in said["detail"], route
    for route, answer in (await _each(state_no_sim, path=str(raw), dialect="ngspice")).items():
        assert "log_pairing_not_checked" not in answer.said(), (route, answer.said())
        assert "simulator_not_known" not in answer.said().values(), (route, answer.said())
        if route != "recipe":  # The log holds no measurement.
            assert answer.refusal is None, (route, answer.refusal)
    shutil.copyfile(rec.recorded(LT26, "raw/tran.log"), log)
    unchecked = await _each(state_no_sim, path=str(raw))
    assert dict(_rows(unchecked["measurements"])) == _TRAN[LT26]
    for route, answer in (await _each(state_no_sim, path=str(raw), dialect="ngspice")).items():
        assert "Read the log that is there on its own" in (answer.refusal or ""), (route, answer)


async def test_the_dialect_given_beside_a_job_has_its_log_checked_on_every_route(
    state_no_sim: SessionState, work_dir: Path
):
    """A job that recorded no simulator, whose ngspice raw names none either,
    with another run's log in the place of its own: ``dialect`` tells."""
    raw = _alone(work_dir / "ng", "x.raw", FIXTURES_DIR / "ngspice_runs/tran_killed.raw")
    shutil.copyfile(rec.recorded(LT26, "raw/tran.log"), raw.with_suffix(".log"))
    job = make_experiment_job(state_no_sim, job_id="exp_ng", raw=raw)
    job.simulator = ""
    for route, answer in (await _each(state_no_sim, job_id="exp_ng")).items():
        assert answer.refusal is None, (route, answer.refusal)
    found = await _each(state_no_sim, job_id="exp_ng", dialect="ngspice")
    for route, answer in found.items():
        assert "Read the log that is there on its own" in (answer.refusal or ""), (route, answer)


async def test_the_python_log_readers_refuse_a_dialect_that_names_no_simulator(
    state_no_sim: SessionState, work_dir: Path
):
    raw = _stage(work_dir, LT26, "raw/tran")
    for route in _CALLS:
        answer = await _read(state_no_sim, route, path=str(raw), dialect="spice3")
        assert answer.refusal == "dialect must be ltspice, ngspice, qspice, xyce or None", route


# --------------------------------------------------------------------------
# No log where the results file's log is looked for
# --------------------------------------------------------------------------


def _alone(folder: Path, name: str, source: Path) -> Path:
    folder.mkdir()
    target = folder / name
    shutil.copyfile(source, target)
    return target


@pytest.mark.parametrize(
    ("name", "recorded", "looked_for"),
    [
        pytest.param("x.raw", rec.recorded(LT26, "raw/tran.raw"), "x.log", id="26-raw"),
        pytest.param("x.raw", rec.recorded(XVII, "raw/tran.raw"), "x.log", id="17-raw"),
        pytest.param("x.fra_1.raw", rec.recorded(LT26, "raw/fra.fra_1.raw"), "x.log", id="fra"),
        pytest.param("x.cir", INPUTS / "raw/tran.cir", "x.log", id="deck"),
        pytest.param("run.out", rec.recorded(LT26, "raw/tran.log"), "run.log", id="log-as-out"),
    ],
)
async def test_a_results_file_with_no_log_is_refused_and_its_log_given_by_path_answers(
    state_no_sim: SessionState, work_dir: Path, name: str, recorded: Path, looked_for: str
):
    """No route answers with an empty table: each names the log looked for, says
    the suffix rule, and names two ways on. The second, the log given by its
    own path, is sent here."""
    named = _alone(work_dir / "alone", name, recorded)
    log = named.with_name(looked_for)
    for route, answer in (await _each(state_no_sim, path=str(named))).items():
        assert answer.refusal is not None, route
        assert f"No log is at {log}. " in answer.refusal, (route, answer.refusal)
        assert answer.refusal.endswith(say("results_log_missing")), (route, answer.refusal)
        assert ("(log_unread)" in answer.refusal) is (route in _MEASURING), route
        assert answer.hint is None, (route, answer.hint)
        assert "job" not in answer.refusal, route
    # "give the log by a path that ends in .log or .fail"
    for suffix in (".log", ".fail"):
        elsewhere = named.with_name(f"kept{suffix}")
        shutil.copyfile(rec.recorded(LT26, "raw/tran.log"), elsewhere)
        given = await _each(state_no_sim, path=str(elsewhere))
        assert dict(_rows(given["measurements"])) == _TRAN[LT26], suffix
        assert all(answer.refusal is None for answer in given.values()), given


@pytest.mark.parametrize(
    ("name", "recorded", "build"),
    [
        ("x.raw", rec.recorded(LT26, "raw/tran.raw"), LT26),
        ("x.raw", rec.recorded(XVII, "raw/tran.raw"), XVII),
        ("run.out", rec.recorded(LT26, "raw/tran.log"), LT26),
    ],
)
async def test_a_copy_of_the_log_at_the_name_looked_for_answers_the_same_request(
    state_no_sim: SessionState, work_dir: Path, name: str, recorded: Path, build: str
):
    """The refusal's first way on: the request is sent again unchanged."""
    named = _alone(work_dir / "alone", name, recorded)
    assert (await _read(state_no_sim, "measurements", path=str(named))).refusal is not None
    shutil.copyfile(rec.recorded(build, "raw/tran.log"), named.with_suffix(".log"))
    found = await _each(state_no_sim, path=str(named))
    assert all(answer.refusal is None for answer in found.values()), found
    assert dict(_rows(found["measurements"])) == _TRAN[build]


async def test_a_request_that_chose_a_plot_is_told_to_leave_it_out_beside_a_log(
    state_no_sim: SessionState, work_dir: Path
):
    """``analyze_results`` refuses ``plot_index`` beside a log, so a
    refusal of a request that sent one says to leave it out, for a missing log
    and for another run's; sent so, the log answers."""
    raw = _alone(work_dir / "alone", "x.raw", rec.recorded(LT26, "raw/tran.raw"))
    rerun = _stage(work_dir, LT26, "raw/rerun_refused")
    missing = await _read(state_no_sim, "recipe", path=str(raw), plot_index=0)
    other = await _read(state_no_sim, "recipe", path=str(rerun), plot_index=0)
    assert missing.refusal is not None and other.refusal is not None
    assert missing.refusal.endswith("ends in .log or .fail, without plot_index.")
    assert "Read the log that is there on its own, by its path and without plot_index, or" in other.refusal
    shutil.copyfile(rec.recorded(LT26, "raw/tran.log"), raw.with_name("kept.log"))
    answer = await _read(state_no_sim, "recipe", path=str(raw.with_name("kept.log")))
    assert answer.refusal is None, answer.refusal


@pytest.mark.parametrize("recorded", [True, False], ids=["file-gone", "none-recorded"])
async def test_a_jobs_case_with_no_log_is_refused_not_answered_with_an_empty_table(
    state_no_sim: SessionState, work_dir: Path, recorded: bool
):
    raw = _alone(work_dir / "alone", "x.raw", rec.recorded(LT26, "raw/tran.raw"))
    job = make_experiment_job(state_no_sim, job_id="exp_nolog", raw=raw)
    if not recorded:
        job.cases[0].log_file = None
    for route in _LOG_READERS:
        answer = await _read(state_no_sim, route, job_id="exp_nolog")
        assert answer.refusal is not None, route
        expected = (
            f"No log is at {raw.with_suffix('.log')}."
            if recorded
            else "Experiment case 'case-0000' has no log file."
        )
        assert answer.refusal.endswith(expected), (route, answer.refusal)


async def test_the_run_end_of_a_missing_log_is_no_log_to_a_raw_reader_and_simulator_not_known_to_a_log_reader(
    state_no_sim: SessionState, work_dir: Path
):
    """LTspice 26's raw header names no build. A reader of the raw knows the
    simulator from what it decoded; a reader of the log alone does not, so
    the two give the run's unknown end different reasons."""
    raw = _alone(work_dir / "alone", "x.raw", rec.recorded(LT26, "raw/tran.raw"))
    assert (await _read(state_no_sim, "recipe", path=str(raw))).said() == {
        "run_end_unknown": "no_log"
    }
    source = services.source_for_path(state_no_sim, str(raw))
    logs = await services.load_logs(source, state_no_sim)
    (entry,) = await services.log_read_observations(source, logs, state_no_sim)
    assert (entry["code"], entry["evidence"]["reason"]) == (
        "run_end_unknown",
        "simulator_not_known",
    )


@pytest.mark.parametrize("log_there", [True, False])
async def test_a_named_file_that_is_not_there_is_refused_even_when_its_log_is(
    state_no_sim: SessionState, work_dir: Path, log_there: bool
):
    """LTspice XVII wrote no raw for ``raw/op_killed``, and a log. Guards the
    check that the named file is there: without it, the log is read."""
    raw = work_dir / "x.raw"
    if log_there:
        shutil.copyfile(rec.recorded(XVII, "raw/op_killed.log"), raw.with_suffix(".log"))
    for route, answer in (await _each(state_no_sim, path=str(raw))).items():
        assert answer.code == "result_file_not_found", (route, answer)
        assert answer.refusal == f"No result file at {raw}", route
        assert answer.hint, route


# --------------------------------------------------------------------------
# Links beside the named file, with a sandbox
# --------------------------------------------------------------------------


def _sandboxed(state: SessionState, folder: Path) -> SessionState:
    config = dataclasses.replace(state.config, allowed_paths=[folder])
    return SessionState.create(config, available={})


async def test_no_answer_tells_whether_a_log_linked_outside_the_allowed_paths_exists(
    state_no_sim: SessionState, work_dir: Path, tmp_path_factory: pytest.TempPathFactory
):
    """``c.fra_1.log`` beside ``c.fra_1.raw`` is a link out of the sandbox.
    Every route refuses it the same way with and without its target."""
    inside = work_dir / "inside"
    raw = _alone(inside, "c.fra_1.raw", rec.recorded(LT26, "raw/fra.fra_1.raw"))
    target = tmp_path_factory.mktemp("outside") / "private.log"
    symlink_or_skip(raw.with_suffix(".log"), target)
    state = _sandboxed(state_no_sim, inside)
    absent = await _each(state, path=str(raw))
    shutil.copyfile(rec.recorded(LT26, "raw/fra.log"), target)
    present = await _each(state, path=str(raw))
    assert present == absent
    for route, answer in present.items():
        assert "is outside allowed directories" in (answer.refusal or ""), (route, answer)


async def test_no_answer_tells_whether_a_results_file_linked_outside_the_allowed_paths_exists(
    state_no_sim: SessionState, work_dir: Path, tmp_path_factory: pytest.TempPathFactory
):
    """An XVII log read alone takes its build from the raw beside it. A link
    out of the sandbox is not read for it."""
    inside = work_dir / "inside"
    log = _alone(inside, "c.log", rec.recorded(XVII, "raw/tran.log"))
    target = tmp_path_factory.mktemp("outside") / "private.raw"
    symlink_or_skip(log.with_suffix(".raw"), target)
    state = _sandboxed(state_no_sim, inside)
    absent = await _each(state, path=str(log))
    shutil.copyfile(rec.recorded(XVII, "raw/tran.raw"), target)
    present = await _each(state, path=str(log))
    for route in _ROUTES:
        assert present[route].said() == absent[route].said(), route
        assert present[route].refusal is None, (route, present[route].refusal)


async def test_a_log_of_the_results_files_own_name_can_be_a_link_inside_the_allowed_paths(
    state_no_sim: SessionState, work_dir: Path
):
    """A link to a file there is read; one to a file that is not is the log
    looked for, and ``c.log``, another circuit's, is not read in its place."""
    inside = work_dir / "inside"
    raw = _alone(inside, "c.op.raw", rec.recorded(LT26, "raw/tran.raw"))
    shutil.copyfile(rec.recorded(LT26, "raw/step_tran.log"), inside / "c.log")
    symlink_or_skip(raw.with_suffix(".log"), inside / "kept.txt")
    state = _sandboxed(state_no_sim, inside)
    for route, answer in (await _each(state, path=str(raw))).items():
        assert f"No log is at {raw.with_suffix('.log')}." in (answer.refusal or ""), route
    shutil.copyfile(rec.recorded(LT26, "raw/tran.log"), inside / "kept.txt")
    found = await _each(state, path=str(raw))
    assert all(answer.refusal is None for answer in found.values()), found
    assert dict(_rows(found["measurements"])) == _TRAN[LT26]


# --------------------------------------------------------------------------
# Results files whose log holds no measurement, or whose pairing is not known
# --------------------------------------------------------------------------


def _stage_deck(work_dir: Path) -> Path:
    deck = _alone(work_dir / "deck", "x.cir", INPUTS / "raw/tran.cir")
    shutil.copyfile(rec.recorded(LT26, "raw/tran.log"), deck.with_suffix(".log"))
    return deck


def _stage_fra(work_dir: Path) -> Path:
    folder = work_dir / "fra"
    folder.mkdir()
    for name in ("fra.raw", "fra.fra_1.raw", "fra.log"):
        shutil.copyfile(rec.recorded(LT26, f"raw/{name}"), folder / name)
    return folder / "fra.fra_1.raw"


def _stage_ngspice(work_dir: Path) -> Path:
    raw = _alone(work_dir / "ng", "x.raw", FIXTURES_DIR / "ngspice_runs/op_device_params.raw")
    shutil.copyfile(
        FIXTURES_DIR / "ngspice_runs/op_device_params.log", raw.with_suffix(".log")
    )
    return raw


_NOT_ENDED = {"run_not_ended": "log_has_no_end"}
_UNPAIRED = {"log_pairing_not_checked": "raw_names_no_run", "run_end_unknown": "log_not_paired"}


@pytest.mark.parametrize(
    ("stage", "said"),
    [
        *(
            pytest.param(lambda d, b=b, c=c: _stage(d, b, c), _NOT_ENDED, id=f"{b}-{c}")
            for b in BUILDS
            for c in ("raw/tran_meas_killed", "raw/ac_killed")
        ),
        pytest.param(lambda d: _stage(d, LT26, "raw/op_killed"), _UNPAIRED, id="26-empty-raw"),
        pytest.param(
            _stage_ngspice,
            {
                "log_pairing_not_checked": "simulator_unknown",
                "run_end_unknown": "simulator_not_known",
            },
            id="ngspice",
        ),
        pytest.param(_stage_fra, {}, id="fra"),
    ],
)
async def test_a_results_file_whose_log_holds_no_measurement_says_so_and_what_was_not_known(
    state_no_sim: SessionState, work_dir: Path, stage: Any, said: dict[str, str]
):
    """The view and the Python call give no row and the same observations: the
    run's end, and a pairing that could not be checked. The recipe fails, as
    a recipe with nothing to give does."""
    raw = stage(work_dir)
    found = await _each(state_no_sim, path=str(raw))
    for route in _VIEWS:
        assert found[route].data["section"]["status"] == "absent", (route, found[route])
    for route in (*_VIEWS, "api.measurements"):
        assert found[route].said() == said, (route, found[route])
    assert found["measurements"].observations == found["api.measurements"].observations
    assert found["api.measurements"].data.get("measurements", {}) == {}
    assert said.items() <= found["api.device_op_points"].said().items()
    assert (found["recipe"].refusal or "").startswith("No .MEAS results in log:")


async def test_a_deck_with_a_log_beside_it_gives_the_logs_values_and_says_they_are_unpaired(
    state_no_sim: SessionState, work_dir: Path
):
    found = await _each(state_no_sim, path=str(_stage_deck(work_dir)))
    assert dict(_rows(found["measurements"])) == _TRAN[LT26]
    for route, answer in found.items():
        assert answer.refusal is None, (route, answer.refusal)
        assert _UNPAIRED.items() <= answer.said().items(), (route, answer.said())
    assert found["measurements"].observations == found["api.measurements"].observations


# --------------------------------------------------------------------------
# The rule is asked in one place
# --------------------------------------------------------------------------

#: Every scope that builds a source by hand, with why it may: none is given a
#: path by a caller but the two of ``services`` that resolve one.
_SOURCE_BUILDERS = {
    ("lib/services.py", "source_for_path"): "a caller's log, by the suffix rule",
    ("lib/services.py", "source_for_raw_path"): "a caller's results file, with its run's log",
    ("lib/services.py", "source_for_run"): "a job's case",
    ("lib/services.py", "read_steps"): "a job's case",
    ("lib/experiment_runner.py", "ExperimentRunner._read_measurements"): "a job's case",
    ("lib/experiment_runner.py", "ExperimentRunner._with_logs"): "a job's case",
    (
        "lib/experiment_runner.py",
        "ExperimentRunner._submit_case_under_cancel_gate.completion_logs",
    ): "a job's case",
    ("tools/analyze.py", "_verify_direct_sources"): "the files a stored result was read from",
    ("tools/analyze.py", "_deserialize_runs"): "the files a stored result was read from",
}

#: Every scope that takes a caller's path as a results file whatever its
#: suffix: the readers of a raw's own points.
_RAW_ONLY = {
    ("lib/services.py", "source_for_path"),
    ("lib/services.py", "resolve_analysis_source"),
    ("api/_primitives.py", "load_raw_result"),
    ("tools/analysis.py", "_direct_source"),
    ("tools/inspect_tools.py", "_results_page"),
}


def _named(node: ast.AST) -> str | None:
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)


def test_a_log_alone_is_read_from_a_callers_path_only_through_the_suffix_rule():
    """A second way to turn a caller's path into a source would read a results
    file as a log again. Fails for a new scope that builds a source or takes a
    path as a results file without asking ``source_for_path``."""
    builders: set[tuple[str, str]] = set()
    raw_only: set[tuple[str, str]] = set()
    for path, tree in modules().items():
        for scope, nodes in scopes(tree):
            for node in nodes:
                if isinstance(node, ast.Call) and _named(node.func) == "AnalysisSource":
                    builders.add((path, scope))
                if _named(node) in {"source_for_raw_path", "resolve_analysis_source"}:
                    raw_only.add((path, scope))
    assert builders == set(_SOURCE_BUILDERS)
    assert raw_only == _RAW_ONLY
