"""The ``summary`` of a run whose results file no read takes.

A run that failed part way, whose simulator was killed, or that met its time
limit produced no results: its job counts it as failed and no recipe reads
the file it may have left, so ``summary`` lists the case as missing, as every
recipe does (``services.case_unreadable``), and says beside it what the record
and the log say of how the run ended. ``results_hold_no_point`` is said
of a results file that was read and holds none
(``test_summary_of_a_run_without_points.py``), never of one that was not, and
a log read alone says nothing of a results file.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import experiment_store
from ltspice_mcp.lib.log_conditions import run_diagnostics
from ltspice_mcp.lib.log_parser import extract_log_diagnostics
from ltspice_mcp.lib.proc_kill import kill_simulator_by_token, simulator_executable_names
from ltspice_mcp.lib.raw_parser import read_partial_raw_progress
from ltspice_mcp.lib.services import run_producer
from ltspice_mcp.lib.simulator import detect_simulators
from ltspice_mcp.state import SessionState
from tests import _ltspice_recorded as rec
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    SyncApi,
    await_until,
    dispatched,
    ngspice_binary_raw,
    terminal_experiment,
)
from tests.test_killed_result_files import _read
from tests.test_run_end import _files_of, _stopped_job

_SUMMARY = {"key": "s", "metric": "summary"}
_RUN_ENDS = {"run_not_ended", "run_stopped_on_failure", "case_not_produced", "run_end_unknown"}
_STATS = {"key": "g", "metric": "signal_stats", "signal": "V(in)"}

#: ngspice stops on a time step failure at 1 ms of 5 ms.
_FAILS_PART_WAY = """* part way
V1 in 0 PULSE(0 1 1m 1n 1n 1m 2m)
R1 in a 1k
C1 a 0 1n
B1 b 0 V=sqrt(1e-3-time)*ln(1e-3-time)/(1.0001e-3-time)
R2 b 0 1k
.tran 1u 5m
.end
"""
#: 200 million points: it runs until something stops it.
_RUNS_ON = """* runs on
V1 in 0 SIN(0 1 1meg)
R1 in out 1k
C1 out 0 1n
.tran 0.1n 20m 0 0.1n
.end
"""
#: ngspice refuses the deck and writes no results file.
_REFUSED = """* refused
V1 in 0 1
R1 in out 1k
Q1 out in 0 nomodel
.tran 1u 1m
.end
"""


async def _through_both_doors(
    state: SessionState, source: dict[str, Any], recipes: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The reply of one ``analyze_results`` call as a tool, then in Python."""
    api = SyncApi(state)
    return [
        await dispatched(state, "analyze_results", sources=[source], recipes=recipes),
        await asyncio.to_thread(lambda: api.analyze_results(sources=[source], recipes=recipes)),
    ]


async def _says_the_case_is_missing(
    state: SessionState, job_id: str, failure: str, *, run_end: str | None
) -> None:
    """Each recipe, and both in one call, at both doors: the case is not
    analyzed, and its row names ``failure``, the code its job gave it. The
    summary alone says how the run ended with the code ``run_end``, and claims
    nothing of the results file."""
    source = {"job_id": job_id, "label": "j"}
    for recipes in ([_SUMMARY], [_STATS], [_SUMMARY, _STATS]):
        for reply in await _through_both_doors(state, source, recipes):
            assert "results_hold_no_point" not in json.dumps(reply), reply
            assert reply["outcome"] == "partial", reply
            assert reply["coverage"]["runs_analyzed"] == 0, reply
            (row,) = reply["coverage"]["missing_cases"]["items"]
            assert row["code"] == "raw_not_produced", row
            assert f"({failure})" in row["detail"], row
            if recipes == [_SUMMARY]:
                ends = [o for o in reply.get("observations", []) if o["code"] in _RUN_ENDS]
                assert [o["code"] for o in ends] == ([run_end] if run_end else []), reply
                for end in ends:
                    assert end["evidence"]["job_id"] == job_id, end
                    assert end["evidence"]["case_id"] == row["case_id"], end
                    assert "points" not in end["evidence"], end


# --------------------------------------------------------------------------
# Runs of ngspice
# --------------------------------------------------------------------------


@pytest.fixture
def ngspice_state(work_dir: Path) -> SessionState:
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice is not on PATH")
    config = ServerConfig(simulator="ngspice", working_dir=work_dir, allowed_paths=[work_dir])
    return SessionState.create(config, available=detect_simulators(config))


def _payload(work_dir: Path, deck: str, **execution: Any) -> dict[str, Any]:
    path = work_dir / "deck.cir"
    path.write_text(deck, encoding="utf-8")
    return {
        "request_id": "not-read",
        "circuits": [{"path": str(path), "id": "dut"}],
        "execution": execution,
        "lint": "off",
    }


def _points_left(state: SessionState, job_id: str) -> int | None:
    """The points of the results file at the job's one case's path."""
    job = state.job_registry.live[job_id].job
    raw = experiment_store.case_raw_path(job, job.cases[0])
    assert raw is not None
    try:
        progress = read_partial_raw_progress(raw, "ngspice")
    except FileNotFoundError:
        return None
    return progress.points if progress is not None else None


async def test_a_run_that_failed_part_way_is_missing_from_its_summary(
    ngspice_state: SessionState, work_dir: Path
):
    receipt = await terminal_experiment(
        ngspice_state, _payload(work_dir, _FAILS_PART_WAY, wait_s=30)
    )
    assert _points_left(ngspice_state, receipt["job_id"]), "the run left no point"
    await _says_the_case_is_missing(
        ngspice_state, receipt["job_id"], "execution_failed", run_end="run_stopped_on_failure"
    )


async def test_a_run_whose_simulator_was_killed_is_missing_from_its_summary(
    ngspice_state: SessionState, work_dir: Path
):
    submitted = await dispatched(
        ngspice_state, "run_experiments", **_payload(work_dir, _RUNS_ON, wait_s=0)
    )
    job_id = submitted["job_id"]
    await await_until(
        lambda: _points_left(ngspice_state, job_id), what="the running simulator to write a point"
    )
    case = ngspice_state.job_registry.live[job_id].job.cases[0]
    names = simulator_executable_names(ngspice_state.available_simulators["ngspice"])
    assert kill_simulator_by_token(case.run_token, names) >= 1
    ended = await dispatched(ngspice_state, "jobs", action="wait", job_id=job_id, wait_s=30)
    assert ended["status"] == "completed_with_failures", ended
    assert _points_left(ngspice_state, job_id), "the run left no point"
    await _says_the_case_is_missing(
        ngspice_state, job_id, "execution_failed", run_end="case_not_produced"
    )


async def test_a_run_that_met_its_time_limit_is_missing_from_its_summary(
    ngspice_state: SessionState, work_dir: Path
):
    receipt = await terminal_experiment(
        ngspice_state,
        _payload(
            work_dir, _RUNS_ON, wait_s=30, run_timeout_s=1
        ),  # timing: the limit the run must meet
    )
    await _says_the_case_is_missing(
        ngspice_state, receipt["job_id"], "run_timeout", run_end="run_not_ended"
    )


async def test_a_run_that_wrote_no_results_file_is_missing_from_its_summary(
    ngspice_state: SessionState, work_dir: Path
):
    receipt = await terminal_experiment(ngspice_state, _payload(work_dir, _REFUSED, wait_s=30))
    await _says_the_case_is_missing(
        ngspice_state, receipt["job_id"], "execution_failed", run_end="case_not_produced"
    )


# --------------------------------------------------------------------------
# What the file a failed run left has to hold
# --------------------------------------------------------------------------


#: XVII's log of a run it stopped on a time step failure.
_STEP_FAILURE = rec.recorded("ltspice17", "log/err_timestep.log")


def _failed_job(
    state: SessionState,
    simulator: str,
    failure: str,
    raw: bytes,
    *,
    log: Path | None = _STEP_FAILURE,
    cases: int = 1,
) -> str:
    """A job whose ``cases`` cases each failed with ``failure``, left ``raw`` at its
    results path and kept a copy of ``log``, classified as its runner does."""
    job = _stopped_job(state.working_dir, "exp_failed", simulator, ["failed"] * cases)
    for case in job.cases:
        left, case.log_file = _files_of(job, case, _STEP_FAILURE, log or _STEP_FAILURE)
        left.write_bytes(raw)
        case.log_diagnostics = dict(
            run_diagnostics(
                extract_log_diagnostics(case.log_file)["conditions"], run_producer(job, case)
            )
        )
        if log is None:
            case.log_file = None
        case.failure_code = failure
        case.error = "the run failed"
    job.status = "completed_with_failures"
    experiment_store.save_job(job)
    return job.job_id


def _without_a_point() -> bytes:
    return rec.recorded("ltspice17", "log/err_timestep.raw").read_bytes()


async def test_a_failed_run_whose_results_file_holds_no_point_is_summarised(
    state_no_sim: SessionState,
):
    """Guards the job record the refusals below are built from: unchanged but
    for one fact each, it is summarised from its log, so each refusal is for
    that fact."""
    job_id = _failed_job(state_no_sim, "LTspice", "convergence_failed", _without_a_point())
    for reply in await _through_both_doors(state_no_sim, {"job_id": job_id}, [_SUMMARY]):
        (row,) = reply["results"]["s"]["values"]
        assert row["value"]["results_hold_no_point"] is True, reply


async def test_a_run_that_produced_its_log_alone_is_summarised_from_it(
    state_no_sim: SessionState,
):
    """Its record names no results file, so none is read or spoken of."""
    job_id = _failed_job(state_no_sim, "LTspice", "", b"")
    job = experiment_store.load_job(job_id, state_no_sim.working_dir)
    assert job is not None
    (case,) = job.cases
    case.status, case.failure_code, case.error = "produced", None, None
    raw = experiment_store.case_raw_path(job, case)
    assert raw is not None
    raw.unlink()
    job.status = "completed"
    experiment_store.save_job(job)
    for reply in await _through_both_doors(state_no_sim, {"job_id": job_id}, [_SUMMARY]):
        assert reply["outcome"] == "complete", reply
        (row,) = reply["results"]["s"]["values"]
        assert "results_hold_no_point" not in row["value"], reply


async def test_a_stopped_run_whose_results_file_holds_no_point_is_missing(
    state_no_sim: SessionState,
):
    """The job stopped it, which its log does not say and its failure does."""
    job_id = _failed_job(state_no_sim, "LTspice", "run_timeout", _without_a_point())
    await _says_the_case_is_missing(state_no_sim, job_id, "run_timeout", run_end="run_not_ended")


@pytest.mark.parametrize(
    "said",
    [
        "",
        "Note: v9: has no value, DC 0 assumed\n",
        "No .measure possible in batch mode (-b) with -r rawfile set!\n",
        "Warning: singular matrix:  check node a\n",
        "Error: no such vector v(x)\n",
    ],
    ids=["nothing", "note", "measurement", "warning", "error"],
)
async def test_a_run_killed_before_its_first_point_is_missing(
    said: str, state_no_sim: SessionState, work_dir: Path
):
    """The files of the recorded killed run, its results file cut after the
    header, as a kill before the first point leaves it. Its log says nothing
    of why it ended, also when it holds a line ngspice goes on past, so a
    summary of the log would read as a whole run's."""
    raw = FIXTURES_DIR / "ngspice_runs" / "tran_killed.raw"
    header, data, _ = raw.read_bytes().partition(b"Binary:\n")
    log = work_dir / "killed.log"
    log.write_text(raw.with_suffix(".log").read_text(encoding="utf-8") + said, encoding="utf-8")
    job_id = _failed_job(
        state_no_sim, "NGspiceSimulator", "execution_failed", header + data, log=log
    )
    await _says_the_case_is_missing(
        state_no_sim, job_id, "execution_failed", run_end="case_not_produced"
    )


@pytest.mark.parametrize(
    ("build", "log"),
    [
        # Lines LTspice goes on past: a run killed after them ends its log there.
        ("ltspice17", "deck/element_grid_nothing_v"),
        ("ltspice26", "deck/element_grid_nothing_v"),
        # The recorded killed operating point: an empty results file.
        ("ltspice26", "raw/op_killed"),
    ],
)
async def test_an_ltspice_run_killed_before_its_first_point_is_missing(
    build: str, log: str, state_no_sim: SessionState, work_dir: Path
):
    """No line of its log says that LTspice ended the run."""
    written = rec.recorded(build, f"{log}.log").read_bytes()
    encoding = "utf-16-le" if written[1:2] == b"\0" else "utf-8"
    kept = [
        line
        for line in written.decode(encoding).splitlines(keepends=True)
        if not line.startswith("Total elapsed time")
    ]
    killed = work_dir / "killed.log"
    killed.write_bytes("".join(kept).encode(encoding))
    raw = _without_a_point() if build == "ltspice17" else b""
    job_id = _failed_job(state_no_sim, "LTspice", "execution_failed", raw, log=killed)
    await _says_the_case_is_missing(
        state_no_sim, job_id, "execution_failed", run_end="run_not_ended"
    )


@pytest.mark.parametrize("case_id", ["raw/fra_flist", "log/err_source_loop"])
async def test_a_run_ltspice_ended_without_a_point_is_summarised(
    case_id: str, state_no_sim: SessionState
):
    """Guards that the end line is enough, also beside a line no rule knows."""
    raw = rec.recorded("ltspice26", f"{case_id}.raw").read_bytes()
    log = rec.recorded("ltspice26", f"{case_id}.log")
    job_id = _failed_job(state_no_sim, "LTspice", "execution_failed", raw, log=log)
    for reply in await _through_both_doors(state_no_sim, {"job_id": job_id}, [_SUMMARY]):
        (row,) = reply["results"]["s"]["values"]
        assert row["value"]["results_hold_no_point"] is True, reply


async def test_a_failed_run_whose_file_holds_part_of_a_point_is_missing(
    state_no_sim: SessionState,
):
    """LTspice's count is 0 and bytes follow the header: a read says that the
    points were not read, not that there is none. The recorded killed sweep,
    cut inside its first point."""
    killed = rec.recorded("ltspice17", "raw/ac_killed.raw").read_bytes()
    data = "Binary:\n".encode("utf-16-le")
    cut = killed[: killed.index(data) + len(data) + 8]
    job_id = _failed_job(state_no_sim, "LTspice", "convergence_failed", cut)
    await _says_the_case_is_missing(
        state_no_sim, job_id, "convergence_failed", run_end="run_stopped_on_failure"
    )


async def test_a_failed_run_whose_first_plot_ended_is_missing(state_no_sim: SessionState):
    """The plot the file ends in holds no point, and the one before it does."""
    raw = ngspice_binary_raw([(1.0,)], ["V(in)"], plot="Operating Point", declared=1)
    raw += ngspice_binary_raw([], ["time", "V(in)"])
    job_id = _failed_job(state_no_sim, "NGspiceSimulator", "convergence_failed", raw)
    await _says_the_case_is_missing(
        state_no_sim, job_id, "convergence_failed", run_end="case_not_produced"
    )


async def test_a_failed_run_whose_text_file_holds_points_is_missing(state_no_sim: SessionState):
    """ngspice writes text when its startup file asks for it, as the Windows
    build's does, and the count of an unfinished plot is 0 there too, with
    its points after it."""
    job_id = _failed_job(
        state_no_sim, "NGspiceSimulator", "execution_failed", _text_header() + _TEXT_POINTS
    )
    await _says_the_case_is_missing(
        state_no_sim, job_id, "execution_failed", run_end="case_not_produced"
    )


async def test_the_summary_of_a_missing_run_relays_what_its_log_says_failed(
    state_no_sim: SessionState,
):
    """The log of a run left out is relayed as that of a run read is: the
    failed solve it names, or that it was not read."""
    raw = _text_header() + _TEXT_POINTS
    job_id = _failed_job(state_no_sim, "NGspiceSimulator", "execution_failed", raw)
    source = {"job_id": job_id, "label": "j"}
    for reply in await _through_both_doors(state_no_sim, source, [_SUMMARY]):
        relayed = [o["evidence"] for o in reply["observations"] if o["code"] == "solve_failure"]
        assert any("Time step too small" in item["log"] for item in relayed), reply
        assert all(item["runs"] == ["j"] for item in relayed), reply

    (log,) = [
        path for path in state_no_sim.working_dir.rglob("*") if path.suffix in {".log", ".fail"}
    ]
    log.unlink()
    for reply in await _through_both_doors(state_no_sim, source, [_SUMMARY]):
        assert reply["coverage"]["missing_cases"]["items"][0]["code"] == "raw_not_produced", reply
        assert "log_unread" in [o["code"] for o in reply["observations"]], reply


async def test_a_failed_run_that_left_no_log_is_missing(state_no_sim: SessionState):
    """Guards that a case whose summary would have nothing to say keeps its
    failure: its results file holds no point, and there is no log."""
    job_id = _failed_job(state_no_sim, "LTspice", "execution_failed", _without_a_point(), log=None)
    await _says_the_case_is_missing(state_no_sim, job_id, "execution_failed", run_end=None)


# --------------------------------------------------------------------------
# A text results file read by its path
# --------------------------------------------------------------------------

_TEXT_POINTS = b" 0\t0.0e+00\n\t1.0e+00\n\n 1\t1.0e-06\n\t2.0e+00\n\n"


def _text_header(encoding: str = "ascii") -> bytes:
    header = ngspice_binary_raw([], ["time", "V(in)"]).replace(b"Binary:", b"Values:")
    return header.decode("ascii").encode(encoding)


@pytest.mark.parametrize("encoding", ["ascii", "utf-16-le"])
async def test_a_text_file_that_declares_no_point_and_holds_some_is_said_not_to_be_read(
    encoding: str, state_no_sim: SessionState, work_dir: Path
):
    points = _TEXT_POINTS.decode("ascii").encode(encoding)
    raw = work_dir / "part.raw"
    raw.write_bytes(_text_header(encoding) + points)
    source = {"path": str(raw)}
    for reply in await _through_both_doors(state_no_sim, source, [_SUMMARY]):
        (row,) = reply["results"]["s"]["values"]
        assert row["value"]["results_not_read"] == {
            "code": "raw_count_not_written",
            "bytes_after_header": len(points),
        }, reply
        assert "results_hold_no_point" not in json.dumps(reply), reply
    for reply in await _through_both_doors(state_no_sim, source, [_STATS]):
        assert reply["outcome"] == "failed", reply
        (failure,) = reply["failures"]
        assert f"holds {len(points)} bytes of text after its header" in failure["message"], reply


@pytest.mark.parametrize("after", [b"", b"\n \r\n\t\n", _text_header()])
async def test_a_text_file_whose_plot_is_empty_holds_no_point(
    after: bytes, state_no_sim: SessionState, work_dir: Path
):
    """Nothing, blank lines or the next plot's header is no content of it."""
    raw = work_dir / "empty.raw"
    raw.write_bytes(_text_header() + after)
    for reply in await _through_both_doors(state_no_sim, {"path": str(raw)}, [_SUMMARY]):
        (row,) = reply["results"]["s"]["values"]
        assert row["value"]["results_hold_no_point"] is True, reply
        assert "results_not_read" not in row["value"], reply


def _text_file(work_dir: Path) -> Path:
    raw = work_dir / "part.raw"
    raw.write_bytes(_text_header() + _TEXT_POINTS)
    return raw


def _said_of_the_end(reply: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (o["code"], o["evidence"]["reason"])
        for o in reply["observations"]
        if o["code"] in _RUN_ENDS
    ]


async def _follow_the_refusal(state: SessionState, raw: Path) -> None:
    """The call the refusal of ``raw`` names, sent exactly as written, says
    that the run did not end; so does the call with the dialect."""
    api = SyncApi(state)
    source = {"path": str(raw), "dialect": "ngspice"}
    for refused in await _through_both_doors(state, source, [_STATS]):
        (failure,) = refused["failures"]
        named = re.search(r"analyze_results\((sources=.*), (recipes=.*)\)\.", failure["message"])
        assert named is not None, failure
        sources, recipes = (json.loads(part.partition("=")[2]) for part in named.groups())
        assert "dialect" not in sources[0], sources
        for asked in (sources, [source]):
            replies = [
                await dispatched(state, "analyze_results", sources=asked, recipes=recipes),
                await asyncio.to_thread(
                    lambda asked=asked, recipes=recipes: api.analyze_results(
                        sources=asked, recipes=recipes
                    )
                ),
            ]
            for reply in replies:
                assert _said_of_the_end(reply) == [("run_not_ended", "raw_declares_no_point")], (
                    reply
                )


async def test_the_call_a_text_file_refusal_names_says_the_run_did_not_end(
    state_no_sim: SessionState, work_dir: Path
):
    await _follow_the_refusal(state_no_sim, _text_file(work_dir))


@pytest.mark.parametrize(
    ("dialect", "said"),
    [
        (None, ("run_not_ended", "raw_declares_no_point")),
        ("ngspice", ("run_not_ended", "raw_declares_no_point")),
        ("xyce", ("run_end_unknown", "simulator_not_covered")),
        ("qspice", ("run_end_unknown", "simulator_not_covered")),
    ],
)
async def test_the_count_ngspice_writes_says_nothing_of_a_run_of_another_simulator(
    dialect: str | None, said: tuple[str, str], state_no_sim: SessionState, work_dir: Path
):
    """Beside a file of no known writer, which takes ngspice's rule."""
    source = {"path": str(_text_file(work_dir)), **({"dialect": dialect} if dialect else {})}
    for recipes in ([_SUMMARY], [_STATS], [_SUMMARY, _STATS]):
        for reply in await _through_both_doors(state_no_sim, source, recipes):
            assert _said_of_the_end(reply) == [said], reply
            if dialect in ("xyce", "qspice"):
                assert "ngspice writes" not in json.dumps(reply["observations"]), reply


def _text_run(work_dir: Path, deck: str) -> tuple[list[str], Path]:
    """The ngspice command that writes a text results file for ``deck``,
    outside any job, and that file."""
    program = shutil.which("ngspice")
    if program is None:
        pytest.skip("ngspice is not on PATH")
    circuit, raw = work_dir / "text.cir", work_dir / "text.raw"
    circuit.write_text(deck, encoding="utf-8")
    command = [program, "-n", "-D", "filetype=ascii", "-b", "-r", str(raw), str(circuit)]
    return command, raw


async def test_the_text_file_of_a_killed_ngspice_run_is_said_not_to_have_ended(
    state_no_sim: SessionState, work_dir: Path
):
    """Killed, not stopped on a failure: ngspice 47 writes the count of a plot
    it ends on a failure, and 42 does not."""
    command, raw = _text_run(work_dir, _RUNS_ON)

    def holds_points() -> bool:
        if not raw.exists():
            return False
        with raw.open("rb") as handle:
            return len(handle.read(4096).partition(b"Values:")[2].split()) > 3

    run = await asyncio.create_subprocess_exec(
        *command, cwd=work_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        await await_until(holds_points, what="ngspice to write a point as text")
        assert run.returncode is None, "the run ended before it was killed"
    finally:
        if run.returncode is None:
            run.kill()
        await run.wait()
    await _follow_the_refusal(state_no_sim, raw)


@pytest.mark.parametrize("card", [".tran 1u 1m", ".op", ".ac dec 5 1 1k", ".dc V1 0 1 0.1"])
async def test_the_text_file_of_a_run_ngspice_finished_declares_its_points(
    card: str, state_no_sim: SessionState, work_dir: Path
):
    """What the answer above rests on: a plot that ended has its count. Of a
    transient of ngspice 44 or later, whose header has a ``Command:`` line,
    the count does not show that it finished, and no log is beside this one."""
    deck = f"* whole\nV1 in 0 DC 1 AC 1\nR1 in out 1k\nC1 out 0 1n\n{card}\n.end\n"
    command, raw = _text_run(work_dir, deck)
    await asyncio.to_thread(
        subprocess.run,
        command,
        cwd=work_dir,
        capture_output=True,
        timeout=LIVENESS_S,
        check=False,
    )
    written = raw.read_bytes()
    assert b"Values:" in written
    counts_a_failure_too = card.startswith(".tran") and b"\nCommand:" in written
    said = [("run_end_unknown", "no_log")] if counts_a_failure_too else []
    source = {"path": str(raw), "dialect": "ngspice"}
    for reply in await _through_both_doors(state_no_sim, source, [_SUMMARY]):
        (row,) = reply["results"]["s"]["values"]
        assert row["value"]["point_count"] >= 1, reply
        assert _said_of_the_end(reply) == said, reply


@pytest.mark.parametrize("dialect", [None, "ngspice", "xyce", "qspice"])
async def test_every_reader_of_a_text_file_with_points_undeclared_refuses_it_alike(
    dialect: str | None, state_no_sim: SessionState, work_dir: Path
):
    raw = _text_file(work_dir)
    found = await _read(state_no_sim, raw, "V(in)", dialect=dialect)
    for route in ("inspect", "plot_waveform", "load_raw"):
        refusal = found[route]
        assert isinstance(refusal, str), (route, refusal)
        assert "raw_count_not_written" in refusal, (route, refusal)
        assert f"holds {len(_TEXT_POINTS)} bytes of text after its header" in refusal, route


# --------------------------------------------------------------------------
# Several runs left out
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("simulator", "failure", "code"),
    [
        ("LTspice", "execution_failed", "run_stopped_on_failure"),
        ("LTspice", "run_timeout", "run_not_ended"),
        ("NGspiceSimulator", "execution_failed", "case_not_produced"),
    ],
)
async def test_an_entry_for_several_runs_left_out_promises_no_fact_of_their_files(
    simulator: str, failure: str, code: str, state_no_sim: SessionState
):
    """No file was read, so what each holds is neither given nor promised."""
    if simulator == "LTspice":
        raw = rec.recorded("ltspice17", "raw/tran_killed.raw").read_bytes()
    else:
        raw = ngspice_binary_raw([(0.0, 1.0)], ["time", "V(in)"], declared=1)
    job_id = _failed_job(state_no_sim, simulator, failure, raw, cases=2)
    for reply in await _through_both_doors(state_no_sim, {"job_id": job_id}, [_SUMMARY]):
        (entry,) = [o for o in reply["observations"] if o["code"] in _RUN_ENDS]
        assert entry["code"] == code, entry
        assert len(entry["evidence"]["held"]) == 2, entry
        for held in entry["evidence"]["held"]:
            assert held["case_id"], held
            assert not {"points", "axis", "last_axis_value", "steps"} & set(held), held
        assert "file holds" not in entry["detail"], entry


async def test_an_entry_for_several_runs_read_names_what_their_files_hold(
    state_no_sim: SessionState, work_dir: Path
):
    """Guards the sentence where the files were read."""
    sources = []
    for name in ("a", "b"):
        raw = work_dir / f"{name}.raw"
        shutil.copyfile(FIXTURES_DIR / "ngspice_runs" / "tran_killed.raw", raw)
        sources.append({"path": str(raw), "dialect": "ngspice", "label": name})
    reply = await dispatched(state_no_sim, "analyze_results", sources=sources, recipes=[_SUMMARY])
    (entry,) = [o for o in reply["observations"] if o["code"] in _RUN_ENDS]
    assert all(held["points"] > 0 for held in entry["evidence"]["held"]), entry
    assert "What each run's file holds is in evidence.held." in entry["detail"], entry


# --------------------------------------------------------------------------
# A log read alone
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "suffix", "points"),
    [("ltspice17", ".log", "203"), ("ltspice26", ".log", "377"), ("ltspice26", ".fail", "377")],
)
async def test_the_summary_of_a_log_read_alone_says_nothing_of_a_results_file(
    build: str, suffix: str, points: str, state_no_sim: SessionState, work_dir: Path
):
    """The recorded run left a results file that holds points, which this read
    does not take."""
    assert rec.header_fields(build, "log/meas_trig")["No. Points"] == [points]
    log = work_dir / f"run{suffix}"
    shutil.copyfile(rec.recorded(build, "log/meas_trig.log"), log)
    for reply in await _through_both_doors(state_no_sim, {"path": str(log)}, [_SUMMARY]):
        (row,) = reply["results"]["s"]["values"]
        # What the log says is still given: LTspice's default temperature.
        assert row["value"]["temp_c"] == 27.0, reply
        assert "results_hold_no_point" not in json.dumps(reply), reply


@pytest.mark.parametrize("fields", [None, ["value"], ["value.temp_c"]])
@pytest.mark.parametrize(
    "case_id", ["tran_killed", "ac_killed", "tran_step_killed", "tran_meas_killed"]
)
async def test_the_summary_of_a_log_that_says_nothing_has_no_empty_value(
    case_id: str, fields: list[str] | None, state_no_sim: SessionState, work_dir: Path
):
    """XVII's log of a killed run, its results file beside it: the row names
    the run and leaves its value out, and the reply says how the run ended."""
    for suffix in (".log", ".raw"):
        shutil.copyfile(
            rec.recorded("ltspice17", f"raw/{case_id}{suffix}"), work_dir / f"k{suffix}"
        )
    source = {"path": str(work_dir / "k.log")}
    include: dict[str, Any] = {"include": {"fields": fields}} if fields else {}
    api = SyncApi(state_no_sim)
    for reply in [
        await dispatched(
            state_no_sim, "analyze_results", sources=[source], recipes=[_SUMMARY], **include
        ),
        await asyncio.to_thread(
            lambda: api.analyze_results(sources=[source], recipes=[_SUMMARY], **include)
        ),
    ]:
        (row,) = reply["results"]["s"]["values"]
        assert row["source"] == "k", row
        assert not [key for key, item in row.items() if item in ([], {})], row
        assert "value" not in row, row
        assert _said_of_the_end(reply) == [("run_not_ended", "log_has_no_end")], reply
