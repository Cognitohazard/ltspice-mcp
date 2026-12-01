"""Every reader of a page sends what it sent before the readers were joined.

The cursors of ``verify_circuit`` (``findings_cursor``), ``analyze_results``
(``continue`` and ``include.per_run.cursor``), ``jobs(action="list")`` and
``jobs(action="runs")`` are read by one reader (``_base.read_page``). Moving
a tool onto it must change no reply of a working request, so each first reply
and every page read from it is checked here against the record of the
replies those calls gave before the move (``tests/fixtures/page_readers_record.json``),
with a ``run_experiments`` receipt whose run rows are cut beside them.

What differs between machines is replaced before the comparison: the working
directory and the store by placeholders, each id made from a hash or a clock by
its order of appearance, each cursor by the body it carries, and each time by
``<time>``. The working directory has the same length on every machine, so
the size of each reply, and with it where a list is cut, is the recorded one.

Record again with ``LTSPICE_MCP_RECORD_PAGE_READERS=1`` after a deliberate
change to one of these replies; ``git diff`` then shows what changed.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib import recent
from ltspice_mcp.lib.cursor_codec import CursorError, decode_cursor
from ltspice_mcp.state import SessionState
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    dispatched,
    make_experiment_job,
    recorded_fixture_simulator,
    stage_recorded_fixture,
    submit_experiment,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason=(
        "the record holds POSIX paths; a Windows path escapes its separators, which "
        "changes each reply's size and so where its lists are cut"
    ),
)

_RECORD = FIXTURES_DIR / "page_readers_record.json"
_RECORDING = os.environ.get("LTSPICE_MCP_RECORD_PAGE_READERS") == "1"

#: The length of the working directory's path on every machine.
_WORK_LENGTH = 72

_TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
#: Ids made from a hash or a clock: a stored answer's, a result set's and a
#: submitted job's.
_MADE_ID = re.compile(r"(?:sa|rs)_[0-9a-f]{32}|exp_[a-z]+_\d{10}_[0-9a-f]{8}")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{40,}")

_GRID_DECK = "* grid\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n"


@pytest.fixture
def work_dir() -> Iterator[Path]:
    """A working directory whose resolved path is ``_WORK_LENGTH`` characters
    long.

    The session resolves its working directory, so the length is measured on
    the resolved path: a temporary folder reached through a symbolic link (on
    macOS, ``/var`` is ``/private/var``) is longer once resolved.
    """
    base = Path(tempfile.mkdtemp(prefix="pr")).resolve()
    room = _WORK_LENGTH - len(str(base)) - 1
    if room < 1:
        shutil.rmtree(base)
        pytest.skip(f"the temporary folder {base} is too long for a path of {_WORK_LENGTH}")
    work = base / ("w" * room)
    work.mkdir()
    try:
        yield work
    finally:
        shutil.rmtree(base, ignore_errors=True)


class _Normal:
    """Replaces what differs between machines and runs in a reply."""

    def __init__(self, places: dict[str, str]) -> None:
        self.places = sorted(places.items(), key=lambda item: -len(item[0]))
        self.ids: dict[str, str] = {}

    def _id(self, match: re.Match[str]) -> str:
        return self.ids.setdefault(match.group(0), f"<id:{len(self.ids) + 1}>")

    def _cursor(self, match: re.Match[str]) -> str:
        try:
            body = decode_cursor(match.group(0))
        except CursorError:
            return match.group(0)
        return "<cursor:" + json.dumps(self.value(body), sort_keys=True) + ">"

    def text(self, text: str) -> str:
        for place, name in self.places:
            text = text.replace(place, name)
        text = _TOKEN.sub(self._cursor, text)
        text = _MADE_ID.sub(self._id, text)
        return _TIME.sub("<time>", text)

    def value(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {self.text(key): self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, str):
            return self.text(value)
        return value


def _normal(state: SessionState, replies: list[dict[str, Any]]) -> list[Any]:
    normal = _Normal(
        {
            str(state.store.root): "<store>",
            str(state.working_dir): "<work>",
        }
    )
    return [normal.value(reply) for reply in replies]


def _check(name: str, state: SessionState, replies: list[dict[str, Any]]) -> None:
    """The replies, as recorded under ``name``: recorded now when recording."""
    seen = _normal(state, replies)
    record = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.exists() else {}
    if _RECORDING:
        record[name] = seen
        _RECORD.write_text(
            json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return
    assert name in record, f"no record of {name}; run with LTSPICE_MCP_RECORD_PAGE_READERS=1"
    assert seen == record[name], "\n".join(_differences(seen, record[name], ""))


def _differences(seen: Any, recorded: Any, where: str) -> list[str]:
    """Where ``seen`` differs from ``recorded``, one line per place."""
    if isinstance(seen, dict) and isinstance(recorded, dict):
        return [
            line
            for key in sorted(seen.keys() | recorded.keys())
            for line in _differences(seen.get(key), recorded.get(key), f"{where}/{key}")
        ]
    if isinstance(seen, list) and isinstance(recorded, list) and len(seen) == len(recorded):
        return [
            line
            for index, (one, other) in enumerate(zip(seen, recorded, strict=True))
            for line in _differences(one, other, f"{where}/{index}")
        ]
    return [] if seen == recorded else [f"{where}: {seen!r} != recorded {recorded!r}"[:400]]


async def _pages(
    state: SessionState, tool: str, first: dict[str, Any], pointer: str, **arguments: Any
) -> list[dict[str, Any]]:
    """``first`` and every page read on from its cut entry at ``pointer``,
    each read with ``arguments`` and the cursor under the name the tool takes."""
    replies = [first]
    entry = first["cut"][pointer]
    while "next" in entry:
        cursor = entry["next"]
        if tool == "verify_circuit":
            page = await dispatched(state, tool, findings_cursor=cursor, **arguments)
        elif tool == "analyze_results":
            page = await dispatched(
                state,
                tool,
                **{"continue": {"result_set_id": first["result_set_id"], "cursor": cursor}},
            )
        else:
            page = await dispatched(state, tool, cursor=cursor, **arguments)
        replies.append(page)
        entry = page["cut"][pointer]
    return replies


@pytest.mark.asyncio
async def test_verify_findings_pages_are_the_recorded_ones(state_no_sim: SessionState):
    cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(90))
    deck = state_no_sim.working_dir / "ohms.cir"
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    replies = await _pages(state_no_sim, "verify_circuit", first, "/findings", path=str(deck))
    assert len(replies) > 2
    _check("verify_circuit findings_cursor", state_no_sim, replies)


def _analysis_job(state: SessionState, count: int) -> str:
    raw = stage_recorded_fixture(state.working_dir, "ltspice_tran_rc")
    return make_experiment_job(state, job_id="exp_rows", count=count, raw=raw).job_id


def _analysis_request(job_id: str, **per_run: Any) -> dict[str, Any]:
    return {
        "sources": [{"job_id": job_id, "label": "dut"}],
        "recipes": [{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        "include": {"per_run": per_run or True},
    }


@pytest.mark.asyncio
async def test_analyze_results_pages_by_continue_are_the_recorded_ones(
    state_no_sim: SessionState,
):
    state_no_sim.config.default_budget = 0
    job_id = _analysis_job(state_no_sim, 120)
    first = await dispatched(state_no_sim, "analyze_results", **_analysis_request(job_id))
    replies = await _pages(state_no_sim, "analyze_results", first, "/results/v/per_run/items")
    assert len(replies) == 3
    _check("analyze_results continue", state_no_sim, replies)


@pytest.mark.asyncio
async def test_analyze_results_pages_by_per_run_cursor_are_the_recorded_ones(
    state_no_sim: SessionState,
):
    state_no_sim.config.default_budget = 0
    job_id = _analysis_job(state_no_sim, 80)
    first = await dispatched(state_no_sim, "analyze_results", **_analysis_request(job_id))
    cursor = first["results"]["v"]["per_run"]["next_cursor"]
    page = await dispatched(
        state_no_sim, "analyze_results", **_analysis_request(job_id, cursor=cursor)
    )
    _check("analyze_results include.per_run.cursor", state_no_sim, [first, page])


@pytest.mark.asyncio
async def test_jobs_list_pages_are_the_recorded_ones(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state_no_sim.working_dir / "recent-state"))
    for index in range(3):
        circuit = state_no_sim.working_dir / f"c{index}.cir"
        circuit.write_text(_GRID_DECK)
        await asyncio.to_thread(recent.touch, circuit)
    first = await dispatched(state_no_sim, "jobs", action="list", limit=1)
    replies = await _pages(state_no_sim, "jobs", first, "/items", action="list", limit=1)
    assert len(replies) == 3
    _check("jobs list cursor", state_no_sim, replies)


@pytest.mark.asyncio
@pytest.mark.parametrize("run_fields", [None, ["case_id", "status", "raw"]])
async def test_jobs_runs_pages_are_the_recorded_ones(
    state_no_sim: SessionState, run_fields: list[str] | None
):
    state_no_sim.config.default_budget = 0
    job = make_experiment_job(state_no_sim, job_id="exp_runs", count=120)
    extra: dict[str, Any] = {} if run_fields is None else {"run_fields": run_fields}
    first = await dispatched(state_no_sim, "jobs", action="runs", job_id=job.job_id, **extra)
    replies = await _pages(
        state_no_sim, "jobs", first, "/items", action="runs", job_id=job.job_id, **extra
    )
    assert len(replies) == 3
    _check(f"jobs runs cursor, run_fields {run_fields}", state_no_sim, replies)


@pytest.mark.asyncio
async def test_a_run_receipt_cut_over_its_rows_is_the_recorded_one(
    state_with_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    recorded_fixture_simulator(monkeypatch)
    state_with_sim.config.default_budget = 0
    deck = state_with_sim.working_dir / "grid.cir"
    deck.write_text(_GRID_DECK)
    payload: dict[str, Any] = {
        "request_id": "grid-receipt",
        "circuits": [{"path": str(deck), "id": "dut"}],
        "execution": {"wait_s": LIVENESS_S},
        "variations": [
            {
                "kind": "assign",
                "assign": {
                    "R1": [f"{i}k" for i in range(1, 17)],
                    "C1": ["1u", "2u"],
                    "V1": ["1", "2"],
                },
            }
        ],
    }
    _is_error, receipt = await submit_experiment(state_with_sim, payload)
    if receipt["status"] != "completed":
        job = state_with_sim.all_jobs[receipt["job_id"]]
        runner = state_with_sim.runners.get_experiment_runner_for(job)
        assert runner is not None
        await asyncio.wait_for(runner.settled(job), LIVENESS_S)
        _is_error, receipt = await submit_experiment(state_with_sim, payload)
    assert receipt["status"] == "completed"
    assert receipt["cut"]["/runs/items"]["returned"] == 50
    _check("run_experiments receipt", state_with_sim, [receipt])


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2, 50, None])
async def test_a_jobs_list_cursor_page_held_by_its_call_or_by_default_is_the_recorded_one(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch, limit: int | None
):
    """A list cursor's page holds as many groups as its own call's limit, or
    the default page size when the call sends none."""
    state_no_sim.config.default_budget = 0
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state_no_sim.working_dir / "recent-state"))
    for index in range(60):
        circuit = state_no_sim.working_dir / f"c{index:02d}.cir"
        circuit.write_text(_GRID_DECK)
        recent.touch(circuit, cap=100)
    first = await dispatched(state_no_sim, "jobs", action="list", limit=1)
    held: dict[str, Any] = {} if limit is None else {"limit": limit}
    page = await dispatched(
        state_no_sim, "jobs", action="list", cursor=first["cut"]["/items"]["next"], **held
    )
    _check(f"jobs list cursor, limit {limit}", state_no_sim, [first, page])
