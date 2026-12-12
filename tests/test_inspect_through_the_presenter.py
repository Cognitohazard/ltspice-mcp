"""inspect answers through the reply presenter.

Each query computes its complete answer once; the presenter sends it whole
when it fits the reply's target, else stores it and cuts its lists, each cut
naming the cursor that reads on. A page is read from the stored answer, with
a statement when the files it was read from changed since. The Python API
reads the complete answers and never a cut.

The sheet under test is the benchmark's labelled RLC line (153 parts; net
``R0.2`` has 102 pins and 102 coordinates), with the benchmark's symbols
beside it. Every call goes through the server's dispatch with a real session,
or through the Python API's methods over the same session.
"""

from __future__ import annotations

import asyncio
import dataclasses
import itertools
import json
import os
import random
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import presenter
from ltspice_mcp.lib.continuation import PAGE_CALL, inspect_call
from ltspice_mcp.lib.cursor_codec import encode_cursor
from ltspice_mcp.lib.ltspice_window import OpenWindows
from ltspice_mcp.lib.presenter import Answer, present_many
from ltspice_mcp.lib.reply_cuts import schema_lists
from ltspice_mcp.lib.response_budget import BUDGET_MIN_TOKENS, estimate_tokens
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import inspect_tools
from tests._ltspice_recorded import recorded
from tests._ltspice_window import PID, a_window, as_ltspice_reads, put_windows, write_world
from tests.conftest import (
    FIXTURES_DIR,
    LIVENESS_S,
    SyncApi,
    dispatched,
    make_experiment_job,
    read_page_entry,
)
from tests.test_inspect_open_in_ltspice import lines, wires
from tests.test_presenter_fit_property import _over_only_at_its_floor

BENCHMARK = FIXTURES_DIR / "ltspice_recorded" / "inputs" / "benchmark"
SHEET = "rlc_line_labelled.asc"
SYMBOLS = (
    "cap", "current", "diode", "e", "g", "ind", "nmos", "nmos4", "pmos4", "res", "voltage",
)  # fmt: skip
PARTS, PINS, COORDINATES = 153, 102, 102
TARGET = 4000
STORED = "sa_"

#: The length of the working directory's resolved path, the same on every
#: machine, so a reply's size does not depend on where the temp folder is.
_WORK_LENGTH = 72


@pytest.fixture
def work_dir() -> Iterator[Path]:
    base = Path(tempfile.mkdtemp(prefix="pr")).resolve()
    room = _WORK_LENGTH - len(str(base)) - 1
    if room < 1:
        shutil.rmtree(base, ignore_errors=True)
        pytest.skip("the temp folder's path is longer than the fixed working path")
    work = base / ("w" * room)
    work.mkdir()
    try:
        yield work
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.fixture
def sheet(work_dir: Path) -> Path:
    """The labelled RLC line of the benchmark, with its symbols beside it."""
    for name in SYMBOLS:
        shutil.copyfile(BENCHMARK / f"{name}.asy", work_dir / f"{name}.asy")
    shutil.copyfile(BENCHMARK / SHEET, work_dir / SHEET)
    return work_dir / SHEET


def components(path: Path, **extra: Any) -> dict[str, Any]:
    return {"kind": "components", "path": str(path), "detail": "full", **extra}


def net(path: Path, **extra: Any) -> dict[str, Any]:
    return {"kind": "net", "path": str(path), "at": "R0.2", **extra}


SYMBOL_RES = {"kind": "symbol", "name": "res"}


async def inspect(state: SessionState, *queries: dict[str, Any], budget: int | None = None):
    arguments: dict[str, Any] = {"queries": list(queries)}
    if budget is not None:
        arguments["budget"] = budget
    return await dispatched(state, "inspect", **arguments)


def unindexed(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "index"}


def over_target(reply: dict[str, Any]) -> list[dict[str, Any]]:
    return [o for o in reply.get("observations", []) if o.get("code") == "budget_not_met"]


def stored_files(state: SessionState) -> list[Path]:
    folder = state.store.results_dir
    return sorted(folder.glob(f"{STORED}*.json")) if folder.is_dir() else []


def page_by_page(
    api: SyncApi, query: dict[str, Any], pointer: str = "/data/components"
) -> list[dict[str, Any]]:
    """The query's first entry and each page read on from its cut with the
    page call, through the API's raw-page door."""
    pages = [api.inspect(raw_page=True, queries=[query])["results"][0]]
    while "next" in pages[-1].get("cut", {}).get(pointer, {}):
        assert len(pages) < 200, "the cursor never ran out"
        cursor = pages[-1]["cut"][pointer]["next"]
        (entry,) = api.inspect(raw_page=True, queries=[{"kind": "page", "cursor": cursor}])[
            "results"
        ]
        assert entry["ok"], entry
        pages.append(entry["reply"])
    return pages


def count_dispatches(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each query the handler computes, by kind, through the real ``_dispatch``."""
    calls: list[str] = []
    real = inspect_tools._dispatch

    async def counted(query: Any, state: SessionState) -> dict[str, Any]:
        calls.append(query.kind)
        return await real(query, state)

    monkeypatch.setattr(inspect_tools, "_dispatch", counted)
    return calls


def not_shown_counts(entry: dict[str, Any]) -> dict[str, int]:
    """The counts of ``entries_not_shown``, summed over its groups."""
    counts: dict[str, int] = {}
    for group in entry.get("entries_not_shown", {}).values():
        for kind, n in group.get("counts", {}).items():
            counts[kind] = counts.get(kind, 0) + n
    return counts


def not_shown_entries(entry: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    """Every entry ``entries_not_shown`` names with ``kind``, in any group."""
    found: list[dict[str, Any]] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            if kind in value.get("kinds", ()):
                found.append(value)
            for key, inner in value.items():
                if key != "counts":
                    walk(inner)
        elif isinstance(value, list):
            for inner in value:
                walk(inner)

    walk(entry.get("entries_not_shown", {}))
    return found


async def first_reply(state: SessionState, sheet: Path) -> dict[str, Any]:
    return await inspect(state, components(sheet), net(sheet), SYMBOL_RES)


def page_query(cursor: str) -> dict[str, Any]:
    return {"kind": "page", "cursor": cursor}


def next_of(entry: dict[str, Any]) -> str:
    """The cursor of the one list a cut entry cut."""
    ((held),) = entry["cut"].values()
    return held["next"]


def cursor_of(entry: dict[str, Any], pointer: str = "/data/components") -> str:
    return entry["cut"][pointer]["next"]


# -- 1. a batch whose first query alone exceeds the target -------------------


async def test_a_first_query_over_the_target_is_cut_and_stored_and_its_neighbours_sent_whole(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while inspect pages components at a fixed size instead of
    cutting the complete answer to the target: no ``cut``, no stored answer."""
    reply = await first_reply(state_no_sim, sheet)

    first, second, third = reply["results"]
    assert set(first["cut"]) == {"/data/components"}
    cut = first["cut"]["/data/components"]
    k, c = cut["returned"], cut["next"]
    assert cut["total"] == PARTS
    assert 1 <= k < PARTS
    assert first["stored_answer"]["id"].startswith(STORED)
    data = first["data"]
    assert (data["detail"], data["total"]) == ("full", PARTS)
    assert len(data["components"]) == k
    # The hint names the page call once; the cursor stays in the cut entry.
    assert data["hint"].count(PAGE_CALL) == 1
    assert c not in data["hint"]
    for entry, query in ((second, net(sheet)), (third, SYMBOL_RES)):
        assert "cut" not in entry
        (alone,) = (await inspect(state_no_sim, query))["results"]
        assert unindexed(entry) == unindexed(alone)
    assert reply["outcome"] == "complete"
    assert estimate_tokens(reply, as_sent=True) <= TARGET


# -- 2. reading on rebuilds the list ----------------------------------------


def test_reading_on_from_the_cut_rebuilds_the_list_the_api_returns(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a page is a fresh fixed-size page of the query rather than a
    page of the stored answer: it carries no ``page_of`` and no ``cut``."""
    api = SyncApi(state_no_sim)
    query = components(sheet)
    pages = page_by_page(api, query)
    (whole,) = api.inspect(queries=[query])["results"]

    assert len(pages) > 1
    rows = [row for page in pages for row in page["data"]["components"]]
    assert rows == whole["data"]["components"]
    assert len(rows) == PARTS
    for page in pages[1:]:
        assert page["page_of"] == "/data/components"
        assert set(page["cut"]) == {"/data/components"}
        assert "offset" in page["cut"]["/data/components"]
        assert page["data"]["sha256"] == pages[0]["data"]["sha256"]
        assert "warnings" not in page["data"]
        assert "repeated_references" not in page["data"]


# -- 3. one failed query among cut ones -------------------------------------


async def test_a_failed_query_is_sent_whole_beside_two_cut_ones_that_keep_their_detail(
    state_no_sim: SessionState, sheet: Path, work_dir: Path
):
    """A tight target cuts the full rows; it does not lower ``detail`` to
    "list"."""
    missing = {"kind": "net", "path": str(work_dir / "missing.asc"), "at": "R1.1"}
    reply = await inspect(
        state_no_sim, components(sheet), missing, components(sheet, prefix="R"), budget=2000
    )

    first, failed, third = reply["results"]
    assert failed["ok"] is False
    assert "cut" not in failed
    for entry in (first, third):
        assert entry["ok"] is True
        assert "/data/components" in entry["cut"]
        assert entry["data"]["detail"] == "full"
    # Neither is cut while the other could be cut further: one of the two is
    # held at one row, and the other keeps the most rows that fit beside it.
    kept = sorted(entry["cut"]["/data/components"]["returned"] for entry in (first, third))
    assert kept[0] == 1, kept
    assert estimate_tokens(reply) <= 2000
    assert not over_target(reply)
    assert reply["outcome"] == "partial"
    assert reply["error_count"] == 1
    assert "1 of 3 queries failed" in reply["hint"]


async def test_a_short_list_beside_a_cut_one_leaves_the_cut_one_the_rows_that_fit(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while the size search stops when the reply with every list at one
    row is over the target: two repeated references held at one cost their
    ``cut`` entry, more than the row left out, so that measure is over targets
    many components fit, and one component is sent with no statement that
    the target was not met."""
    deck = work_dir / "repeats.cir"
    cards = "".join(f"R{n} n{n} n{n + 1} 1k\n" for n in range(200))
    deck.write_text(f"* repeats\n{cards}R5 x y 1k\nR7 x y 1k\n.end\n", encoding="ascii")
    query = {"kind": "components", "path": str(deck)}
    # The least the reply is cut to: one component and both references, its
    # size set by the deck's path, so the targets are measured from it.
    floor = estimate_tokens(await inspect(state_no_sim, query, budget=BUDGET_MIN_TOKENS))
    kept = []
    start = max(floor + 20, BUDGET_MIN_TOKENS)
    for budget in range(start, start + 251, 50):
        reply = await inspect(state_no_sim, query, budget=budget)
        (entry,) = reply["results"]
        count = len(entry["data"]["components"])
        assert len(entry["data"]["repeated_references"]) == 2, budget
        assert not over_target(reply), budget
        assert estimate_tokens(reply) <= budget, budget
        kept.append(count)
    # Each 50 tokens more keeps more rows; the most that fit, less the bound
    # reserved for the note on the rows left out (``presenter._fit``).
    assert kept[0] > 1, kept
    assert all(smaller < larger for smaller, larger in itertools.pairwise(kept)), kept


# -- 4. no target -----------------------------------------------------------


async def test_with_no_target_each_list_is_held_to_its_page_size_and_stored(
    config: ServerConfig, sheet: Path
):
    """Fails while a reply with no target is paged by the handler, which
    stores nothing and names no ``cut``."""
    state = SessionState.create(dataclasses.replace(config, default_budget=0), available={})

    reply = await inspect(state, components(sheet), net(sheet))

    parts, trace = reply["results"]
    cut = parts["cut"]["/data/components"]
    assert (cut["total"], cut["returned"]) == (PARTS, 100)
    assert "next" in cut
    assert parts["stored_answer"]["id"].startswith(STORED)
    assert set(trace["cut"]) == {"/data/pins"}
    pins = trace["cut"]["/data/pins"]
    assert (pins["total"], pins["returned"]) == (PINS, 100)
    assert "next" in pins
    assert len(trace["data"]["coordinates"]) == COORDINATES
    assert over_target(reply) == []


async def test_the_last_page_of_pins_cut_alone_claims_no_coordinates_cursor(
    config: ServerConfig, sheet: Path
):
    """Fails while the last page of a net's pins says the coordinates continue
    from the first reply's cut when that reply sent them whole: the cut entry
    it names does not exist."""
    state = SessionState.create(dataclasses.replace(config, default_budget=0), available={})
    (first,) = (await inspect(state, net(sheet)))["results"]
    assert set(first["cut"]) == {"/data/pins"}
    assert len(first["data"]["coordinates"]) == COORDINATES

    last = await read_page_entry(state, first["cut"]["/data/pins"]["next"])

    assert set(last["cut"]) == {"/data/pins"}
    assert "next" not in last["cut"]["/data/pins"]
    # The first reply sent the coordinates whole: the page names no cut of them.
    assert "coordinates" not in last["data"].get("hint", "")


async def test_a_results_limit_is_the_rows_sent_with_or_without_a_target(
    config: ServerConfig, state_no_sim: SessionState, work_dir: Path
):
    """guard: a results view's ``limit`` caps the rows of every MCP reply."""
    raw = work_dir / "step.raw"
    shutil.copyfile(FIXTURES_DIR / "ltspice_step_tran.raw", raw)
    query = {"kind": "results", "view": "signals", "path": str(raw), "limit": 7}
    untargeted = SessionState.create(dataclasses.replace(config, default_budget=0), available={})

    for state in (state_no_sim, untargeted):
        (entry,) = (await inspect(state, query))["results"]
        assert len(entry["data"]["signals"]) == 7


# -- 5. the Python API on the same input ------------------------------------


def test_the_python_api_reads_each_complete_answer_once_and_stores_nothing(
    state_no_sim: SessionState, sheet: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fails while the API joins pages by calling the handler again for each
    page, so a query is computed more than once."""
    api = SyncApi(state_no_sim)
    calls = count_dispatches(monkeypatch)
    reference = {"kind": "reference", "query": "phase margin", "limit": 30}

    parts, trace, matches = api.inspect(queries=[components(sheet), net(sheet), reference])[
        "results"
    ]

    assert len(parts["data"]["components"]) == PARTS
    assert len(trace["data"]["pins"]) == PINS
    assert len(trace["data"]["coordinates"]) == COORDINATES
    assert 1 <= len(matches["data"]["matches"]) <= 30
    for entry in (parts, trace, matches):
        assert "cut" not in entry
        assert "stored_answer" not in entry
    assert stored_files(state_no_sim) == []
    assert calls == ["components", "net", "reference"]

    raw = api.inspect(raw_page=True, queries=[components(sheet), net(sheet), SYMBOL_RES])
    assert "/data/components" in raw["results"][0]["cut"]


# -- 6. a cursor from before the change --------------------------------------


async def test_a_cursor_of_an_earlier_release_is_refused_and_says_to_start_again(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while an offset cursor is still read as an offset into a fresh
    page instead of being refused as a cursor of an earlier release."""
    old = encode_cursor({"kind": "components:" + "0" * 16, "offset": 100})
    reply = await inspect(
        state_no_sim,
        page_query(old),
        page_query("o:100"),
        net(sheet),
    )

    first, second, other = reply["results"]
    # An offset cursor is named as one of an earlier release.
    assert second["ok"] is False
    assert second["error"]["code"] == "invalid_cursor"
    assert "earlier release" in second["error"]["message"]
    assert "starts from the first entry" in second["error"]["message"]
    # A body that names a view and an offset is a view cursor, read by edit_schematic alone.
    assert first["ok"] is False
    assert first["error"]["code"] == "invalid_cursor"
    assert "edit_schematic" in first["error"]["message"]
    assert other["ok"] is True
    assert len(other["data"]["pins"]) == PINS


# -- 7. an expired stored answer ---------------------------------------------


def expire(path: Path) -> None:
    """Set a stored answer's expiry, and its file's time, into the past."""
    record = json.loads(path.read_text(encoding="utf-8"))
    record["expires_at"] = "2000-01-01T00:00:00+00:00"
    path.write_text(json.dumps(record), encoding="utf-8")
    os.utime(path, (946684800, 946684800))


async def test_a_page_of_an_expired_answer_is_refused_and_its_file_removed(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a cut components answer is not stored: no stored answer to expire."""
    (first, *_) = (await first_reply(state_no_sim, sheet))["results"]
    answer_id = first["stored_answer"]["id"]
    stored = Path(first["stored_answer"]["path"])
    assert stored == state_no_sim.store.stored_answer(answer_id)
    expire(stored)

    (page,) = (await inspect(state_no_sim, page_query(cursor_of(first))))["results"]

    assert page["ok"] is False
    assert page["error"]["code"] == "invalid_cursor"
    assert page["error"]["message"] == (
        f"The stored answer {answer_id} is gone: it expired or was removed. "
        "Send the query again to read it afresh."
    )
    assert not stored.exists()  # noqa: ASYNC240


# -- 8. a page after the file changed ----------------------------------------


async def test_a_page_after_the_sheet_changed_is_served_and_says_what_changed(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a page whose sheet changed is refused instead of served
    from the stored answer with ``source_changed``."""
    (first, *_) = (await first_reply(state_no_sim, sheet))["results"]
    cursor = cursor_of(first)
    before = await read_page_entry(state_no_sim, cursor)
    assert "source_changed" not in before
    assert "source_not_checked" not in before

    with sheet.open("ab") as file:
        file.write(b"SYMBOL res 4800 4800 R0\nSYMATTR InstName R999\n")
    after = await read_page_entry(state_no_sim, cursor)

    assert after["page_of"] == "/data/components"
    assert after["source_changed"]["changed"] == [str(sheet)]
    assert after["source_changed"]["detail"].endswith(
        inspect_call("components", path=str(sheet), detail="full")
    )
    assert after["data"]["sha256"] == first["data"]["sha256"]


async def test_a_page_after_the_sheet_was_deleted_is_served_and_says_it_is_gone(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a page needs its sheet to exist: it is refused instead of
    served from the stored answer with ``source_not_checked``."""
    (first, *_) = (await first_reply(state_no_sim, sheet))["results"]
    sheet.unlink()  # noqa: ASYNC240

    page = await read_page_entry(state_no_sim, cursor_of(first))

    assert page["source_not_checked"]["reason"] == "gone"
    detail = page["source_not_checked"]["detail"]
    assert str(sheet) in detail
    assert inspect_call("components", path=str(sheet), detail="full") in detail


async def test_a_page_of_a_log_replaced_by_another_run_says_the_log_changed(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while a results view is paged by re-reading the file: the page
    reads the new log with no statement that it changed."""
    log = work_dir / "x.log"
    shutil.copyfile(recorded("ltspice26", "log/meas_failed.log"), log)
    query = {"kind": "results", "view": "measurements", "path": str(log), "limit": 1}
    (first,) = (await inspect(state_no_sim, query, budget=500))["results"]
    cursor = first["cut"]["/data/measurements"]["next"]
    shutil.copyfile(FIXTURES_DIR / "ltspice_step_when.log", log)

    page = await read_page_entry(state_no_sim, cursor, budget=500)

    assert page["source_changed"]["changed"] == [str(log)]


async def test_a_page_of_a_jobs_measurements_checks_no_file_of_the_job(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fails while a job's results are stamped like a file given by path: the
    page of a job's measurements stats the job's log, or carries a statement
    that it changed or was not checked, although a job's results never change."""
    folder = work_dir / "runs" / "exp_meas_0001"
    folder.mkdir(parents=True)
    log = folder / "meas.log"
    shutil.copyfile(recorded("ltspice26", "log/meas_failed.log"), log)
    job = make_experiment_job(state_no_sim, job_id="exp_meas_0001", raw=folder / "meas.raw")
    query = {"kind": "results", "view": "measurements", "job_id": job.job_id, "limit": 1}
    (first,) = (await inspect(state_no_sim, query, budget=500))["results"]
    cursor = first["cut"]["/data/measurements"]["next"]

    seen: list[str] = []
    real_stat = os.stat

    def recording(path: Any, *args: Any, **kwargs: Any) -> os.stat_result:
        if not isinstance(path, int):
            seen.append(os.fsdecode(os.fspath(path)))
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", recording)
        page = await read_page_entry(state_no_sim, cursor, budget=500)

    assert page["page_of"] == "/data/measurements"
    assert "source_changed" not in page
    assert "source_not_checked" not in page
    assert [path for path in seen if Path(path).is_relative_to(folder)] == []


# -- 9. a large results view -------------------------------------------------

#: Rows of the wide table view: 11 signals at 9091 points each.
WIDE = 100_001
SIGNALS, POINTS = 11, 9091


def a_wide_operating_point(path: Path, signals: int = SIGNALS, points: int = POINTS) -> Path:
    """An LTspice raw with no sampled axis whose table view has
    ``signals * points`` rows (``WIDE`` by default), as LTspice writes one: a
    UTF-16LE header, then at each point the first value as a double and the
    rest as floats (the layout of ``tests/fixtures/op_extreme_node.raw``)."""
    names = ["V(a)"] + [f"V(n{i})" for i in range(1, signals)]
    header = (
        "Title: * wide\n"
        "Date: Sun Jun  7 20:09:07 2026\n"
        "Plotname: Operating Point\n"
        "Flags: real\n"
        f"No. Variables: {signals}\n"
        f"No. Points: {points:>12}\n"
        "Offset:    0.0000000000000000e+00\n"
        "Command: Linear Technology Corporation LTspice\n"
        "Variables:\n"
        + "".join(f"\t{n}\t{name}\tvoltage\n" for n, name in enumerate(names))
        + "Binary:\n"
    )
    point = struct.pack("<d", 1.5) + struct.pack("<f", 2.0) * (signals - 1)
    path.write_bytes(header.encode("utf-16-le") + point * points)
    return path


def names_the_count(message: str, count: int) -> bool:
    return any(
        spelled in message
        for spelled in (f"{count}", f"{count:,}", f"{count:_}".replace("_", " "))
    )


def test_a_view_over_the_bound_is_refused_with_fixes_that_each_work(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while a view of any size is paged: a table of 100 001 rows is
    answered page by page instead of refused as ``view_too_large``."""
    raw = a_wide_operating_point(work_dir / "wide.raw")
    api = SyncApi(state_no_sim)

    (refused,) = api.inspect(queries=[{"kind": "results", "view": "table", "path": str(raw)}])[
        "results"
    ]

    assert refused["ok"] is False
    assert refused["error"]["code"] == "view_too_large", refused["error"]["message"]
    message = refused["error"]["message"]
    assert names_the_count(message, WIDE), message
    assert names_the_count(message, 100_000), message
    for fix in ("prefix", "analyze_results", "api.load_raw"):
        assert fix in message, fix
    # Each fix the message names answers.
    (narrowed,) = api.inspect(
        queries=[{"kind": "results", "view": "table", "path": str(raw), "prefix": "V(a"}]
    )["results"]
    assert narrowed["ok"] is True, narrowed
    loaded = api.load_raw(str(raw), signals=["V(a)"])
    assert loaded is not None
    analysed = api.analyze_results(
        sources=[{"path": str(raw), "label": "wide"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(a)"}],
    )
    (value,) = analysed["results"]["v"]["values"]
    assert value["value"]["value"] == 1.5


def test_a_view_of_a_jobs_case_over_the_bound_names_only_fixes_that_work(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while the refusal of a job's view offers to pick one case with
    ``case_id``: a job's view reads one case's files whichever is named, so the
    same view of a named case is refused again, with the same offer."""
    raw = a_wide_operating_point(work_dir / "wide.raw")
    job = make_experiment_job(state_no_sim, job_id="exp_wide", count=2, raw=raw)
    api = SyncApi(state_no_sim)
    view = {"kind": "results", "view": "table", "job_id": job.job_id}

    for named in ({}, {"case_id": job.cases[1].case_id}):
        (refused,) = api.inspect(queries=[{**view, **named}])["results"]
        assert refused["error"]["code"] == "view_too_large"
        message = refused["error"]["message"]
        assert "case_id" not in message, message
        for fix in ("prefix", "analyze_results", "api.load_raw"):
            assert fix in message, fix
    # The fixes it names answer for a job's case.
    (narrowed,) = api.inspect(queries=[{**view, "prefix": "V(a"}])["results"]
    assert narrowed["ok"] is True, narrowed
    analysed = api.analyze_results(
        sources=[{"job_id": job.job_id, "label": "wide"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(a)"}],
    )
    assert {value["value"]["value"] for value in analysed["results"]["v"]["values"]} == {1.5}


#: A ``.tran`` deck for ngspice whose raw holds more than 100 000 points (a
#: step of at most 1 ns from 0 to 100.008 us) of 5 traces: the nodes a, b, c,
#: d and the branch current of V1, beside the time axis. ``.options interp``
#: is left out: under it ngspice writes a few points past its header's count.
LONG_TRAN_DECK = """* long transient
V1 a 0 SIN(0 1 10k)
R1 a b 1k
R2 b c 1k
R3 c d 1k
C1 d 0 1n
.tran 1n 100.008u 0 1n
.end
"""
LONG_TRAN_POINTS, LONG_TRAN_VARIABLES = 100_009, 6


def _header_field(header: str, name: str) -> int:
    (value,) = [line.split(":", 1)[1] for line in header.splitlines() if line.startswith(name)]
    return int(value)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not on PATH")
def test_the_signals_of_a_long_ngspice_transient_answer(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while a results view counts the raw's points against the bound of
    its rows: the signals view of a transient of over 100 000 points
    is refused."""
    deck = work_dir / "long.cir"
    deck.write_text(LONG_TRAN_DECK, encoding="ascii")
    raw = work_dir / "long.raw"
    subprocess.run(
        [str(shutil.which("ngspice")), "-b", "-r", str(raw), str(deck)],
        cwd=work_dir,
        check=True,
        capture_output=True,
        timeout=LIVENESS_S,
    )
    # ngspice writes a binary raw on Linux and, by default, an ASCII one on
    # Windows; the header ends at the line that names which.
    data = raw.read_bytes()
    (end,) = {data.find(marker) for marker in (b"Binary:", b"Values:")} - {-1}
    header = data[:end].decode("ascii")
    assert _header_field(header, "No. Variables:") == LONG_TRAN_VARIABLES
    assert _header_field(header, "No. Points:") >= LONG_TRAN_POINTS

    (entry,) = SyncApi(state_no_sim).inspect(
        # A raw ngspice writes with ``-r`` names no writer, so the query names it.
        queries=[{"kind": "results", "view": "signals", "path": str(raw), "dialect": "ngspice"}]
    )["results"]

    assert entry["ok"] is True, entry
    assert len(entry["data"]["signals"]) >= LONG_TRAN_VARIABLES - 1


#: The bound of a results view, which a view of exactly that many rows meets.
BOUND = 100_000


def counting_sizes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Each size the presenter measures of a reply, in the order measured:
    the work of presenting, counted rather than timed."""
    measured: list[int] = []
    size = presenter._size

    def counted(reply: Any) -> int:
        measured.append(size(reply))
        return measured[-1]

    monkeypatch.setattr(presenter, "_size", counted)
    return measured


async def test_a_view_of_exactly_the_bound_answers_cut_and_sizes_no_whole_view(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fails while the bound of a results view is exclusive, or while a view
    at the bound is sized whole before it is cut: a table of 100 000 rows
    (10 signals at 10 000 points) is refused, or measured at its full size."""
    raw = a_wide_operating_point(work_dir / "bound.raw", signals=10, points=10_000)
    query = {"kind": "results", "view": "table", "path": str(raw)}
    measured = counting_sizes(monkeypatch)

    (entry,) = (await inspect(state_no_sim, query))["results"]

    assert entry["ok"] is True, entry
    cut = entry["cut"]["/data/table"]
    assert cut["total"] == BOUND
    assert 1 <= cut["returned"] < BOUND
    assert entry["stored_answer"]["id"].startswith(STORED)
    assert 1 <= len(measured) <= 4, measured
    assert max(measured) < 2 * state_no_sim.config.default_budget, measured


# -- 10. a page after the window changed -------------------------------------


def window_query(asc_file: Path, **extra: Any) -> dict[str, Any]:
    return {"kind": "open_in_ltspice", "path": str(asc_file), **extra}


async def a_cut_difference(state: SessionState, asc_file: Path, world: Path) -> dict[str, Any]:
    sheet = as_ltspice_reads(asc_file)
    put_windows(state, world, [a_window({str(asc_file): sheet + lines(wires(2000, 200))})])
    (first,) = (await inspect(state, window_query(asc_file), budget=500))["results"]
    assert first["cut"], first
    return first


async def test_a_page_after_the_window_changed_is_served_naming_the_window(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """Fails while a page of a difference whose window changed is refused
    instead of served from the stored answer with ``source_changed``."""
    world = tmp_path / "world.json"
    first = await a_cut_difference(asc_state, asc_file, world)
    sheet = as_ltspice_reads(asc_file)
    write_world(world, [a_window({str(asc_file): sheet + lines(wires(2000, 201))})])

    page = await read_page_entry(asc_state, next_of(first), budget=500)

    said = json.dumps(page["source_changed"])
    assert str(PID) in said
    assert json.dumps(str(asc_file))[1:-1] in said


async def test_a_page_after_the_window_closed_is_served_and_says_so(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """Fails while a page needs its window open: refused instead of served
    with ``source_not_checked`` reason "window_closed"."""
    world = tmp_path / "world.json"
    first = await a_cut_difference(asc_state, asc_file, world)
    write_world(world, [])

    page = await read_page_entry(asc_state, next_of(first), budget=500)

    assert page["source_not_checked"]["reason"] == "window_closed"


async def test_a_page_with_no_bridge_is_served_and_says_it_was_not_checked(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """Fails while a page asks the bridge for the window again: refused
    instead of served with ``source_not_checked`` reason "bridge_unavailable"."""
    first = await a_cut_difference(asc_state, asc_file, tmp_path / "world.json")
    asc_state.open_windows = OpenWindows(None, unavailable="needs the server to run on Windows")

    page = await read_page_entry(asc_state, next_of(first), budget=500)

    assert page["source_not_checked"]["reason"] == "bridge_unavailable"


# -- 11. the listing referral and the whole difference -----------------------


async def test_a_listing_row_names_the_call_for_its_whole_difference_and_it_reads_whole(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """Fails while a row with a long difference carries only a count and a
    hint, with no ``difference_referral`` naming the call to read it whole."""
    in_window, in_file = wires(2000, 130), wires(3000, 140)
    sheet = as_ltspice_reads(asc_file)
    put_windows(
        asc_state, tmp_path / "world.json", [a_window({str(asc_file): sheet + lines(in_window)})]
    )
    with asc_file.open("ab") as file:
        file.write(lines(in_file).encode("ascii"))

    (listing,) = (await inspect(asc_state, {"kind": "open_in_ltspice"}))["results"]
    (row,) = listing["data"]["designs"]
    assert (len(row["only_in_window"]), len(row["only_in_file"])) == (25, 25)
    assert row["difference_referral"] == {
        "call": inspect_call("open_in_ltspice", path=row["path"], pid=row["pid"]),
        "omitted": {"only_in_window": 105, "only_in_file": 115},
    }

    query = window_query(asc_file, pid=row["pid"])
    pages = (await inspect(asc_state, query, budget=500))["results"]
    assert "/data/only_in_window" in pages[0]["cut"] or "/data/only_in_file" in pages[0]["cut"]
    cursors = [held["next"] for held in pages[0]["cut"].values()]
    while cursors:
        assert len(pages) < 100, "the cursors never ran out"
        page = await read_page_entry(asc_state, cursors.pop(), budget=2000)
        pages.append(page)
        cursors.extend(held["next"] for held in page.get("cut", {}).values() if "next" in held)
    read = {
        side: sorted(entry for page in pages for entry in page["data"].get(side, []))
        for side in ("only_in_window", "only_in_file")
    }
    assert read == {"only_in_window": sorted(in_window), "only_in_file": sorted(in_file)}


def test_the_python_api_reads_the_whole_difference_in_one_call(
    asc_state: SessionState, asc_file: Path, tmp_path: Path
):
    """guard: the API returns every entry of a long difference in one call."""
    in_window, in_file = wires(2000, 30), wires(3000, 40)
    sheet = as_ltspice_reads(asc_file)
    put_windows(
        asc_state, tmp_path / "world.json", [a_window({str(asc_file): sheet + lines(in_window)})]
    )
    with asc_file.open("ab") as file:
        file.write(lines(in_file).encode("ascii"))

    (item,) = SyncApi(asc_state).inspect(queries=[window_query(asc_file)])["results"]

    assert item["data"]["only_in_window"] == sorted(in_window)
    assert item["data"]["only_in_file"] == sorted(in_file)


# -- 12. a reply whose uncut part alone exceeds the target -------------------


async def test_a_guide_section_over_the_target_is_sent_whole_and_says_so(
    state_no_sim: SessionState,
):
    """Fails while an answer with nothing to cut goes over the target with no
    ``budget_not_met`` naming the argument that narrows it."""
    reply = await inspect(state_no_sim, {"kind": "guide", "section": "schematics"})

    (entry,) = reply["results"]
    assert entry["ok"] is True
    assert "cut" not in entry
    assert "stored_answer" not in entry
    (said,) = over_target(reply)
    assert "heading" in said["detail"]
    assert stored_files(state_no_sim) == []


async def test_a_symbol_at_every_rotation_over_a_small_target_names_rotation(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a symbol answer over its target carries no ``budget_not_met``."""
    symbol = {"kind": "symbol", "name": "nmos4", "path": str(sheet)}
    reply = await inspect(state_no_sim, symbol, budget=500)

    (entry,) = reply["results"]
    assert entry["ok"] is True
    assert "cut" not in entry
    (said,) = over_target(reply)
    assert "rotation" in said["detail"]


async def test_a_list_beside_an_uncut_answer_over_the_target_is_cut_to_one_row(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while components beside a large guide section are paged at a
    fixed size: no cut to one row and no ``budget_not_met`` naming it."""
    reply = await inspect(
        state_no_sim, {"kind": "guide", "section": "schematics"}, components(sheet)
    )

    parts = reply["results"][1]
    assert parts["cut"]["/data/components"]["returned"] == 1
    (said,) = over_target(reply)
    assert "/results/1/data/components" in said["detail"]
    assert "heading" in said["detail"]


# -- 13. a fact on a cut entry -----------------------------------------------


async def test_a_missing_symbol_in_the_cut_part_is_named_with_a_cursor_to_its_row(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a cut list says nothing of the rows it left out: no
    ``entries_not_shown`` naming the part whose symbol is not found."""
    z = sheet.with_name("z.asc")
    z.write_bytes(sheet.read_bytes() + b"SYMBOL nosuch 4800 4800 R0\nSYMATTR InstName Z9\n")  # noqa: ASYNC240

    (entry,) = (await inspect(state_no_sim, components(z), budget=500))["results"]

    assert not_shown_counts(entry).get("symbol_problem") == 1
    (named,) = not_shown_entries(entry, "symbol_problem")
    assert named["reference"] == "Z9"
    page = await read_page_entry(state_no_sim, named["cursor"])
    assert page["data"]["components"][0]["reference"] == "Z9"


async def test_a_repeated_parameter_in_the_cut_part_is_named(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while a cut list says nothing of the rows it left out: no
    ``entries_not_shown`` naming the card whose parameter repeats."""
    deck = work_dir / "ladder.cir"
    deck.write_text(
        "* ladder\n"
        + "".join(f"C{n} n{n} n{n + 1} 1p\n" for n in range(60))
        + "M1 d g 0 0 NM w=1u l=1u W=2u\n"
        + ".model NM NMOS\n.end\n",
        encoding="utf-8",
    )

    (entry,) = (await inspect(state_no_sim, components(deck), budget=500))["results"]

    assert not_shown_counts(entry).get("repeated_params") == 1
    (named,) = not_shown_entries(entry, "repeated_params")
    assert named["reference"] == "M1"


async def test_a_failed_measurement_in_the_cut_part_is_named(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while a cut measurements view says nothing of the failed rows it
    left out: no ``entries_not_shown`` naming them."""
    log = work_dir / "meas.log"
    shutil.copyfile(recorded("ltspice26", "log/meas_failed.log"), log)
    query = {"kind": "results", "view": "measurements", "path": str(log), "limit": 1}

    (entry,) = (await inspect(state_no_sim, query, budget=500))["results"]

    assert not_shown_counts(entry).get("failed") == 2
    (named,) = not_shown_entries(entry, "failed")
    assert named["measurement"] == "never"
    assert set(entry["data"]["failed_measurements"]) == {"never", "depends"}


# -- 14. a page beside a fresh query ----------------------------------------


async def test_a_page_beside_a_fresh_query_shares_one_target(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a page is a fresh fixed-size page: it carries no ``page_of``."""
    (first, *_) = (await first_reply(state_no_sim, sheet))["results"]

    reply = await inspect(state_no_sim, page_query(cursor_of(first)), net(sheet))

    page, trace = reply["results"]
    assert page["reply"]["page_of"] == "/data/components"
    assert "cut" not in trace
    assert len(trace["data"]["pins"]) == PINS
    assert estimate_tokens(reply, as_sent=True) <= TARGET


# -- 15. the 8-bit reading ---------------------------------------------------


async def test_the_eight_bit_reading_is_said_once_and_kept_with_the_stored_answer(
    state_no_sim: SessionState, work_dir: Path
):
    """Fails while a cut components answer is not stored with the statement
    that its deck was read as Windows-1252."""
    deck = work_dir / "accent.cir"
    deck.write_bytes(
        b"* caf\xe9\n"
        + b"".join(f"R{n} n{n} n{n + 1} 1k\n".encode() for n in range(200))
        + b".end\n"
    )
    query = {"kind": "components", "path": str(deck)}

    reply = await inspect(state_no_sim, query, budget=500)

    codes = [o.get("code") for o in reply.get("observations", [])]
    assert codes.count("read_as_windows_1252") == 1
    (entry,) = reply["results"]
    stored = Path(entry["stored_answer"]["path"])
    assert "read_as_windows_1252" in stored.read_text(encoding="utf-8")  # noqa: ASYNC240
    page_reply = await inspect(state_no_sim, page_query(cursor_of(entry)), budget=500)
    assert "read_as_windows_1252" not in json.dumps(page_reply)


def label_in_eight_bits(sheet: Path) -> None:
    """Label the net of the sheet's first flag "café", written in Windows-1252."""
    first = next(line for line in sheet.read_bytes().splitlines() if line.startswith(b"FLAG"))
    x, y = first.split()[1:3]
    sheet.write_bytes(sheet.read_bytes() + b"FLAG " + x + b" " + y + b" caf\xe9\n")


async def test_the_eight_bit_reading_is_said_by_each_query_of_one_sheet(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while the queries of one call share the sheet read once and only
    the first records the reading: the second query's refusal of a name does
    not say the sheet was read as Windows-1252, as the same query alone does."""
    label_in_eight_bits(sheet)
    found = net(sheet, at="caf\u00e9")
    missing = net(sheet, at="na\u00efve")

    (alone,) = (await inspect(state_no_sim, missing))["results"]
    _, second = (await inspect(state_no_sim, found, missing))["results"]

    assert alone["ok"] is False
    assert "Windows-1252" in alone["error"]["message"]
    assert second["ok"] is False
    assert second["error"]["message"] == alone["error"]["message"]


@pytest.mark.parametrize("tool", ["inspect", "verify_circuit"])
async def test_a_page_of_a_path_the_sandbox_now_refuses_is_refused_by_the_sandbox(
    state_no_sim: SessionState, work_dir: Path, tool: str
):
    """Fails while a page whose path is the one its answer was stored for,
    now outside ``[security] allowed_paths``, is refused as asked for another
    file, which tells the caller to send the same path again and names no
    sandbox."""
    deck = work_dir / "ohms.cir"
    cards = "".join(f"R{n} a 0 {n + 1}\u03a9\n" for n in range(400))
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    if tool == "inspect":
        query = {"kind": "components", "path": str(deck)}
        (entry,) = (await inspect(state_no_sim, query, budget=500))["results"]
        cursor = entry["cut"]["/data/components"]["next"]
    else:
        first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
        cursor = first["cut"]["/findings"]["next"]
    arguments = {"queries": [page_query(cursor)], "budget": 500}
    elsewhere = work_dir / "elsewhere"
    elsewhere.mkdir()
    sandboxed = SessionState.create(
        dataclasses.replace(state_no_sim.config, allowed_paths=[elsewhere]), available={}
    )

    reply = await dispatched(sandboxed, "inspect", **arguments)

    refused = reply["results"][0]["error"]
    assert refused["code"] == "path_denied", refused
    assert "give the path it was returned for" not in json.dumps(reply)


async def test_a_verify_page_stored_without_stamps_is_still_refused_by_the_sandbox(
    state_no_sim: SessionState, work_dir: Path
):
    """An answer stored by a release that kept no stamps names its circuit only
    in its snapshot; a page of it, read after the sandbox left that circuit
    out, is refused as the check itself would be."""
    deck = work_dir / "ohms.cir"
    cards = "".join(f"R{n} a 0 {n + 1}\u03a9\n" for n in range(400))
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    stored = Path(first["stored_answer"]["path"])

    def without_stamps() -> None:
        record = json.loads(stored.read_text(encoding="utf-8"))
        record.pop("stamps", None)
        stored.write_text(json.dumps(record), encoding="utf-8")

    await asyncio.to_thread(without_stamps)
    elsewhere = work_dir / "elsewhere"
    elsewhere.mkdir()
    sandboxed = SessionState.create(
        dataclasses.replace(state_no_sim.config, allowed_paths=[elsewhere]), available={}
    )

    reply = await dispatched(
        sandboxed, "inspect", queries=[page_query(first["cut"]["/findings"]["next"])]
    )

    assert reply["results"][0]["error"]["code"] == "path_denied", reply


async def test_a_page_of_symbols_names_a_library_subfolder_a_symbol_was_added_to(
    config: ServerConfig, work_dir: Path
):
    """Fails while a symbols answer's sources are its folders unstamped: every
    page says they could not be checked ("unreadable"), and a symbol added to
    a library's subfolder is never named."""
    library = work_dir / "lib"
    deep = library / "sub" / "deeper"
    deep.mkdir(parents=True)
    for index in range(413):
        (deep / f"part{index:03d}.asy").write_text("Version 4\nSymbolType CELL\n")
    state = SessionState.create(dataclasses.replace(config, symbol_paths=[library]), available={})
    query = {"kind": "symbols"}
    (first,) = (await inspect(state, query, budget=500))["results"]
    cursor = cursor_of(first, "/data/symbols")

    before = await read_page_entry(state, cursor, budget=500)
    (deep / "added.asy").write_text("Version 4\nSymbolType CELL\n")
    after = await read_page_entry(state, cursor, budget=500)

    assert "source_not_checked" not in before, before.get("source_not_checked")
    assert "source_changed" not in before
    assert "source_not_checked" not in after
    assert after["source_changed"]["changed"] == [str(deep)]


# -- 16. the net's two cut lists --------------------------------------------


async def test_following_a_nets_cuts_reads_every_pin_and_names_the_coordinates(
    state_no_sim: SessionState, sheet: Path
):
    """Fails while a net is paged by one cursor that advances pins and
    coordinates together: no target cuts both lists apart."""
    for budget in range(500, TARGET + 1, 100):
        (first,) = (await inspect(state_no_sim, net(sheet), budget=budget))["results"]
        if {"/data/pins", "/data/coordinates"} <= set(first.get("cut", {})):
            break
    else:
        pytest.fail("no target cuts both the pins and the coordinates")
    coordinates_next = first["cut"]["/data/coordinates"]["next"]
    assert coordinates_next not in first["data"]["hint"]
    assert first["data"]["hint"].count(PAGE_CALL) == 1

    pages = [first]
    cursor: str | None = first["cut"]["/data/pins"]["next"]
    while cursor is not None:
        assert len(pages) < 100, "the cursor never ran out"
        pages.append(await read_page_entry(state_no_sim, cursor, budget=budget))
        cursor = pages[-1].get("cut", {}).get("/data/pins", {}).get("next")
    pins = [row for page in pages for row in page["data"].get("pins", [])]
    assert len(pins) == PINS
    assert (
        "Every pin is read. The coordinates continue from the first reply's "
        "cut['/data/coordinates'].next."
    ) in pages[-1]["data"]["hint"]

    coordinates = list(first["data"]["coordinates"])
    cursor = coordinates_next
    while cursor is not None:
        page = await read_page_entry(state_no_sim, cursor, budget=budget)
        coordinates.extend(page["data"]["coordinates"])
        cursor = page.get("cut", {}).get("/data/coordinates", {}).get("next")
    assert len(coordinates) == COORDINATES


# -- 17. guards ----------------------------------------------------------------


async def test_a_reply_that_fits_computes_each_query_once_and_stores_nothing(
    state_no_sim: SessionState, sheet: Path, monkeypatch: pytest.MonkeyPatch
):
    """guard: a reply that fits its target is computed once per query and writes no file."""
    calls = count_dispatches(monkeypatch)

    reply = await inspect(state_no_sim, net(sheet), SYMBOL_RES)

    assert all("cut" not in entry for entry in reply["results"])
    assert calls == ["net", "symbol"]
    assert stored_files(state_no_sim) == []


def test_only_the_query_models_and_the_page_opener_name_a_cursor_or_a_budget():
    """Fails while inspect's handlers each page their own lists: many functions
    of ``inspect_tools.py`` name a cursor or a budget."""
    from tests.test_reply_cuts import _sites

    scopes = {
        site.split(":", 1)[1] for site in _sites() if site.startswith("tools/inspect_tools.py:")
    }
    others = {
        scope
        for scope in scopes
        if scope not in ("<module>", "InspectInput") and not scope.endswith("Query")
    }
    assert others <= {"_answer_batch", "_page_of_any_tool"}, sorted(others)


async def test_sixty_four_net_queries_size_the_reply_about_once_per_list(
    state_no_sim: SessionState, sheet: Path, monkeypatch: pytest.MonkeyPatch
):
    """Fails while a batch over its target even at one entry a list is fitted
    by a search per list: 64 net queries on the sheet, each a trace of 102
    pins and 102 coordinates, size the whole reply several times per list."""
    queries = [net(sheet) for _ in range(64)]
    measured = counting_sizes(monkeypatch)

    reply = await inspect(state_no_sim, *queries)

    assert len(reply["results"]) == 64
    assert all(entry["ok"] is True for entry in reply["results"])
    lists = [pointer for entry in reply["results"] for pointer in entry.get("cut", {})]
    assert len(lists) == 128
    assert len(measured) <= len(lists) + 8, len(measured)


def _inspect_entry_lists() -> dict[str, tuple[str, ...]]:
    """Each list of an inspect entry's data that the presenter may cut, with
    the key fields of its rows (none for a list cut by items). The lists are
    in the entry's answered form, so each path is read without its branch."""
    entry = inspect_tools._OUTPUT_SCHEMA["properties"]["results"]["items"]
    paths = ((presenter._unbranched(found.path), found) for found in schema_lists(entry))
    return {
        path.removeprefix("data."): found.keys
        for path, found in paths
        if path.startswith("data.")
        and "." not in path.removeprefix("data.")
        and "[" not in path
        and found.kind in ("items", "rows")
    }


@pytest.mark.parametrize("seed", range(20))
def test_a_batch_of_inspect_entries_is_over_its_target_only_when_its_floor_is(
    seed: int, tmp_path: Path
):
    """Fails while inspect's entry schema leaves a list it sends undeclared,
    so the presenter cannot cut it: a batch of entries holding the lists
    every kind sends is over a target at or above its floor."""
    lists = _inspect_entry_lists()
    assert {"components", "pins", "coordinates", "table", "signals", "measurements"} <= set(
        lists
    ), sorted(lists)
    rng = random.Random(seed)
    entry_schema = inspect_tools._OUTPUT_SCHEMA["properties"]["results"]["items"]
    entries = []
    for index in range(rng.randint(2, 4)):
        data = {
            name: [
                {
                    **{key: f"{key}-{row}" for key in lists[name]},
                    "pad": "p" * rng.randint(1, 200),
                }
                for row in range(rng.randint(1, 40))
            ]
            for name in rng.sample(sorted(lists), rng.randint(1, 3))
        }
        entries.append({"index": index, "kind": "components", "ok": True, "data": data})
    reply = {"outcome": "complete", "results": entries}
    answers = [Answer("", inspect_tools._OUTPUT_SCHEMA, "inspect", {})] + [
        Answer(f"/results/{index}", entry_schema, "inspect", {"entry": index})
        for index in range(len(entries))
    ]

    def shown(target: int) -> dict[str, Any]:
        return present_many(
            reply, answers, target=target, store=Store(tmp_path), ttl_hours=1
        ).reply

    whole = estimate_tokens(reply)
    _over_only_at_its_floor(shown, rng, whole // 4, whole + 200)
