"""A page says whether the files its answer was computed from changed, the
store of answers is held to a size, and a page can sit inside a batch.

``docs/design/mcp_surface.md`` §2: a page of a stored answer is served until
the answer expires or is removed, never refused as stale. It carries
``source_changed`` when a file its answer was computed from changed since,
``source_not_checked`` when that could not be checked, and neither when the
files are as they were. Design principles "Every check reports what's not
covered" and "Results are reported as facts without conclusions"
(``docs/DESIGN.md``).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import InvalidCursorError
from ltspice_mcp.lib.cursor_codec import encode_cursor
from ltspice_mcp.lib.presenter import (
    Answer,
    PageOf,
    StoredAnswer,
    check_stamps,
    open_page,
    present,
    present_many,
    resolve_pointer,
    source_fields,
    stamp_sources,
)
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER
from ltspice_mcp.lib.store import Store
from ltspice_mcp.server import call_tool
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import _base
from tests.conftest import (
    call_tool_params,
    dispatched,
    fake_request_context,
    make_experiment_job,
    stage_recorded_fixture,
    tool_text,
)

# ---------------------------------------------------------------------------
# verify_circuit: the circuit is stamped
# ---------------------------------------------------------------------------


def _ohms_deck(state: SessionState) -> Path:
    """A deck whose 90 cards each draw a finding, so the findings are cut."""
    cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(90))
    deck = state.working_dir / "ohms.cir"
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    return deck


async def _next_verify_page(state: SessionState, deck: Path, first: dict[str, Any]):
    cursor = first["cut"]["/findings"]["next"]
    return await dispatched(state, "verify_circuit", path=str(deck), findings_cursor=cursor)


@pytest.mark.asyncio
async def test_a_verify_page_after_its_circuit_changed_says_so_with_the_call_again(
    state_no_sim: SessionState,
):
    """Guards against a page of an edited circuit's findings read as current."""
    deck = _ohms_deck(state_no_sim)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    before = deck.stat()
    edit = b"* edited\n"
    deck.write_bytes(deck.read_bytes() + edit)
    os.utime(deck, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
    page = await _next_verify_page(state_no_sim, deck, first)

    # Served, with the stored findings from where the first reply stopped.
    assert page["page_of"] == "/findings"
    assert page["findings"][0] not in first["findings"]
    changed = page["source_changed"]
    assert changed["changed"] == [str(deck)]
    assert f"before {deck} changed (it was {before.st_size} bytes" in changed["detail"]
    assert f"now {before.st_size + len(edit)} bytes" in changed["detail"]
    assert "verify_circuit(path=" in changed["detail"]
    assert "source_not_checked" not in page


@pytest.mark.asyncio
async def test_a_verify_page_of_an_unchanged_circuit_carries_neither_field(
    state_no_sim: SessionState,
):
    """Guards against a page that cries change, or says nothing was checked,
    when its circuit is as it was."""
    deck = _ohms_deck(state_no_sim)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    page = await _next_verify_page(state_no_sim, deck, first)
    assert page["page_of"] == "/findings"
    assert "source_changed" not in page
    assert "source_not_checked" not in page


@pytest.mark.asyncio
async def test_a_verify_page_whose_circuit_is_gone_says_it_was_not_checked(
    state_no_sim: SessionState,
):
    """Guards against a page that, its circuit deleted, is refused or reads
    as checked and unchanged."""
    deck = _ohms_deck(state_no_sim)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    cursor = first["cut"]["/findings"]["next"]
    deck.unlink()
    page = await dispatched(
        state_no_sim, "verify_circuit", path=str(deck), findings_cursor=cursor
    )
    assert page["page_of"] == "/findings"
    not_checked = page["source_not_checked"]
    assert not_checked["reason"] == "gone"
    assert str(deck) in not_checked["detail"]
    assert "source_changed" not in page


# ---------------------------------------------------------------------------
# analyze_results: a path source is stamped, a job source is not
# ---------------------------------------------------------------------------

_ROWS = "/results/v/per_run/items"


def _recipes() -> list[dict[str, Any]]:
    return [{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}]


@pytest.mark.asyncio
async def test_an_analysis_page_after_its_raw_file_changed_says_so(state_no_sim: SessionState):
    """Guards against a page of an analysis of a rewritten ``.raw`` read as
    the analysis of the file as it is now."""
    state_no_sim.config.default_budget = 0
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    # Sixty sources over one file: sixty rows of per_run, more than its 50.
    request = {
        "sources": [{"path": str(raw), "label": f"dut{index}"} for index in range(60)],
        "recipes": _recipes(),
        "include": {"per_run": True},
    }
    first = await dispatched(state_no_sim, "analyze_results", **request)
    entry = first["cut"][_ROWS]
    before = raw.stat()
    os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
    page = await dispatched(
        state_no_sim,
        "analyze_results",
        **{"continue": {"result_set_id": first["result_set_id"], "cursor": entry["next"]}},
    )
    assert page["page_of"] == _ROWS
    assert page["source_changed"]["changed"] == [str(raw)]
    assert "sent again without its cursor, gives the current answer" in page["source_changed"]["detail"]


@pytest.mark.asyncio
async def test_an_analysis_page_of_a_job_source_is_not_stamped(state_no_sim: SessionState):
    """A job's results are the server's own and are not stamped: the page of
    an analysis of a job says nothing of them even after its raw file is
    touched (``mcp_surface.md`` §2)."""
    state_no_sim.config.default_budget = 0
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    job = make_experiment_job(state_no_sim, job_id="exp_rows", count=120, raw=raw)
    request = {
        "sources": [{"job_id": job.job_id, "label": "dut"}],
        "recipes": _recipes(),
        "include": {"per_run": True},
    }
    first = await dispatched(state_no_sim, "analyze_results", **request)
    before = raw.stat()
    os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
    page = await dispatched(
        state_no_sim,
        "analyze_results",
        **{
            "continue": {
                "result_set_id": first["result_set_id"],
                "cursor": first["cut"][_ROWS]["next"],
            }
        },
    )
    assert page["page_of"] == _ROWS
    assert "source_changed" not in page
    assert "source_not_checked" not in page


# ---------------------------------------------------------------------------
# A cursor of an earlier release
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [{"kind": "components", "offset": 100}, {"kind": "net", "offsets": [10, 4]}],
    ids=["one list", "a pair of lists"],
)
async def test_a_view_cursor_of_an_earlier_release_is_named_as_one(
    state_no_sim: SessionState, body: dict[str, Any]
):
    """Guards against a caller holding an ``inspect`` cursor from before the
    move being told only that it is not a cursor, with no way to start again."""
    deck = _ohms_deck(state_no_sim)
    result = await call_tool(
        fake_request_context(state_no_sim),
        call_tool_params(
            "verify_circuit", {"path": str(deck), "findings_cursor": encode_cursor(body)}
        ),
    )
    assert result.is_error
    assert result.structured_content["code"] == "invalid_cursor"
    assert (
        "View cursors from earlier releases are not read; the same call with no cursor "
        "starts again from the first entry." in tool_text(result)
    )


def test_a_body_naming_a_kind_without_an_offset_is_not_called_a_view_cursor(tmp_path: Path):
    """Guards against every malformed body being named a cursor of an earlier release."""
    store = Store(tmp_path / "store")
    with pytest.raises(InvalidCursorError, match="is not a cursor this tool returned") as refused:
        open_page(encode_cursor({"kind": "components"}), {}, tool="t", store=store, gone="")
    assert "earlier releases" not in str(refused.value)


# ---------------------------------------------------------------------------
# The size of the store
# ---------------------------------------------------------------------------

_LIST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"items": {"type": "array", CUT: ITEMS, "items": {"type": "object"}}},
}


def _store(tmp_path: Path) -> Store:
    return Store(tmp_path / "store")


def _old_answer(store: Store, name: str, size: int, created_ago_s: float, ttl_hours: float) -> Path:
    """A stored answer file of ``size`` bytes, created ``created_ago_s``
    seconds ago by a process whose answers live ``ttl_hours``: its access
    time is its creation and its modification time its expiry."""
    store.results_dir.mkdir(parents=True, exist_ok=True)
    path = store.results_dir / f"sa_{name:0>32}.json"
    path.write_bytes(b"x" * size)
    created = time.time() - created_ago_s
    os.utime(path, (created, created + ttl_hours * 3600))
    return path


def _store_one(store: Store, ttl_hours: float, max_stored_mb: float) -> dict[str, Any]:
    answer = {"items": [{"n": index, "pad": "p" * 40} for index in range(60)]}
    return present(
        answer,
        _LIST_SCHEMA,
        target=200,
        tool="t",
        snapshot={},
        store=store,
        ttl_hours=ttl_hours,
        max_stored_mb=max_stored_mb,
    ).reply


def test_the_store_over_its_limit_loses_its_earliest_to_expire_first(tmp_path: Path):
    """Guards against a store of answers that grows without bound, and against
    removing a newer answer while an older one stays."""
    store = _store(tmp_path)
    oldest = _old_answer(store, "1", 4000, created_ago_s=7200, ttl_hours=24)
    older = _old_answer(store, "2", 4000, created_ago_s=3600, ttl_hours=24)
    old = _old_answer(store, "3", 4000, created_ago_s=1800, ttl_hours=24)
    # 12 kB stored and a new answer of a few kB, held to 10 kB: the two
    # earliest to expire go, and the one left with the new one fits.
    reply = _store_one(store, ttl_hours=24, max_stored_mb=0.010)
    new = store.results_dir / f"{reply['stored_answer']['id']}.json"
    # Two removed and not one: 4000 + new fits 10 kB, 8000 + new does not.
    assert 4000 + new.stat().st_size <= 10_000 < 8000 + new.stat().st_size
    assert (oldest.exists(), older.exists(), old.exists(), new.exists()) == (
        False,
        False,
        True,
        True,
    )


def test_an_answer_stored_in_the_last_ten_minutes_stays_and_the_excess_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """Guards against removing an answer whose cursor a reply just gave, in
    this process or another sharing the store."""
    store = _store(tmp_path)
    recent_one = _old_answer(store, "1", 20_000, created_ago_s=300, ttl_hours=24)
    old = _old_answer(store, "2", 4000, created_ago_s=3600, ttl_hours=24)
    with caplog.at_level(logging.WARNING, logger="ltspice_mcp.events"):
        reply = _store_one(store, ttl_hours=24, max_stored_mb=0.010)
    new = store.results_dir / f"{reply['stored_answer']['id']}.json"
    assert (recent_one.exists(), old.exists(), new.exists()) == (True, False, True)
    (event,) = [
        record.ltspice_event  # type: ignore[attr-defined]
        for record in caplog.records
        if getattr(record, "ltspice_event", {}).get("event") == "stored_answers_over_limit"
    ]
    assert event["count"] == 2
    assert event["limit_mb"] == 0.010
    assert event["size_mb"] == round((20_000 + new.stat().st_size) / 1_000_000, 3)


def test_an_answer_another_process_stored_recently_stays_whatever_its_ttl(tmp_path: Path):
    """Guards against judging an answer's age from this process's time-to-live:
    an answer another process stored five minutes ago with a ttl of a day,
    read by a process whose ttl is a week, looks six days old from its expiry
    alone and would be removed while its cursor is still being read."""
    store = _store(tmp_path)
    theirs = _old_answer(store, "1", 20_000, created_ago_s=300, ttl_hours=24)
    _store_one(store, ttl_hours=168, max_stored_mb=0.010)
    assert theirs.exists()


def test_a_store_held_over_its_limit_says_so_once_per_sweep_interval(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """Guards against a warning on every stored answer while the store stays
    over its limit, which floods the log of a busy server."""
    store = _store(tmp_path)
    _old_answer(store, "1", 20_000, created_ago_s=300, ttl_hours=24)
    with caplog.at_level(logging.WARNING, logger="ltspice_mcp.events"):
        _store_one(store, ttl_hours=24, max_stored_mb=0.010)
        _store_one(store, ttl_hours=24, max_stored_mb=0.010)
    events = [
        record
        for record in caplog.records
        if getattr(record, "ltspice_event", {}).get("event") == "stored_answers_over_limit"
    ]
    assert len(events) == 1


def test_a_file_that_could_not_be_stamped_is_said_not_checked(tmp_path: Path):
    """Guards against a page calling a source unchanged when its stamp could
    not be read when the answer was computed, so nothing was compared."""
    folder = tmp_path / "not_a_file"
    folder.mkdir()
    stamps = stamp_sources([folder])
    assert [path for path, *_ in stamps] == [str(folder)]
    fields = source_fields(check_stamps(stamps), "Send it again.")
    assert "source_changed" not in fields
    assert fields["source_not_checked"]["reason"] == "unreadable"
    assert str(folder) in fields["source_not_checked"]["detail"]
    assert fields["source_not_checked"]["detail"].endswith("Send it again.")


def test_a_changed_file_and_a_gone_file_are_both_said(tmp_path: Path):
    """Guards against one finding hiding the other: a page whose answer read
    a file that changed and one that is gone says both."""
    changed = tmp_path / "changed.cir"
    gone = tmp_path / "gone.cir"
    changed.write_bytes(b"* one\n")
    gone.write_bytes(b"* two\n")
    stamps = stamp_sources([changed, gone])
    changed.write_bytes(b"* one, longer now\n")
    gone.unlink()
    fields = source_fields(check_stamps(stamps), None)
    assert fields["source_changed"]["changed"] == [str(changed)]
    assert fields["source_not_checked"]["reason"] == "gone"
    assert str(gone) in fields["source_not_checked"]["detail"]


def test_a_store_under_its_limit_loses_nothing(tmp_path: Path):
    """Guards against the limit removing answers the store has room for."""
    store = _store(tmp_path)
    old = _old_answer(store, "1", 4000, created_ago_s=7200, ttl_hours=24)
    _store_one(store, ttl_hours=24, max_stored_mb=1)
    assert old.exists()


@pytest.mark.asyncio
async def test_the_store_limit_is_read_from_the_configuration(state_no_sim: SessionState):
    """Guards against the option being declared and never applied."""
    store = state_no_sim.store
    oldest = _old_answer(store, "1", 20_000, created_ago_s=7200, ttl_hours=24)
    state_no_sim.config.max_stored_answers_mb = 0.010
    await _base.present_reply(
        {"items": [{"n": index, "pad": "p" * 40} for index in range(400)]},
        tool="t",
        schema=_LIST_SCHEMA,
        snapshot={},
        state=state_no_sim,
    )
    assert not oldest.exists()


# ---------------------------------------------------------------------------
# A page inside a batch
# ---------------------------------------------------------------------------

_ENTRY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "index": {"type": "integer"},
        "data": {
            "type": "object",
            "properties": {
                "table": {"type": "array", CUT: ITEMS, "items": {"type": "object"}}
            },
        },
    },
}

_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"results": {"type": "array", CUT: NEVER, "items": _ENTRY_SCHEMA}},
}


def _rows(name: str, count: int) -> list[dict[str, Any]]:
    return [{"row": f"{name}{index}", "pad": "q" * 30} for index in range(count)]


def _stored_entry(store: Store, rows: list[dict[str, Any]]) -> tuple[StoredAnswer, int]:
    """An entry answer stored by a cut reply, and where its first page stopped."""
    shown = present(
        {"index": 1, "data": {"table": rows}},
        _ENTRY_SCHEMA,
        target=150,
        tool="t",
        snapshot={"entry": 1},
        store=store,
        ttl_hours=1,
    ).reply
    stored, pointer, offset = open_page(
        shown["cut"]["/data/table"]["next"], _ENTRY_SCHEMA, tool="t", store=store, gone=""
    )
    assert pointer == "/data/table"
    return stored, offset


def test_a_fresh_answer_and_a_page_sit_side_by_side_in_a_batch(tmp_path: Path):
    """Guards against a batch whose entries are each an answer failing to
    place them: a fresh answer inside a list, and a page of a stored answer
    beside it, each with its own cut, under one target."""
    store = _store(tmp_path)
    source = tmp_path / "source.cir"
    source.write_bytes(b"* before\n")
    stamps = stamp_sources([source])
    source.write_bytes(b"* after, longer\n")
    said = source_fields(check_stamps(stamps), None)
    paged_rows = _rows("p", 40)
    stored, offset = _stored_entry(store, paged_rows)
    fresh_rows = _rows("f", 40)
    reply = {"results": [{"index": 0, "data": {"table": fresh_rows}}, {}]}
    answers = [
        Answer("", _BATCH_SCHEMA, "t", {}),
        Answer("/results/0", _ENTRY_SCHEMA, "t", {"entry": 0}),
        Answer(
            "/results/1",
            _ENTRY_SCHEMA,
            "t",
            stored.snapshot,
            page=PageOf(stored, "/data/table", offset, source=said),
        ),
    ]
    shown = present_many(reply, answers, target=300, store=store, ttl_hours=1).reply

    fresh, page = shown["results"]
    # The fresh entry is cut and stored on its own, from its first row.
    assert fresh["data"]["table"] == fresh_rows[: fresh["cut"]["/data/table"]["returned"]]
    assert fresh["stored_answer"]["id"] != stored.id
    # The page is placed as a page of the stored entry, from where it stopped.
    assert page["page_of"] == "/data/table"
    assert page["index"] == 1
    returned = page["cut"]["/data/table"]["returned"]
    assert page["data"]["table"] == paged_rows[offset : offset + returned]
    assert page["source_changed"] == said["source_changed"]
    assert page["source_changed"]["changed"] == [str(source)]
    # Reading on from the page continues the stored entry, not the fresh one.
    again, pointer, at = open_page(
        page["cut"]["/data/table"]["next"], _ENTRY_SCHEMA, tool="t", store=store, gone=""
    )
    assert (again.id, pointer, at) == (stored.id, "/data/table", offset + returned)
    assert resolve_pointer(shown, "/results/0/index") == 0


# ---------------------------------------------------------------------------
# The readers
# ---------------------------------------------------------------------------


def test_a_second_page_reader_for_a_tool_is_refused():
    """Guards against two modules each registering how a tool's pages are
    read, the later one silently replacing the earlier."""
    with pytest.raises(RuntimeError, match="a page reader for 'verify_circuit' is already registered"):
        _base.register_page_reader(
            "verify_circuit",
            schema={},
            gone="",
            again=lambda stored: None,
            annotate=lambda stored: (None, None),
        )
