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

import contextlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.errors import InvalidCursorError
from ltspice_mcp.lib import file_stamp, presenter
from ltspice_mcp.lib.continuation import PAGE_CALL
from ltspice_mcp.lib.cursor_codec import encode_cursor
from ltspice_mcp.lib.presenter import (
    Answer,
    PageOf,
    StoredAnswer,
    check_stamps,
    open_page,
    present,
    present_many,
    present_page,
    resolve_pointer,
    source_fields,
    stamp_sources,
)
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER
from ltspice_mcp.lib.response_budget import estimate_tokens
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import _base
from tests.conftest import (
    LIVENESS_S,
    dispatched,
    make_experiment_job,
    read_page_entry,
    stage_recorded_fixture,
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


async def _next_verify_page(state: SessionState, first: dict[str, Any]):
    return await read_page_entry(state, first["cut"]["/findings"]["next"])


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
    page = await _next_verify_page(state_no_sim, first)

    # Served, with the stored findings from where the first reply stopped.
    assert page["page_of"] == "/findings"
    assert page["findings"][0] not in first["findings"]
    changed = page["source_changed"]
    assert changed["changed"] == [str(deck)]
    assert f"before {deck} changed (it was {before.st_size} bytes" in changed["detail"]
    assert f"now {before.st_size + len(edit)} bytes" in changed["detail"]
    # The path as a JSON string, so a Windows path is written as it is passed.
    assert f"verify_circuit(path={json.dumps(str(deck))})" in changed["detail"]
    assert "source_not_checked" not in page


@pytest.mark.asyncio
async def test_a_verify_page_of_an_unchanged_circuit_carries_neither_field(
    state_no_sim: SessionState,
):
    """Guards against a page that cries change, or says nothing was checked,
    when its circuit is as it was."""
    deck = _ohms_deck(state_no_sim)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    page = await _next_verify_page(state_no_sim, first)
    assert page["page_of"] == "/findings"
    assert "source_changed" not in page
    assert "source_not_checked" not in page


@pytest.mark.asyncio
async def test_a_page_of_a_file_whose_change_time_cannot_be_read_is_still_checked(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """Guards against a page that says its circuit was not checked on a file
    system that reports no change time (a Windows share can report a zero):
    a page's stamp is the file's device, inode, size and modification time,
    read in one stat."""
    monkeypatch.setattr(file_stamp, "_change_time", lambda path, info: None)
    deck = _ohms_deck(state_no_sim)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    page = await _next_verify_page(state_no_sim, first)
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
    page = await read_page_entry(state_no_sim, cursor)
    assert page["page_of"] == "/findings"
    not_checked = page["source_not_checked"]
    assert not_checked["reason"] == "gone"
    assert str(deck) in not_checked["detail"]
    assert "source_changed" not in page


@pytest.mark.asyncio
async def test_a_verify_page_of_an_answer_stored_without_stamps_says_it_was_not_checked(
    state_no_sim: SessionState,
):
    """Guards against a page of an answer stored by a release that kept no
    stamps read as checked and unchanged."""
    deck = _ohms_deck(state_no_sim)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    stored = list(state_no_sim.store.results_dir.glob("sa_*.json"))
    assert len(stored) == 1
    data = json.loads(stored[0].read_text(encoding="utf-8"))
    del data["stamps"]
    kept = stored[0].stat()
    stored[0].write_text(json.dumps(data), encoding="utf-8")
    os.utime(stored[0], ns=(kept.st_atime_ns, kept.st_mtime_ns))
    page = await _next_verify_page(state_no_sim, first)
    assert page["page_of"] == "/findings"
    assert page["source_not_checked"]["reason"] == "not_stamped"
    assert "it was stored without stamps" in page["source_not_checked"]["detail"]
    assert "source_changed" not in page


# ---------------------------------------------------------------------------
# analyze_results: a path source is stamped, a job source is not
# ---------------------------------------------------------------------------

_ROWS = "/results/v/per_run/items"


def _recipes() -> list[dict[str, Any]]:
    return [{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}]


@pytest.mark.asyncio
async def test_an_analysis_page_after_its_raw_file_changed_says_so(state_no_sim: SessionState):
    """Guards against a page of an analysis of a replaced ``.raw`` read as
    the analysis of the file as it is now, and against a page that says so
    before anything changed."""
    state_no_sim.config.default_budget = 0
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    # Sixty sources over one file: sixty rows of per_run, more than its 50.
    request = {
        "sources": [{"path": str(raw), "label": f"dut{index}"} for index in range(60)],
        "recipes": _recipes(),
        "include": {"per_run": True},
    }
    first = await dispatched(state_no_sim, "analyze_results", **request)
    cursor = first["cut"][_ROWS]["next"]
    before = await read_page_entry(state_no_sim, cursor)
    assert before["page_of"] == _ROWS
    assert "source_changed" not in before
    assert "source_not_checked" not in before
    # Another recording put in its place, as a new run of the simulator would.
    other = state_no_sim.working_dir / "other"
    other.mkdir()
    os.replace(stage_recorded_fixture(other, "ltspice_step_tran"), raw)
    page = await read_page_entry(state_no_sim, cursor)
    assert page["page_of"] == _ROWS
    assert page["results"] == before["results"]
    assert page["source_changed"]["changed"] == [str(raw)]
    assert (
        "The request that gave this cursor, sent again, gives the current answer."
        in page["source_changed"]["detail"]
    )
    assert "source_not_checked" not in page


@pytest.mark.asyncio
async def test_an_analysis_page_of_a_job_source_is_not_stamped(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    """A job's results are the server's own and are not stamped: neither the
    answer nor its page reads the metadata of a job's files, and the page
    says nothing of them even after its raw file is touched
    (``mcp_surface.md`` §2)."""
    state_no_sim.config.default_budget = 0
    stamped: list[str] = []
    real = presenter.content_stamp

    def recorded(path: str):
        stamped.append(str(path))
        return real(path)

    monkeypatch.setattr(presenter, "content_stamp", recorded)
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
    page = await read_page_entry(state_no_sim, first["cut"][_ROWS]["next"])
    assert page["page_of"] == _ROWS
    assert "source_changed" not in page
    assert "source_not_checked" not in page
    assert stamped == []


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
    (entry,) = (
        await dispatched(
            state_no_sim, "inspect", queries=[{"kind": "page", "cursor": encode_cursor(body)}]
        )
    )["results"]
    assert not entry["ok"]
    assert entry["error"]["code"] == "invalid_cursor"
    assert "is an edit_schematic view cursor, not a page cursor" in entry["error"]["message"]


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


def _old_answer(
    store: Store, name: str, size: int, created_ago_s: float, ttl_hours: float
) -> Path:
    """A stored answer file of ``size`` bytes, created ``created_ago_s``
    seconds ago by a process whose answers live ``ttl_hours``: its
    modification time is its expiry, and its access time says nothing."""
    store.results_dir.mkdir(parents=True, exist_ok=True)
    path = store.results_dir / f"sa_{name:0>32}.json"
    path.write_bytes(b"x" * size)
    expires = time.time() - created_ago_s + ttl_hours * 3600
    os.utime(path, (time.time(), expires))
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


def _aged(store: Store, rows: int, mark: str, created_ago_s: float) -> tuple[Path, str]:
    """A real stored answer of ``rows`` rows, made to look created
    ``created_ago_s`` seconds ago with a 24-hour life, and its cursor."""
    answer = {"items": [{"n": index, "pad": mark * 40} for index in range(rows)]}
    shown = present(
        answer, _LIST_SCHEMA, target=200, tool="t", snapshot={}, store=store, ttl_hours=24
    )
    assert shown.stored is not None
    path = Path(shown.stored.path)
    os.utime(path, (time.time(), time.time() - created_ago_s + 24 * 3600))
    (entry,) = shown.cut.values()
    assert entry.next is not None
    return path, entry.next


def test_the_store_over_its_limit_loses_its_earliest_to_expire_first(tmp_path: Path):
    """Guards against a store of answers that grows without bound, against
    removing a newer answer while an older one stays, and against removing
    the largest first: removals go in expiry order whatever the sizes."""
    store = _store(tmp_path)
    oldest, oldest_cursor = _aged(store, 60, "a", created_ago_s=7200)
    older, _ = _aged(store, 200, "b", created_ago_s=3600)
    old, _ = _aged(store, 100, "c", created_ago_s=1800)
    sizes = {path: path.stat().st_size for path in (oldest, older, old)}
    assert sizes[oldest] < sizes[old] < sizes[older]
    # The new answer's size, from the same answer stored apart.
    _aged(_store(tmp_path / "apart"), 60, "n", created_ago_s=0)
    (measured,) = _store(tmp_path / "apart").results_dir.glob("*.json")
    new_size = measured.stat().st_size
    # Room for the youngest old answer and the new one, with less than the
    # oldest to spare. By expiry the oldest and the older go; by size the
    # older and the old would go and the oldest stay.
    limit = sizes[old] + new_size + sizes[oldest] // 2
    shown = present(
        {"items": [{"n": index, "pad": "n" * 40} for index in range(60)]},
        _LIST_SCHEMA,
        target=200,
        tool="t",
        snapshot={},
        store=store,
        ttl_hours=24,
        max_stored_mb=limit / 1_000_000,
    )
    assert shown.stored is not None
    assert Path(shown.stored.path).stat().st_size == new_size
    assert (oldest.exists(), older.exists(), old.exists()) == (False, False, True)
    with pytest.raises(InvalidCursorError) as refused:
        open_page(oldest_cursor, _LIST_SCHEMA, tool="t", store=store, gone="Run it again.")
    assert "is gone: it expired or was removed. Run it again." in str(refused.value)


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
    # The answer that left the store over its limit is read by its cursor.
    stored, pointer, offset = open_page(
        reply["cut"]["/items"]["next"], _LIST_SCHEMA, tool="t", store=store, gone=""
    )
    assert (stored.id, pointer, offset) == (reply["stored_answer"]["id"], "/items", offset)
    assert offset == reply["cut"]["/items"]["returned"]
    # Another process sharing the folder keeps both young answers too.
    other = _store(tmp_path)
    _store_one(other, ttl_hours=24, max_stored_mb=0.010)
    assert (recent_one.exists(), new.exists()) == (True, True)


def _present_stored(store: Store, ttl_hours: float, max_stored_mb: float, mark: str = "p"):
    answer = {"items": [{"n": index, "pad": mark * 40} for index in range(60)]}
    return present(
        answer,
        _LIST_SCHEMA,
        target=200,
        tool="t",
        snapshot={},
        store=store,
        ttl_hours=ttl_hours,
        max_stored_mb=max_stored_mb,
    )


def test_an_old_answer_that_was_paged_is_still_removed_in_expiry_order(tmp_path: Path):
    """Guards against a page read making an old answer look new: reading a
    page updates a file's access time, never its expiry."""
    store = _store(tmp_path)
    first = _present_stored(store, ttl_hours=24, max_stored_mb=1, mark="a")
    second = _present_stored(store, ttl_hours=24, max_stored_mb=1, mark="b")
    assert first.stored is not None and second.stored is not None
    paged, kept = Path(first.stored.path), Path(second.stored.path)
    # Both stored an hour and more ago; the paged one expires first.
    moment = time.time()
    os.utime(paged, (moment, moment - 7200 + 24 * 3600))
    os.utime(kept, (moment, moment - 3600 + 24 * 3600))
    (entry,) = first.cut.values()
    assert entry.next is not None
    open_page(entry.next, _LIST_SCHEMA, tool="t", store=store, gone="")
    os.utime(paged, (time.time(), paged.stat().st_mtime))
    size = paged.stat().st_size
    # Room for two answers of this size and not three: one must go.
    third = _present_stored(store, ttl_hours=24, max_stored_mb=(2.5 * size) / 1_000_000, mark="c")
    assert third.stored is not None
    assert (paged.exists(), kept.exists(), Path(third.stored.path).exists()) == (False, True, True)


def test_an_answer_whose_access_time_is_cut_to_midnight_survives_the_call_that_stored_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Guards against judging an answer's age by its access time, which some
    file systems keep only to the day (FAT and exFAT keep the date alone): an
    answer just stored would look hours old and be removed by the call that
    gave its cursor."""
    real_utime = os.utime

    def to_the_day(path: Any, times: tuple[float, float] | None = None, **kwargs: Any) -> None:
        if times is not None:
            accessed = time.localtime(times[0])
            midnight = time.mktime((*accessed[:3], 0, 0, 0, 0, 0, -1))
            times = (midnight, times[1])
        real_utime(path, times, **kwargs)

    monkeypatch.setattr(os, "utime", to_the_day)
    store = _store(tmp_path)
    shown = _present_stored(store, ttl_hours=24, max_stored_mb=0.000_001)
    assert shown.stored is not None
    assert Path(shown.stored.path).exists()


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


def test_a_file_that_could_not_be_stamped_is_said_not_checked():
    """Guards against a page calling a source unchanged when its stamp could
    not be read when the answer was computed, so nothing was compared. The
    null device is neither a file nor a folder on any platform."""
    device = os.devnull
    stamps = stamp_sources([device])
    assert [path for path, *_ in stamps] == [device]
    fields = source_fields(check_stamps(stamps), "Send it again.")
    assert "source_changed" not in fields
    assert fields["source_not_checked"]["reason"] == "unreadable"
    assert device in fields["source_not_checked"]["detail"]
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


def test_a_file_replaced_by_one_of_the_same_size_and_time_is_said_changed(tmp_path: Path):
    """Guards against a stamp that compares only size and modification time:
    a file replaced by another with both kept is another file."""
    source = tmp_path / "deck.cir"
    source.write_bytes(b"* one\n")
    stamps = stamp_sources([source])
    was = source.stat()
    other = tmp_path / "other.cir"
    other.write_bytes(b"* two\n")
    os.utime(other, ns=(was.st_atime_ns, was.st_mtime_ns))
    os.replace(other, source)
    now = source.stat()
    assert (now.st_size, now.st_mtime_ns) == (was.st_size, was.st_mtime_ns)
    fields = source_fields(check_stamps(stamps), None)
    assert fields["source_changed"]["changed"] == [str(source)]
    assert "source_not_checked" not in fields


_WRITER = """
import sys, time
from pathlib import Path
from ltspice_mcp.lib.presenter import present
from ltspice_mcp.lib.store import Store

root, mark, go = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
schema = {"type": "object", "properties": {"rows": {"type": "array", "x-cut": "items"}}}
deadline = time.monotonic() + float(sys.argv[4])
while not go.exists():
    if time.monotonic() > deadline:
        sys.exit("no start signal")
    time.sleep(0.01)
for index in range(int(sys.argv[5])):
    rows = [{"n": f"{mark}{index}-{row}", "pad": "x" * 1000} for row in range(2000)]
    shown = present(
        {"rows": rows}, schema, target=200, tool="t", snapshot={}, store=Store(root),
        ttl_hours=24, max_stored_mb=50,
    )
    assert "stored_answer" in shown.reply, shown.reply
"""


def _stored_sizes(store: Store) -> dict[str, int]:
    """Each stored answer's size; a file another process removed between the
    listing and its stat is not counted."""
    sizes: dict[str, int] = {}
    for path in store.results_dir.glob("sa_*.json"):
        with contextlib.suppress(FileNotFoundError):
            sizes[path.name] = path.stat().st_size
    return sizes


def test_two_processes_storing_at_once_keep_every_young_answer(tmp_path: Path):
    """Guards against a process holding the store to its limit removing an
    answer another process stored a moment ago, whose cursor it just gave,
    and against an older store never brought back under its limit."""
    store = _store(tmp_path)
    go = tmp_path / "go"
    writers = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _WRITER,
                str(store.working_dir),
                mark,
                str(go),
                str(LIVENESS_S),
                "20",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for mark in ("a", "b")
    ]
    go.touch()
    for writer in writers:
        _out, err = writer.communicate(timeout=LIVENESS_S * 4)
        assert writer.returncode == 0, err.decode(errors="replace")
    sizes = _stored_sizes(store)
    # All forty are younger than the sweep interval: each stays, over the limit.
    assert len(sizes) == 40
    assert sum(sizes.values()) > 50_000_000

    # Aged past the interval, one more answer brings the store under its limit.
    for path in store.results_dir.glob("sa_*.json"):
        expires = time.time() - 660 + 24 * 3600
        os.utime(path, (expires, expires))
    shown = _present_stored(store, ttl_hours=24, max_stored_mb=50, mark="last")
    after = _stored_sizes(store)
    assert sum(after.values()) <= 50_000_000
    assert shown.stored is not None
    assert shown.stored.path.name in after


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

    def say_how_to_read_on(reply: dict[str, Any], *_rest: Any) -> None:
        # As a tool's own words do: its reply is cut and read on.
        reply["hint"] = f"Read the rest with {PAGE_CALL}."

    await _base.present_reply(
        {"items": [{"n": index, "pad": "p" * 40} for index in range(400)]},
        tool="t",
        schema=_LIST_SCHEMA,
        snapshot={},
        state=state_no_sim,
        annotate=say_how_to_read_on,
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
            "properties": {"table": {"type": "array", CUT: ITEMS, "items": {"type": "object"}}},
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


#: Room for a few rows of each entry beside the page's change note, not for
#: all forty of either.
_BATCH_TARGET = 700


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
    result = present_many(reply, answers, target=_BATCH_TARGET, store=store, ttl_hours=1)
    shown = result.reply
    # The reply fits its target.
    assert estimate_tokens(shown, as_sent=False) <= _BATCH_TARGET

    fresh, page = shown["results"]
    # The fresh entry is cut and stored on its own, from its first row.
    assert fresh["data"]["table"] == fresh_rows[: fresh["cut"]["/data/table"]["returned"]]
    assert fresh["stored_answer"]["id"] != stored.id
    # The page is placed as a page of the stored entry, from where it stopped.
    assert page["page_of"] == "/data/table"
    assert page["index"] == 1
    returned = page["cut"]["/data/table"]["returned"]
    assert page["cut"]["/data/table"]["offset"] == offset
    assert page["data"]["table"] == paged_rows[offset : offset + returned]
    assert page["source_changed"] == said["source_changed"]
    assert page["source_changed"]["changed"] == [str(source)]
    # Reading on from the page continues the stored entry, not the fresh one.
    again, pointer, at = open_page(
        page["cut"]["/data/table"]["next"], _ENTRY_SCHEMA, tool="t", store=store, gone=""
    )
    assert (again.id, pointer, at) == (stored.id, "/data/table", offset + returned)
    assert resolve_pointer(shown, "/results/0/index") == 0
    # Following each entry's cursors gives back its whole list.
    assert _read_on(store, fresh) == fresh_rows
    assert paged_rows[:offset] + _read_on(store, page) == paged_rows


def _read_on(store: Store, entry: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows of ``entry`` and of every page its cursors lead to."""
    rows = list(entry["data"]["table"])
    cursor = entry["cut"]["/data/table"].get("next")
    while cursor is not None:
        stored, pointer, at = open_page(cursor, _ENTRY_SCHEMA, tool="t", store=store, gone="")
        assert at == len(rows) + (entry["cut"]["/data/table"].get("offset") or 0)
        page = present_page(stored, pointer, at, _ENTRY_SCHEMA, target=_BATCH_TARGET).reply
        assert estimate_tokens(page, as_sent=False) <= _BATCH_TARGET
        assert page["cut"]["/data/table"]["offset"] == at
        rows.extend(page["data"]["table"])
        cursor = page["cut"]["/data/table"].get("next")
    return rows


def test_two_fresh_answers_in_a_list_never_cut_are_each_cut_and_stored(tmp_path: Path):
    """Guards against a batch whose list of entries is never cut losing an
    entry, or storing two fresh entries as one: each entry's own list is cut,
    each is stored apart, and each cursor reads on in its own entry."""
    store = _store(tmp_path)
    # Each entry alone is longer than the target, so each is cut.
    first_rows, second_rows = _rows("a", 60), _rows("b", 60)
    reply = {
        "results": [
            {"index": 0, "data": {"table": first_rows}},
            {"index": 1, "data": {"table": second_rows}},
        ]
    }
    answers = [
        Answer("", _BATCH_SCHEMA, "t", {}),
        Answer("/results/0", _ENTRY_SCHEMA, "t", {"entry": 0}),
        Answer("/results/1", _ENTRY_SCHEMA, "t", {"entry": 1}),
    ]
    shown = present_many(reply, answers, target=_BATCH_TARGET, store=store, ttl_hours=1).reply
    assert estimate_tokens(shown, as_sent=False) <= _BATCH_TARGET
    assert "cut" not in shown or "/results" not in shown["cut"]
    first, second = shown["results"]
    assert (first["index"], second["index"]) == (0, 1)
    assert first["stored_answer"]["id"] != second["stored_answer"]["id"]
    assert first["data"]["table"] == first_rows[: first["cut"]["/data/table"]["returned"]]
    assert second["data"]["table"] == second_rows[: second["cut"]["/data/table"]["returned"]]
    assert _read_on(store, first) == first_rows
    assert _read_on(store, second) == second_rows


@pytest.mark.parametrize("folder", ["s", "l" * 30, "l" * 60])
def test_a_cut_answer_shows_the_most_rows_that_fit_beside_an_answer_sent_whole(
    tmp_path: Path, folder: str
):
    """Guards against one answer of a reply being sized with the stored copy
    of another answer that goes out whole: that copy is not sent, so it took
    room from the cut answer's rows, more of it the longer the store's path.
    The cut answer shows as many rows as fit; one more is over the target.
    Each folder's full path stays short of the Windows path limit."""
    store = Store(tmp_path / folder)
    cut_rows = [{"r": index} for index in range(400)]
    whole_rows = [{"r": index} for index in range(10)]
    reply = {
        "results": [
            {"index": 0, "data": {"table": cut_rows}},
            {"index": 1, "data": {"table": whole_rows}},
        ]
    }
    answers = [
        Answer("", _BATCH_SCHEMA, "t", {}),
        Answer("/results/0", _ENTRY_SCHEMA, "t", {"entry": 0}),
        Answer("/results/1", _ENTRY_SCHEMA, "t", {"entry": 1}),
    ]
    shown = present_many(reply, answers, target=_BATCH_TARGET, store=store, ttl_hours=1).reply
    cut, whole = shown["results"]
    assert whole["data"]["table"] == whole_rows
    assert not whole.get("cut") and "stored_answer" not in whole
    returned = cut["cut"]["/data/table"]["returned"]
    assert cut["data"]["table"] == cut_rows[:returned]
    assert estimate_tokens(shown, as_sent=False) <= _BATCH_TARGET
    more = json.loads(json.dumps(shown))
    more["results"][0]["data"]["table"] = cut_rows[: returned + 1]
    more["results"][0]["cut"]["/data/table"]["returned"] = returned + 1
    assert estimate_tokens(more, as_sent=False) > _BATCH_TARGET


def test_a_capped_reply_over_a_long_list_is_not_sized_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Guards against a reply whose list is capped being sized whole before
    it is cut: the cap cuts it whatever the target, so no size is taken of
    more entries than the cap keeps."""
    store = _store(tmp_path)
    rows = [{"n": index} for index in range(100_000)]
    schema = {"type": "object", "properties": {"rows": {"type": "array", CUT: ITEMS}}}
    sized: list[int] = []
    real = presenter._size

    def recorded(reply):
        held = reply.get("rows")
        sized.append(len(held) if isinstance(held, list) else 0)
        return real(reply)

    monkeypatch.setattr(presenter, "_size", recorded)
    shown = present_many(
        {"rows": rows},
        [Answer("", schema, "t", {}, caps={"/rows": 50})],
        target=10_000,
        store=store,
        ttl_hours=1,
    ).reply
    assert shown["rows"] == rows[:50]
    assert shown["cut"]["/rows"]["total"] == 100_000
    assert max(sized, default=0) <= 50


# ---------------------------------------------------------------------------
# The readers
# ---------------------------------------------------------------------------


def test_a_second_page_reader_for_a_tool_is_refused():
    """Guards against two modules each registering how a tool's pages are
    read, the later one silently replacing the earlier."""
    with pytest.raises(
        RuntimeError, match="a page reader for 'verify_circuit' is already registered"
    ):
        _base.register_page_reader(
            "verify_circuit",
            schema={},
            gone="",
            again=lambda stored: None,
            annotate=lambda stored: (None, None),
        )
