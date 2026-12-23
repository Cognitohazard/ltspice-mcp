"""One call reads a page of any cut reply: ``inspect`` with a ``page`` query.

``verify_circuit``, ``run_experiments``, ``jobs``, ``analyze_results`` and
``inspect`` send a reply too long for its target cut, each cut list naming a
cursor (``cut[<pointer>].next``). ``inspect(queries=[{"kind": "page",
"cursor": <next>}])`` reads the page that cursor names, whichever tool gave it:
a stored answer's page is read by that tool's registered page reader, a record
cursor (a job's run rows, a job's circuit-check findings) by its kind's record
reader. The page sits under the entry's ``reply``, in the owning tool's output
schema, named by ``tool``. Several pages and fresh queries in one call share
the call's target. Every cut reply names this call once, through
``continuation.page_call``.

Every call goes through the server's dispatch with a real session, or through
the Python API's methods over the same session.
"""

from __future__ import annotations

import ast
import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import ApiValidationError
from ltspice_mcp.config import ServerConfig
from ltspice_mcp.lib import continuation, presenter
from ltspice_mcp.lib.continuation import Unfilled
from ltspice_mcp.lib.cursor_codec import encode_cursor
from ltspice_mcp.lib.pin_legend import encode_page_cursor
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS
from ltspice_mcp.lib.response_budget import estimate_tokens
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import receipts
from tests._source_scan import modules
from tests.conftest import (
    LIVENESS_S,
    SyncApi,
    dispatched,
    make_experiment_job,
    recorded_fixture_simulator,
    stage_recorded_fixture,
    submit_experiment,
)
from tests.reply_check import refused_reply

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "ltspice_mcp"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _at(node: Any, pointer: str) -> Any:
    for part in presenter.split_pointer(pointer):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


async def _page(state: SessionState, cursor: str, **arguments: Any) -> dict[str, Any]:
    """The one entry of a page call for ``cursor``."""
    reply = await dispatched(
        state, "inspect", queries=[{"kind": "page", "cursor": cursor}], **arguments
    )
    (entry,) = reply["results"]
    return entry


async def _read_on(
    state: SessionState, cut: dict[str, Any], pointer: str, *, tool: str, **arguments: Any
) -> list[dict[str, Any]]:
    """Every page read on from ``cut[pointer]`` with the page call, each a
    page of ``tool``'s reply."""
    pages = []
    entry = cut[pointer]
    while "next" in entry:
        page = await _page(state, entry["next"], **arguments)
        assert page["ok"], page
        assert page["kind"] == "page"
        assert page["tool"] == tool
        pages.append(page["reply"])
        entry = page["reply"]["cut"][pointer]
    return pages


def _ohms_deck(state: SessionState, count: int) -> Path:
    """A deck of ``count`` resistors, each value written with an Ω sign: one
    finding per card."""
    cards = "".join(f"R{index} a 0 {index + 1}Ω\n" for index in range(count))
    deck = state.working_dir / "ohms.cir"
    deck.write_bytes(f"* ohms\n{cards}.end\n".encode())
    return deck


def _big_netlist(state: SessionState, parts: int = 200) -> Path:
    deck = state.working_dir / "big.cir"
    deck.write_text(
        "* big\n" + "".join(f"R{i} n{i} n{i + 1} 1k\n" for i in range(parts)) + ".end\n"
    )
    return deck


def page_call(cursor: Any) -> str:
    return continuation.page_call(cursor)


def _said() -> str:
    """The sentence every cut reply names its way on with, as the one writer
    writes it: the page call with the cut entry's next as a placeholder."""
    return page_call(Unfilled("the cut entry's next"))


# ---------------------------------------------------------------------------
# The writer
# ---------------------------------------------------------------------------


def test_the_page_call_is_written_one_way_with_its_python_form():
    assert page_call("c1") == (
        'inspect(queries=[{"kind": "page", "cursor": "c1"}]) '
        '(Python: api.inspect(queries=[{"kind": "page", "cursor": "c1"}], raw_page=True))'
    )
    assert _said() == continuation.PAGE_CALL
    assert "<the cut entry's next>" in _said()


# ---------------------------------------------------------------------------
# verify_circuit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_verify_findings_read_on_by_the_page_call_rebuild_the_complete_answer(
    state_no_sim: SessionState,
):
    deck = _ohms_deck(state_no_sim, 300)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    cut = first["cut"]["/findings"]
    assert cut["total"] == 300
    assert cut["returned"] < 300
    assert first["hint"].count(_said()) == 1
    pages = await _read_on(state_no_sim, first["cut"], "/findings", tool="verify_circuit")
    for page in pages:
        assert page["page_of"] == "/findings"
        assert page["stored_answer"]["id"] == first["stored_answer"]["id"]
    rebuilt = [*first["findings"], *(row for page in pages for row in page["findings"])]
    whole = await asyncio.to_thread(lambda: SyncApi(state_no_sim).verify_circuit(path=str(deck)))
    assert len(whole["findings"]) == 300
    assert rebuilt == whole["findings"]


@pytest.mark.asyncio
async def test_a_page_of_a_changed_circuit_says_so_through_the_page_call(
    state_no_sim: SessionState,
):
    deck = _ohms_deck(state_no_sim, 300)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    deck.write_bytes(deck.read_bytes() + b"* edited\n")
    page = await _page(state_no_sim, first["cut"]["/findings"]["next"])
    assert page["ok"]
    changed = page["reply"]["source_changed"]
    assert changed["changed"] == [str(deck)]
    assert "verify_circuit" in changed["detail"]


# ---------------------------------------------------------------------------
# analyze_results
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_per_run_page_holds_the_request_s_limit_through_the_page_call(
    state_no_sim: SessionState,
):
    state_no_sim.config.default_budget = 0
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    job = make_experiment_job(state_no_sim, job_id="exp_rows", count=400, raw=raw)
    first = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": job.job_id, "label": "dut"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        include={"per_run": {"limit": 50}},
    )
    pointer = "/results/v/per_run/items"
    assert first["cut"][pointer]["returned"] == 50
    assert first["hint"].count(_said()) == 1
    pages = await _read_on(state_no_sim, first["cut"], pointer, tool="analyze_results")
    assert [len(_at(page, pointer)) for page in pages] == [50] * 7
    rows = [*_at(first, pointer), *(row for page in pages for row in _at(page, pointer))]
    assert [row["case_id"] for row in rows] == [f"case-{index:04d}" for index in range(400)]


@pytest.mark.asyncio
async def test_a_per_run_page_keeps_the_measured_false_its_tool_keeps(
    state_no_sim: SessionState,
):
    """A value recipe at a time between samples reports ``exact_match: false``
    (900 us is not a sample of the recorded transient). The first reply keeps
    it, as analyze_results keeps every measured value; a page read with the
    page call, through the server or the Python API, keeps it too."""
    state_no_sim.config.default_budget = 0
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    job = make_experiment_job(state_no_sim, job_id="exp_rows", count=80, raw=raw)
    first = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": job.job_id, "label": "dut"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        include={"per_run": True},
    )
    pointer = "/results/v/per_run/items"
    assert {row["value"]["exact_match"] for row in _at(first, pointer)} == {False}
    cursor = first["cut"][pointer]["next"]
    page = (await _page(state_no_sim, cursor))["reply"]
    assert [row["value"].get("exact_match") for row in _at(page, pointer)] == [False] * len(
        _at(page, pointer)
    )
    api = SyncApi(state_no_sim)
    read = await asyncio.to_thread(
        lambda: api.inspect(queries=[{"kind": "page", "cursor": cursor}], raw_page=True)
    )
    (entry,) = read["results"]
    assert {row["value"].get("exact_match") for row in _at(entry["reply"], pointer)} == {False}


# ---------------------------------------------------------------------------
# jobs: list and run rows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_jobs_list_reads_on_through_the_page_call(
    state_no_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    from ltspice_mcp.lib import recent

    monkeypatch.setenv("LTSPICE_MCP_HOME", str(state_no_sim.working_dir / "recent-state"))
    for index in range(3):
        circuit = state_no_sim.working_dir / f"c{index}.cir"
        circuit.write_text("* c\nR1 a 0 1k\n.op\n.end\n")
        await asyncio.to_thread(recent.touch, circuit)
    first = await dispatched(state_no_sim, "jobs", action="list", limit=1)
    assert first["hint"].count(_said()) == 1
    pages = await _read_on(state_no_sim, first["cut"], "/circuits/items", tool="jobs")
    paths = [row["path"] for row in (*first["circuits"]["items"], *(r for p in pages for r in p["circuits"]["items"]))]
    assert len(paths) == len(set(paths)) == 3


@pytest.mark.asyncio
async def test_run_rows_read_by_the_page_call_keep_the_run_fields_of_the_first_call(
    state_no_sim: SessionState,
):
    state_no_sim.config.default_budget = 0
    job = make_experiment_job(state_no_sim, job_id="exp_runs", count=120)
    first = await dispatched(
        state_no_sim, "jobs", action="runs", job_id=job.job_id, run_fields=["case_id", "status"]
    )
    assert first["hint"].count(_said()) == 1
    pages = await _read_on(state_no_sim, first["cut"], "/runs/items", tool="jobs")
    assert len(pages) == 2
    for page in [first, *pages]:
        assert {tuple(sorted(row)) for row in page["runs"]["items"]} == {("case_id", "status")}
    rows = [*first["runs"]["items"], *(row for page in pages for row in page["runs"]["items"])]
    assert [row["case_id"] for row in rows] == [f"case-{index:04d}" for index in range(120)]


@pytest.mark.asyncio
async def test_a_run_rows_cursor_of_the_old_form_reads_every_field_and_says_so(
    state_no_sim: SessionState,
):
    state_no_sim.config.default_budget = 0
    job = make_experiment_job(state_no_sim, job_id="exp_runs", count=120)
    # A record cursor as written before the row projection travelled in it.
    old = encode_cursor({"record": "job_runs", "key": job.job_id, "offset": 50})
    page = await _page(state_no_sim, old)
    assert page["ok"], page
    reply = page["reply"]
    assert reply["cut"]["/runs/items"]["offset"] == 50
    assert "raw" in reply["runs"]["items"][0]
    assert (
        "This cursor is from before run_fields travelled with it; every field is shown."
        in reply["hint"]
    )
    fresh = await dispatched(state_no_sim, "jobs", action="runs", job_id=job.job_id)
    again = await _page(state_no_sim, fresh["cut"]["/runs/items"]["next"])
    assert "before run_fields" not in again["reply"]["hint"]


# ---------------------------------------------------------------------------
# run_experiments
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_receipt_cut_over_its_run_rows_reads_on_from_the_job_s_record(
    state_with_sim: SessionState, monkeypatch: pytest.MonkeyPatch
):
    recorded_fixture_simulator(monkeypatch)
    state_with_sim.config.default_budget = 0
    deck = state_with_sim.working_dir / "grid.cir"
    deck.write_text("* grid\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.tran 1m\n.end\n")
    payload: dict[str, Any] = {
        "request_id": "grid-page-call",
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
    assert receipt["cut"]["/runs/items"]["returned"] == 50
    assert receipt["hint"].count(_said()) == 1
    page = await _page(state_with_sim, receipt["cut"]["/runs/items"]["next"])
    assert page["ok"], page
    assert page["tool"] == "jobs"
    reply = page["reply"]
    assert reply["action"] == "runs"
    assert reply["status"] == "completed"
    assert reply["progress"]
    assert len(reply["runs"]["items"]) == 14
    assert reply["runs"]["items"][0]["run_index"] == receipt["runs"]["items"][-1]["run_index"] + 1


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_components_answer_read_on_by_the_page_call_rebuilds_every_row(
    state_no_sim: SessionState,
):
    deck = _big_netlist(state_no_sim)
    reply = await dispatched(
        state_no_sim, "inspect", queries=[{"kind": "components", "path": str(deck)}], budget=1000
    )
    (entry,) = reply["results"]
    pages = await _read_on(
        state_no_sim, entry["cut"], "/data/components", tool="inspect", budget=1000
    )
    rows = [*entry["data"]["components"], *(r for p in pages for r in p["data"]["components"])]
    names = [row["reference"] for row in rows]
    assert len(names) == 200
    assert set(names) == {f"R{index}" for index in range(200)}


@pytest.mark.asyncio
async def test_a_small_budget_page_names_the_call_once_and_holds_more_than_one_row(
    state_no_sim: SessionState,
):
    """At budget 500 a page of a 200-part netlist's components held one row
    before the page call: its hint wrote the query and its cursor twice, in
    the MCP and the Python form. Named once, with the cursor left in cut, a
    page holds more."""
    deck = _big_netlist(state_no_sim)
    reply = await dispatched(
        state_no_sim, "inspect", queries=[{"kind": "components", "path": str(deck)}], budget=500
    )
    (entry,) = reply["results"]
    cursor = entry["cut"]["/data/components"]["next"]
    assert cursor not in entry["data"]["hint"]
    assert entry["data"]["hint"].count(_said()) == 1
    page = (await _page(state_no_sim, cursor, budget=500))["reply"]
    assert page["data"]["hint"].count(_said()) == 1
    assert page["cut"]["/data/components"]["returned"] > 1
    assert entry["cut"]["/data/components"]["returned"] > 1


# ---------------------------------------------------------------------------
# A batch of pages
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pages_of_three_tools_and_a_fresh_query_share_one_target(
    state_no_sim: SessionState,
):
    deck = _ohms_deck(state_no_sim, 300)
    # verify_circuit takes no budget: the session's default target cuts it.
    state_no_sim.config.default_budget = 4000
    findings = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    state_no_sim.config.default_budget = 0
    raw = stage_recorded_fixture(state_no_sim.working_dir, "ltspice_tran_rc")
    rows_job = make_experiment_job(state_no_sim, job_id="exp_rows", count=400, raw=raw)
    analysis = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"job_id": rows_job.job_id, "label": "dut"}],
        recipes=[{"key": "v", "metric": "value", "expr": "V(out)", "at": "900u"}],
        include={"per_run": {"limit": 50}},
    )
    runs = await dispatched(state_no_sim, "jobs", action="runs", job_id=rows_job.job_id)
    netlist = _big_netlist(state_no_sim)
    cursors = [
        findings["cut"]["/findings"]["next"],
        analysis["cut"]["/results/v/per_run/items"]["next"],
        runs["cut"]["/runs/items"]["next"],
    ]
    budget = 3000
    reply = await dispatched(
        state_no_sim,
        "inspect",
        queries=[
            *({"kind": "page", "cursor": cursor} for cursor in cursors),
            {"kind": "components", "path": str(netlist)},
        ],
        budget=budget,
    )
    entries = reply["results"]
    assert [entry.get("tool") for entry in entries] == [
        "verify_circuit",
        "analyze_results",
        "jobs",
        None,
    ]
    assert all(entry["ok"] for entry in entries)
    assert estimate_tokens(reply) <= budget
    held = [
        entries[0]["reply"]["cut"]["/findings"],
        entries[1]["reply"]["cut"]["/results/v/per_run/items"],
        entries[2]["reply"]["cut"]["/runs/items"],
        entries[3]["cut"]["/data/components"],
    ]
    # Every list is cut and keeps at least one entry: none is emptied for
    # another, and none sent whole while another is cut short.
    for entry in held:
        assert entry["returned"] >= 1
        assert "next" in entry


# ---------------------------------------------------------------------------
# edit_schematic's view cursors
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_view_cursor_given_to_the_page_call_is_refused_naming_view_cursors(
    state_no_sim: SessionState,
):
    page = await _page(state_no_sim, encode_page_cursor("touched", 20))
    assert not page["ok"]
    assert page["error"]["code"] == "invalid_cursor"
    assert (
        "is an edit_schematic view cursor, not a page cursor; pass it to edit_schematic "
        "as view_cursors" in page["error"]["message"]
    )


# ---------------------------------------------------------------------------
# Expired, removed, unknown
# ---------------------------------------------------------------------------


def _stored_file(reply: dict) -> Path:
    """The file holding the answer a cut reply stored."""
    return Path(reply["stored_answer"]["path"])


def _rewrite_stored(reply: dict, **fields: object) -> None:
    """Change fields of the file holding the answer a cut reply stored."""
    path = _stored_file(reply)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.asyncio
async def test_an_expired_answer_s_page_is_refused_with_its_tool_s_way_to_a_fresh_one(
    state_no_sim: SessionState,
):
    from ltspice_mcp.tools import verify

    deck = _ohms_deck(state_no_sim, 300)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    _rewrite_stored(first, expires_at="2000-01-01T00:00:00+00:00")
    page = await _page(state_no_sim, first["cut"]["/findings"]["next"])
    assert not page["ok"]
    assert page["error"]["code"] == "invalid_cursor"
    assert "is gone" in page["error"]["message"]
    assert verify._CHECK_AGAIN in page["error"]["message"]


@pytest.mark.asyncio
async def test_a_removed_answer_s_page_is_refused_as_gone(state_no_sim: SessionState):
    deck = _ohms_deck(state_no_sim, 300)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    _stored_file(first).unlink()
    page = await _page(state_no_sim, first["cut"]["/findings"]["next"])
    assert not page["ok"]
    assert page["error"]["code"] == "invalid_cursor"
    assert "is gone" in page["error"]["message"]


@pytest.mark.asyncio
async def test_a_stored_answer_of_a_tool_with_no_reader_is_refused(state_no_sim: SessionState):
    deck = _ohms_deck(state_no_sim, 300)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    _rewrite_stored(first, tool="no_such_tool")
    page = await _page(state_no_sim, first["cut"]["/findings"]["next"])
    assert not page["ok"]
    assert page["error"]["code"] == "invalid_cursor"


# ---------------------------------------------------------------------------
# The Python API
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_python_api_reads_a_page_with_raw_page_only(state_no_sim: SessionState):
    deck = _ohms_deck(state_no_sim, 300)
    first = await dispatched(state_no_sim, "verify_circuit", path=str(deck))
    cursor = first["cut"]["/findings"]["next"]
    api = SyncApi(state_no_sim)
    read = await asyncio.to_thread(
        lambda: api.inspect(queries=[{"kind": "page", "cursor": cursor}], raw_page=True)
    )
    (entry,) = read["results"]
    assert entry["tool"] == "verify_circuit"
    assert (
        entry["reply"]["findings"][0]
        == (await _page(state_no_sim, cursor))["reply"]["findings"][0]
    )
    with pytest.raises(ApiValidationError, match=r"raw_page=True"):
        await asyncio.to_thread(lambda: api.inspect(queries=[{"kind": "page", "cursor": cursor}]))


@pytest.mark.asyncio
async def test_the_python_api_refuses_a_removed_continuation_argument_naming_the_page_call(
    state_no_sim: SessionState,
):
    deck = _ohms_deck(state_no_sim, 3)
    api = SyncApi(state_no_sim)
    with pytest.raises(
        ApiValidationError,
        match=re.escape(
            "'findings_cursor' was removed: read a later page with "
            'inspect(queries=[{"kind": "page", "cursor": <the cut entry\'s next>}])'
        ),
    ):
        await asyncio.to_thread(lambda: api.verify_circuit(path=str(deck), findings_cursor="x"))


@pytest.mark.asyncio
async def test_the_python_api_refuses_a_query_cursor_as_removed_not_as_a_paging_control(
    state_no_sim: SessionState,
):
    """A ``cursor`` in a query of another kind than ``page`` is no paging
    control the automatic mode could hand to ``raw_page=True``: it is a
    removed argument, and both modes fail that query alone, as the MCP call
    does, naming the page call."""
    deck = _ohms_deck(state_no_sim, 3)
    api = SyncApi(state_no_sim)
    query = {"kind": "components", "path": str(deck), "cursor": "x"}
    removed = (
        "'cursor' was removed: read a later page with "
        'inspect(queries=[{"kind": "page", "cursor": <the cut entry\'s next>}])'
    )
    wire = await dispatched(state_no_sim, "inspect", queries=[query])
    for raw_page in (False, True):
        read = await asyncio.to_thread(
            lambda raw_page=raw_page: api.inspect(queries=[query], raw_page=raw_page)
        )
        (entry,) = read["results"]
        assert entry["ok"] is False
        assert entry["error"]["code"] == "invalid_query"
        assert removed in entry["error"]["message"]
        assert entry == wire["results"][0]


# ---------------------------------------------------------------------------
# The conformance hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_hook_checks_a_page_against_its_owning_tool_s_schema(
    state_no_sim: SessionState,
):
    from ltspice_mcp.tools import _base, inspect_tools

    schema = {
        "type": "object",
        "properties": {
            "items": {"type": "array", CUT: ITEMS, "items": {"type": "integer"}},
            "cut": _base.CUT_SCHEMA,
            "stored_answer": _base.STORED_ANSWER_SCHEMA,
            "page_of": _base.PAGE_OF_SCHEMA,
        },
        "additionalProperties": False,
    }
    _base.register_page_reader(
        "test_strict_tool",
        schema=schema,
        gone="Ask again.",
        again=lambda stored: None,
        annotate=lambda stored: (None, None),
        sources=lambda stored: presenter.SourceCheck(),
    )
    try:
        answer = {"items": list(range(300)), "extra": "not in the schema"}
        stored = presenter.present(
            answer,
            schema,
            target=200,
            tool="test_strict_tool",
            snapshot={},
            store=state_no_sim.store,
            ttl_hours=1,
        )
        cursor = stored.reply["cut"]["/items"]["next"]
        # Called below the server, which would turn the hook's failure into an
        # error reply.
        with refused_reply("test_strict_tool"):
            await inspect_tools.handle_inspect(
                inspect_tools.InspectInput.model_validate(
                    {"queries": [{"kind": "page", "cursor": cursor}]}
                ),
                state_no_sim,
            )
    finally:
        _base._PAGE_READERS.pop("test_strict_tool", None)


# ---------------------------------------------------------------------------
# A job's circuit-check findings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_job_s_circuit_findings_cut_read_on_from_its_record(
    config: ServerConfig, project_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from tests.conftest import fake_simulator
    from tests.test_run_checks import _many_findings_sheet, _run, _state

    fake_simulator(monkeypatch)
    state = _state(config)
    sheet = _many_findings_sheet(state, project_dir)
    data = await _run(state, sheet, budget=500, request_id="many-findings-paged")
    pointer = receipts.CHECK_ROWS
    cut = data["cut"][pointer]
    # The run rows are whole: the findings' sentence names the page call on
    # its own, with no run-rows sentence beside it.
    assert "/runs/items" not in data["cut"]
    assert cut["total"] == 306
    assert "next" in cut
    assert data["hint"].count(_said()) == 1
    assert "verify_circuit reports all" not in data["hint"]
    pages = await _read_on(state, data["cut"], pointer, tool="jobs", budget=4000)
    rows = [*_at(data, pointer), *(row for page in pages for row in _at(page, pointer))]
    record = json.loads(Store(state.working_dir).job_record(data["job_id"]).read_text())
    (source,) = record["sources"]
    assert [(row["rule_id"], row["at"]) for row in rows] == [
        (row["rule_id"], row["at"]) for row in source["checks"]["findings"]
    ]


@pytest.mark.asyncio
async def test_a_receipt_with_its_rows_and_findings_cut_names_the_page_call_once(
    config: ServerConfig, project_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    from tests.conftest import fake_simulator
    from tests.test_run_checks import _many_findings_sheet, _run, _state

    fake_simulator(monkeypatch)
    state = _state(config)
    sheet = _many_findings_sheet(state, project_dir)
    data = await _run(
        state,
        sheet,
        budget=3000,
        variations=[{"kind": "assign", "assign": {"R0": [f"{n}k" for n in range(1, 80)]}}],
    )
    assert "next" in data["cut"][receipts.CHECK_ROWS]
    assert "next" in data["cut"]["/runs/items"]
    assert data["hint"].count(_said()) == 1
    # Each list reads on from its own cut entry.
    assert f"cut['{receipts.CHECK_ROWS}'].next" in data["hint"]


# ---------------------------------------------------------------------------
# capabilities' inspect_page_size
# ---------------------------------------------------------------------------


def test_the_page_size_limit_says_it_holds_only_with_no_target():
    from ltspice_mcp.tools import inspect_tools

    found = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "inspect_page_size" and isinstance(value, dict):
                    found.append(value.get("description", ""))
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(inspect_tools._OUTPUT_SCHEMA)
    (description,) = found
    assert "no size target" in description
    surface = (PACKAGE.parents[1] / "docs" / "design" / "mcp_surface.md").read_text(
        encoding="utf-8"
    )
    (line,) = [line for line in surface.splitlines() if "inspect_page_size" in line]
    assert "no size target" in line


# ---------------------------------------------------------------------------
# The last page of a net's pins
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_last_pins_page_names_the_coordinates_only_when_they_were_cut(
    state_no_sim: SessionState, work_dir_sheet: tuple[SessionState, Path]
):
    state, sheet = work_dir_sheet
    query = {"kind": "net", "path": str(sheet), "at": "R0.2"}

    async def last_pins_page(**arguments: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        (entry,) = (await dispatched(state, "inspect", queries=[query], **arguments))["results"]
        pages = await _read_on(state, entry["cut"], "/data/pins", tool="inspect", **arguments)
        return entry, pages[-1]

    # No target: the pins are held to 100 of 102, the 102 coordinates to 500.
    state.config.default_budget = 0
    entry, page = await last_pins_page()
    assert "/data/coordinates" not in entry["cut"]
    assert "coordinates" not in page["data"].get("hint", "")
    # A small target cuts both.
    state.config.default_budget = 600
    entry, page = await last_pins_page()
    assert "next" in entry["cut"]["/data/coordinates"]
    assert "cut['/data/coordinates'].next" in page["data"]["hint"]
    assert "Where the first reply cut" not in page["data"]["hint"]
    # An answer stored before it kept what its first reply cut: the page says
    # where the coordinates continue in the case they were cut.
    path = _stored_file(entry)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["first_cut"]
    path.write_text(json.dumps(data), encoding="utf-8")
    pages = await _read_on(state, entry["cut"], "/data/pins", tool="inspect")
    assert "Where the first reply cut the coordinates" in pages[-1]["data"]["hint"]


@pytest.fixture
def work_dir_sheet(state_no_sim: SessionState) -> tuple[SessionState, Path]:
    import shutil

    from tests.test_inspect_through_the_presenter import BENCHMARK, SHEET, SYMBOLS

    for symbol in SYMBOLS:
        shutil.copy(BENCHMARK / f"{symbol}.asy", state_no_sim.working_dir / f"{symbol}.asy")
    sheet = state_no_sim.working_dir / SHEET
    shutil.copy(BENCHMARK / SHEET, sheet)
    return state_no_sim, sheet


# ---------------------------------------------------------------------------
# Comments
# ---------------------------------------------------------------------------


def test_no_comment_describes_the_removed_budget_ladder_as_present():
    text = " ".join((PACKAGE / "tools" / "receipts.py").read_text(encoding="utf-8").split())
    for said in ("budget ladder", "budget-negotiate", "a budget re-renders", "as the ladder"):
        assert said not in text, said


# ---------------------------------------------------------------------------
# The writer guard
# ---------------------------------------------------------------------------


def _is_page_query(node: ast.Dict) -> bool:
    """Whether a dict literal is a page query: kind "page" with a cursor (a
    page entry of a reply has a kind "page" and no cursor)."""
    fields = {
        key.value: value
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant)
    }
    kind = fields.get("kind")
    return isinstance(kind, ast.Constant) and kind.value == "page" and "cursor" in fields


def test_no_page_call_is_written_by_hand():
    """The page call is written by ``continuation.page_call`` alone: no other
    module spells it in a string or builds its query as a dict literal."""
    written = []
    for name, tree in modules().items():
        if name == "lib/continuation.py":
            continue
        for node in ast.walk(tree):
            spelled = (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and '"kind": "page"' in node.value
            )
            built = isinstance(node, ast.Dict) and _is_page_query(node)
            if (spelled or built) and isinstance(node, ast.expr):
                written.append(f"{name}:{node.lineno}")
    assert not written, written


#: The flags that said an ``inspect`` list was cut before ``cut`` said it: no
#: reply holds one now, so no module writes one. (``edit_schematic`` views
#: keep their own flags.)
_RETIRED_CUT_FLAGS = ("coordinates_truncated",)


def test_no_module_writes_a_retired_cut_flag():
    written = [
        f"{name}:{node.lineno}"
        for name, tree in modules().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value in _RETIRED_CUT_FLAGS
    ]
    assert not written, written
