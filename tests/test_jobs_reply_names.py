"""One name for one thing: the lists of a ``jobs`` reply, the files a
provenance row names, and the bound of a wait.

Every list a ``jobs`` reply carries sits under the name of what it lists
(``circuits``, ``kills``, ``runs``), as the run receipt's ``runs`` does; a
provenance row of ``analyze_results`` names a run's file by its role (``raw``,
``log``, ``console``), as the run row does; and a wait is bounded by
``wait_s`` at both doors, as ``execution.wait_s`` is. An old name is refused
or absent, never served beside the new one. The stored formats (the result
set's manifest, the job record) keep their keys: the names change where a
stored record becomes a reply row.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import Api, ApiValidationError
from ltspice_mcp.lib import experiment_store, recent, result_store
from ltspice_mcp.lib.cursor_codec import decode_cursor, encode_cursor
from ltspice_mcp.lib.store import Store
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.analyze import _source_hashes
from ltspice_mcp.tools.jobs import JOBS_OUTPUT_SCHEMA
from tests.conftest import (
    SyncApi,
    dispatch,
    dispatched,
    make_experiment_job,
    read_page_entry,
    stage_recorded_fixture,
)
from tests.reply_check import declared_output_schemas

#: The names a run's file had in a provenance row before it was named by its role.
_PATH_NAMES = frozenset({"raw_path", "log_path", "console_path"})


def _forms(schema: dict[str, Any]) -> list[dict[str, Any]]:
    """Each form a ``jobs`` reply takes: one per action."""
    return [form for key in ("oneOf", "anyOf") for form in schema.get(key, ())] or [schema]


def _property_names(node: Any) -> set[str]:
    """Every property name declared anywhere in a schema."""
    names: set[str] = set()
    if isinstance(node, dict):
        properties = node.get("properties")
        if isinstance(properties, dict):
            names.update(properties)
        for child in node.values():
            names |= _property_names(child)
    elif isinstance(node, list):
        for child in node:
            names |= _property_names(child)
    return names


def test_no_jobs_reply_form_declares_a_page_at_its_top_level():
    forms = _forms(JOBS_OUTPUT_SCHEMA)
    assert len(forms) > 1
    for form in forms:
        action = form["properties"]["action"].get("const")
        top = set(form["properties"]) & {"items", "total", "returned"}
        assert not top, f"jobs(action={action!r}) declares {sorted(top)} at its top level"
    lists = {
        form["properties"]["action"]["const"]: form["properties"]
        for form in forms
        if form["properties"]["action"].get("const") in {"list", "cancel", "runs"}
    }
    for action, name in (("list", "circuits"), ("cancel", "kills"), ("runs", "runs")):
        assert {"items", "total", "returned"} <= set(lists[action][name]["properties"])


def test_no_reply_names_a_run_file_by_its_path_name():
    found = {
        f"{module.__name__}.{handler.__name__}": sorted(_property_names(schema) & _PATH_NAMES)
        for module, handler, schema in declared_output_schemas()
    }
    assert {where: names for where, names in found.items() if names} == {}


@pytest.mark.asyncio
async def test_a_list_page_sits_under_circuits_and_reads_on_from_its_pointer(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
    for index in range(20):
        circuit = work_dir / f"c{index:02d}.cir"
        circuit.write_text("V1 in 0 1\nR1 in 0 1k\n.op\n.end\n")
        await asyncio.to_thread(recent.touch, circuit)

    first = await dispatched(state_no_sim, "jobs", action="list", limit=50, budget=500)
    whole = await asyncio.to_thread(lambda: SyncApi(state_no_sim).jobs(action="list"))

    assert "items" not in first and "total" not in first
    assert first["circuits"]["total"] == 20
    held = first["cut"]["/circuits/items"]
    assert held["returned"] == first["circuits"]["returned"] == len(first["circuits"]["items"])
    assert held["returned"] < 20 and held["next"]
    # The Python door is the whole answer, under the same name.
    assert whole["circuits"]["total"] == whole["circuits"]["returned"] == 20
    assert "items" not in whole

    shown = [group["path"] for group in first["circuits"]["items"]]
    cursor = held["next"]
    while cursor is not None:
        page = await read_page_entry(state_no_sim, cursor, budget=500)
        shown += [group["path"] for group in page["circuits"]["items"]]
        cursor = page["cut"]["/circuits/items"].get("next")
    assert shown == [group["path"] for group in whole["circuits"]["items"]]


@pytest.mark.asyncio
async def test_a_list_cursor_naming_the_list_at_the_top_is_refused_as_invalid(
    state_no_sim: SessionState, work_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    """A cursor minted while a list's groups sat at the top of its reply names
    ``/items`` over an answer stored in that shape; read now, it is refused,
    never answered with a page of another list."""
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "recent-state"))
    for index in range(3):
        circuit = work_dir / f"c{index}.cir"
        circuit.write_text("V1 in 0 1\nR1 in 0 1k\n.op\n.end\n")
        await asyncio.to_thread(recent.touch, circuit)
    first = await dispatched(state_no_sim, "jobs", action="list", limit=1)
    body = decode_cursor(first["cut"]["/circuits/items"]["next"])

    # The stored answer and its cursor as they were written before the rename.
    path = Store(state_no_sim.working_dir).stored_answer(body["answer"])
    stored = json.loads(path.read_text(encoding="utf-8"))
    answer = stored["answer"]
    answer.update(answer.pop("circuits"))
    path.write_text(json.dumps(stored), encoding="utf-8")
    old = encode_cursor({**body, "list": "/items"})

    (entry,) = (
        await dispatched(state_no_sim, "inspect", queries=[{"kind": "page", "cursor": old}])
    )["results"]

    assert entry["ok"] is False
    assert entry["error"]["code"] == "invalid_cursor"
    assert "reply" not in entry
    assert "send the call that gave the cursor again" in entry["error"]["hint"]


@pytest.mark.asyncio
async def test_a_wait_bounded_by_timeout_s_is_refused_naming_wait_s_at_the_tool(
    state_no_sim: SessionState,
):
    job = make_experiment_job(state_no_sim, job_id="exp-waiting", status="queued")

    result = await dispatch(
        state_no_sim,
        "jobs",
        {"action": "wait", "job_id": job.job_id, "timeout_s": 1},  # timing: data; an argument the call refuses, which nothing waits on
    )

    assert result.is_error
    data = result.structured_content
    assert data is not None
    assert data["code"] == "invalid_arguments"
    assert "'timeout_s' is now 'wait_s'" in data["error"]
    waited = await dispatched(state_no_sim, "jobs", action="wait", job_id=job.job_id, wait_s=0)
    assert waited["timed_out"] is True


def test_a_wait_bounded_by_timeout_s_is_refused_naming_wait_s_in_python(
    state_no_sim: SessionState,
):
    api = SyncApi(state_no_sim)
    job = make_experiment_job(state_no_sim, job_id="exp-waiting", status="queued")

    with pytest.raises(ApiValidationError, match="'timeout_s' is now 'wait_s'"):
        api.jobs(action="wait", job_id=job.job_id, timeout_s=1)  # timing: data; an argument the call refuses, which nothing waits on


def test_api_wait_takes_wait_s_and_refuses_the_old_names(state_no_sim: SessionState):
    assert "wait_s" in inspect.signature(Api.wait).parameters
    api = SyncApi(state_no_sim)
    job = make_experiment_job(state_no_sim, job_id="exp-waiting", status="queued")

    # timing: data; arguments the call refuses, which nothing waits on
    for old, given in (("timeout_s", 5), ("timeout", 5), ("timeout_s", None)):
        with pytest.raises(ApiValidationError, match=rf"wait takes no '{old}': .* named wait_s"):
            api.wait(job.job_id, **{old: given})
    waited = api.wait(job.job_id, wait_s=0)
    assert waited["timed_out"] is True
    assert waited["status"] == "queued"


def test_a_runs_answer_holds_its_rows_under_runs(state_no_sim: SessionState):
    api = SyncApi(state_no_sim)
    job = make_experiment_job(state_no_sim, job_id="exp-rows", count=2)

    answer = api.jobs(action="runs", job_id=job.job_id)

    with pytest.raises(KeyError, match="items"):
        answer["items"]
    rows = answer["runs"]["items"]
    assert [row["case_id"] for row in rows] == ["case-0000", "case-0001"]
    # The row names the case's files by role, read from the record's raw_file.
    assert rows[0]["raw"] == str(job.cases[0].raw_file)
    saved = json.loads(experiment_store.save_job(job).read_text(encoding="utf-8"))
    assert {"raw_file", "log_file"} <= set(saved["cases"][0])


@pytest.mark.asyncio
async def test_a_provenance_row_names_each_file_by_its_role(
    state_no_sim: SessionState, work_dir: Path
):
    raw = stage_recorded_fixture(work_dir, "ltspice_tran_rc")
    log = raw.with_suffix(".log")

    data = await dispatched(
        state_no_sim,
        "analyze_results",
        sources=[{"path": "ltspice_tran_rc.raw", "label": "a"}],
        recipes=[{"key": "s", "metric": "summary"}],
        include={"provenance": True},
    )

    (row,) = data["source_hashes"]
    assert not set(row) & _PATH_NAMES
    assert Path(row["raw"]) == raw.resolve()
    assert Path(row["log"]) == log.resolve()
    assert row["raw_present"] is True and row["log_present"] is True

    # The result set on disk keeps the manifest keys it was stored under, so
    # a set stored before the rename reads as the same row.
    stored_file = result_store.result_path(data["result_set_id"], state_no_sim.working_dir)
    stored = json.loads(stored_file.read_text(encoding="utf-8"))
    (manifest,) = stored["source_manifests"]
    assert {"raw_path", "log_path", "console_path"} <= set(manifest)
    item = result_store._decode(stored, stored_file)
    (reread,) = _source_hashes(item, provenance=True)
    assert reread["raw"] == manifest["raw_path"] == row["raw"]
    assert reread["log"] == manifest["log_path"] == row["log"]
    assert reread["console"] == manifest["console_path"]
