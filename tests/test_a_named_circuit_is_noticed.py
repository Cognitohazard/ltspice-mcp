"""A circuit a call names is noticed the same way through both entries.

A call whose top-level ``path`` or ``netlist`` names a circuit file puts that
circuit in the recent-circuits index, so ``jobs(action="list")`` lists it, and
loads the jobs the store holds for it, so a session started after a restart
answers for them. The tool call and the Python API notice it in one place,
after the call's arguments are validated.

The tool call runs through the server's dispatch on the test's loop. The
Python API is a real ``Api``, which runs every call of a script on its own
loop: the recent-index write is a background task of the session, so it is
awaited on that loop through the session's ``settled``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.api import Api
from ltspice_mcp.lib import recent
from ltspice_mcp.lib.job_registry import JobRegistry
from ltspice_mcp.resources import handle_read_resource
from ltspice_mcp.state import SessionState
from tests.conftest import (
    dispatch,
    fake_simulator,
    patch_stub_bootstrap,
    persist_experiment_record,
)

_DECK = "* noticed\nR1 in out 1k\nC1 out 0 1n\nV1 in 0 1\n.op\n.end\n"


@pytest.fixture(autouse=True)
def _own_home(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A recent-circuits index of this test's own, empty at its start."""
    monkeypatch.setenv("LTSPICE_MCP_HOME", str(work_dir / "home"))


class _Entry:
    """One way in: the tool call through the server's dispatch, or a real
    ``Api`` adopting the same session."""

    def __init__(self, state: SessionState, api: Api | None) -> None:
        self.state = state
        self.api = api

    async def call(self, tool: str, **arguments: Any) -> dict[str, Any]:
        if self.api is None:
            result = await dispatch(self.state, tool, arguments)
            assert result.structured_content is not None, result.content
            return result.structured_content
        return await asyncio.to_thread(getattr(self.api, tool), **arguments)

    async def settled(self) -> None:
        """Wait for the session's background work on the loop that started it."""
        if self.api is None:
            await self.state.settled()
            return
        api = self.api
        await asyncio.to_thread(lambda: api._call(self.state.settled()))


@pytest.fixture(params=["tool call", "python api"])
def entry(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    opened: list[Api] = []

    def open_entry(state: SessionState) -> _Entry:
        if request.param == "tool call":
            return _Entry(state, None)
        patch_stub_bootstrap(monkeypatch, state)
        api = Api()
        opened.append(api)
        return _Entry(state, api)

    yield open_entry
    for api in opened:
        api.close()


def _indexed() -> list[str]:
    return [entry["path"] for entry in recent.load()]


def _listed(data: dict[str, Any]) -> list[str]:
    return [group["path"] for group in data["circuits"]["items"]]


def _deck(path: Path) -> Path:
    path.write_text(_DECK, encoding="utf-8")
    return path


async def test_a_circuit_named_by_a_call_that_does_not_run_it_is_listed(
    state_no_sim: SessionState, work_dir: Path, entry: Any
):
    """A circuit only verified is in the recent index and the job list. One
    named only inside an argument (an inspect query's ``path``) is in neither:
    only a top-level ``path`` or ``netlist`` names the call's circuit."""
    caller = entry(state_no_sim)
    never = _deck(work_dir / "never.cir")
    nested = _deck(work_dir / "nested.cir")

    await caller.call("verify_circuit", path=str(never))
    await caller.call("inspect", queries=[{"kind": "components", "path": str(nested)}])
    await caller.settled()

    assert _indexed() == [str(never.resolve())]
    listed = _listed(await caller.call("jobs", action="list"))
    assert listed == [str(never.resolve())]


def _results_resource_ids(state: SessionState) -> list[str]:
    result = handle_read_resource("spice://results/", state)
    text = result.contents[0].text  # type: ignore[union-attr]
    return [item["job_id"] for item in json.loads(text)["jobs"]]


async def test_a_circuit_named_after_a_restart_loads_its_stored_jobs(
    state_no_sim: SessionState, work_dir: Path, entry: Any
):
    """A new session on the same store, with nothing preloaded, loads the
    stored job of the circuit a call names."""
    circuit = _deck(work_dir / "rc.cir")
    persist_experiment_record(work_dir, circuit, "exp_before_restart")
    caller = entry(state_no_sim)
    assert "exp_before_restart" not in state_no_sim.all_jobs

    await caller.call("verify_circuit", path=str(circuit))
    await caller.settled()

    assert "exp_before_restart" in state_no_sim.all_jobs
    assert "exp_before_restart" in await asyncio.to_thread(_results_resource_ids, state_no_sim)
    assert _indexed() == [str(circuit.resolve())]


async def test_a_tool_call_refused_for_its_arguments_no_longer_notices_its_circuit(
    state_no_sim: SessionState, work_dir: Path
):
    """The circuit of a call is read from its validated arguments, so a call
    refused for them names no circuit: neither its stored jobs are loaded nor
    the recent index is written."""
    circuit = _deck(work_dir / "refused.cir")
    persist_experiment_record(work_dir, circuit, "exp_of_refused")

    result = await dispatch(
        state_no_sim, "verify_circuit", {"path": str(circuit), "no_such_field": 1}
    )
    await state_no_sim.settled()

    assert result.is_error
    assert result.structured_content is not None
    assert result.structured_content["code"] == "invalid_arguments"
    assert "exp_of_refused" not in state_no_sim.all_jobs
    assert _indexed() == []


async def test_a_circuit_named_through_the_tool_call_and_the_python_api_is_read_and_indexed_once(
    state_with_sim: SessionState,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """A raw page passes the tool call's entry and an automatic call the
    Python API's. One session reads a circuit's stored jobs once and writes it
    to the recent index once, however many calls name it. ``run_experiments``
    names its circuit only inside ``circuits[]``, which neither entry reads;
    it adds no read and no second write."""
    circuit = _deck(work_dir / "once.cir")
    persist_experiment_record(work_dir, circuit, "exp_stored")
    reads: list[Path] = []
    touches: list[Path] = []
    read_jobs = JobRegistry._read_persisted_jobs
    touch = recent.touch

    def counted_read(registry: JobRegistry, resolved: Path) -> Any:
        reads.append(resolved)
        return read_jobs(registry, resolved)

    def counted_touch(path: Path, *args: Any, **kwargs: Any) -> Any:
        touches.append(path)
        return touch(path, *args, **kwargs)

    monkeypatch.setattr(JobRegistry, "_read_persisted_jobs", counted_read)
    monkeypatch.setattr(recent, "touch", counted_touch)
    fake_simulator(monkeypatch)
    patch_stub_bootstrap(monkeypatch, state_with_sim)
    api = Api()
    try:

        def calls() -> dict[str, Any]:
            api.verify_circuit(raw_page=True, path=str(circuit))
            api.verify_circuit(path=str(circuit))
            receipt = api.run_experiments(
                request_id="noticed-once", circuits=[{"path": str(circuit)}]
            )
            api._call(state_with_sim.settled())
            return receipt

        receipt = await asyncio.to_thread(calls)
    finally:
        api.close()

    assert receipt["status"] == "completed", receipt
    resolved = circuit.resolve()
    assert reads.count(resolved) == 1
    assert touches == [resolved]
    assert "exp_stored" in state_with_sim.all_jobs
