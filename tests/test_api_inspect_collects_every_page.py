"""The Python API's inspect returns every row of a query, computed once.

``Api.inspect`` returns each query's complete answer: it computes the query
once and cuts nothing, where an MCP reply too long for its target is cut and
read on page by page. Each query here runs through the real handlers both
ways: page by page through the API's raw-page door under the smallest
target, which returns each page as MCP sends it, and once through the API,
whose rows must be every row of every page, in order.

Before the API read a query's complete answer, it followed each page's
cursor and joined the pages, which computed the query again for every page
and, for a kind that pages one list, kept the newest page alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.config import ServerConfig
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import inspect_tools
from tests._ltspice_window import a_window, put_windows
from tests.conftest import SyncApi
from tests.test_inspect_simulator_docs import an_install

#: The smallest target a call may ask for, under which each input below is cut.
SMALL = 500

#: Rows enough that each list below is cut under ``SMALL``.
MANY = 120


@pytest.fixture
def computed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each query the handler computes, by kind, through the real ``_dispatch``."""
    calls: list[str] = []
    real = inspect_tools._dispatch

    async def counted(query: Any, state: SessionState) -> dict[str, Any]:
        calls.append(query.kind)
        return await real(query, state)

    monkeypatch.setattr(inspect_tools, "_dispatch", counted)
    return calls


def page_by_page(api: SyncApi, query: dict[str, Any], rows: str) -> list[dict[str, Any]]:
    """The query's first entry under ``SMALL`` and each page after it, read
    through the API's raw-page door with the page call."""
    pointer = f"/data/{rows}"
    pages = [api.inspect(raw_page=True, budget=SMALL, queries=[query])["results"][0]]
    cursor = pages[-1].get("cut", {}).get(pointer, {}).get("next")
    while cursor is not None:
        assert len(pages) < 4 * MANY, "the cursor never ran out"
        (entry,) = api.inspect(
            raw_page=True, budget=SMALL, queries=[{"kind": "page", "cursor": cursor}]
        )["results"]
        assert entry["ok"], entry
        pages.append(entry["reply"])
        cursor = pages[-1]["cut"][pointer].get("next")
    return pages


def collected_whole(
    state: SessionState, computed: list[str], query: dict[str, Any], rows: str
) -> None:
    """The query read through the API, computed once, holds every row its
    pages hold, in order."""
    api = SyncApi(state)
    pages = page_by_page(api, query, rows)
    assert pages[0]["ok"], pages[0]
    assert len(pages) > 1, "one page proves nothing about reading on"
    del computed[:]
    (whole,) = api.inspect(queries=[query])["results"]
    assert computed == [query["kind"]]
    assert whole["ok"], whole
    assert not {"cut", "stored_answer", "next_cursor"} & set(whole)
    assert whole["data"][rows] == [row for page in pages for row in page["data"].get(rows, [])]
    assert len(whole["data"][rows]) == pages[0]["cut"][f"/data/{rows}"]["total"]


def a_deck(work_dir: Path) -> Path:
    deck = work_dir / "ladder.cir"
    deck.write_text(
        "* ladder\n" + "".join(f"R{n} a n{n} 1k\n" for n in range(MANY)) + ".end\n",
        encoding="utf-8",
    )
    return deck


def test_components(state_no_sim: SessionState, work_dir: Path, computed: list[str]):
    query = {"kind": "components", "path": str(a_deck(work_dir))}
    collected_whole(state_no_sim, computed, query, "components")


def test_a_netlist_net(state_no_sim: SessionState, work_dir: Path, computed: list[str]):
    query = {"kind": "net", "path": str(a_deck(work_dir)), "at": "a"}
    collected_whole(state_no_sim, computed, query, "members")


def test_models(state_no_sim: SessionState, work_dir: Path, computed: list[str]):
    library = work_dir / "diodes.lib"
    library.write_text(
        "".join(f".model D{n} D(Is=1e-14)\n" for n in range(MANY)), encoding="utf-8"
    )
    query = {"kind": "model", "mode": "enumerate", "libs": [str(library)]}
    collected_whole(state_no_sim, computed, query, "results")


def test_hierarchy(state_no_sim: SessionState, work_dir: Path, computed: list[str]):
    deck = work_dir / "blocks.cir"
    blocks = "".join(f"X{n} n{n} leaf\n" for n in range(MANY))
    deck.write_text(
        f"* blocks\n.subckt leaf p\nR1 p 0 1k\n.ends leaf\n{blocks}.end\n", encoding="utf-8"
    )
    query = {"kind": "hierarchy", "path": str(deck), "simulator": "ngspice"}
    collected_whole(state_no_sim, computed, query, "instances")


def test_the_documents_open_in_ltspice(
    asc_state: SessionState, asc_file: Path, tmp_path: Path, computed: list[str]
):
    designs = {str(asc_file.with_name(f"deck{n}.net")): "* deck\n" for n in range(MANY)}
    put_windows(asc_state, tmp_path / "world.json", [a_window(designs)])
    collected_whole(asc_state, computed, {"kind": "open_in_ltspice"}, "designs")


@pytest.mark.parametrize(("query", "rows"), [({}, "docs"), ({"name": "keys.md"}, "sections")])
def test_simulator_docs_whole_and_computed_once(
    config: ServerConfig,
    tmp_path_factory: pytest.TempPathFactory,
    computed: list[str],
    query: dict[str, Any],
    rows: str,
):
    """A short list is the complete answer at once, as on MCP."""
    simulator = an_install(tmp_path_factory.mktemp("install"))
    state = SessionState.create(config, available={"fake": simulator})
    asked = {"kind": "simulator_docs", **query}
    (page,) = SyncApi(state).inspect(raw_page=True, queries=[asked])["results"]
    del computed[:]
    (whole,) = SyncApi(state).inspect(queries=[asked])["results"]
    assert computed == ["simulator_docs"]
    assert whole["data"][rows] == page["data"][rows]
    assert "next_cursor" not in page
