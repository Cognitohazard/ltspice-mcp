"""A reference lookup states each field entry its matches share once.

``inspect(kind="reference")`` with a ``query`` returns matches, each with its
``fields``. A field entry (compared as a whole) that two or more matches of
the same tool carry is given once, in ``data.shared_fields[tool][name]``, and
each such match lists the name alone, a string, in its place.
Matches of different tools share nothing, and an entry that differs in any
key is not shared.

Every call goes through the server's dispatch with a real session, or through
the Python API's methods over the same session.
"""

from __future__ import annotations

import json
from typing import Any

from mcp import types

from ltspice_mcp.state import SessionState
from ltspice_mcp.tools.reference_index import (
    BranchEntry,
    FieldEntry,
    build_index,
    search_branches,
    shared_view,
)
from tests.conftest import SyncApi, dispatch, dispatched, read_page_entry

#: The reply the server sent before this change for "phase margin", limit 5,
#: in characters of its text block, measured on a fresh session's first call:
#: the state the test below measures in too. Both replies then carry the same
#: reminder to read the guide in their hint, so only the matches differ.
_BEFORE_CHARS = 8725

#: The fields at least two of the five "phase margin" matches carry alike, by
#: hand from the five recipes' field tables: all five take key, sources and
#: signal; stability, tone, bode_point and signal_stats take reduce, spec and
#: spec's three keys; stability, tone and signal_stats take field; tone and
#: signal_stats take window and its two keys.
_PHASE_MARGIN_SHARED = (
    "key",
    "sources",
    "reduce",
    "field",
    "spec",
    "spec.min",
    "spec.max",
    "spec.allow_incomplete",
    "signal",
    "window",
    "window.start",
    "window.end",
)


def _reference(query: str, limit: int = 5, **more: Any) -> dict[str, Any]:
    return {"kind": "reference", "query": query, "limit": limit, **more}


def _entry(name: str, tool: str = "analyze_results") -> BranchEntry:
    (found,) = (e for e in build_index() if e.tool == tool and e.name == name)
    return found


def _field(branch: BranchEntry, name: str) -> dict[str, Any]:
    (found,) = (f.as_dict() for f in branch.fields if f.name == name)
    return found


def _resolved(matches: list[dict[str, Any]], shared: dict[str, dict[str, dict]]):
    """The matches with every stub replaced by the entry it names."""
    return [
        {
            **match,
            "fields": [
                shared[match["tool"]][f] if isinstance(f, str) else f
                for f in match.get("fields", [])
            ],
        }
        for match in matches
    ]


def _stubs(match: dict[str, Any]) -> list[str]:
    return [f for f in match.get("fields", []) if isinstance(f, str)]


async def test_phase_margin_states_its_shared_fields_once_and_resolves_to_the_whole_answer(
    state_no_sim: SessionState,
):
    """Fails while each match repeats every field entry in full: the reply
    carries no ``shared_fields`` and is no shorter than before. Before this
    change the reply measured 8725 characters (``_BEFORE_CHARS``)."""
    result = await dispatch(state_no_sim, "inspect", {"queries": [_reference("phase margin")]})
    (entry,) = result.structured_content["results"]
    data = entry["data"]
    matches, shared = data["matches"], data["shared_fields"]

    assert [m["name"] for m in matches] == [
        "stability", "tone", "bode_point", "bode_crossing", "signal_stats",
    ]  # fmt: skip
    stability = _entry("stability")
    assert shared == {
        "analyze_results": {name: _field(_entry("tone"), name) for name in _PHASE_MARGIN_SHARED}
    }
    assert {name: shared["analyze_results"][name] for name in ("key", "sources", "signal")} == {
        name: _field(stability, name) for name in ("key", "sources", "signal")
    }
    for match in matches:
        assert {"key", "sources", "signal"} <= set(_stubs(match))

    whole, _ = search_branches("phase margin", limit=5)
    assert _resolved(matches, shared) == [branch.as_dict() for branch in whole]

    text = result.content[-1]
    assert isinstance(text, types.TextContent)
    sent = len(text.text)
    assert sent <= _BEFORE_CHARS * 0.70, (sent, _BEFORE_CHARS)


async def test_rise_time_shares_only_within_a_tool(state_no_sim: SessionState):
    """Fails if a field the four recipes and ``run_experiments`` both take were
    shared across the two tools, or if a field one recipe alone carries were
    made a stub."""
    # run_experiments is among the matches by the word "timeout" of its
    # execution.run_timeout_s: a query word matches whole words only.
    (entry,) = (
        await dispatched(state_no_sim, "inspect", queries=[_reference("rise time timeout")])
    )["results"]
    data = entry["data"]
    matches, shared = data["matches"], data["shared_fields"]

    assert [(m["tool"], m["name"]) for m in matches] == [
        ("analyze_results", "edges"),
        ("analyze_results", "time_steps"),
        ("analyze_results", "transient_response"),
        ("analyze_results", "waveform"),
        ("run_experiments", "run_experiments"),
    ]
    assert list(shared) == ["analyze_results"]
    (run,) = (m for m in matches if m["tool"] == "run_experiments")
    assert _stubs(run) == []
    # signal: edges and transient_response; window: all four. levels and
    # edge: edges alone, so each stays in full in its one match.
    assert set(shared["analyze_results"]) == {
        "key", "sources", "reduce", "field", "spec", "spec.min", "spec.max",
        "spec.allow_incomplete", "signal", "window", "window.start", "window.end",
    }  # fmt: skip
    (edges,) = (m for m in matches if m["name"] == "edges")
    assert {"levels", "edge"}.isdisjoint(_stubs(edges))
    whole, _ = search_branches("rise time timeout", limit=5)
    assert _resolved(matches, shared) == [branch.as_dict() for branch in whole]


async def test_one_match_has_nothing_to_share(state_no_sim: SessionState):
    """A guard: fails if a lone match's own fields were made stubs of
    themselves, or an empty ``shared_fields`` were sent."""
    (entry,) = (await dispatched(state_no_sim, "inspect", queries=[_reference("stability", 1)]))[
        "results"
    ]
    (match,) = entry["data"]["matches"]
    assert "shared_fields" not in entry["data"]
    assert _stubs(match) == []
    assert match == _entry("stability").as_dict()


def _branch(tool: str, name: str, *fields: FieldEntry) -> BranchEntry:
    return BranchEntry(tool, "recipe", name, "s", "c", (), fields)


def test_an_entry_that_differs_in_any_key_is_not_shared():
    """Fails if fields were matched by name rather than as a whole entry, or
    if two tools' alike entries were shared."""
    one = FieldEntry("n", "number", False, "1", "")
    other = FieldEntry("n", "number", False, "2", "")
    alike = FieldEntry("k", "string", True, "", "")
    matches, shared = shared_view(
        [_branch("a", "x", one, alike), _branch("a", "y", other, alike), _branch("b", "z", alike)]
    )
    assert shared == {"a": {"k": alike.as_dict()}}
    assert [m["fields"] for m in matches] == [
        [one.as_dict(), "k"],
        [other.as_dict(), "k"],
        [alike.as_dict()],
    ]


def test_the_form_most_matches_carry_is_the_one_shared():
    """Where one tool's matches carry a name in two forms, the form two of
    them carry is shared and the form one carries stays in full. Fails if the
    form shared were the first met rather than the most carried."""
    lone = FieldEntry("n", "number", False, "1", "")
    common = FieldEntry("n", "number", False, "2", "")
    matches, shared = shared_view(
        [_branch("a", "x", lone), _branch("a", "y", common), _branch("a", "z", common)]
    )
    assert shared == {"a": {"n": common.as_dict()}}
    assert [m["fields"] for m in matches] == [[lone.as_dict()], ["n"], ["n"]]


async def test_a_page_of_matches_names_where_its_shared_entries_are(state_no_sim: SessionState):
    """Fails if a page of a cut answer held a name the first reply's
    ``shared_fields`` cannot resolve, or did not say where to read it."""
    query = _reference("signal", 50)
    reply = await dispatched(state_no_sim, "inspect", queries=[query])
    (first,) = reply["results"]
    assert "/data/matches" in first["cut"], "the default target no longer cuts 50 matches"
    # shared_fields is never cut: the first reply fits its target with it.
    assert not [o for o in reply.get("observations", []) if o.get("code") == "budget_not_met"]
    shared = first["data"]["shared_fields"]
    whole, _ = search_branches("signal", limit=50)

    matches = list(first["data"]["matches"])
    cursor = first["cut"]["/data/matches"].get("next")
    stub_pages = 0
    while cursor is not None:
        page = await read_page_entry(state_no_sim, cursor)
        assert "shared_fields" not in page["data"]
        held = page["data"]["matches"]
        if any(_stubs(m) for m in held):
            stub_pages += 1
            assert "shared_fields" in page["data"]["hint"]
        for match in held:
            for name in _stubs(match):
                assert name in shared[match["tool"]]
        matches.extend(held)
        cursor = page["cut"]["/data/matches"].get("next")
    assert stub_pages, "no page held a stub: the page's hint went unchecked"
    assert _resolved(matches, shared) == [branch.as_dict() for branch in whole]


def test_the_python_api_returns_the_same_shape_with_every_match(state_no_sim: SessionState):
    """Fails if the Python API's complete answer differed in shape from the
    reply (full entries where the reply names a shared one)."""
    api = SyncApi(state_no_sim)
    (entry,) = api.inspect(queries=[_reference("signal", 20)])["results"]
    data = entry["data"]
    assert len(data["matches"]) == 20
    whole, _ = search_branches("signal", limit=20)
    assert data["shared_fields"]
    assert any(_stubs(m) for m in data["matches"])
    assert _resolved(data["matches"], data["shared_fields"]) == [b.as_dict() for b in whole]
    assert "cut" not in entry
    json.dumps(data)
