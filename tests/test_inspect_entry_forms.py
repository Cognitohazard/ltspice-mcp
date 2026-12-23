"""An ``inspect`` entry is one of two forms, by ``ok``.

A good entry (``ok: true``) carries its answer (``data``, or ``tool`` and
``reply`` on a page) and never ``error``; a failed entry (``ok: false``)
carries ``error`` and nothing of an answer. The Python API answers only the
fields of an entry's own form: reading ``data`` of a failed entry raises
``KeyError`` naming the form, where one object holding every field answered
an empty ``data`` and a failed query read as a circuit with no components.
The replies on the wire are unchanged: every entry the tool sends is of one
form, and the presenter cuts the lists of a good entry as before.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ltspice_mcp.lib import presenter
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools import inspect_tools
from ltspice_mcp.tools._base import MAX_PAGE_SIZE, caps_without_target
from tests.conftest import SyncApi, dispatched

pytestmark = pytest.mark.asyncio

#: Resistors in the deck below: more than a reply under ``SMALL`` holds.
PARTS = 120

#: The smallest target a call may ask for.
SMALL = 500

#: The fields of each form, in the order the schema declares them.
GOOD_FIELDS = (
    "index, kind, ok, tool, reply, data, cut, stored_answer, page_of, "
    "source_changed, source_not_checked, entries_not_shown"
)
FAILED_FIELDS = "index, kind, ok, error"


def _deck(work_dir: Path) -> Path:
    deck = work_dir / "ok.cir"
    lines = [f"R{i} n{i} n{i + 1} 1k" for i in range(PARTS)]
    deck.write_text("* chain\n" + "\n".join(lines) + "\n.op\n.end\n", encoding="utf-8")
    return deck


def _other_form(field: str, form: str, fields: str) -> str:
    return re.escape(
        f"{field!r} belongs to another form of this result. This one is the form "
        f"with {form}; its fields are {fields}."
    )


def _entry_validator(form: int | None = None) -> jsonschema.Draft202012Validator:
    """A validator of one entry as the tool publishes it, or of one of its forms."""
    published = inspect_tools.handle_inspect.__dict__["__output_schema__"]
    entry = published["properties"]["results"]["items"]
    return jsonschema.Draft202012Validator(entry if form is None else entry["oneOf"][form])


async def test_reading_the_other_forms_field_raises_in_python(
    state_no_sim: SessionState, work_dir: Path
):
    queries = [
        {"kind": "components", "path": str(work_dir / "missing.cir")},
        {"kind": "components", "path": str(_deck(work_dir))},
    ]
    result = await asyncio.to_thread(lambda: SyncApi(state_no_sim).inspect(queries=queries))
    bad, good = result["results"]

    with pytest.raises(KeyError, match=_other_form("data", "ok=False", FAILED_FIELDS)):
        bad["data"]
    with pytest.raises(KeyError, match=_other_form("error", "ok=True", GOOD_FIELDS)):
        good["error"]
    assert bad.get("data") is None
    assert bad["error"]["code"] == "circuit_not_found"
    assert {row["reference"] for row in good["data"]["components"]} == {
        f"R{i}" for i in range(PARTS)
    }


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(
            {"index": 0, "kind": "components", "ok": False, "error": {"code": "read_error", "message": "m"}, "data": {}},
            id="a failed entry with data",
        ),
        pytest.param(
            {"index": 0, "kind": "components", "ok": True, "data": {}, "error": {"code": "read_error", "message": "m"}},
            id="a good entry with an error",
        ),
        pytest.param({"index": 0, "kind": None, "ok": False}, id="a failed entry with no error"),
        pytest.param({"index": 0, "kind": "components", "ok": True, "answer": {}}, id="an undeclared field"),
    ],
)  # fmt: skip
async def test_the_entry_schema_refuses_a_field_of_the_other_form(entry: dict[str, Any]):
    assert not _entry_validator().is_valid(entry)


async def test_a_page_and_a_cut_stored_answer_are_of_the_good_form(
    state_no_sim: SessionState, work_dir: Path
):
    query = {"kind": "components", "path": str(_deck(work_dir))}
    (first,) = (await dispatched(state_no_sim, "inspect", queries=[query], budget=SMALL))["results"]
    assert {"cut", "stored_answer"} <= set(first)
    cursor = first["cut"]["/data/components"]["next"]
    (page,) = (
        await dispatched(
            state_no_sim, "inspect", queries=[{"kind": "page", "cursor": cursor}], budget=SMALL
        )
    )["results"]
    assert {"tool", "reply"} <= set(page)
    for entry in (first, page):
        _entry_validator(0).validate(entry)


async def test_a_batch_half_failing_cuts_only_the_good_entries_lists(
    state_no_sim: SessionState, work_dir: Path
):
    deck = _deck(work_dir)
    queries = [
        {"kind": "components", "path": str(deck if i % 2 == 0 else work_dir / f"missing{i}.cir")}
        for i in range(50)
    ]
    reply = await dispatched(state_no_sim, "inspect", queries=queries, budget=SMALL)
    entries = reply["results"]
    assert [e["index"] for e in entries] == list(range(50))
    for entry in entries[1::2]:
        assert set(entry) == {"index", "kind", "ok", "error"}
        _entry_validator(1).validate(entry)
    for entry in entries[0::2]:
        assert set(entry["cut"]) == {"/data/components"}
        _entry_validator(0).validate(entry)


async def test_the_lists_cut_and_their_caps_follow_the_good_form():
    """Guards the readers of the entry schema that find the lists to cut and
    their caps: a walk that did not enter the entry's forms would find no list
    of an answered entry, and every list of its reply would go uncut."""
    good = {
        "index": 0,
        "kind": "components",
        "ok": True,
        "data": {"components": [{"reference": "R1"}], "coordinates": [{"x": 0, "y": 0}]},
    }
    failed = {"index": 1, "kind": "components", "ok": False, "error": {"code": "c", "message": "m"}}
    schema = inspect_tools._ENTRY_SCHEMA
    assert [p for p, _ in presenter.cuttable_lists(good, schema)] == [
        "/data/components",
        "/data/coordinates",
    ]
    assert presenter.cuttable_lists(failed, schema) == []
    assert caps_without_target(
        good, schema, named={"/data/coordinates": inspect_tools._COORDINATES_WITHOUT_TARGET}
    ) == {
        "/data/components": MAX_PAGE_SIZE,
        "/data/coordinates": inspect_tools._COORDINATES_WITHOUT_TARGET,
    }
