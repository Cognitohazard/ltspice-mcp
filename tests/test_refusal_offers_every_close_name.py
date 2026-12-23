"""A refusal of a name that names nothing offers every known name that is as
close, and a value of a fixed list and a field inside a recipe or an
``inspect`` query get an offer too.

Design principle "Refusals say how to fix the request" (``docs/DESIGN.md``).
The question is which known name a name that names nothing was meant to be;
``closest_name.reading`` answers it, and every refusal renders its answer
(``did_you_mean``). Each refusal below is sent through the server's own
dispatch (``server.call_tool``) and through the Python API.

The names that two known names are as close to are computed from the input
schemas the server publishes, not copied: one typo (a letter added, dropped
or changed, or two neighbours swapped, counted on the name's letters) of a
name of a place that is also one typo from another name of that place.
"""

from __future__ import annotations

import ast
import asyncio
import string
from collections.abc import Iterator
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pytest

import ltspice_mcp.tools  # noqa: F401  (registers every tool)
from ltspice_mcp.api import ApiValidationError
from ltspice_mcp.lib.closest_name import CLOSENESS, did_you_mean, reading
from ltspice_mcp.state import SessionState
from tests._source_scan import modules
from tests.conftest import FIXTURES_DIR, SyncApi, advertised_input_schemas, dispatch, dispatched

# ---------------------------------------------------------------------------
# The names the server publishes, by place
# ---------------------------------------------------------------------------


def _walk(
    node: Any, defs: dict[str, Any], places: list[tuple[str, ...]], seen: tuple[str, ...] = ()
) -> None:
    """Collect each place's names (an object's properties) and each fixed
    list's values (an ``enum``, or the tags of a union) under ``node``."""
    if isinstance(node, list):
        for item in node:
            _walk(item, defs, places, seen)
        return
    if not isinstance(node, dict):
        return
    if "$ref" in node:
        name = str(node["$ref"]).rpartition("/")[2]
        if name not in seen:
            _walk(defs.get(name, {}), defs, places, (*seen, name))
        return
    if isinstance(node.get("enum"), list) and all(isinstance(v, str) for v in node["enum"]):
        places.append(tuple(node["enum"]))
    if isinstance(node.get("properties"), dict):
        places.append(tuple(node["properties"]))
    for key in ("oneOf", "anyOf"):
        branches = [_resolved(branch, defs) for branch in node.get(key, ())]
        tags: dict[str, list[str]] = {}
        for branch in branches:
            for name, spec in (branch.get("properties") or {}).items():
                if isinstance(spec, dict) and isinstance(spec.get("const"), str):
                    tags.setdefault(name, []).append(spec["const"])
        places.extend(tuple(values) for values in tags.values() if len(values) > 1)
    for value in node.values():
        _walk(value, defs, places, seen)


def _resolved(node: Any, defs: dict[str, Any]) -> dict[str, Any]:
    if isinstance(node, dict) and "$ref" in node:
        return defs.get(str(node["$ref"]).rpartition("/")[2], {})
    return node if isinstance(node, dict) else {}


def _published_places() -> list[tuple[str, ...]]:
    """Every place's names and every fixed list's values, once each."""
    places: list[tuple[str, ...]] = []
    for schema in advertised_input_schemas().values():
        _walk(schema, schema.get("$defs", {}), places)
    return list(dict.fromkeys(tuple(sorted(set(names))) for names in places if len(names) > 1))


def _letters(name: str) -> str:
    return "".join(ch for ch in name if ch not in "_- ").lower()


def _one_typo(one: str, other: str) -> bool:
    """Whether ``other`` is ``one`` with one letter added, dropped or changed,
    or two neighbouring letters swapped."""
    if one == other or abs(len(one) - len(other)) > 1:
        return False
    if len(one) == len(other):
        differ = [i for i in range(len(one)) if one[i] != other[i]]
        return len(differ) == 1 or (
            len(differ) == 2
            and differ[1] == differ[0] + 1
            and one[differ[0]] == other[differ[1]]
            and one[differ[1]] == other[differ[0]]
        )
    short, long_ = sorted((one, other), key=len)
    return any(long_[:i] + long_[i + 1 :] == short for i in range(len(long_)))


def _typos(name: str) -> Iterator[str]:
    """Every one-typo respelling of ``name``."""
    for i in range(len(name)):
        yield name[:i] + name[i + 1 :]
        if i + 1 < len(name):
            yield name[:i] + name[i + 1] + name[i] + name[i + 2 :]
        for ch in string.ascii_lowercase + string.digits + "_":
            yield name[:i] + ch + name[i + 1 :]
    for i in range(len(name) + 1):
        for ch in string.ascii_lowercase:
            yield name[:i] + ch + name[i:]


def _between_two() -> list[tuple[str, tuple[str, str], tuple[str, ...]]]:
    """Each written name that names nothing at its place and is one typo
    from exactly two of its names, both close to it as an offer measures
    closeness (:data:`CLOSENESS`), with those two and the place's names."""
    found: dict[tuple[str, tuple[str, ...]], tuple[str, str]] = {}
    for known in _published_places():
        letters = {name: _letters(name) for name in known}
        for name in known:
            for written in _typos(name):
                if written in known or any(
                    _letters(written) == spelled for spelled in letters.values()
                ):
                    continue
                close = tuple(
                    n
                    for n in known
                    if _one_typo(_letters(written), letters[n])
                    and SequenceMatcher(None, written, n).ratio() >= CLOSENESS
                )
                if len(close) == 2:
                    found[(written, known)] = (close[0], close[1])
    return [(written, close, known) for (written, known), close in found.items()]


_BETWEEN_TWO = _between_two()


def test_the_published_schemas_hold_names_between_two_names_of_one_place():
    # A walk that found no such name would pass every check below.
    assert len(_BETWEEN_TWO) > 100
    pairs = {frozenset(close) for _, close, _ in _BETWEEN_TWO}
    assert frozenset({"symbol", "symbols"}) in pairs
    assert frozenset({"R90", "M90"}) in pairs
    assert frozenset({"case_id", "case_ids"}) in pairs


def test_a_name_one_typo_from_two_names_is_offered_both_and_read_as_neither():
    alone = [
        (written, close, did_you_mean(written, known))
        for written, close, known in _BETWEEN_TWO
        if not all(f"{name!r}" in did_you_mean(written, known) for name in close)
    ]
    assert not alone, f"{len(alone)} of {len(_BETWEEN_TWO)} offer less than both: {alone[:5]}"
    certain = [
        (written, close, reading(written, known).certain)
        for written, close, known in _BETWEEN_TWO
        if reading(written, known).certain is not None
    ]
    assert not certain, certain[:5]


# ---------------------------------------------------------------------------
# What reading gives: one certain name, or the names a refusal offers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "known", "certain", "offered"),
    [
        # Letter case and separators leave one name with the same letters.
        ("Recipes", ("recipes", "sources", "step"), "recipes", ("recipes",)),
        ("allSteps", ("all_steps", "step", "steps"), "all_steps", ("all_steps",)),
        ("ALL-STEPS", ("all_steps", "step"), "all_steps", ("all_steps",)),
        # One typo from exactly one name, no other close name.
        ("al_steps", ("all_steps", "sources", "recipes"), "all_steps", ("all_steps",)),
        # Two names are as close: neither is read.
        ("symbolz", ("symbol", "symbols", "net"), None, ("symbol", "symbols")),
        # One typo from one name, but another is alike word for word: not read.
        ("rulse", ("rules", "runs", "seed"), None, ("rules", "runs")),
        # A typo that changes a unit word: offered, not read.
        ("level_ms", ("level_s", "gain"), None, ("level_s",)),
        # One typo, but not close as an offer measures it: neither read nor offered.
        ("a_b_c_d", ("abce",), None, ()),
        # A unit word is never added: offered, not read.
        ("wait", ("wait_s", "job_id"), None, ("wait_s",)),
        # A name of three letters is never read through a typo.
        ("nte", ("net", "at", "x"), None, ("net",)),
        # Two names with the same letters: neither is read.
        ("ab_c", ("a_bc", "abc_"), None, ("a_bc", "abc_")),
    ],
)
def test_reading_gives_the_one_certain_name_or_the_offer(
    written: str, known: tuple[str, ...], certain: str | None, offered: tuple[str, ...]
):
    read = reading(written, known)
    assert read.certain == certain
    assert read.offered == offered


def test_every_case_and_separator_respelling_of_a_published_name_is_read_as_it():
    wrong = []
    for known in _published_places():
        for name in known:
            words = [w for w in name.split("_") if w]
            for written in {
                name.upper(),
                name.capitalize(),
                "-".join(words),
                words[0] + "".join(w.capitalize() for w in words[1:]),
            } - set(known):
                if reading(written, known).certain != name:
                    wrong.append((written, name, reading(written, known)))
    assert not wrong, wrong[:5]


def test_no_module_reads_a_readings_certain_name():
    """No request is read as another name yet: a refusal renders the offer,
    and no module of the server applies ``Reading.certain``."""
    allowed: set[str] = set()
    readers = {
        path
        for path, tree in modules().items()
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and node.attr == "certain"
    }
    assert readers == allowed


# ---------------------------------------------------------------------------
# At the tool call and in the Python API
# ---------------------------------------------------------------------------


async def _refused(state: SessionState, tool: str, arguments: dict[str, Any]) -> list[str]:
    """The message of the refusal at the tool call and in the Python API."""
    result = await dispatch(state, tool, arguments)
    assert result.is_error, result.structured_content
    data = result.structured_content
    assert data is not None
    assert data["code"] == "invalid_arguments", data
    api = SyncApi(state)
    with pytest.raises(ApiValidationError, match=r"Did you mean ") as raised:
        await asyncio.to_thread(lambda: getattr(api, tool)(**arguments))
    assert raised.value.code == "invalid_arguments"
    return [data["error"], str(raised.value)]


@pytest.mark.parametrize(
    ("tool", "arguments", "offer"),
    [
        pytest.param(
            "run_experiments",
            {"circuits": [{"path": "a.cir"}], "lint": "warning"},
            "lint: Input should be 'block', 'warn' or 'off'. Did you mean 'warn'?",
            id="run_experiments-lint",
        ),
        pytest.param(
            "verify_circuit",
            {"path": "a.cir", "checks": ["syntx"]},
            "Did you mean 'syntax'?",
            id="verify_circuit-checks-item",
        ),
        pytest.param(
            "analyze_results",
            {
                "sources": [{"path": "a.raw", "dialect": "ngspce"}],
                "recipes": [{"key": "v", "metric": "value", "expr": "V(out)", "at": "1m"}],
            },
            "Did you mean 'ngspice'",
            id="analyze_results-sources-dialect",
        ),
        pytest.param(
            "edit_schematic",
            {
                "path": "a.asc",
                "base": "blank",
                "ops": [
                    {
                        "op": "add_component",
                        "reference": "R1",
                        "symbol": "res",
                        "x": 0,
                        "y": 0,
                        "rotation": "N90",
                    }
                ],
            },
            "Did you mean 'R90' or 'M90'?",
            id="edit_schematic-op-rotation-between-two",
        ),
    ],
)
async def test_a_value_of_a_fixed_list_is_refused_with_the_closest_values(
    tool: str, arguments: dict[str, Any], offer: str, state_no_sim: SessionState
):
    for message in await _refused(state_no_sim, tool, arguments):
        assert offer in message, message


async def test_an_inspect_query_kind_between_two_kinds_is_offered_both(
    state_no_sim: SessionState,
):
    queries = [{"kind": "symbolz"}]
    reply = await dispatched(state_no_sim, "inspect", queries=queries)
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).inspect(queries=queries))
    for answer in (reply, in_python):
        [entry] = answer["results"]
        assert entry["error"]["code"] == "unsupported_variant"
        assert "Did you mean 'symbol' or 'symbols'?" in entry["error"]["message"]


def _rc(work_dir: Path) -> Path:
    raw = work_dir / "rc.raw"
    raw.write_bytes((FIXTURES_DIR / "ltspice_tran_rc.raw").read_bytes())
    return raw


async def test_a_misspelled_field_of_a_recipe_is_refused_with_the_field_it_meant(
    state_no_sim: SessionState, work_dir: Path
):
    arguments: dict[str, Any] = {
        "sources": [{"path": str(_rc(work_dir))}],
        "recipes": [{"key": "s", "metric": "signal_stats", "sigal": "V(out)"}],
    }
    reply = await dispatched(state_no_sim, "analyze_results", **arguments)
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).analyze_results(**arguments))
    for answer in (reply, in_python):
        [failure] = answer["failures"]
        assert failure["code"] == "recipe_invalid"
        assert "Did you mean 'signal' for 'sigal'?" in failure["message"], failure


async def test_a_recipe_field_one_typo_from_two_fields_is_offered_both(
    state_no_sim: SessionState, work_dir: Path
):
    arguments: dict[str, Any] = {
        "sources": [{"path": str(_rc(work_dir))}],
        "recipes": [
            {"key": "t", "metric": "transient_response", "signal": "V(out)", "band_o": "step"}
        ],
    }
    reply = await dispatched(state_no_sim, "analyze_results", **arguments)
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).analyze_results(**arguments))
    for answer in (reply, in_python):
        [failure] = answer["failures"]
        assert failure["code"] == "recipe_invalid"
        assert "Did you mean 'band_of' or 'band' for 'band_o'?" in failure["message"], failure


async def test_a_misspelled_field_of_an_inspect_query_is_refused_with_the_field_it_meant(
    state_no_sim: SessionState, work_dir: Path
):
    deck = work_dir / "a.cir"
    deck.write_text("* a\nR1 a 0 1k\n.end\n", encoding="utf-8")
    queries = [{"kind": "components", "pth": str(deck)}]
    reply = await dispatched(state_no_sim, "inspect", queries=queries)
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).inspect(queries=queries))
    for answer in (reply, in_python):
        [entry] = answer["results"]
        assert entry["error"]["code"] == "invalid_query"
        assert "Did you mean 'path' for 'pth'?" in entry["error"]["message"], entry


def test_a_name_of_the_callers_data_is_offered_the_closest_alone():
    """A node or a signal comes in sequences (``n001``, ``n002``), so a
    typo is routinely one from several real names; the refusal offers the
    closest alone, and lists the rest after its offer."""
    # Equally close, the matcher takes the later in sort order.
    assert did_you_mean("n003", ["n001", "n002"], data=True) == " Did you mean 'n002'?"
    assert did_you_mean("n003", ["n001", "n002"]) == " Did you mean 'n002' or 'n001'?"


async def test_an_unknown_net_label_is_offered_the_closest_label_alone(
    state_no_sim: SessionState, work_dir: Path
):
    deck = work_dir / "a.cir"
    deck.write_text("* a\nR1 n001 n002 1k\nR2 n002 0 1k\n.end\n", encoding="utf-8")
    queries = [{"kind": "net", "path": str(deck), "at": "net:n003"}]
    reply = await dispatched(state_no_sim, "inspect", queries=queries)
    in_python = await asyncio.to_thread(lambda: SyncApi(state_no_sim).inspect(queries=queries))
    for answer in (reply, in_python):
        [entry] = answer["results"]
        assert "Did you mean 'n002'?" in entry["error"]["message"], entry
