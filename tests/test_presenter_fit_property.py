"""The size search, held to its rule over many lists and targets.

A reply is over its target only when every list it cut, held at one entry,
is over it together: a reply of one answer, of answers rooted in the entries
of a list, and a page of a stored answer alike. And, for lists of whole entries (no series) at targets
at or above that floor, a larger target never gives a reply more than
:data:`MONOTONE_TOLERANCE` smaller. That second rule does not hold beyond
those cases: a series is redrawn at the most points that fit, so a larger
target can redraw it differently (eight waveform rows: 4245 estimated tokens
at 4500, 3897 at 4550), and below the floor the note that says a reply is
over its target adds its own size (2369 at 2100, 2137 at 2150).
"""

from __future__ import annotations

import itertools
import random
from pathlib import Path
from typing import Any

import pytest

from ltspice_mcp.lib.presenter import Answer, open_page, present, present_many, present_page
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER
from ltspice_mcp.lib.response_budget import estimate_tokens
from ltspice_mcp.lib.store import Store

#: How far, in estimated tokens, a reply may shrink when its target rises:
#: the search cuts the largest list first, so a larger target can keep a
#: different list longer, whose cursors and notes differ by a few tokens.
MONOTONE_TOLERANCE = 40

#: How far, in estimated tokens, a cut entry's counts and cursor can move
#: when one more entry is kept.
CURSOR_SLACK = 8


def _schema(names: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            name: {"type": "array", CUT: ITEMS, "items": {"type": "object"}} for name in names
        },
    }


def _answer(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    names = [f"list_{index}_{'k' * rng.randint(0, 50)}" for index in range(rng.randint(2, 8))]
    answer = {
        name: [
            {"entry": entry, "pad": "p" * rng.randint(1, 200)}
            for entry in range(rng.randint(1, 40))
        ]
        for name in names
    }
    return answer, _schema(names)


def _note(reply: dict[str, Any], cut: Any, stored: Any, paged: Any) -> None:
    """A note on the entries left out, as ``rows_not_shown`` is: it names a
    few of them, so its size moves with the counts kept, not with them."""
    named = {
        pointer: [
            f"left-{index}-{'n' * (index % 7) * 9}" for index in range(entry.returned, entry.total)
        ][:3]
        for pointer, entry in cut.items()
    }
    if named:
        reply["note"] = named


def _shown(answer: dict[str, Any], schema: dict[str, Any], target: int, tmp: Path) -> dict:
    # The bound reserved is a first estimate, below the note's largest size,
    # as the presenter allows (``_fit``): the whole reply at a count decides.
    return present(
        answer,
        schema,
        target=target,
        tool="t",
        snapshot={},
        store=Store(tmp),
        ttl_hours=1,
        annotate=_note,
        apart={"/note": 30},
    ).reply


@pytest.mark.parametrize("seed", range(60))
def test_a_reply_is_over_its_target_only_when_its_floor_is(seed: int, tmp_path: Path):
    rng = random.Random(seed)
    answer, schema = _answer(rng)
    whole = estimate_tokens(answer)
    floor_reply = _shown(answer, schema, 1, tmp_path)
    floor = estimate_tokens(floor_reply)
    sizes = []
    for target in sorted(rng.sample(range(max(100, floor - 200), whole + 200), 25)):
        shown = _shown(answer, schema, target, tmp_path)
        size = estimate_tokens(shown)
        if floor <= target:
            assert size <= target, (target, size, floor)
            sizes.append(size)
    for smaller, larger in itertools.pairwise(sizes):
        assert larger >= smaller - MONOTONE_TOLERANCE, sizes


def _over_only_at_its_floor(shown, rng: random.Random, low: int, high: int) -> None:
    """Every target at or above the reply's floor (its size at a target of
    one) gives a reply within it."""
    floor = estimate_tokens(shown(1))
    for target in sorted(rng.sample(range(max(100, low), high), 15)):
        size = estimate_tokens(shown(target))
        if floor <= target:
            assert size <= target, (target, size, floor)


@pytest.mark.parametrize("seed", range(20))
def test_a_batch_of_answers_is_over_its_target_only_when_its_floor_is(seed: int, tmp_path: Path):
    """Answers rooted in the entries of a list that is never cut."""
    rng = random.Random(seed)
    entries = [_answer(rng) for _ in range(rng.randint(2, 4))]
    batch = {
        "type": "object",
        "properties": {"results": {"type": "array", CUT: NEVER, "items": {"type": "object"}}},
    }
    reply = {"results": [answer for answer, _ in entries]}
    answers = [Answer("", batch, "t", {})] + [
        Answer(f"/results/{index}", schema, "t", {"entry": index})
        for index, (_, schema) in enumerate(entries)
    ]

    def shown(target: int) -> dict[str, Any]:
        return present_many(
            reply, answers, target=target, store=Store(tmp_path), ttl_hours=1
        ).reply

    whole = estimate_tokens(reply)
    _over_only_at_its_floor(shown, rng, whole // 4, whole + 200)


@pytest.mark.parametrize("seed", range(20))
def test_a_page_is_over_its_target_only_when_its_floor_is(seed: int, tmp_path: Path):
    """A page of a stored answer, read from where its first reply stopped."""
    rng = random.Random(seed)
    answer, schema = _answer(rng)
    longest = max(answer, key=lambda name: len(answer[name]))
    answer[longest] = answer[longest] * 3
    first = present(
        answer, schema, target=150, tool="t", snapshot={}, store=Store(tmp_path), ttl_hours=1
    ).reply
    cursor = first["cut"][f"/{longest}"]["next"]
    stored, pointer, offset = open_page(cursor, schema, tool="t", store=Store(tmp_path), gone="")

    def shown(target: int) -> dict[str, Any]:
        return present_page(stored, pointer, offset, schema, target=target).reply

    whole = estimate_tokens(answer[longest][offset:])
    _over_only_at_its_floor(shown, rng, whole // 4, whole + 200)


def test_a_short_list_whose_cut_would_lengthen_the_reply_leaves_the_long_one_searched(
    tmp_path: Path,
):
    """Fails while the size search stops when the reply with every list at one
    entry is over the target: a two-entry list held at one costs its ``cut``
    entry, more than the entry it leaves out, so that measure is over targets
    that many entries of the long list fit, and the long list is sent at one
    entry. The search holds a list at one entry only where that shortens the
    reply, and keeps the most entries of the long list that fit."""
    long = [{"entry": index, "pad": "p" * 40} for index in range(200)]
    short = [{"e": 0}, {"e": 1}]
    answer, schema = {"long": long, "short": short}, _schema(["long", "short"])
    floor = estimate_tokens(_shown(answer, schema, 1, tmp_path))
    kept = []
    for target in range(floor, estimate_tokens(answer), 60):
        shown = present(
            answer,
            schema,
            target=target,
            tool="t",
            snapshot={},
            store=Store(tmp_path),
            ttl_hours=1,
        ).reply
        count = len(shown["long"])
        assert shown["short"] == short, target
        assert estimate_tokens(shown) <= target, target
        # One more entry, its cut entry and cursor as they stand: the real
        # ones at that count differ by a few tokens.
        one_more = {**shown, "long": long[: count + 1]}
        assert estimate_tokens(one_more) > target - CURSOR_SLACK, (target, count)
        kept.append(count)
    assert kept == sorted(kept) and kept[-1] > 10 * kept[0], kept
