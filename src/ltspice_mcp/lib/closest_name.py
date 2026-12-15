"""Which known name a name that names nothing was meant to be.

The one answer every refusal of an unknown name gives: a field, a branch
(a ``jobs`` action, an op, a query kind, a recipe metric), a signal of a
result, a node of a deck. It only suggests: no code reads the suggestion
back, and nothing is suggested where no known name is close.

A close name can mean something else: ``run_timeout_s`` is a word longer
than ``timeout_s`` and bounds one run, not the wait a caller who wrote
``timeout_s`` may have meant. So a close name is offered alone only where it
respells the written one: as many ``_``-separated words, each alike, or the
same letters but for one typo once the ``_`` are dropped (``addwire`` for
``add_wire``). Any other close name is offered only with what it means,
beside the next closest known name that shares a word with the written one
(a unit suffix such as ``s`` is a word, so one time bound offers another),
each with its meaning too; a refusal that cannot say what the names mean
offers none.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterable, Mapping

#: How alike two names must be to be offered, as ``difflib`` measures it.
CLOSENESS = 0.6

#: The most names one offer lists.
OFFERED = 2

#: How many letters, on both sides together, a respelling may differ by once
#: the ``_`` are dropped: one added, dropped or changed letter, or two swapped.
_TYPO_LETTERS = 2


def closest_name(
    name: str,
    known: Iterable[str],
    *,
    fold: Callable[[str], str] | None = None,
    cutoff: float = CLOSENESS,
) -> str | None:
    """The name of ``known`` closest to ``name``, as ``known`` spells it, or
    None when none is at least ``cutoff`` alike. ``fold`` maps both sides to
    the form they are compared in (a case fold, for names a reader takes in
    any case)."""
    by_key = {(fold or str)(spelling): spelling for spelling in known}
    close = difflib.get_close_matches(  # noqa: TID251 - the one caller of the matcher
        (fold or str)(name), list(by_key), n=1, cutoff=cutoff
    )
    return by_key[close[0]] if close else None


def _alike(one: str, other: str) -> float:
    return difflib.SequenceMatcher(None, one, other).ratio()


def _words(name: str) -> list[str]:
    return [word for word in name.split("_") if word]


def respells(name: str, close: str, *, fold: Callable[[str], str] | None = None) -> bool:
    """Whether ``close`` differs from ``name`` by its spelling only: as many
    words, each alike to the word in its place (:data:`CLOSENESS`), or the
    same letters but for one typo (:data:`_TYPO_LETTERS`) with the ``_``
    dropped."""
    written, offered = _words((fold or str)(name)), _words((fold or str)(close))
    if len(written) == len(offered) and all(
        _alike(one, other) >= CLOSENESS for one, other in zip(written, offered, strict=True)
    ):
        return True
    one, other = "".join(written), "".join(offered)
    matched = sum(
        block.size for block in difflib.SequenceMatcher(None, one, other).get_matching_blocks()
    )
    return len(one) + len(other) - 2 * matched <= _TYPO_LETTERS


def _meaning(description: str) -> str:
    """The first clause of a name's description, as an offer says it."""
    clause = description.strip()
    for stop in (". ", "; ", ", ", " ("):
        clause = clause.split(stop, 1)[0]
    clause = clause.rstrip(".")
    if len(clause) > 1 and not clause[1].isupper():
        clause = clause[0].lower() + clause[1:]
    return clause


def did_you_mean(
    name: str,
    known: Iterable[str],
    *,
    fold: Callable[[str], str] | None = None,
    cutoff: float = CLOSENESS,
    meanings: Mapping[str, str] | None = None,
    written: bool = False,
) -> str:
    """The sentence offering the names of ``known`` ``name`` may have meant,
    after a space, or empty when none is offered.

    The closest name (:func:`closest_name`) is offered alone where it
    respells ``name`` (:func:`respells`). Otherwise it may mean something
    else, so it is offered only where ``meanings`` (each known name's
    description) says what it means: with it, the other known names that
    share a word with ``name``, the closest first, at most :data:`OFFERED` in
    all, each with the
    first clause of its description. ``written`` adds ``for '<name>'``.
    """
    known = list(known)
    close = closest_name(name, known, fold=fold, cutoff=cutoff)
    if close is None:
        return ""
    about = f" for {name!r}" if written else ""
    if respells(name, close, fold=fold):
        return f" Did you mean {close!r}{about}?"
    meant = {spelling: text for spelling, text in (meanings or {}).items() if text.strip()}
    if close not in meant:
        return ""
    fold = fold or str
    words = set(_words(fold(name)))
    sharing = sorted(
        (
            spelling
            for spelling in known
            if spelling != close and spelling in meant and words & set(_words(fold(spelling)))
        ),
        key=lambda spelling: -_alike(fold(name), fold(spelling)),
    )
    offered = [f"{spelling!r} ({_meaning(meant[spelling])})" for spelling in [close, *sharing]]
    offered = offered[:OFFERED]
    listed = (
        offered[0] if len(offered) == 1 else f"{', '.join(offered[:-1])} or {offered[-1]}"
    )
    return f" Did you mean {listed}{about}?"
