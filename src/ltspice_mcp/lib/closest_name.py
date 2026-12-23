"""Which known name a name that names nothing was meant to be.

The one answer every refusal of an unknown name gives (:func:`reading`): a
field, a value of a fixed list, a branch (a ``jobs`` action, an op, a query
kind, a recipe metric), a signal of a result, a node of a deck. A refusal
only offers what it finds (:func:`did_you_mean`): no code reads the offer
back, and nothing is offered where no known name is close.

Where two known names are as close, both are offered, so the caller is not
sent to the wrong one. Only where one known name has the written name's
letters (``allSteps``, ``all-steps`` for ``all_steps``), or is the only one a
typo away, is that name certain (:attr:`Reading.certain`).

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
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

#: How alike two names must be to be offered, as ``difflib`` measures it.
CLOSENESS = 0.6

#: The most names one offer lists.
OFFERED = 2

#: How many letters, on both sides together, a respelling may differ by once
#: the ``_`` are dropped: one added, dropped or changed letter, or two swapped.
_TYPO_LETTERS = 2

#: The fewest letters a written name needs before a typo of it reads as one
#: known name: ``dx`` and ``dy``, ``x1`` and ``x2``, ``R0`` and ``M0`` are each
#: one typo from the other.
_TYPO_READ_LETTERS = 4

#: The words that name a unit in a name (``wait_s``, ``level_deg``). A typo
#: never adds, drops or changes one: ``wait`` is one letter from ``wait_s``,
#: and reading it so would give a bare number a unit the caller did not write.
_UNIT_WORDS = frozenset({"s", "ms", "hz", "pct", "db", "deg"})

#: Where a name's words part: ``_``, ``-``, a space, or a lower-case letter or
#: digit followed by a capital (``allSteps``).
_WORD_BREAK = re.compile(r"[_\-\s]+|(?<=[a-z0-9])(?=[A-Z])")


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


@dataclass(frozen=True)
class Reading:
    """Which known names a written name that names nothing may have meant.

    ``certain`` is the one known name it can only be: the one with the same
    letters (case and separators aside), or else the one a typo away
    (:func:`_one_typo`) when no other known name is close to it
    (:func:`respells`), it has at least :data:`_TYPO_READ_LETTERS` letters and
    the typo leaves its unit word (:data:`_UNIT_WORDS`) as written; None
    otherwise.

    ``offered`` is what a refusal offers, the closest first, at most
    :data:`OFFERED`: the certain name alone; else every close known name that
    respells the written one; else, where ``meanings`` says what they mean,
    the closest name and those sharing a word with the written one, each with
    the first clause of its meaning in ``said``. ``said`` is empty where the
    names are offered as respellings.
    """

    certain: str | None
    offered: tuple[str, ...]
    said: tuple[str, ...] = ()


def _letters(name: str) -> str:
    return "".join(_WORD_BREAK.split(name)).lower()


def _unit(name: str) -> str | None:
    words = [word for word in _WORD_BREAK.split(name) if word]
    last = words[-1].lower() if len(words) > 1 else ""
    return last if last in _UNIT_WORDS else None


def _one_typo(one: str, other: str) -> bool:
    """Whether ``other`` is ``one`` with one letter added, dropped or changed,
    or two neighbouring letters swapped."""
    if one == other or abs(len(one) - len(other)) > 1:
        return False
    if len(one) == len(other):
        differ = [index for index, (a, b) in enumerate(zip(one, other, strict=True)) if a != b]
        if len(differ) == 1:
            return True
        first, second = differ if len(differ) == 2 else (0, 0)
        return second == first + 1 and (one[first], one[second]) == (other[second], other[first])
    short, long = sorted((one, other), key=len)
    return any(long[:index] + long[index + 1 :] == short for index in range(len(long)))


def reading(
    written: str,
    known: Iterable[str],
    *,
    fold: Callable[[str], str] | None = None,
    cutoff: float = CLOSENESS,
    meanings: Mapping[str, str] | None = None,
    data: bool = False,
) -> Reading:
    """Which of ``known`` ``written`` may have meant (:class:`Reading`).

    ``fold`` maps both sides to the form they are compared in (a case fold,
    for names a reader takes in any case); ``cutoff`` is how alike a name
    must be to be close (:func:`closest_name`); ``meanings`` holds each known
    name's description.

    ``data`` marks names of the caller's data (a signal, a node, a net
    label) rather than names the server defines. Their offer is the closest
    name alone where it respells the written one: such names come in
    sequences (``n001``, ``n002``), so a typo is routinely one from several,
    and the refusal lists them all after its offer.
    """
    known = list(dict.fromkeys(known))
    fold = fold or str
    letters = _letters(fold(written))
    certain: str | None = None
    same = [spelling for spelling in known if _letters(fold(spelling)) == letters]
    closest = closest_name(written, known, fold=fold, cutoff=cutoff)
    close = sorted(
        (
            spelling
            for spelling in known
            if spelling != closest and _alike(fold(written), fold(spelling)) >= cutoff
        ),
        key=lambda spelling: -_alike(fold(written), fold(spelling)),
    )
    close = [closest, *close] if closest is not None else close
    # A name a typo away is closer than one only alike word for word.
    respelled = sorted(
        (spelling for spelling in close if respells(written, spelling, fold=fold)),
        key=lambda spelling: not _one_typo(letters, _letters(fold(spelling))),
    )
    if len(same) == 1:
        certain = same[0]
    elif not same and len(letters) >= _TYPO_READ_LETTERS:
        typos = [spelling for spelling in known if _one_typo(letters, _letters(fold(spelling)))]
        if (
            len(typos) == 1
            and typos[0] in respelled
            and _unit(fold(written)) == _unit(fold(typos[0]))
            and all(spelling == typos[0] for spelling in respelled)
        ):
            certain = typos[0]
    if data:
        offered = (closest,) if closest is not None and closest in respelled else ()
        return Reading(certain, offered)
    if certain is not None:
        return Reading(certain, (certain,))
    if same:
        return Reading(None, tuple(same[:OFFERED]))
    if respelled:
        return Reading(None, tuple(respelled[:OFFERED]))
    meant = {spelling: text for spelling, text in (meanings or {}).items() if text.strip()}
    if closest is None or closest not in meant:
        return Reading(None, ())
    words = set(_words(fold(written)))
    sharing = sorted(
        (
            spelling
            for spelling in known
            if spelling != closest and spelling in meant and words & set(_words(fold(spelling)))
        ),
        key=lambda spelling: -_alike(fold(written), fold(spelling)),
    )
    offered = tuple([closest, *sharing][:OFFERED])
    return Reading(None, offered, tuple(_meaning(meant[spelling]) for spelling in offered))


def did_you_mean(
    name: str,
    known: Iterable[str],
    *,
    fold: Callable[[str], str] | None = None,
    cutoff: float = CLOSENESS,
    meanings: Mapping[str, str] | None = None,
    written: bool = False,
    data: bool = False,
) -> str:
    """The sentence offering the names of ``known`` ``name`` may have meant
    (:func:`reading`, its ``offered``), after a space, or empty when none is
    offered. A name offered for its meaning comes with the first clause of
    its description. ``written`` adds ``for '<name>'``; ``data`` is
    :func:`reading`'s."""
    read = reading(name, known, fold=fold, cutoff=cutoff, meanings=meanings, data=data)
    if not read.offered:
        return ""
    offered = [
        f"{spelling!r} ({said})" if said else repr(spelling)
        for spelling, said in zip(read.offered, read.said or [""] * len(read.offered), strict=True)
    ]
    listed = offered[0] if len(offered) == 1 else f"{', '.join(offered[:-1])} or {offered[-1]}"
    about = f" for {name!r}" if written else ""
    return f" Did you mean {listed}{about}?"
