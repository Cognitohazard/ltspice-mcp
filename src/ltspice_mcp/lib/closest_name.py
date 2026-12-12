"""Which known name a name that names nothing was meant to be.

The one answer every refusal of an unknown name gives: a field, a branch
(a ``jobs`` action, an op, a query kind, a recipe metric), a signal of a
result, a node of a deck. It only suggests: no code reads the suggestion
back, and nothing is suggested where no known name is close.
"""

from __future__ import annotations

import difflib
from collections.abc import Callable, Iterable

#: How alike two names must be to be offered, as ``difflib`` measures it.
CLOSENESS = 0.6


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


def did_you_mean(
    name: str,
    known: Iterable[str],
    *,
    fold: Callable[[str], str] | None = None,
    cutoff: float = CLOSENESS,
) -> str:
    """The sentence offering the closest of ``known`` to ``name``, after a
    space, or empty when none is close (:func:`closest_name`)."""
    close = closest_name(name, known, fold=fold, cutoff=cutoff)
    return f" Did you mean '{close}'?" if close is not None else ""
