"""The page shape of a list a reply carries whole.

One page is ``{items, total, returned}``. What a reply holds of a list it cut
is said by its ``cut`` entry, and the page call (``inspect`` kind ``page``)
reads the rest (``lib/presenter.py``); the page object itself carries no
cursor.
"""

from __future__ import annotations

from typing import Any


def page_of(window: list[Any], *, total: int) -> dict[str, Any]:
    """Report ``window``, items a caller already chose, as one page: ``total``
    counts every item the caller asked about, ``returned`` the ones it holds."""
    return {"items": window, "total": total, "returned": len(window)}


def unpaged(items: list[Any]) -> dict[str, Any]:
    """The page holding every one of ``items``."""
    return page_of(items, total=len(items))
