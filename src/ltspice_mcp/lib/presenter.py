"""How a complete answer is sent: whole when it fits, else stored and cut.

A tool computes its whole answer and hands it here with its output schema, a
target size and the identity of what the answer was computed from (its
snapshot). :func:`present` decides what is sent:

- An answer within the target is sent as it is: no field is added and
  nothing is stored.
- An answer over the target is stored whole, as one JSON file in the store's
  results folder (:meth:`Store.stored_answer`), under the expiry of
  ``[analysis] result_set_ttl_hours``. Its id is the digest of the answer and
  its snapshot, so the same answer of the same inputs is one file. Then the
  lists its schema declares ``items`` or ``rows`` (``lib/reply_cuts.py``) are
  cut from the end, whole entries only, the largest first, until the reply
  fits or each holds one entry. A reply that still does not fit goes out over
  the target. A list declared ``never``, a ``series`` or a list that declares
  nothing is never touched, and neither is anything inside the entries of any
  list. The reply then carries ``cut``, by each cut list's JSON Pointer, and
  ``stored_answer``.

A list the server already keeps elsewhere, such as the run rows a job's own
record holds, is a second kind of source (:class:`Record`): when it is cut, its
cursor names the record and an offset, nothing is stored for it, and a page is
read from the record when asked (:func:`open_record`, :func:`present_record_page`),
so it carries the record as it stands then. A reply whose cut lists are all
records writes no file.

A cursor names a stored answer, a list's pointer and an offset.
:func:`open_cursor` reads what it names, and a page is presented as a
:class:`PageOf` the stored answer, alone or inside a batch
(:func:`present_many`): the entries of that list from the offset on, cut to
the target the same way. Nothing is computed again and no request is
replayed, so a page is never refused as stale. An answer is stored with a
stamp of each file it was computed from (:func:`stamp_sources`); a page
checks them again (:func:`check_stamps`) and says ``source_changed`` or
``source_not_checked`` when they are not as they were. The store is held to
``[analysis] max_stored_answers_mb``.

Only this module cuts a reply's lists for the tools that use it
(``tests/test_reply_cuts.py``). It holds no MCP types; ``tools/_base.py``
calls it beside ``reply_payload``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from ltspice_mcp.errors import InvalidCursorError
from ltspice_mcp.lib import now, parse_iso_datetime, read_text_file
from ltspice_mcp.lib.cursor_codec import CursorError, canonical_hash
from ltspice_mcp.lib.cursor_codec import decode_cursor as _decode_body
from ltspice_mcp.lib.cursor_codec import encode_cursor as _encode_body
from ltspice_mcp.lib.file_stamp import ABSENT, content_stamp
from ltspice_mcp.lib.observability import emit_store_event
from ltspice_mcp.lib.pointers import POINTERS
from ltspice_mcp.lib.reply_cuts import ITEMS, ITEMS_FIRST, schema_lists
from ltspice_mcp.lib.response_budget import append_hint, estimate_tokens
from ltspice_mcp.lib.store import KIND_STORED_ANSWER, Store, accept, atomic_write_json, envelope

logger = logging.getLogger(__name__)

#: The prefix of a stored answer's id; the rest is 32 hex digits.
STORED_PREFIX = "sa_"

#: The kinds of list the presenter may cut: entries, entries before any other
#: list, and rows.
_CUTTABLE = frozenset({ITEMS, ITEMS_FIRST, "rows"})

_MISSING: Any = object()


@dataclass(frozen=True)
class ListCut:
    """What a reply holds of one list: ``returned`` entries from ``offset``,
    of ``total``, and the cursor (``next``) for the entries after them, or,
    where no cursor reads them, where they are (``rest``)."""

    total: int
    returned: int
    offset: int = 0
    next: str | None = None
    rest: str | None = None

    @property
    def after(self) -> int:
        """How many entries come after the ones held."""
        return self.total - self.offset - self.returned

    @property
    def left_out(self) -> bool:
        """Whether entries come after the ones held: what a page's
        ``truncated`` says, with or without a cursor to read them."""
        return self.after > 0

    def as_reply(self) -> dict[str, Any]:
        """The ``cut`` entry a reply carries, without the fields that say
        nothing: no ``offset`` on a first reply, no ``next`` on the last page,
        no ``rest`` where a cursor reads on."""
        entry: dict[str, Any] = {"total": self.total, "returned": self.returned}
        if self.offset:
            entry["offset"] = self.offset
        if self.next is not None:
            entry["next"] = self.next
        if self.rest is not None:
            entry["rest"] = self.rest
        return entry


def say_where_the_rest_is(reply: dict[str, Any], pointer: str, entry: ListCut, rest: str) -> None:
    """Write ``reply``'s cut entry at ``pointer`` as one no cursor reads on
    from, carrying ``rest``: where the entries it left out are. The one
    writer of ``rest``; an annotation that knows why a list has no cursor
    calls it, and says it nowhere else in the reply."""
    reply["cut"][pointer] = replace(entry, next=None, rest=rest).as_reply()


@dataclass(frozen=True)
class StoredAnswer:
    """A complete answer kept on disk, with what it was computed from."""

    id: str
    path: Path
    tool: str
    snapshot: dict[str, Any]
    answer: dict[str, Any] = field(repr=False)
    #: Why the answer could not be written to ``path``, when it could not:
    #: no cursor then reads it, and its reply says so.
    not_kept: str | None = None
    #: The files the answer was computed from, as each stood then
    #: (:func:`stamp_sources`): kept in its file, never sent, and compared by
    #: a page of it (:func:`check_stamps`); ``None`` when its file holds
    #: none, as one written by a release that kept no stamps.
    stamps: tuple[SourceStamp, ...] | None = ()
    #: The lists the first reply left entries out of, by pointer, as that
    #: reply's fit decided: kept in its file, never sent, so a page can say
    #: what the first reply holds; ``None`` when its file holds none.
    first_cut: tuple[str, ...] | None = ()

    def as_reply(self) -> dict[str, Any]:
        """The ``stored_answer`` field a reply carries."""
        if self.not_kept is not None:
            return {"not_kept": not_kept_note(self.not_kept)}
        return {"id": self.id, "path": str(self.path), "snapshot": self.snapshot}


#: A file a stored answer was computed from, as it stood then: its path,
#: device, inode, size and modification time in nanoseconds.
SourceStamp = tuple[str, int, int, int, int]


#: The stamp kept for a file whose stamp could not be read when the answer
#: was computed: a page then says it was not checked.
UNSTAMPED: Final = (-1, -1, -1, -1)


def stamp_sources(paths: Iterable[str | Path]) -> tuple[SourceStamp, ...]:
    """The stamp of each of ``paths`` that is a file or folder now: taken
    before an answer is computed from them, so a change made while it is
    computed is seen by its pages. A folder's stamp moves when an entry is
    added, removed or renamed in it. A path that is not there is not stamped;
    one whose stamp cannot be read is kept as :data:`UNSTAMPED`, so its pages
    say they did not check it."""
    stamps: list[SourceStamp] = []
    for path in dict.fromkeys(str(path) for path in paths):
        stamp = content_stamp(path)
        if isinstance(stamp, tuple):
            stamps.append((path, *stamp))
        elif stamp is None:
            stamps.append((path, *UNSTAMPED))
    return tuple(stamps)


@dataclass(frozen=True)
class SourceCheck:
    """What a page found of its answer's sources: the files that ``changed``
    (with ``changed_detail`` saying how), and, when a file could not be
    checked, the ``reason`` (with ``unchecked_detail`` saying which and why).
    Neither, when every file is as it was."""

    changed: tuple[str, ...] = ()
    changed_detail: str = ""
    reason: str = ""
    unchecked_detail: str = ""


def _stamp_moment(mtime_ns: int) -> str:
    return datetime.fromtimestamp(mtime_ns / 1e9, UTC).isoformat(timespec="seconds")


def check_stamps(stamps: Iterable[SourceStamp] | None) -> SourceCheck:
    """Whether each stamped file is as it was: one stat each. A file whose
    device, inode, size or modification time moved changed; one that is gone,
    whose metadata cannot be read, or that could not be stamped was not
    checked. Both are said when both happened. ``None``, an answer stored
    without stamps, is not checked."""
    if stamps is None:
        return SourceCheck(
            reason="not_stamped",
            unchecked_detail=(
                "Whether the files this answer was computed from changed was not checked: "
                "it was stored without stamps."
            ),
        )
    changed: list[str] = []
    said: list[str] = []
    unchecked: tuple[str, str, str] | None = None
    for path, *was in stamps:
        if tuple(was) == UNSTAMPED:
            unchecked = unchecked or (
                path,
                "unreadable",
                "its metadata could not be read when the answer was computed",
            )
            continue
        stamp = content_stamp(path)
        if stamp == ABSENT:
            unchecked = unchecked or (path, "gone", "it is gone")
            continue
        if not isinstance(stamp, tuple):
            unchecked = unchecked or (path, "unreadable", "its metadata could not be read")
            continue
        if list(stamp) != was:
            changed.append(path)
            said.append(
                f"{path} changed (it was {was[2]} bytes, modified {_stamp_moment(was[3])}; "
                f"now {stamp[2]} bytes, modified {_stamp_moment(stamp[3])})"
            )
    check = SourceCheck()
    if changed:
        check = SourceCheck(
            tuple(changed),
            "This page is of the answer computed before " + " and ".join(said) + ".",
        )
    if unchecked is not None:
        path, reason, why = unchecked
        check = SourceCheck(
            check.changed,
            check.changed_detail,
            reason,
            f"Whether {path} changed since this answer was computed was not checked: {why}.",
        )
    return check


#: The fields a page carries at its answer's root when its sources changed,
#: or could not be checked; neither when they are as they were.
SOURCE_CHANGED: Final = "source_changed"
SOURCE_NOT_CHECKED: Final = "source_not_checked"


def source_fields(check: SourceCheck, again: str | None) -> dict[str, Any]:
    """What a page says of ``check``, each detail ending with ``again``, the
    call that gives the current answer, when there is one."""

    def ending(detail: str) -> str:
        return f"{detail} {again}" if again else detail

    fields: dict[str, Any] = {}
    if check.changed:
        fields[SOURCE_CHANGED] = {
            "changed": list(check.changed),
            "detail": ending(check.changed_detail),
        }
    if check.reason:
        fields[SOURCE_NOT_CHECKED] = {
            "reason": check.reason,
            "detail": ending(check.unchecked_detail),
        }
    return fields


@dataclass(frozen=True)
class Record:
    """A list the server already keeps, named by the kind of record and its
    key (a job's run rows: the kind ``job_runs`` and the job's id): a cut of
    it is read back from the record, not from a stored copy."""

    kind: str
    key: str
    #: The row projection a cursor of the record carries, written into its
    #: body when ``projected``: the fields each row keeps, None for every
    #: field. A page read from the cursor alone keeps the rows the caller saw.
    fields: tuple[str, ...] | None = None
    projected: bool = False


@dataclass(frozen=True)
class Presented:
    """The reply to send, the lists it cut, the stored answer behind it, and
    its size against the target it was presented to."""

    reply: dict[str, Any]
    cut: dict[str, ListCut]
    stored: StoredAnswer | None
    size: int = 0
    target: int | None = None

    @property
    def met(self) -> bool:
        """Whether the reply is within its target (always, with no target)."""
        return self.target is None or self.size <= self.target


#: Adds the tool's own words about a cut to a reply: ``(reply, cut, stored,
#: paged)``, where ``stored`` is None when every cut list is a record, and
#: ``paged`` is the pointer of the list a page reads, or None on a first
#: reply. Called on each candidate, so what it adds is measured.
Annotate = Callable[[dict[str, Any], Mapping[str, ListCut], StoredAnswer | None, str | None], None]

#: Says, once, that a reply went out over its target: ``(reply, size, target)``.
#: Called on the reply sent, after the cut, only when it is still over.
Over = Callable[[dict[str, Any], int, int], None]


# ---------------------------------------------------------------------------
# The closing note
# ---------------------------------------------------------------------------

#: A sentence the reply being answered closes its ``hint`` with, asked for
#: when the reply is built (the server's read-the-guide reminder on a
#: session's first reply). A function, so a handler that changes what it
#: says (a call that reads the guide) is answered by what holds when its
#: reply is presented; it returns None when there is nothing to add.
_closing: ContextVar[Callable[[], str | None] | None] = ContextVar("closing", default=None)


@contextlib.contextmanager
def closing_note(note: Callable[[], str | None]) -> Iterator[None]:
    """Close every reply presented inside this block with ``note()``.

    The note is in the reply the target is measured on, so it is never
    added after the cut: a reply the note takes over its target has its
    lists cut further, and the note is not what is cut. It is never part of
    a stored answer, whose id is the same with or without it.
    """
    token = _closing.set(note)
    try:
        yield
    finally:
        _closing.reset(token)


#: Every sentence a door closes a reply with (:func:`closing_note`): the
#: server's read-the-guide reminder, on the first reply of a server that no
#: guide read has reached. :func:`with_closing_note` refuses any other, so
#: :func:`size_sent_whole` counts the longest a reply can carry.
CLOSING_NOTES: Final = (POINTERS["guide_reminder"].text(),)


def with_closing_note(reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` with the pending closing note at the end of its ``hint``, as
    a copy; ``reply`` itself when no note is pending."""
    note = _closing.get()
    said = note() if note is not None else None
    if not said:
        return reply
    assert said in CLOSING_NOTES, f"a closing note not in CLOSING_NOTES: {said!r}"
    noted = dict(reply)
    append_hint(noted, said)
    return noted


def size_sent_whole(reply: Mapping[str, Any]) -> int:
    """The least target at which :func:`present` sends ``reply``, a complete
    answer as ``reply_payload`` makes it, whole in any session: its size as
    :func:`present` measures it, closed with the longest of
    :data:`CLOSING_NOTES`.

    A call named as enough to send every entry of a cut reply is sent later,
    as the first call of a session or not, so whether the door closes it
    with a note is not known when the reply names it. Counting the longest
    note makes the named target enough in either case; a reply that goes out
    with no note fits it with that note's size to spare, some 60 tokens.
    """
    sizes = []
    for note in CLOSING_NOTES:
        noted = dict(reply)
        append_hint(noted, note)
        sizes.append(_size(noted))
    return max(sizes, default=_size(reply))


# ---------------------------------------------------------------------------
# JSON Pointers
# ---------------------------------------------------------------------------


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _segments(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ValueError(f"not a JSON Pointer: {pointer!r}")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]]


def split_pointer(pointer: str) -> list[str]:
    """The keys a JSON Pointer names, unescaped."""
    return _segments(pointer)


def join_pointer(keys: Iterable[str]) -> str:
    """The JSON Pointer of ``keys``, escaped."""
    return "".join(f"/{_escape(str(key))}" for key in keys)


def resolve_pointer(document: Any, pointer: str, *, default: Any = _MISSING) -> Any:
    """The value at ``pointer`` in ``document``; ``default`` when absent, else
    ``KeyError``."""
    node = document
    for part in _segments(pointer):
        try:
            node = node[int(part)] if isinstance(node, list) else node[part]
        except (KeyError, IndexError, ValueError, TypeError):
            if default is _MISSING:
                raise KeyError(pointer) from None
            return default
    return node


# ---------------------------------------------------------------------------
# Which lists of an answer may be cut
# ---------------------------------------------------------------------------

_BRANCH = re.compile(r"<(?:anyOf|oneOf|allOf)\d+>")


def _unbranched(path: str) -> str:
    """A schema path without its union branches, as the payload walk spells it."""
    plain = _BRANCH.sub("", path)
    if plain.startswith(".") and not plain.startswith(".*"):
        plain = plain[1:]
    return plain


def _declarations(schema: Mapping[str, Any]) -> tuple[dict[str, str | None], set[str]]:
    """Each declared list's path with its kind, and every prefix of those
    paths, a list cut before the others (``first``) by :data:`ITEMS_FIRST`. A
    path declared differently in two branches of a union is cut only when
    every branch lets it be."""
    kinds: dict[str, str | None] = {}
    for item in schema_lists(schema):
        path = _unbranched(item.path)
        kind: str | None = ITEMS_FIRST if item.first else item.kind
        if path in kinds and kinds[path] != kind:
            kind = kind if kinds[path] in _CUTTABLE and kind in _CUTTABLE else None
        kinds[path] = kind
    prefixes: set[str] = set()
    for path in kinds:
        for match in re.finditer(r"\.|\[\]", path):
            prefixes.add(path[: match.start()])
        prefixes.add(path)
    return kinds, prefixes


def cuttable_lists(answer: Mapping[str, Any], schema: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The lists of ``answer`` the presenter may cut, with each one's JSON
    Pointer and declared kind (:data:`ITEMS_FIRST` for one cut before the
    others), in the order they appear.

    The walk enters objects and the values of maps, never a list's entries,
    so a list inside a row is cut only with the whole row.
    """
    kinds, prefixes = _declarations(schema)
    found: list[tuple[str, str]] = []

    def walk(node: Any, path: str, pointer: str) -> None:
        if isinstance(node, list):
            kind = kinds.get(path)
            if kind in _CUTTABLE:
                assert kind is not None
                found.append((pointer, kind))
            return
        if not isinstance(node, dict):
            return
        for key, child in node.items():
            named = f"{path}.{key}" if path else str(key)
            mapped = f"{path}.*"
            if named in prefixes:
                walk(child, named, f"{pointer}/{_escape(str(key))}")
            elif mapped in prefixes:
                walk(child, mapped, f"{pointer}/{_escape(str(key))}")

    walk(answer, "", "")
    return found


# ---------------------------------------------------------------------------
# Building and measuring a reply
# ---------------------------------------------------------------------------


def _with_lists(answer: dict[str, Any], lists: Mapping[str, list[Any] | None]) -> dict[str, Any]:
    """``answer`` with the list at each pointer replaced, or removed for None
    (:func:`_with_values`)."""
    return _with_values(
        answer, {pointer: _REMOVED if value is None else value for pointer, value in lists.items()}
    )


def _without(reply: dict[str, Any], pointers: Iterable[str]) -> dict[str, Any]:
    """``reply`` without the fields at ``pointers`` that it holds."""
    absent = object()
    present = {
        pointer: None
        for pointer in pointers
        if resolve_pointer(reply, pointer, default=absent) is not absent
    }
    return _with_lists(reply, present) if present else reply


def _size(reply: Mapping[str, Any]) -> int:
    return estimate_tokens(reply, as_sent=False)


def _fit(
    sources: Mapping[str, list[Any]],
    build: Callable[[Mapping[str, int]], dict[str, Any]],
    target: int,
    caps: Mapping[str, int] | None = None,
    apart: Mapping[str, int] | None = None,
    first: AbstractSet[str] = frozenset(),
) -> dict[str, int]:
    """How many entries of each list in ``sources`` the reply keeps.

    A list starts at its cap, when ``caps`` names one (a count the caller set,
    such as a page size). A list declared to be cut before the others
    (``first``, by pointer) is chosen before the rest, and the largest of
    them first; then the largest list still holding more than one entry. The
    list chosen is cut to the most entries that let the reply fit; when none
    does, to one entry, and the next is chosen. A list whose cut to one entry
    would make the reply no shorter (a short list, whose ``cut`` entry costs
    more than its entries) is left as it is.

    ``apart`` names, by JSON Pointer, the fields of a reply that are sized
    apart, each with the bound it reserves: a note the annotation adds on the
    entries left out, which shrinks as more are kept. The entries are sized
    against the target less those bounds, without those fields, so the size
    grows with every entry kept and a binary search is right. The reserve is
    a first estimate: the whole reply at the count found decides, and while it
    is over, one entry comes off; a list that is over at one entry is held
    there and the search goes on to the next. Where the search finds no
    count, every count that fits without the reserve is tried whole, from
    the largest. A reply is over its target only when the lists, each at the
    least this search would cut it to, are over it together.
    """
    apart = apart or {}
    reserve = sum(apart.values())

    def bare(keep: Mapping[str, int]) -> int:
        return _size(_without(build(keep), apart))

    def whole(keep: Mapping[str, int]) -> int:
        return _size(build(keep))

    keep = {
        pointer: min(len(entries), max(1, (caps or {}).get(pointer, len(entries))))
        for pointer, entries in sources.items()
    }
    current = whole(keep)
    if current <= target:
        return keep
    # Over the target with every list at one entry, before the fields sized
    # apart (which can shrink as entries are kept, while the rest only grows),
    # no count of any list is searched: each list is only held at one entry
    # where that shortens the reply, so a reply of many answers is sized once
    # per list rather than once per step. A short list's cut can lengthen the
    # reply, so the lists as held then can fit after all: the search runs
    # from the start.
    if bare({pointer: min(count, 1) for pointer, count in keep.items()}) > target:
        held = _cut_lists(sources, keep, current, target, bare, whole, apart, reserve, True, first)
        if bare(held) > target:
            return held
    return _cut_lists(sources, keep, current, target, bare, whole, apart, reserve, False, first)


def _cut_lists(
    sources: Mapping[str, list[Any]],
    keep: dict[str, int],
    current: int,
    target: int,
    bare: Callable[[Mapping[str, int]], int],
    whole: Callable[[Mapping[str, int]], int],
    apart: Mapping[str, int],
    reserve: int,
    hopeless: bool,
    first: AbstractSet[str] = frozenset(),
) -> dict[str, int]:
    """The cut :func:`_fit` describes, from ``keep`` (sized ``current``);
    ``hopeless`` holds each list at one entry, where that shortens the reply,
    with no search. A list of ``first`` is chosen before any other."""
    keep = dict(keep)
    settled: set[str] = set()
    while True:
        open_lists = [
            pointer for pointer, count in keep.items() if count > 1 and pointer not in settled
        ]
        if not open_lists:
            return keep
        largest = max(
            [pointer for pointer in open_lists if pointer in first] or open_lists,
            key=lambda p: len(json.dumps(sources[p][: keep[p]], default=str)),
        )
        settled.add(largest)
        best = (
            None
            if hopeless
            else _largest(
                lambda count, at=largest: bare({**keep, at: count}) + reserve <= target,
                keep[largest] - 1,
            )
        )
        if best is None and apart and not hopeless:
            most = _largest(
                lambda count, at=largest: bare({**keep, at: count}) <= target, keep[largest] - 1
            )
            # The note shrinks as entries are kept, so the counts that fit
            # whole can be a band away from both ends: every count is tried,
            # from the largest. This runs only when no count fits beside the
            # reserve, a target near the reserve, so the counts are few.
            best = next(
                (
                    count
                    for count in range(most or 0, 0, -1)
                    if whole({**keep, largest: count}) <= target
                ),
                None,
            )
        # The reserve is a first estimate: the note at the count chosen can
        # be larger than at one entry (the entries left out change). The
        # whole reply at that count decides; while it is over, one entry
        # comes off.
        while best is not None and best > 1 and whole({**keep, largest: best}) > target:
            best -= 1
        if best is not None:
            size = whole({**keep, largest: best})
            if size <= target:
                keep[largest] = best
                return keep
        # No count of this list fits with the others as they are: it is held
        # at one entry, when that shortens the reply, and the next is cut.
        size = whole({**keep, largest: 1})
        if size < current:
            keep[largest], current = 1, size


def _largest(fits: Callable[[int], bool], most: int) -> int | None:
    """The largest count from 1 to ``most`` that fits, for a ``fits`` that
    holds up to some count and fails above it; None when 1 does not."""
    return _largest_from(fits, 1, most)


def _largest_from(fits: Callable[[int], bool], least: int, most: int) -> int | None:
    """The largest count from ``least`` to ``most`` that fits, as
    :func:`_largest`; None when ``least`` does not."""
    low, high, best = least, most, None
    while low <= high:
        middle = (low + high) // 2
        if fits(middle):
            best, low = middle, middle + 1
        else:
            high = middle - 1
    return best


# ---------------------------------------------------------------------------
# The stored answer
# ---------------------------------------------------------------------------


def _answer_id(tool: str, answer: Mapping[str, Any], snapshot: Mapping[str, Any]) -> str:
    digest = canonical_hash({"tool": tool, "snapshot": snapshot, "answer": answer})
    return STORED_PREFIX + digest[:32]


def is_stored_answer_id(text: object) -> bool:
    """Whether ``text`` has the form of a stored answer's id."""
    return (
        isinstance(text, str)
        and text.startswith(STORED_PREFIX)
        and len(text) == len(STORED_PREFIX) + 32
        and all(char in "0123456789abcdef" for char in text[len(STORED_PREFIX) :])
    )


# Not result_store's expiry: a result set computed from jobs lives as long as
# its jobs, while a stored answer depends on no job and expires by time alone.
# Both read [analysis] result_set_ttl_hours; result_store.cleanup says the same.
def _expired(data: Mapping[str, Any]) -> bool:
    expires = parse_iso_datetime(str(data.get("expires_at", "")))
    return expires is None or expires <= now()


#: The least time, in seconds, between two sweeps a cut reply runs.
SWEEP_INTERVAL_S: Final = 600.0


def cleanup(store: Store) -> int:
    """Delete the stored answers past their expiry; how many were deleted.

    A stored answer's file has its expiry as its modification time
    (:func:`_store_answer`), so the sweep reads no answer: one stat per file.
    """
    removed = 0
    try:
        paths = list(store.results_dir.glob(f"{STORED_PREFIX}*.json"))
    except OSError:
        return 0
    moment = now().timestamp()
    for path in paths:
        try:
            if path.stat().st_mtime <= moment:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _sweep_if_due(store: Store) -> None:
    """Sweep when the last sweep is :data:`SWEEP_INTERVAL_S` old or more: a
    cut reply spends one stat here, and on a due sweep one more per stored
    answer, reading none."""
    marker = store.stored_answers_swept()
    moment = now().timestamp()
    try:
        last = marker.stat().st_mtime
    except OSError:
        last = None
    if last is not None and moment - last < SWEEP_INTERVAL_S:
        return
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        os.utime(marker, (moment, moment))
    except OSError:
        return
    cleanup(store)


def _store_answer(
    store: Store, stored: StoredAnswer, ttl_hours: float, max_stored_mb: float | None = None
) -> None:
    """Write ``stored`` to its file, with its expiry as the file's
    modification time, after a sweep when one is due, then hold the stored
    answers to ``max_stored_mb`` (:func:`_hold_to_limit`). The time is set on
    the temp before the rename, so the file is never at its path with a
    time a sweep reads as expired."""
    _sweep_if_due(store)
    created = now()
    expires = created + timedelta(hours=ttl_hours)
    store.ensure_root()
    stored.path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        stored.path,
        envelope(
            KIND_STORED_ANSWER,
            id=stored.id,
            tool=stored.tool,
            created_at=created.isoformat(),
            expires_at=expires.isoformat(),
            snapshot=stored.snapshot,
            stamps=[list(stamp) for stamp in stored.stamps or ()],
            first_cut=list(stored.first_cut or ()),
            answer=stored.answer,
        ),
        mtime=expires.timestamp(),
    )
    if max_stored_mb is not None:
        _hold_to_limit(store, max_stored_mb, ttl_hours)


#: When each store last said it stayed over its limit, by its folder.
_SAID_OVER_LIMIT: dict[str, float] = {}


def _hold_to_limit(store: Store, max_stored_mb: float, ttl_hours: float) -> None:
    """Remove stored answers, the earliest to expire first (a file's
    modification time), while together they hold more than ``max_stored_mb``:
    one directory scan, a stat per file and an unlink per removal, reading
    none.

    An answer stored within the last :data:`SWEEP_INTERVAL_S` stays, so a
    reply that just gave its cursor (in this process or another one sharing
    the store) can be read. An answer was stored at its expiry less
    ``ttl_hours``, the time-to-live in force now: one stored under another
    time-to-live is taken to be older when that one was shorter, and younger
    when it was longer. When what stays is still over the limit, the event
    ``stored_answers_over_limit`` says so, once per sweep interval."""
    limit = max_stored_mb * 1_000_000
    files: list[tuple[float, int, str]] = []
    try:
        with os.scandir(store.results_dir) as entries:
            for entry in entries:
                if not (entry.name.startswith(STORED_PREFIX) and entry.name.endswith(".json")):
                    continue
                try:
                    info = entry.stat()
                except OSError:
                    continue
                files.append((info.st_mtime, info.st_size, entry.path))
    except OSError:
        return
    total = sum(size for _expires, size, _path in files)
    if total <= limit:
        return
    moment = now().timestamp()
    young = moment - SWEEP_INTERVAL_S + ttl_hours * 3600
    left = len(files)
    for expires, size, path in sorted(files):
        if total <= limit:
            break
        if expires > young:
            continue
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            continue
        total -= size
        left -= 1
    folder = str(store.results_dir)
    said = _SAID_OVER_LIMIT.get(folder)
    if total > limit and (said is None or moment - said >= SWEEP_INTERVAL_S):
        _SAID_OVER_LIMIT[folder] = moment
        emit_store_event(
            "stored_answers_over_limit",
            size_mb=total / 1_000_000,
            limit_mb=max_stored_mb,
            count=left,
        )


def not_sent(left: Mapping[str, int], *, kept: bool) -> str:
    """The words a reply says of the entries it did not send: how many of
    each list (``left``, by name), and, when its answer was not ``kept``,
    that no cursor reads them. The one writer of those words, for every
    tool."""
    counted = ", ".join(f"{count} of {name}" for name, count in left.items())
    if not kept:
        return (
            f"Not sent: {counted}, and no cursor reads them: the answer was not kept "
            "(see stored_answer.not_kept)."
        )
    return f"Not sent: {counted}."


#: The code of the note a cut reply carries when its answer was not kept.
NOT_KEPT_CODE: Final = "stored_answer_not_kept"


def not_kept_note(reason: str) -> dict[str, str]:
    """What a cut reply says when its complete answer could not be written:
    it cannot be read on, why, and what to ask instead."""
    return {
        "code": NOT_KEPT_CODE,
        "message": (
            f"The complete answer could not be kept ({reason}), so this cut reply "
            "cannot be read on and its cut entries carry no cursor. Ask again with a "
            "larger budget or a narrower request; analyze_results can also write a "
            "waveform's every sample to a file with format 'csv'."
        ),
    }


def _cursor(answer_id: str, pointer: str, offset: int) -> str:
    return _encode_body({"answer": answer_id, "list": pointer, "offset": offset})


def stored_cursor(stored: StoredAnswer, pointer: str, offset: int) -> str | None:
    """The cursor that reads the list at ``pointer`` of ``stored`` from
    ``offset``; None when the answer was not kept, so nothing reads it."""
    return None if stored.not_kept is not None else _cursor(stored.id, pointer, offset)


def record_cursor(record: Record, offset: int) -> str:
    """The cursor that reads ``record``'s list from ``offset``, with the row
    projection of a projected record (``Record.fields``)."""
    body: dict[str, Any] = {"record": record.kind, "key": record.key, "offset": offset}
    if record.projected:
        body["fields"] = None if record.fields is None else list(record.fields)
    return _encode_body(body)


# ---------------------------------------------------------------------------
# Presenting
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PageOf:
    """A page of a stored answer: the entries of the list at ``pointer`` of
    ``stored`` from ``offset`` on, at most ``cap`` of them when given. An
    :class:`Answer` with a page is placed as the page, not as a fresh answer:
    it is read from ``stored`` and never stored again."""

    stored: StoredAnswer
    pointer: str
    offset: int
    cap: int | None = None
    #: What the page says of the files its answer was computed from
    #: (:func:`source_fields`), placed at its root beside ``page_of``.
    source: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class RecordRead:
    """A page of a list the server keeps in a record: ``answer`` is the
    complete answer read from the record now, as its tool makes it, and the
    page holds its list at ``pointer`` from ``offset`` on, at most ``cap``
    entries when given. Every other field of ``answer`` is sent as it is;
    the list continues by the record cursor of its :class:`Answer`'s
    ``records``. Read from the start, an answer that fits is sent whole."""

    answer: dict[str, Any]
    pointer: str
    offset: int
    cap: int | None = None


@dataclass(frozen=True)
class Answer:
    """One answer of a reply, with what presenting it needs: where it sits in
    the reply (``root``, a JSON Pointer; ``""`` for the reply itself), the
    output schema of its tool, the tool it is an answer of, and what it was
    computed from (``snapshot``, or a function called only when it is
    stored). ``annotate``, ``records``, ``caps`` and ``apart`` are as for
    :func:`present`, each named relative to ``root``. With ``page``, the
    answer at ``root`` is that page of a stored answer, which the reply need
    not hold: :func:`present_many` places it there; with a :class:`RecordRead`
    page, the answer at ``root`` is that page of a record."""

    root: str
    schema: Mapping[str, Any]
    tool: str
    snapshot: dict[str, Any] | Callable[[], dict[str, Any]]
    annotate: Annotate | None = None
    records: Mapping[str, Record] | None = None
    caps: Mapping[str, int] | None = None
    apart: Mapping[str, int] | None = None
    page: PageOf | RecordRead | None = None
    #: The files the answer was computed from (:func:`stamp_sources`), kept
    #: with it when it is stored.
    stamps: tuple[SourceStamp, ...] = ()
    #: What is stored, and what the stored answer's id is computed from, when
    #: the answer at ``root`` sends less than the complete answer (an attached
    #: analysis that sends an observation of the receipt by reference); None
    #: for the answer at ``root`` as the reply holds it before the cut.
    complete: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class Series:
    """How a tool redraws the samples a schema declares as one ``series``:
    ``redraw(holder, points)`` gives the object that holds them at no more
    than ``points`` points, aligned (a waveform's axis and its values). A
    thinned series is never paged: its ``cut`` entry gives the points held
    and returned, with no cursor. Never thinned below ``floor`` points."""

    redraw: Callable[[dict[str, Any], int], dict[str, Any]]
    floor: int = 32


def _within(pointer: str, root: str) -> bool:
    return root == "" or pointer == root or pointer.startswith(root + "/")


def _relative(pointer: str, root: str) -> str:
    return pointer[len(root) :] if root else pointer


@dataclass
class _Placed:
    """One answer while a reply is presented: its global pointers."""

    answer: Answer
    stored: StoredAnswer | None = None
    records: dict[str, Record] = field(default_factory=dict)
    caps: dict[str, int] = field(default_factory=dict)
    apart: dict[str, int] = field(default_factory=dict)


def _place(answers: Sequence[Answer]) -> list[_Placed]:
    placed = []
    for answer in answers:
        root = answer.root

        def at(relative: str, root: str = root) -> str:
            # A pointer relative to the answer's root, or a field at its root.
            return root + (relative if relative.startswith("/") else "/" + _escape(relative))

        placed.append(
            _Placed(
                answer,
                records={at(p): r for p, r in (answer.records or {}).items()},
                caps={at(p): c for p, c in (answer.caps or {}).items()},
                apart={at(p): n for p, n in (answer.apart or {}).items()},
            )
        )
    return placed


def _owner(pointer: str, placed: Sequence[_Placed]) -> _Placed:
    """The answer a global pointer belongs to: the deepest whose root holds it."""
    return max(
        (part for part in placed if _within(pointer, part.answer.root)),
        key=lambda part: len(part.answer.root),
    )


def _all_lists(document: Any, placed: Sequence[_Placed]) -> list[tuple[str, str]]:
    """Every cuttable list of every answer, by global pointer, each found by
    its own answer's schema and owned by the deepest answer that holds it."""
    found: list[tuple[str, str]] = []
    for part in placed:
        root = part.answer.root
        node = resolve_pointer(document, root, default=None)
        if not isinstance(node, dict):
            continue
        for pointer, kind in cuttable_lists(node, part.answer.schema):
            whole = root + pointer
            if _owner(whole, placed) is part:
                found.append((whole, kind))
    return found


def _series_lists(document: Any, schema: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Each list ``schema`` declares a ``series``, by the pointer of the
    object holding it and the list's key, entering the entries of lists."""
    kinds: dict[str, str | None] = {}
    for item in schema_lists(schema):
        kinds[_unbranched(item.path)] = item.kind
    prefixes: set[str] = set()
    for path in kinds:
        for match in re.finditer(r"\.|\[\]", path):
            prefixes.add(path[: match.start()])
        prefixes.add(path)
    found: list[tuple[str, str]] = []

    def walk(node: Any, path: str, pointer: str) -> None:
        if isinstance(node, list):
            entry = f"{path}[]"
            if entry in prefixes:
                for index, child in enumerate(node):
                    walk(child, entry, f"{pointer}/{index}")
            return
        if not isinstance(node, dict):
            return
        for key, child in node.items():
            named = f"{path}.{key}" if path else str(key)
            mapped = f"{path}.*"
            chosen = named if named in prefixes else mapped if mapped in prefixes else None
            if chosen is None:
                continue
            if isinstance(child, list) and kinds.get(chosen) == "series":
                found.append((pointer, str(key)))
                continue
            walk(child, chosen, f"{pointer}/{_escape(str(key))}")

    walk(document, "", "")
    return found


def _thin(
    document: dict[str, Any],
    placed: Sequence[_Placed],
    series: Series | None,
    target: int | None,
    measure: Callable[[dict[str, Any], Mapping[str, ListCut]], int],
) -> tuple[dict[str, Any], dict[str, ListCut]]:
    """``document`` with every series redrawn at the most points that let the
    reply fit ``target``, never below the floor, and the ``cut`` entry of each
    list thinned. ``measure`` sizes the reply presented from a document with
    those entries, every list at its cap, so the words a cut adds are part of
    what fits. Unchanged when it fits, or nothing is declared a series."""
    if series is None or target is None or measure(document, {}) <= target:
        return document, {}
    holders: dict[str, list[str]] = {}
    for part in placed:
        root = part.answer.root
        node = resolve_pointer(document, root, default=None)
        if not isinstance(node, dict):
            continue
        for holder, key in _series_lists(node, part.answer.schema):
            holders.setdefault(root + holder, []).append(key)
    if not holders:
        return document, {}
    originals = {pointer: resolve_pointer(document, pointer) for pointer in holders}
    held = {
        f"{pointer}/{_escape(key)}": len(originals[pointer][key])
        for pointer, keys in holders.items()
        for key in keys
    }
    most = max(held.values(), default=0)
    if most <= series.floor:
        return document, {}

    @functools.cache
    def at(points: int) -> tuple[dict[str, Any], dict[str, ListCut]]:
        drawn = _with_values(
            document,
            {pointer: series.redraw(holder, points) for pointer, holder in originals.items()},
        )
        cuts: dict[str, ListCut] = {}
        for pointer, total in held.items():
            shown = len(resolve_pointer(drawn, pointer))
            if shown < total:
                cuts[pointer] = ListCut(total=total, returned=shown)
        return drawn, cuts

    def kept(count: int) -> bool:
        drawn, _ = at(count)
        return all(
            len(resolve_pointer(drawn, pointer)) >= min(series.floor, total)
            for pointer, total in held.items()
        )

    # A drawing can hold fewer points than it is asked for (a bucket with no
    # sample), so the floor is held on what is drawn: the fewest points asked
    # for whose drawing keeps it, then the most that fit from there.
    low, high = series.floor, most
    while low < high:
        middle = (low + high) // 2
        if kept(middle):
            high = middle
        else:
            low = middle + 1
    if low >= most:
        return document, {}
    points = _largest_from(lambda count: measure(*at(count)) <= target, low, most - 1)
    return at(points if points is not None else low)


#: A value :func:`_with_values` removes the field at its pointer for.
_REMOVED: Final = object()


def _with_values(answer: dict[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """``answer`` with the value at each pointer replaced, or the field
    removed for ``_REMOVED``, copying only the containers on the way to each,
    lists included (an answer of a batch sits at an entry of a list)."""
    reply = dict(answer)
    for pointer, value in values.items():
        parts = _segments(pointer)
        node: Any = reply
        for part in parts[:-1]:
            child = node[int(part)] if isinstance(node, list) else node[part]
            copied = list(child) if isinstance(child, list) else dict(child)
            if isinstance(node, list):
                node[int(part)] = copied
            else:
                node[part] = copied
            node = copied
        last = parts[-1]
        if isinstance(node, list):
            if value is _REMOVED:
                node.pop(int(last))
            else:
                node[int(last)] = value
        elif value is _REMOVED:
            node.pop(last, None)
        else:
            node[last] = value
    return reply


def _present_lists(
    base: dict[str, Any],
    sources: Mapping[str, list[Any]],
    offsets: Mapping[str, int],
    totals: Mapping[str, int],
    placed: Sequence[_Placed],
    *,
    target: int,
    paged: AbstractSet[str] = frozenset(),
    fixed: Mapping[str, ListCut] | None = None,
    over: Over | None = None,
    counts: Mapping[str, int] | None = None,
    first: AbstractSet[str] = frozenset(),
) -> Presented:
    """``base`` with each list of ``sources`` cut to fit ``target``, a list of
    ``first`` before the others. A list
    is named in ``cut`` of the answer that owns it when the reply holds less
    than all of it, or when it is a list a page reads (``paged``);
    ``fixed`` names lists the reply leaves out whole or thinned. A list in
    its answer's ``records`` continues by a record cursor; every other by a
    cursor into its answer's stored copy. Every pointer here is global: each
    answer's ``cut`` names its lists relative to its root. ``counts``, when
    given, is the count of each list the reply keeps, decided already."""
    owners = {pointer: _owner(pointer, placed) for pointer in [*sources, *(fixed or {})]}

    def owner_of(pointer: str) -> _Placed:
        # Each list's owner is found once: a reply of many answers is built
        # once per step of the fit, and a scan of every answer per list and
        # step grows with the square of the answers.
        if pointer not in owners:
            owners[pointer] = _owner(pointer, placed)
        return owners[pointer]

    caps = {pointer: cap for part in placed for pointer, cap in part.caps.items()}
    apart = {pointer: bound for part in placed for pointer, bound in part.apart.items()}

    def next_cursor(pointer: str, end: int) -> str | None:
        part = owners[pointer]
        if pointer in part.records:
            return record_cursor(part.records[pointer], end)
        assert part.stored is not None, f"{pointer} is cut and is neither stored nor a record"
        if part.stored.not_kept is not None:
            # No copy to read on from: the entry says how many it holds, and
            # the answer's stored_answer says why there is no cursor.
            return None
        return _cursor(part.stored.id, _relative(pointer, part.answer.root), end)

    def cuts(keep: Mapping[str, int]) -> dict[str, ListCut]:
        made: dict[str, ListCut] = {}
        for pointer in sources:
            offset, total = offsets.get(pointer, 0), totals[pointer]
            end = offset + keep[pointer]
            if end >= total and offset == 0 and pointer not in paged:
                continue
            made[pointer] = ListCut(
                total=total,
                returned=keep[pointer],
                offset=offset,
                next=next_cursor(pointer, end) if end < total else None,
            )
        # A thinned list inside an entry the reply leaves out is not named:
        # the rows that fit are decided with the reply they make.
        made.update(
            (pointer, entry) for pointer, entry in (fixed or {}).items() if held(pointer, keep)
        )
        return made

    def cuts_any(made: Mapping[str, ListCut], part: _Placed) -> bool:
        """Whether the reply cuts short a list of ``part`` that continues
        from its stored copy. An answer that has none is measured, and sent,
        without a ``stored_answer``, whatever another answer of the reply
        cuts."""
        return any(
            entry.left_out
            for pointer, entry in made.items()
            if pointer in sources and owner_of(pointer) is part and pointer not in part.records
        )

    def held(pointer: str, keep: Mapping[str, int]) -> bool:
        """Whether the reply holds the entry ``pointer`` lies in, by each
        list of ``sources`` it lies inside."""
        for source in sources:
            if pointer != source and _within(pointer, source):
                index = _segments(_relative(pointer, source))[0]
                if not index.isdigit() or int(index) >= keep[source]:
                    return False
        return True

    def build(keep: Mapping[str, int]) -> dict[str, Any]:
        reply = _with_lists(
            base,
            {pointer: entries[: keep[pointer]] or None for pointer, entries in sources.items()},
        )
        made = cuts(keep)
        # Outermost first, so an inner answer's fields are written into the
        # object its outer answer's root copy holds.
        for part in sorted(placed, key=lambda part: len(part.answer.root)):
            root = part.answer.root
            node = resolve_pointer(reply, root, default=None)
            if not isinstance(node, dict):
                continue
            if root:
                node = dict(node)
                reply = _with_values(reply, {root: node})
            mine = {
                _relative(pointer, root): entry
                for pointer, entry in made.items()
                if owner_of(pointer) is part
            }
            node["cut"] = {pointer: entry.as_reply() for pointer, entry in mine.items()}
            if part.stored is not None and (part.answer.page is not None or cuts_any(made, part)):
                node["stored_answer"] = part.stored.as_reply()
            if part.answer.annotate is not None:
                part.answer.annotate(
                    node,
                    mine,
                    part.stored,
                    next(
                        (_relative(p, root) for p in sorted(paged) if owners[p] is part),
                        None,
                    ),
                )
        return with_closing_note(reply)

    keep = dict(counts) if counts is not None else _fit(sources, build, target, caps, apart, first)
    reply = build(keep)
    size = _size(reply)
    made = cuts(keep)
    if size > target and over is not None:
        over(reply, size, target)
    return Presented(reply, made, placed[0].stored if placed else None, size, target)


def present(
    answer: dict[str, Any],
    schema: Mapping[str, Any],
    *,
    target: int | None,
    tool: str,
    snapshot: dict[str, Any] | Callable[[], dict[str, Any]],
    store: Store,
    ttl_hours: float,
    annotate: Annotate | None = None,
    records: Mapping[str, Record] | None = None,
    caps: Mapping[str, int] | None = None,
    over: Over | None = None,
    apart: Mapping[str, int] | None = None,
    series: Series | None = None,
    stamps: tuple[SourceStamp, ...] = (),
    max_stored_mb: float | None = None,
) -> Presented:
    """Send ``answer`` whole when it fits ``target`` tokens, or cut its
    cuttable lists to fit, storing it when a list that is not a record is cut.

    ``answer`` is the reply as ``reply_payload`` makes it. A ``target`` of
    None sends every answer whole. ``snapshot`` may be a function, called
    only when the answer is stored, so an answer that fits reads nothing.
    ``records`` names, by pointer, the lists the server already keeps, which
    continue from their record and are never stored. ``caps`` names, by
    pointer, the most entries a list may send, whatever the target. ``over``
    says, once, that the reply sent is still over the target. ``apart`` names
    the fields an annotation adds that are sized apart, with their bounds
    (:func:`_fit`). ``series`` redraws the samples the schema declares a
    series, first, at the most points that fit (:func:`_thin`). ``stamps``
    are kept with a stored answer for its pages to check, and the stored
    answers are held to ``max_stored_mb`` (:func:`_hold_to_limit`).
    """
    return present_many(
        answer,
        [Answer("", schema, tool, snapshot, annotate, records, caps, apart, stamps=stamps)],
        target=target,
        store=store,
        ttl_hours=ttl_hours,
        max_stored_mb=max_stored_mb,
        over=over,
        series=series,
    )


def present_many(
    reply: dict[str, Any],
    answers: Sequence[Answer],
    *,
    target: int | None,
    store: Store | None,
    ttl_hours: float,
    max_stored_mb: float | None = None,
    over: Over | None = None,
    series: Series | None = None,
) -> Presented:
    """Present several answers under one target: ``reply`` holds each of
    ``answers`` at its root (the first at ``""``, the reply itself). One size
    search runs over the lists of every answer at once, so a reply that fits
    goes out whole and no answer is cut while room remains. Each answer keeps
    its own tool, snapshot and records, and carries its own ``cut`` and
    ``stored_answer`` at its root: a cut list of an answer continues from
    that answer's stored copy, under its own tool, or from its record.

    An answer with a ``page`` is placed at its root as that page
    (:func:`page_skeleton`, with ``page_of``): its list is named in its
    ``cut`` with the offset it starts at, and it is never stored again. A
    reply that holds a page is always presented, never sent as given. A
    stored answer is written under ``store``, which only a reply of pages
    alone may leave None, and the store is then held to ``max_stored_mb``
    (:func:`_hold_to_limit`).
    """
    placed = _place(answers)
    paged: set[str] = set()
    # The pages of records read from their start: a reply of these alone
    # that fits is sent whole.
    from_start: set[str] = set()
    offsets: dict[str, int] = {}
    page_totals: dict[str, int] = {}
    # Outermost first, so a page inside another answer is placed in the
    # copy its outer answer's root holds.
    for part in sorted(placed, key=lambda part: len(part.answer.root)):
        page = part.answer.page
        if page is None:
            continue
        root = part.answer.root
        if isinstance(page, RecordRead):
            whole = resolve_pointer(page.answer, page.pointer)
            content = _with_lists(page.answer, {page.pointer: whole[page.offset :]})
            reply = content if root == "" else _with_values(reply, {root: content})
            pointer = root + page.pointer
            assert pointer in part.records, f"{pointer} is a record page with no record"
            offsets[pointer] = page.offset
            page_totals[pointer] = len(whole)
            if page.cap is not None:
                part.caps[pointer] = page.cap
            paged.add(pointer)
            if page.offset == 0:
                from_start.add(pointer)
            continue
        whole = resolve_pointer(page.stored.answer, page.pointer)
        content = {
            **_with_lists(
                page_skeleton(page.stored.answer, part.answer.schema, page.pointer),
                {page.pointer: whole[page.offset :]},
            ),
            PAGE_OF: page.pointer,
            **(page.source or {}),
        }
        reply = content if root == "" else _with_values(reply, {root: content})
        pointer = root + page.pointer
        part.stored = page.stored
        offsets[pointer] = page.offset
        page_totals[pointer] = len(whole)
        if page.cap is not None:
            part.caps[pointer] = page.cap
        paged.add(pointer)
    caps = {pointer: cap for part in placed for pointer, cap in part.caps.items()}
    capped = any(
        len(entries) > cap
        for pointer, cap in caps.items()
        if isinstance(entries := resolve_pointer(reply, pointer, default=None), list)
    )
    # A capped list is cut whatever the target, so the whole reply, which may
    # hold a list of any length, is sized only when it may be sent as given.
    if paged <= from_start and not capped:
        whole_reply = with_closing_note(reply)
        size = _size(whole_reply) if target is not None else 0
        if target is None or size <= target:
            return Presented(whole_reply, {}, None, size, target)
    # A page's own list is its only source: whatever else its skeleton holds
    # was sent by the first reply as it is.
    listed = [
        (pointer, kind)
        for pointer, kind in _all_lists(reply, placed)
        if _owner(pointer, placed).answer.page is None and len(resolve_pointer(reply, pointer)) > 1
    ]
    pointers = [pointer for pointer, _ in listed] + sorted(paged)
    # The lists cut before the others, across every answer of the reply.
    first = frozenset(pointer for pointer, kind in listed if kind == ITEMS_FIRST)
    # Stored as computed, before any series is thinned: a page thins its own.
    for part in placed:
        if part.answer.page is None and any(
            _owner(p, placed) is part and p not in part.records for p in pointers
        ):
            assert store is not None, "an answer is cut with no store to keep it in"
            node = (
                dict(part.answer.complete)
                if part.answer.complete is not None
                else resolve_pointer(reply, part.answer.root)
            )
            taken = (
                part.answer.snapshot() if callable(part.answer.snapshot) else part.answer.snapshot
            )
            answer_id = _answer_id(part.answer.tool, node, taken)
            part.stored = StoredAnswer(
                answer_id,
                store.stored_answer(answer_id),
                part.answer.tool,
                taken,
                node,
                stamps=part.answer.stamps,
            )
    full_target = sys.maxsize if target is None else target

    totals = {
        pointer: page_totals.get(pointer, len(resolve_pointer(reply, pointer)))
        for pointer in pointers
    }

    def presented(
        document: dict[str, Any],
        thinned: Mapping[str, ListCut],
        counts: Mapping[str, int] | None = None,
        *,
        aim: int = full_target,
        said: Over | None = over,
    ) -> Presented:
        sources = {pointer: resolve_pointer(document, pointer) for pointer in pointers}
        return _present_lists(
            document,
            sources,
            offsets,
            totals,
            placed,
            target=aim,
            paged=paged,
            fixed=thinned,
            over=said,
            counts=counts,
            first=first,
        )

    def measured(document: dict[str, Any], thinned: Mapping[str, ListCut]) -> int:
        return presented(document, thinned, aim=sys.maxsize, said=None).size

    document, thinned = _thin(reply, placed, series, target, measured)
    if not pointers and not thinned:
        document = with_closing_note(document)
        size = _size(document) if target is not None else 0
        if target is not None and size > target and over is not None:
            document = dict(document)
            over(document, size, target)
        return Presented(document, {}, None, size, target)
    shown = presented(document, thinned)
    if thinned:
        # The series were thinned for every entry; draw them again for the
        # entries the reply keeps, so an entry left out neither thins those
        # shown nor is named in cut.
        kept = {
            pointer: entry.returned
            for pointer, entry in shown.cut.items()
            if pointer in totals and entry.returned < len(resolve_pointer(reply, pointer))
        }
        if kept:
            sliced = _with_lists(
                reply, {p: resolve_pointer(reply, p)[:count] or None for p, count in kept.items()}
            )
            document, thinned = _thin(sliced, placed, series, target, measured)
            shown = presented(document, thinned)
    redo = False
    for part in placed:
        if part.stored is None or part.answer.page is not None:
            continue
        if any(
            entry.next is not None
            for pointer, entry in shown.cut.items()
            if _owner(pointer, placed) is part and pointer not in part.records
        ):
            assert store is not None
            root = part.answer.root
            part.stored = replace(
                part.stored,
                first_cut=tuple(
                    _relative(pointer, root)
                    for pointer, entry in shown.cut.items()
                    if entry.left_out and _owner(pointer, placed) is part
                ),
            )
            try:
                _store_answer(store, part.stored, ttl_hours, max_stored_mb)
            except OSError as exc:
                logger.warning("stored answer %s not kept: %s", part.stored.id, exc)
                part.stored = replace(part.stored, not_kept=f"{type(exc).__name__}: {exc}")
                redo = True
        else:
            # Every list of this answer that is not a record went out whole.
            part.stored = None
            redo = True
    if redo:
        # The same counts, without the stored copy no list continues from:
        # a search again could cut a list the reply now has no copy of.
        counts = {
            pointer: shown.cut[pointer].returned if pointer in shown.cut else len(entries)
            for pointer in pointers
            if isinstance(entries := resolve_pointer(document, pointer), list)
        }
        shown = presented(document, thinned, counts)
    return replace(shown, target=target)


def present_page(
    stored: StoredAnswer,
    pointer: str,
    offset: int,
    schema: Mapping[str, Any],
    *,
    target: int | None,
    annotate: Annotate | None = None,
    cap: int | None = None,
    over: Over | None = None,
    apart: Mapping[str, int] | None = None,
    series: Series | None = None,
    source: Mapping[str, Any] | None = None,
) -> Presented:
    """The entries of the list at ``pointer`` from ``offset`` on, read from
    ``stored`` and cut to fit ``target``, and to ``cap`` entries when given.

    A page holds its list's entries and what identifies it, and nothing the
    first reply already gave (:func:`page_skeleton`): ``page_of`` names the
    list, ``cut`` names only it (where it starts, how many it holds, the
    cursor for the rest) and ``stored_answer`` the answer it reads. Its
    series are thinned as a first reply's are (``series``). It is
    :func:`present_many` with this page as its one answer. ``source`` is
    what the page says of the files its answer was computed from
    (:func:`source_fields`).
    """
    page = PageOf(stored, pointer, offset, cap, source)
    return present_many(
        {},
        [Answer("", schema, stored.tool, stored.snapshot, annotate, None, None, apart, page)],
        target=target,
        store=None,
        ttl_hours=0,
        over=over,
        series=series,
    )


#: The field a page carries: the JSON Pointer of the list it is a page of, so
#: a field it leaves out is read as given by the first reply, not as absent.
PAGE_OF: Final = "page_of"


def page_skeleton(answer: Mapping[str, Any], schema: Mapping[str, Any], pointer: str) -> dict:
    """What a page of the list at ``pointer`` keeps of ``answer``: the objects
    on the way to the list, each with its text, number and flag fields and
    the objects its schema requires in their own least form, and the list. Everything else the first reply gave, and the page leaves out."""
    keys = split_pointer(pointer)

    def child_schema(node_schema: Mapping[str, Any], key: str) -> Mapping[str, Any]:
        properties = node_schema.get("properties") or {}
        if key in properties:
            return properties[key]
        extra = node_schema.get("additionalProperties")
        return extra if isinstance(extra, Mapping) else {}

    def least(node: Mapping[str, Any], node_schema: Mapping[str, Any]) -> dict[str, Any]:
        # Its text, number and flag fields as they are (a tool's action, a
        # recipe's metric, a page's counts), each object its schema requires
        # in its own least form; every list and every other object is left
        # out.
        required = set(node_schema.get("required") or ())
        kept: dict[str, Any] = {}
        for key, value in node.items():
            if isinstance(value, str | int | float):
                kept[key] = value
            elif isinstance(value, Mapping) and key in required:
                kept[key] = least(value, child_schema(node_schema, key))
        return kept

    def keep(node: Any, node_schema: Mapping[str, Any], rest: list[str]) -> Any:
        if not rest or not isinstance(node, Mapping):
            return node
        kept = least({k: v for k, v in node.items() if k != rest[0]}, node_schema)
        if rest[0] in node:
            kept[rest[0]] = keep(node[rest[0]], child_schema(node_schema, rest[0]), rest[1:])
        return kept

    return keep(answer, schema, keys)


def present_record_page(
    answer: dict[str, Any],
    pointer: str,
    offset: int,
    record: Record,
    *,
    target: int | None,
    annotate: Annotate | None = None,
    over: Over | None = None,
    cap: int | None = None,
    apart: Mapping[str, int] | None = None,
) -> Presented:
    """The entries of the record's list at ``pointer`` from ``offset`` on, cut
    to fit ``target``, and to ``cap`` entries when given; ``apart`` as for
    :func:`present`.

    ``answer`` is the complete answer read from the record now, as the tool
    makes it, so a page carries the record as it stands when it is read.
    Nothing is stored. Every other field of ``answer`` is sent as it is. Read
    from the start, an answer that fits is sent whole, as :func:`present`
    sends it. It is :func:`present_many` with this page as its one answer.
    """
    page = RecordRead(answer, pointer, offset, cap)
    return present_many(
        {},
        [Answer("", {}, "", {}, annotate, {pointer: record}, None, apart, page)],
        target=target,
        store=None,
        ttl_hours=0,
        over=over,
    )


@dataclass(frozen=True)
class RecordAt:
    """Where a record cursor reads on: the record and the offset in its list.
    Whether the offset still names an entry is the reader's to check, since
    only it reads the record."""

    record: Record
    offset: int
    #: Whether the cursor carried a row projection (``Record.fields``): a
    #: record cursor written before projections travelled in it carries none.
    carried: bool = True


@dataclass(frozen=True)
class Unread:
    """Why a cursor reads nothing: it is no cursor a registered reader reads
    (``not_a_cursor``), or its stored answer ``answer_id`` is gone, cannot be
    read (``unreadable``, with ``detail``) or was written in a form this
    release does not read (``not_readable``). :func:`refused` says it in the
    words of the tool the cursor was given to."""

    why: str
    answer_id: str = ""
    detail: str = ""
    #: The tool whose stored answer it was, when its file still says so (an
    #: expired answer not yet swept).
    tool: str = ""


NOT_A_CURSOR: Final = Unread("not_a_cursor")


def refused(text: str, unread: Unread, *, returned_by: str, gone: str) -> InvalidCursorError:
    """The refusal of a cursor ``text`` that reads nothing for a call: a
    cursor that is not one ``returned_by`` returned is named as such
    (:func:`_refusal`); a gone or unreadable stored answer says so and adds
    ``gone``, how the call gets a fresh answer."""
    if unread.why == "gone":
        return InvalidCursorError(
            f"The stored answer {unread.answer_id} is gone: it expired or was removed. {gone}",
            show_hint=False,
        )
    if unread.why == "unreadable":
        return InvalidCursorError(
            f"The stored answer {unread.answer_id} cannot be read: {unread.detail}. {gone}"
        )
    if unread.why == "not_readable":
        return InvalidCursorError(
            f"The stored answer {unread.answer_id} is not readable here. {gone}"
        )
    return InvalidCursorError(_refusal(text, returned_by))


def _record_at(body: Mapping[str, Any], kinds: AbstractSet[str]) -> RecordAt | Unread:
    kind, key, offset = body.get("record"), body.get("key"), body.get("offset")
    fields = body.get("fields")
    if not (
        kind in kinds
        and isinstance(key, str)
        and key
        and type(offset) is int
        and offset >= 0
        and (
            fields is None
            or (isinstance(fields, list) and all(isinstance(name, str) for name in fields))
        )
    ):
        return NOT_A_CURSOR
    assert isinstance(kind, str)
    carried = "fields" in body
    record = Record(kind, key, None if fields is None else tuple(fields), projected=carried)
    return RecordAt(record, offset, carried)


def open_cursor(
    text: str,
    *,
    store: Store,
    schemas: Mapping[str, Mapping[str, Any]],
    records: AbstractSet[str],
) -> tuple[StoredAnswer, str, int] | RecordAt | Unread:
    """What a cursor reads, decoded once: a stored answer of one of the tools
    of ``schemas`` with its list's pointer and offset, the list being one its
    tool's schema lets be cut (the codec's checksum is no secret, so any body
    decodes); or, for a record cursor of one of ``records``, where it reads on
    in that record; or, for anything else, why it reads nothing. The caller
    checks the cursor is one it reads (:func:`refused`)."""
    try:
        body = _decode_body(text)
    except CursorError:
        return NOT_A_CURSOR
    if "record" in body:
        return _record_at(body, records)
    return _open_stored(body, schemas, store=store)


def open_record(text: str, *, kind: str) -> tuple[str, int]:
    """The key and offset a record cursor of ``kind`` names.

    ``InvalidCursorError`` for anything else: a cursor this module did not
    write, a stored answer's cursor, or a cursor for another kind of record.
    """
    try:
        at = _record_at(_decode_body(text), {kind})
    except CursorError:
        at = NOT_A_CURSOR
    if isinstance(at, Unread):
        raise refused(text, at, returned_by="this action", gone="")
    return at.record.key, at.offset


def open_page(
    text: str, schema: Mapping[str, Any], *, tool: str, store: Store, gone: str
) -> tuple[StoredAnswer, str, int]:
    """The stored answer a cursor of ``tool`` reads, with its list's pointer
    and offset (:func:`open_cursor`).

    ``InvalidCursorError`` for a cursor this module did not write, one for
    another tool's answer, one naming a list ``schema`` does not let be cut,
    and one whose stored answer has expired or is missing, which says so and
    adds ``gone``: how to get a fresh answer.
    """
    found = open_cursor(text, store=store, schemas={tool: schema}, records=frozenset())
    if isinstance(found, RecordAt):
        found = NOT_A_CURSOR
    if isinstance(found, Unread):
        raise refused(text, found, returned_by="this tool", gone=gone)
    return found


def _refusal(text: str, returned_by: str) -> str:
    """Why ``text`` is refused as a cursor. A cursor of an earlier release (an
    offset cursor ``o:<offset>``, or a view cursor naming its ``kind`` and
    ``offset`` or ``offsets``) is named as one, with the way to start again."""
    said = (
        f"{text[:40]!r} is not a cursor {returned_by} returned: pass a cut entry's next unchanged."
    )
    if text.startswith("o:"):
        said += (
            " Offset cursors from earlier releases are not read; the call that gave it, "
            "sent again, starts from the first entry."
        )
    elif is_view_cursor(text):
        said += (
            " View cursors from earlier releases are not read; the call that gave it, "
            "sent again, starts from the first entry."
        )
    return said


def is_view_cursor(text: str) -> bool:
    """Whether ``text`` is a view cursor: a body naming the view (``kind``)
    and the offset it resumes at (``offset``, or ``offsets`` for a pair of
    lists), as ``edit_schematic`` writes its ``view_cursors``
    (``lib/pin_legend.py``) and earlier releases wrote for other tools."""
    try:
        body = _decode_body(text)
    except CursorError:
        return False
    return isinstance(body.get("kind"), str) and ("offset" in body or "offsets" in body)


def _read_stamps(value: object) -> tuple[SourceStamp, ...] | None:
    """The stamps a stored answer's file holds: ``None`` when it holds none
    (a file written by a release that kept no stamps), so its pages say they
    did not check; an entry of another shape is left out, so it is not
    checked."""
    if not isinstance(value, list):
        return None
    return tuple(
        (entry[0], *entry[1:])
        for entry in value
        if isinstance(entry, list)
        and len(entry) == 5
        and isinstance(entry[0], str)
        and all(type(part) is int for part in entry[1:])
    )


def _read_first_cut(value: object) -> tuple[str, ...] | None:
    """The lists a stored answer's file says its first reply cut: ``None``
    when it says nothing (a file written before it kept them)."""
    if not isinstance(value, list):
        return None
    return tuple(pointer for pointer in value if isinstance(pointer, str))


def _open_stored(
    body: Mapping[str, Any],
    schemas: Mapping[str, Mapping[str, Any]],
    *,
    store: Store,
) -> tuple[StoredAnswer, str, int] | Unread:
    answer_id, pointer, offset = body.get("answer"), body.get("list"), body.get("offset")
    if not (
        is_stored_answer_id(answer_id)
        and isinstance(pointer, str)
        and (pointer == "" or pointer.startswith("/"))
        and type(offset) is int
        and offset >= 0
    ):
        return NOT_A_CURSOR
    assert isinstance(answer_id, str)
    path = store.stored_answer(answer_id)
    try:
        data = json.loads(read_text_file(path))
    except FileNotFoundError:
        return Unread("gone", answer_id)
    except (OSError, ValueError) as exc:
        return Unread("unreadable", answer_id, str(exc))
    if not accept(data, path, kind=KIND_STORED_ANSWER, log=logger):
        return Unread("not_readable", answer_id)
    if _expired(data):
        with contextlib.suppress(OSError):
            path.unlink()
        tool = data.get("tool")
        return Unread("gone", answer_id, tool=tool if isinstance(tool, str) else "")
    tool, answer, snapshot = data.get("tool"), data.get("answer"), data.get("snapshot")
    schema = schemas.get(tool) if isinstance(tool, str) else None
    if schema is None or not isinstance(answer, dict):
        return NOT_A_CURSOR
    assert isinstance(tool, str)
    stored = StoredAnswer(
        answer_id,
        path,
        tool,
        dict(snapshot) if isinstance(snapshot, dict) else {},
        answer,
        stamps=_read_stamps(data.get("stamps")),
        first_cut=_read_first_cut(data.get("first_cut")),
    )
    whole = resolve_pointer(answer, pointer, default=None)
    if (
        pointer not in {listed for listed, _ in cuttable_lists(answer, schema)}
        or not isinstance(whole, list)
        or offset >= len(whole)
    ):
        return NOT_A_CURSOR
    return stored, pointer, offset
