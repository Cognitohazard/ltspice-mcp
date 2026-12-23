"""Whether a committed sheet edit changed only the lines of the records it reports.

``tests/sheet_edit_record.py`` compares a committed sheet as its records, so it
cannot see an edit that rewrites a line it did not mean to touch. This module
compares the sheet's text before and after the call, each decoded with its own
codec, and names every change outside the records the call reports
(:func:`reported`) by one of the kinds in :data:`KINDS`. A change no kind
describes, such as a record added, is named ``unexplained: ...``, which no
entry may hold. A record the commit loses is content lost, never a kind: each
of its lines is named ``content lost: <line>``, and the calls of the suite that
lose content today are listed in :data:`CONTENT_LOST`.

:func:`changes` is the whole answer, each kind with the line that shows it;
``tests/sheet_edit_record.py`` runs it over every committed call of the suite
and holds each call to ``fixtures/sheet_edit_lines.json``, and
``tests/test_sheet_edit_lines.py`` runs it over the recorded sheets written
back.
"""

from __future__ import annotations

import codecs
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from typing import Any

from ltspice_mcp.lib import asc_document
from ltspice_mcp.lib.asc_document import AscDocument, Flag, Opaque, Record, Symbol, Text, Wire
from ltspice_mcp.lib.schematic_scene import decode_text_lines

#: Each way the editor today changes a line outside the records a call reports,
#: named by what happens to the bytes, with what the editor does. Closed: a
#: change none of them names fails the check.
KINDS: dict[str, str] = {
    "records regrouped by kind": (
        "records the call did not name are written in another order: the editor "
        "writes every wire, then every flag, symbol and text, so a record that stood "
        "among records of another kind moves"
    ),
    "attribute lines reordered": (
        "the WINDOW and SYMATTR lines of a part the call did not name are written in another order"
    ),
    "Prefix letter case rewritten": ("a part's SYMATTR Prefix value is written in upper case"),
    "spacing inside a line normalised": (
        "the spaces between the words of a line the call did not name are written as one"
    ),
    "byte order mark dropped": (
        "a UTF-16 sheet that began with a byte order mark is written as UTF-16 LE without it"
    ),
}

_UNEXPLAINED = "unexplained: "
_LOST = "content lost: "

#: Each committed call of the suite whose commit loses content: a line of a
#: record the reply does not report is gone from the sheet. By the call's key in
#: ``fixtures/sheet_edit_record.json``, with the test that makes it, the lines
#: lost, and what should happen. A fault, not a kind of change: the list may only
#: shrink. A loss it does not list fails the call's test, and an entry whose call
#: no longer loses exactly its lines fails until it is removed.
CONTENT_LOST: dict[str, dict[str, Any]] = {
    "f863e58c7583c288": {
        "test": (
            "tests/test_edit_schematic.py::"
            "test_what_the_editor_drops_on_reading_a_sheet_is_not_the_batchs"
        ),
        "lost": ["TEXT 16 16 Left 2 no marker"],
        "should": (
            "the line, a TEXT with neither ! nor ;, is written back byte for byte, "
            "or the reply reports it as dropped"
        ),
    },
}


def _codec(name: str) -> str:
    try:
        return codecs.lookup(name).name
    except LookupError:
        return name


def _counted(records: Sequence[Record], others: Sequence[Record]) -> set[int]:
    """The indexes of ``records`` no record of ``others`` equals, as values, each
    record of ``others`` answering for one."""
    left = list(others)
    unmatched: set[int] = set()
    for index, record in enumerate(records):
        for at, other in enumerate(left):
            if other == record:
                del left[at]
                break
        else:
            unmatched.add(index)
    return unmatched


def _reads(text: Text) -> str:
    """A text as it reads, outer space ignored: as an op takes and reports it."""
    return "\n".join(decode_text_lines(text.body)).strip()


def _same_bytes(data: bytes, doc: AscDocument, codec: str) -> bool:
    """Whether the sheet ``data`` (read as ``doc``) is spelled the same in
    ``codec``: an ASCII sheet is the same bytes in UTF-8 and Windows-1252, so
    one written in either has kept its codec."""
    try:
        return doc.to_text().encode(codec) == data[len(doc.bom) :]
    except (UnicodeError, LookupError):
        return False


def _segment(entry: Mapping[str, Any]) -> frozenset[tuple[int, int]]:
    return frozenset(
        {(entry["from"]["x"], entry["from"]["y"]), (entry["to"]["x"], entry["to"]["y"])}
    )


def _ends(wire: Wire) -> frozenset[tuple[int, int]]:
    return frozenset({(wire.x1, wire.y1), (wire.x2, wire.y2)})


def _wire_is(ends: frozenset[tuple[int, int]], record: Record) -> bool:
    return isinstance(record, Wire) and _ends(record) == ends


def _wire_at(point: tuple[int, int] | None, record: Record) -> bool:
    return isinstance(record, Wire) and point in _ends(record)


def _flag_is(flag: tuple[int, int, str], record: Record) -> bool:
    return isinstance(record, Flag) and (record.x, record.y, record.name) == flag


def _flag_at(point: tuple[int, int] | None, record: Record) -> bool:
    return isinstance(record, Flag) and (record.x, record.y) == point


def _flag_named(name: str, point: tuple[int, int] | None, record: Record) -> bool:
    """A flag of ``name``, at ``point`` unless it is ``None`` (a pin's place,
    which the reply does not give)."""
    return (
        isinstance(record, Flag)
        and record.name == name
        and (point is None or (record.x, record.y) == point)
    )


def _text_reads(reads: str | None, point: tuple[int, int] | None, record: Record) -> bool:
    """A text that reads as ``reads`` (any, for ``None``), at ``point`` (any, for
    ``None``)."""
    return (
        isinstance(record, Text)
        and (reads is None or _reads(record) == reads)
        and (point is None or (record.x, record.y) == point)
    )


def _shifted(record: Record, dx: int, dy: int) -> list[Record]:
    """What ``record`` becomes when a ``move`` by ``dx``, ``dy`` takes it: a
    part, flag or text shifted whole, a wire whole or by one end (a dragged
    wire)."""
    if isinstance(record, Wire):
        return [
            record.changed(
                x1=record.x1 + dx, y1=record.y1 + dy, x2=record.x2 + dx, y2=record.y2 + dy
            ),
            record.changed(x1=record.x1 + dx, y1=record.y1 + dy),
            record.changed(x2=record.x2 + dx, y2=record.y2 + dy),
        ]
    if isinstance(record, (Symbol, Flag, Text)):
        return [record.changed(x=record.x + dx, y=record.y + dy)]
    return []


def _in_region(record: Record, op: Any) -> bool:
    """Whether the ``region`` of a ``move`` holds a wire, flag or text."""
    if isinstance(record, Wire):
        points = [*_ends(record)]
    elif isinstance(record, (Flag, Text)):
        points = [(record.x, record.y)]
    else:
        return False
    return op.region is not None and all(map(op.region.holds, points))


def _landing(
    record: Record,
    op: Any,
    new: Sequence[int],
    before: AscDocument,
    after: AscDocument,
    alone: bool,
) -> int | None:
    """Which of the records ``new`` of ``after`` the ``move`` op made of ``record``.

    A record can land where an equal of itself stood that the move took further:
    that value is then on both sides, and the record that is new is where the
    last of them went. This is followed only where the op's region holds the
    equal, so that it did move, and the op is ``alone`` in its call, since what
    another op draws there would hide the loss of ``record``."""
    at, seen = [record], [record]
    while at:
        moved = [each for one in at for each in _shifted(one, op.dx, op.dy)]
        match = next((j for j in new if after.records[j] in moved), None)
        if match is not None or not alone:
            return match
        at = [
            each
            for each in moved
            if each in before.records
            and each in after.records
            and _in_region(each, op)
            and each not in seen
        ]
        seen += at
    return None


def _chains(wires: Sequence[tuple[int, Wire]]) -> list[list[int]]:
    """The indexes of ``wires`` grouped into runs joined end to end."""
    groups: list[tuple[set[tuple[int, int]], list[int]]] = []
    for index, wire in wires:
        ends = set(_ends(wire))
        joined = [group for group in groups if group[0] & ends]
        for group in joined:
            groups.remove(group)
            ends |= group[0]
        groups.append((ends, [index, *(i for group in joined for i in group[1])]))
    return [sorted(indexes) for _, indexes in groups]


def reported(
    ops: Sequence[Any],
    results: Iterable[Mapping[str, Any]],
    before: AscDocument,
    after: AscDocument,
) -> tuple[set[int], set[int]]:
    """The indexes of the records of ``before`` and of ``after`` a committed call
    reports as added, removed or changed. Every line of such a record is the
    call's own: added, removed, changed or moved anywhere.

    A reply reports what it applied as its ops (every op of a committed batch)
    and what they found as its ``results``, each by the index of its op. A
    record is the call's when:

    - it is a part whose reference an op names (``reference``, or a ``move``'s
      ``references``), in any case as LTspice reads one, on either side, or the
      part a rename gives a new reference (``changed.InstName.now``);
    - it is a wire, flag, text or part that is not on the other side as a value,
      and an op says it made or took that one: a wire or label in
      ``remove_component``'s ``removed_wires`` and ``removed_labels``; a wire
      ``remove_wire`` took, by the segment it names or, for a point or pin, as
      many wires (its ``removed``) as end at the point it names or at one point;
      a wire in its ``cut_wires`` and each part ``left`` of it;
      a flag ``remove_net_label`` took likewise, and the flag of the name
      ``add_net_label`` gives, at the point it gives; a wire of
      ``replace_component``'s ``wires``; a run of new wires joined end to end,
      one for each ``wire_pins``; a text that reads as an ``add_directive``'s
      instruction; the text at the place ``replace_directive`` reports; a text
      in ``remove_directive``'s ``removed_texts`` (texts compared as they read,
      as the ops give them); and a record ``move`` shifted, paired with the
      record it became by the move's ``dx``, ``dy`` (a wire by one end, when
      dragged), also where it took the place of an equal that moved on
      (:func:`_landing`).

    Each such record answers for one record of the other side, so a record an
    op only rewrote, reordered or respelled, or one besides those it reports,
    is not excused by it.
    """
    by_index = {r.get("index"): r for r in results}
    refs = {op.reference.casefold() for op in ops if getattr(op, "reference", None)}
    # A rename names the part by its new reference too.
    refs |= {
        str(change["now"]).casefold()
        for r in by_index.values()
        for name, change in r.get("changed", {}).items()
        if name == "InstName" and change.get("now")
    }
    for op in ops:
        if op.op == "move":
            refs |= {ref.casefold() for ref in op.references}
    ours_before = {
        i
        for i, r in enumerate(before.records)
        if isinstance(r, Symbol) and r.reference.casefold() in refs
    }
    ours_after = {
        i
        for i, r in enumerate(after.records)
        if isinstance(r, Symbol) and r.reference.casefold() in refs
    }
    gone = sorted(_counted(before.records, after.records) - ours_before)
    new = sorted(_counted(after.records, before.records) - ours_after)

    def take(found: Any, limit: int | None = None) -> None:
        """Excuse the records of ``before`` no longer there that ``found``
        holds, up to ``limit``."""
        for i in [i for i in gone if found(before.records[i])][:limit]:
            gone.remove(i)
            ours_before.add(i)

    def make(found: Any, limit: int | None = None) -> None:
        for i in [i for i in new if found(after.records[i])][:limit]:
            new.remove(i)
            ours_after.add(i)

    def one_point(kind: type, count: int) -> tuple[int, int] | None:
        """A point exactly ``count`` of the records of ``kind`` no longer there
        end or stand at, for an op that names a pin, whose place the reply does
        not give."""
        seen: dict[tuple[int, int], int] = {}
        for i in gone:
            record = before.records[i]
            if kind is Wire and isinstance(record, Wire):
                points = _ends(record)
            elif kind is Flag and isinstance(record, Flag):
                points = {(record.x, record.y)}
            else:
                continue
            for point in points:
                seen[point] = seen.get(point, 0) + 1
        return next((point for point, n in seen.items() if n == count), None)

    for index, op in enumerate(ops):
        result = by_index.get(index, {})
        if op.op == "remove_component":
            for w in result.get("removed_wires", ()):
                take(partial(_wire_is, _segment(w)), 1)
            for label in result.get("removed_labels", ()):
                take(partial(_flag_is, (label["x"], label["y"], label["text"])), 1)
        elif op.op == "remove_wire" and "cut_wires" in result:
            for cut in result["cut_wires"]:
                take(partial(_wire_is, _segment(cut["wire"])), 1)
                for part in cut.get("left", ()):
                    make(partial(_wire_is, _segment(part)), 1)
        elif op.op == "remove_wire" and "removed" in result:
            count = result["removed"]
            if op.x1 is not None:
                take(partial(_wire_is, frozenset({(op.x1, op.y1), (op.x2, op.y2)})), count)
            else:
                point = (op.x, op.y) if op.pin is None else one_point(Wire, count)
                take(partial(_wire_at, point), count)
        elif op.op == "remove_net_label" and "removed" in result:
            count = result["removed"]
            point = (op.x, op.y) if op.pin is None else one_point(Flag, count)
            take(partial(_flag_at, point), count)
        elif op.op == "add_net_label":
            make(partial(_flag_named, op.net, None if op.pin else (op.x, op.y)), 1)
        elif op.op == "replace_component":
            for w in result.get("wires", ()):
                make(partial(_wire_is, _segment(w)), 1)
        elif op.op == "add_directive":
            point = None if op.x is None else (op.x, op.y)
            make(partial(_text_reads, op.instruction.strip(), point), 1)
        elif op.op == "replace_directive" and "text" in result:
            point = (result["text"]["x"], result["text"]["y"])
            take(partial(_text_reads, None, point), 1)
            make(partial(_text_reads, None, point), 1)
        elif op.op == "remove_directive":
            for text in result.get("removed_texts", ()):
                point = (text["x"], text["y"])
                take(partial(_text_reads, text["text"].strip(), point), 1)
        elif op.op == "move":
            for i in list(gone):
                match = _landing(before.records[i], op, new, before, after, len(ops) == 1)
                if match is not None:
                    gone.remove(i)
                    new.remove(match)
                    ours_before.add(i)
                    ours_after.add(match)
    # A route's wires are not in the reply (only those it found already
    # drawn), so each wire_pins answers for one run of new wires.
    routes = sum(op.op == "wire_pins" for op in ops)
    runs = _chains([(i, r) for i in new if isinstance(r := after.records[i], Wire)])
    for run in sorted(runs, key=len, reverse=True)[:routes]:
        ours_after.update(run)
    return ours_before, ours_after


def _loose(record: Record) -> str:
    """A record as its words, in any case and spacing: what pairs a respelled
    record with the one it was."""
    lines = record.source or tuple(record.format())
    return "\n".join(sorted(" ".join(line.split()).casefold() for line in lines))


def _pair(
    before: list[tuple[int, Record]], after: list[tuple[int, Record]]
) -> tuple[
    list[tuple[Record, int, Record, int]], list[tuple[int, Record]], list[tuple[int, Record]]
]:
    """Each record of ``before`` with the record of ``after`` it became: first the
    one equal to it as a value, then the one with its words; and the records of
    each side no record of the other answers for."""
    pairs: list[tuple[Record, int, Record, int]] = []
    left = list(after)
    rest: list[tuple[int, Record]] = []
    for key in (lambda r: r, _loose):
        rest = []
        for index, record in before:
            match = next(
                (at for at, (_, other) in enumerate(left) if key(other) == key(record)), None
            )
            if match is None:
                rest.append((index, record))
            else:
                other_index, other = left.pop(match)
                pairs.append((record, index, other, other_index))
        before = rest
    return pairs, rest, left


def _body(line: str) -> str:
    return line.rstrip("\r\n")


def _ending(line: str) -> str:
    return line[len(_body(line)) :]


def _line_kinds(was: Sequence[str], now: Sequence[str]) -> dict[str, str]:
    """How the lines of one record changed when the record itself did not: each
    kind with the line that shows it."""
    kinds: dict[str, str] = {}
    if list(was) == list(now):
        return kinds
    if sorted(was) == sorted(now):
        return {"attribute lines reordered": now[0]}
    lost = list(was)
    added = []
    for line in now:
        if line in lost:
            lost.remove(line)
        else:
            added.append(line)
    kept_was = [line for line in was if line not in lost]
    kept_now = [line for line in now if line not in added]
    if kept_was != kept_now:
        kinds["attribute lines reordered"] = next(
            n for w, n in zip(kept_was, kept_now, strict=True) if w != n
        )
    for old in lost:
        new = next(
            (
                n
                for n in added
                if " ".join(n.split()).casefold() == " ".join(old.split()).casefold()
            ),
            None,
        )
        if new is None:
            kinds.setdefault(f"{_UNEXPLAINED}line rewritten: {_body(old)!r}", old)
            continue
        added.remove(new)
        if _body(old) == _body(new):
            kinds.setdefault(f"{_UNEXPLAINED}line ending changed", new)
        elif _body(new) == " ".join(old.split()) and _ending(new) == _ending(old):
            kinds.setdefault("spacing inside a line normalised", new)
        elif (
            old.split()[:2] == ["SYMATTR", "Prefix"]
            and _body(new) == _body(old)[:15] + _body(old)[15:].upper()
            and _ending(new) == _ending(old)
        ):
            kinds.setdefault("Prefix letter case rewritten", new)
        else:
            kinds.setdefault(f"{_UNEXPLAINED}line respelled: {_body(old)!r}", new)
    for line in added:
        kinds.setdefault(f"{_UNEXPLAINED}line added: {_body(line)!r}", line)
    return kinds


def _lines(record: Record) -> tuple[str, ...]:
    return record.source or record.format()


def _starts(doc: AscDocument) -> list[int]:
    """The number of the first line of each record of ``doc``."""
    starts: list[int] = []
    line = 1
    for record in doc.records:
        starts.append(line)
        line += len(_lines(record))
    return starts


def _kind_order(records: Sequence[Record]) -> list[int]:
    """The order the editor writes ``records`` in: by kind, each kind in the
    order it had. A data label goes after the flags and ahead of the symbols
    (``schematic_edit._with_data_flags``); another line kept as text stays
    behind the record it followed."""
    ranks: list[float] = []
    for record in records:
        rank = record.rank
        if rank is None and isinstance(record, Opaque) and record.keyword == "DATAFLAG":
            rank = 2.5
        ranks.append(rank if rank is not None else (ranks[-1] if ranks else 0))
    return sorted(range(len(records)), key=lambda k: ranks[k])


def changes(
    before_bytes: bytes,
    after_bytes: bytes,
    ops: Sequence[Any],
    results: Iterable[Mapping[str, Any]],
) -> dict[str, str]:
    """Each kind of change from ``before_bytes`` to ``after_bytes`` outside the
    records the call reports (:func:`reported`), with the place that shows it
    (``line <n>: <text>``, of the sheet after the call, or before it for a line
    lost); empty when every line of the other records kept its text, line
    ending and place among them, and the codec and byte order mark are the
    sheet's own.

    A record's place is judged among the records the call did not report,
    whose order must hold; a reported record's lines may go anywhere.
    """
    before = asc_document.parse_asc(before_bytes)
    after = asc_document.parse_asc(after_bytes)
    kinds: dict[str, str] = {}
    if before.bom != after.bom:
        kinds[
            "byte order mark dropped"
            if before.bom and not after.bom
            else f"{_UNEXPLAINED}byte order mark {before.bom.hex()} became {after.bom.hex()}"
        ] = "the first bytes"
    codec_was, codec_now = _codec(before.encoding), _codec(after.encoding)
    # A UTF-16 mark read as utf-16 and the same text without it read as utf-16-le
    # are one change, the mark's.
    mark_only = (
        before.bom
        and not after.bom
        and codec_was.startswith("utf-16")
        and codec_now == "utf-16-le"
    )
    if (
        codec_was != codec_now
        and not mark_only
        and not _same_bytes(before_bytes, before, codec_now)
    ):
        kinds[f"{_UNEXPLAINED}codec {codec_was} became {codec_now}"] = "the whole sheet"
    if before.newline != after.newline:
        kinds[f"{_UNEXPLAINED}line ending {before.newline!r} became {after.newline!r}"] = (
            "the whole sheet"
        )
    ours_before, ours_after = reported(ops, results, before, after)
    pairs, lost, added = _pair(
        [(i, r) for i, r in enumerate(before.records) if i not in ours_before],
        [(i, r) for i, r in enumerate(after.records) if i not in ours_after],
    )
    was_at, now_at = _starts(before), _starts(after)

    def place(starts: list[int], index: int, offset: int, line: str) -> str:
        return f"line {starts[index] + offset}: {_body(line)!r}"

    for index, record in lost:
        for offset, line in enumerate(_lines(record)):
            kinds[f"{_LOST}{_body(line)}"] = place(was_at, index, offset, line)
    for index, record in added:
        line = _lines(record)[0]
        kinds[f"{_UNEXPLAINED}record added: {_body(line)!r}"] = place(now_at, index, 0, line)
    in_order = sorted(pairs, key=lambda pair: pair[1])
    places = [at for _, _, _, at in in_order]
    if places != sorted(places):
        written = sorted(range(len(in_order)), key=lambda k: places[k])
        first = next(k for position, k in enumerate(written) if k != position)
        _, _, record, at = in_order[first]
        kind = (
            "records regrouped by kind"
            if written == _kind_order([was for was, _, _, _ in in_order])
            else f"{_UNEXPLAINED}records reordered"
        )
        kinds[kind] = place(now_at, at, 0, _lines(record)[0])
    for was, _, now, at in pairs:
        for kind, line in _line_kinds(was.source or (), now.source or ()).items():
            lines = list(_lines(now))
            kinds.setdefault(
                kind, place(now_at, at, lines.index(line) if line in lines else 0, line)
            )
    if before.newline != after.newline:
        # The whole sheet's line ending, said once.
        kinds.pop(f"{_UNEXPLAINED}line ending changed", None)
    return kinds


def kinds_of_change(
    before_bytes: bytes,
    after_bytes: bytes,
    ops: Sequence[Any],
    results: Iterable[Mapping[str, Any]],
) -> list[str]:
    """The kinds of :func:`changes`, sorted."""
    return sorted(changes(before_bytes, after_bytes, ops, results))


def lost_lines(kinds: Iterable[str]) -> list[str]:
    """The lines ``kinds`` (from :func:`kinds_of_change`) names as content lost."""
    return sorted(kind.removeprefix(_LOST) for kind in kinds if kind.startswith(_LOST))
