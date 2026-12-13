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

``kinds_of_change`` is the whole answer; ``tests/sheet_edit_record.py`` runs it
over every committed call of the suite and holds each call to
``fixtures/sheet_edit_lines.json``, and ``tests/test_sheet_edit_lines.py`` runs it
over the recorded sheets written back.
"""

from __future__ import annotations

import codecs
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ltspice_mcp.lib import asc_document
from ltspice_mcp.lib.asc_document import AscDocument, Flag, Record, Symbol, Text, Wire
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


def reported(
    ops: Sequence[Any],
    results: Iterable[Mapping[str, Any]],
    before: AscDocument,
    after: AscDocument,
) -> tuple[set[int], set[int]]:
    """The indexes of the records of ``before`` and of ``after`` a committed call
    reports as added, removed or changed. Every line of such a record is the
    call's own: added, removed, changed or moved anywhere.

    A reply reports what it applied as the ops it counts in ``applied`` (every
    op of a committed batch) and what they found as its ``results``; a record is
    the call's when:

    - it is a part whose reference an op names (``reference``, or a ``move``'s
      ``references``), in any case as LTspice reads one, on either side, and the
      part a rename gives a new reference (``changed.InstName.now``);
    - it is a part a ``move`` with a ``region`` shifted: the part of the same
      reference stands ``dx``, ``dy`` from where it stood;
    - it is a wire, flag or text that is not on the other side as a value, and
      an op of the batch makes or takes one of its kind: a wire that
      ``wire_pins`` or ``replace_component`` drew; a wire ``remove_wire`` took,
      by its segment when the op names one, and a wire or label in
      ``remove_component``'s ``removed_wires`` and ``removed_labels``; a flag
      ``add_net_label`` placed or ``remove_net_label`` took; a text that reads
      as an ``add_directive``'s instruction; the text at the place
      ``replace_directive`` reports, and a text ``remove_directive`` reports in
      ``removed_texts`` (texts compared as they read, as the ops give them); and any wire, flag or text that ``move`` or
      ``move_component`` (which may drag wires and labels) shifted.

    A record the other side holds as the same value is never the call's by its
    kind alone, so a wire, flag or text an op only rewrote, reordered or
    respelled is not excused by an op of its kind.
    """
    results = list(results)
    names = {op.op for op in ops}
    refs = {op.reference.casefold() for op in ops if getattr(op, "reference", None)}
    # A rename names the part by its new reference too.
    refs |= {
        str(change["now"]).casefold()
        for r in results
        for name, change in r.get("changed", {}).items()
        if name == "InstName" and change.get("now")
    }
    for op in ops:
        if op.op == "move":
            refs |= {ref.casefold() for ref in op.references}
    gone = _counted(before.records, after.records)
    new = _counted(after.records, before.records)
    shifts = {(op.dx, op.dy) for op in ops if op.op == "move" and op.region is not None}
    placed = {s.reference: (s.x, s.y) for s in after.symbols}
    was = {s.reference: (s.x, s.y) for s in before.symbols}

    removed_wires = {_segment(w) for r in results for w in r.get("removed_wires", ())}
    removed_wires |= {
        frozenset({(op.x1, op.y1), (op.x2, op.y2)})
        for op in ops
        if op.op == "remove_wire" and op.x1 is not None
    }
    any_wire_taken = any(op.op == "remove_wire" and op.x1 is None for op in ops)
    removed_labels = {
        (label["x"], label["y"], label["text"])
        for r in results
        for label in r.get("removed_labels", ())
    }
    removed_texts = {
        (text["x"], text["y"], text["text"].strip())
        for r in results
        for text in r.get("removed_texts", ())
    }
    replaced_at = {(r["text"]["x"], r["text"]["y"]) for r in results if "text" in r}
    directives = {op.instruction.strip() for op in ops if op.op == "add_directive"}
    shifted = bool(names & {"move", "move_component"})

    def shifted_part(symbol: Symbol) -> bool:
        a, b = was.get(symbol.reference), placed.get(symbol.reference)
        return a is not None and b is not None and (b[0] - a[0], b[1] - a[1]) in shifts

    def taken(record: Record) -> bool:
        if isinstance(record, Symbol):
            return shifted_part(record)
        if isinstance(record, Wire):
            return (
                shifted
                or any_wire_taken
                or _ends(record) in removed_wires
                or ("replace_component" in names)
            )
        if isinstance(record, Flag):
            return (
                shifted
                or "remove_net_label" in names
                or (record.x, record.y, record.name) in removed_labels
            )
        if isinstance(record, Text):
            return (
                shifted
                or (record.x, record.y, _reads(record)) in removed_texts
                or (record.x, record.y) in replaced_at
            )
        return False

    def made(record: Record) -> bool:
        if isinstance(record, Symbol):
            return shifted_part(record)
        if isinstance(record, Wire):
            return shifted or bool(names & {"wire_pins", "replace_component"})
        if isinstance(record, Flag):
            return shifted or "add_net_label" in names
        if isinstance(record, Text):
            return shifted or _reads(record) in directives or (record.x, record.y) in replaced_at
        return False

    def own(index: int, record: Record, unmatched: set[int], by_kind: Any) -> bool:
        if isinstance(record, Symbol) and record.reference.casefold() in refs:
            return True
        return index in unmatched and by_kind(record)

    return (
        {i for i, r in enumerate(before.records) if own(i, r, gone, taken)},
        {i for i, r in enumerate(after.records) if own(i, r, new, made)},
    )


def _loose(record: Record) -> str:
    """A record as its words, in any case and spacing: what pairs a respelled
    record with the one it was."""
    lines = record.source or tuple(record.format())
    return "\n".join(sorted(" ".join(line.split()).casefold() for line in lines))


def _pair(
    before: list[tuple[int, Record]], after: list[tuple[int, Record]]
) -> tuple[list[tuple[Record, int, Record, int]], list[Record], list[Record]]:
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
    return pairs, [r for _, r in rest], [r for _, r in left]


def _body(line: str) -> str:
    return line.rstrip("\r\n")


def _line_kinds(was: Sequence[str], now: Sequence[str]) -> set[str]:
    """How the lines of one record changed when the record itself did not."""
    if list(was) == list(now):
        return set()
    if sorted(was) == sorted(now):
        return {"attribute lines reordered"}
    kinds: set[str] = set()
    lost = list(was)
    added = []
    for line in now:
        if line in lost:
            lost.remove(line)
        else:
            added.append(line)
    if [line for line in was if line not in lost] != [line for line in now if line not in added]:
        kinds.add("attribute lines reordered")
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
            kinds.add(f"{_UNEXPLAINED}line rewritten: {_body(old)!r}")
            continue
        added.remove(new)
        if _body(old) == _body(new):
            kinds.add(f"{_UNEXPLAINED}line ending changed")
        elif " ".join(old.split()) == " ".join(new.split()):
            kinds.add("spacing inside a line normalised")
        elif old.split()[:2] == ["SYMATTR", "Prefix"] and old.upper() == new.upper():
            kinds.add("Prefix letter case rewritten")
        else:
            kinds.add(f"{_UNEXPLAINED}case rewritten: {_body(old)!r}")
    for line in added:
        kinds.add(f"{_UNEXPLAINED}line added: {_body(line)!r}")
    return kinds


def kinds_of_change(
    before_bytes: bytes,
    after_bytes: bytes,
    ops: Sequence[Any],
    results: Iterable[Mapping[str, Any]],
) -> list[str]:
    """Each kind of change from ``before_bytes`` to ``after_bytes`` outside the
    records the call reports (:func:`reported`); empty when every line of the
    other records kept its text, line ending and place among them, and the codec
    and byte order mark are the sheet's own.

    A record's place is judged among the records the call did not report,
    whose order must hold; a reported record's lines may go anywhere.
    """
    before = asc_document.parse_asc(before_bytes)
    after = asc_document.parse_asc(after_bytes)
    kinds: set[str] = set()
    if before.bom != after.bom:
        kinds.add(
            "byte order mark dropped"
            if before.bom and not after.bom
            else f"{_UNEXPLAINED}byte order mark {before.bom.hex()} became {after.bom.hex()}"
        )
    codec_was, codec_now = _codec(before.encoding), _codec(after.encoding)
    # A UTF-16 mark read as utf-16 and the same text without it read as utf-16-le
    # are one change, the mark's.
    if (
        codec_was != codec_now
        and not (before.bom and not after.bom and codec_was.startswith("utf-16"))
        and not _same_bytes(before_bytes, before, codec_now)
    ):
        kinds.add(f"{_UNEXPLAINED}codec {codec_was} became {codec_now}")
    if before.newline != after.newline:
        kinds.add(f"{_UNEXPLAINED}line ending {before.newline!r} became {after.newline!r}")
    ours_before, ours_after = reported(ops, results, before, after)
    pairs, lost, added = _pair(
        [(i, r) for i, r in enumerate(before.records) if i not in ours_before],
        [(i, r) for i, r in enumerate(after.records) if i not in ours_after],
    )
    for record in lost:
        kinds |= {f"{_LOST}{_body(line)}" for line in record.source or record.format()}
    for record in added:
        kinds.add(f"{_UNEXPLAINED}record added: {_body((record.source or record.format())[0])!r}")
    places = [at for _, _, _, at in sorted(pairs, key=lambda pair: pair[1])]
    if places != sorted(places):
        kinds.add("records regrouped by kind")
    for was, _, now, _ in pairs:
        kinds |= _line_kinds(was.source or (), now.source or ())
    return sorted(kinds)


def lost_lines(kinds: Iterable[str]) -> list[str]:
    """The lines ``kinds`` (from :func:`kinds_of_change`) names as content lost."""
    return sorted(kind.removeprefix(_LOST) for kind in kinds if kind.startswith(_LOST))
