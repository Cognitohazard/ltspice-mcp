"""A schematic sheet as a read-only value: its records and the parts they place.

``read_sheet`` reads an ``.asc`` file's bytes with ``asc_document`` and finds
each part's symbol with a ``SymbolResolver``. A ``Sheet`` holds the parsed
document and, for each part, where its pins and boxes are. The scene draws it,
and the readers that do not edit a sheet (``inspect``) read it instead of
spicelib's editor.

Nothing here writes a file or needs the event loop.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from ltspice_mcp.errors import NetlistError
from ltspice_mcp.lib.asc_document import (
    AscDocument,
    Opaque,
    Record,
    Symbol,
    parse_asc_text,
    shown_value,  # noqa: TID251 - the one reader of an attribute's shown text
    window_read_past,
)
from ltspice_mcp.lib.connectivity import NamedNets, fold_case, nets_by_ltspice
from ltspice_mcp.lib.continuation import Unfilled, inspect_call
from ltspice_mcp.lib.encoding import decode_circuit_bytes, unmatched_name_note
from ltspice_mcp.lib.geometry import BBox
from ltspice_mcp.lib.nets import LabelAt, Nets, PinAt
from ltspice_mcp.lib.symbol_geometry import (
    compute_placed_geometry,
    place_box,
    usable_symbol_info,
)
from ltspice_mcp.lib.symbol_library import FoundSymbol, SymbolResolver

Point = tuple[int, int]

# The one record a sheet holds that nothing draws or connects through: a data
# label's expression (recorded as export/data_flags: the export is the circuit
# without it). Any other line the records do not read is reported, a bus tap
# among them: LTspice draws one, though it connects nothing in the netlist
# (export/bus_tap).
NOTHING_TO_READ = frozenset({"DATAFLAG"})

#: The call that lists the symbol names a sheet resolves, the sheet named by a
#: placeholder.
SYMBOLS_CALL = inspect_call("symbols", path=Unfilled("the sheet's path"))

#: What to do about a part whose symbol cannot be used, whether no file of its
#: name is found or the file found does not read. Its call names the sheet by a
#: placeholder, so the text is one for every sheet.
UNRESOLVED_REMEDY = (
    "Put a readable .asy file of the symbol beside the sheet, or add the folder that "
    "holds one to [schematic] symbol_paths (LTSPICE_MCP_SYMBOL_PATHS), which the server "
    f"reads when it starts; {SYMBOLS_CALL} lists the symbol names this sheet resolves."
)

#: How many parts, and how many folders, a sentence names before it counts the
#: rest; a finding's own fields hold every one.
PARTS_NAMED = 5
FOLDERS_NAMED = 10

#: Each tier of folders a symbol is looked for in (``SymbolResolver.precedence``),
#: with how a sentence says it, and what it says when the tier has no folder.
_TIERS = (
    ("schematic-local", "beside the sheet", None),
    ("configured", "under [schematic] symbol_paths", "no folder of it exists"),
    ("stock", "under LTspice's symbol library", "none found"),
)


def and_list(words: Sequence[str]) -> str:
    """``words`` joined as a sentence lists them: ``a``, ``a and b``, ``a, b and c``."""
    if len(words) < 2:
        return "".join(words)
    return f"{', '.join(words[:-1])} and {words[-1]}"


def parts_named(names: Sequence[str]) -> str:
    """The parts ``names``, as a sentence lists them: the first
    :data:`PARTS_NAMED`, then how many more; never "1 more part", since
    naming it takes no more words."""
    named = _named(len(names), PARTS_NAMED)
    shown = list(names[:named])
    if len(names) > named:
        shown.append(f"{len(names) - named} more parts")
    return and_list(shown)


def _named(count: int, limit: int) -> int:
    """How many of ``count`` things a sentence names when it names at most
    ``limit``: all of them when only one would be left over."""
    return count if count <= limit + 1 else limit


def searched_phrase(searched: Sequence[tuple[Path, str]]) -> str:
    """Where a symbol was looked for, in words, from the folders searched in
    order with their tiers (``SymbolResolver.precedence``): beside the sheet,
    under the configured folders, under LTspice's library, each with its
    folders, the first :data:`FOLDERS_NAMED` of them named. "Under" says a
    library's subfolders are searched too (``symbol_library.find_in_library``).
    A configured folder that does not exist is dropped when the session starts
    (``simulator.symbol_library_for``), so a tier with none says so. The one
    writer of this phrase, for a sheet's unusable symbols and for an op that
    names a symbol."""
    left = _named(len(searched), FOLDERS_NAMED)
    clauses: list[str] = []
    for tier, where, none in _TIERS:
        folders = [str(folder) for folder, its in searched if its == tier]
        if not folders:
            if none is not None:
                clauses.append(f"{where} ({none})")
            continue
        named = folders[:left]
        left -= len(named)
        if named:
            clauses.append(f"{where} in {and_list(named)}")
    more = len(searched) - _named(len(searched), FOLDERS_NAMED)
    return and_list(clauses) + (f" and {more} more folders" if more > 0 else "")


@dataclass(frozen=True)
class UnresolvedSymbol:
    """A symbol the server cannot use, with every part that places it.

    ``problem`` says why a file that was found cannot be used, in words that
    follow the name (``FoundSymbol.problem``), and is empty when no file was
    found; ``path`` is that file. ``ambiguous`` marks a name that could mean
    more than one file (``AmbiguousName``). ``parts`` are each part's name and
    place, in file order, and ``searched`` the folders the session searched,
    in order, each with its tier.
    """

    symbol: str
    problem: str = ""
    path: Path | None = None
    ambiguous: bool = False
    parts: tuple[tuple[str, Point], ...] = ()
    searched: tuple[tuple[Path, str], ...] = ()

    @classmethod
    def of(
        cls,
        symbol: str,
        found: FoundSymbol | None,
        searched: Sequence[tuple[Path, str]],
        parts: Sequence[tuple[str, Point]] = (),
    ) -> UnresolvedSymbol:
        """``symbol`` as a resolver found it (``found``, None when no file of its
        name was found), placed by ``parts``."""
        return cls(
            symbol,
            problem="" if found is None else found.problem,
            path=None if found is None or found.files else found.path,
            ambiguous=found is not None and bool(found.files),
            parts=tuple(parts),
            searched=tuple(searched),
        )

    @property
    def not_found(self) -> bool:
        """Whether no file of the name was found."""
        return not self.problem

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(name for name, _at in self.parts)

    @property
    def searched_phrase(self) -> str:
        return searched_phrase(self.searched)

    def statement(self, *, folders_said: bool = False) -> str:
        """What is wrong with the symbol and where its parts are, in one
        sentence: "was not found" with the folders searched, or the problem of
        the file found. ``folders_said`` says the folders were named just
        before, for the same search."""
        placed = parts_named([f"{name} at ({x},{y})" for name, (x, y) in self.parts])
        head = f"Symbol '{self.symbol}'" + (f" of {placed}" if placed else "")
        if self.not_found:
            if folders_said:
                return f"{head} was not found in the same folders."
            return f"{head} was not found: searched {self.searched_phrase}."
        if self.path is None:
            return f"{head} {self.problem}."
        return f"{head}, read from {self.path}, {self.problem}."

    @property
    def detail(self) -> str:
        """The one sentence every reply says of the symbol: :meth:`statement`,
        then that what the parts' pins join is not checked."""
        names = self.references
        if len(names) == 1:
            who = f"{names[0]} has"
        elif _named(len(names), PARTS_NAMED) == len(names):
            who = f"{and_list(names)} have"
        else:
            who = f"These {len(names)} parts have"
        return f"{self.statement()} {who} no known pins, so what they join is not checked."


@dataclass(frozen=True)
class PlacedPin:
    """A pin of a placed part, in sheet coordinates."""

    name: str
    #: The pin's SpiceOrder; 0 when the symbol gives it none.
    order: int
    x: int
    y: int
    #: The side of the part the pin points away from, as ``compute_placed_geometry`` names it.
    direction: str

    def as_dict(self) -> dict[str, object]:
        """The pin as ``compute_placed_geometry`` and the tools' replies give one."""
        return {
            "name": self.name,
            "order": self.order,
            "x": self.x,
            "y": self.y,
            "dir": self.direction,
        }


#: An instance's own ``Prefix`` overrides its symbol's: both builds write the
#: part's card with that element letter, in either case of the letter, on a
#: library, stock or block symbol (recorded: ``export/instance_prefix``).
#: spicelib reads the attribute back in upper case.
INSTANCE_PREFIX = "Prefix"


def element_letter(own_prefix: str | None, symbol_prefix: str | None, reference: str) -> str:
    """The element letter a placed part netlists as: from its own ``Prefix``
    when it has one, else from its symbol's (``QN`` is ``Q``), else its
    reference's first letter. LTspice puts that letter in front of a name that
    does not already start with it, so a part named ``Vin`` on a resistor
    symbol is a resistor."""
    return (own_prefix or symbol_prefix or reference)[:1].upper()


#: The attributes whose text LTspice writes onto a part's netlist line, in the
#: order it writes them, after the nodes and any SpiceModel (recorded:
#: ``export-attributes``). A ``KEY=VALUE`` in any of them is a parameter of
#: the part.
PARAMETER_ATTRIBUTES = ("Value", "Value2", "SpiceLine", "SpiceLine2")


@dataclass(frozen=True)
class SheetPart:
    """A placed part.

    ``symbol`` is the symbol file the part's name resolved to, or ``None`` when
    none was found. A found symbol with a ``problem`` is unusable, as it is to
    the schematic editor; the part then has no pins and no boxes.
    """

    record: Symbol
    symbol: FoundSymbol | None
    pins: tuple[PlacedPin, ...] = ()
    #: The part's extent including its pins, and the extent of its drawing alone.
    box: BBox | None = None
    body: BBox | None = None

    @property
    def reference(self) -> str:
        """The instance name, or ``""`` when the part has none."""
        return self.record.reference

    @property
    def symbol_name(self) -> str:
        """The symbol name as the sheet spells it."""
        return self.record.symbol

    @property
    def at(self) -> Point:
        return (self.record.x, self.record.y)

    @property
    def rotation(self) -> str:
        return self.record.rotation

    @property
    def problem(self) -> str:
        """Why the part has no usable symbol, as words that follow the symbol's
        name ("not found"); empty when it has one."""
        return "not found" if self.symbol is None else self.symbol.problem

    @property
    def usable(self) -> bool:
        """True when the symbol was found and can be used."""
        return not self.problem

    def attribute(self, name: str) -> str | None:
        """The value of attribute ``name``; the last one when the part repeats it."""
        return self.record.attr(name)

    def shown_attribute(self, name: str) -> str:
        """The text LTspice draws for attribute ``name`` through its window:
        the part's own value, else its symbol's, and none for a value written
        as ``""``, which hides the symbol's too (``draw/attribute_defaults``)."""
        own = self.attribute(name)
        if own is None and self.symbol is not None and self.usable:
            own = self.symbol.file.attr(name)
        return shown_value(own)

    @property
    def _prefix(self) -> str | None:
        """The ``Prefix`` that decides the part's element letter: its own,
        else that of its symbol when the symbol is usable, else ``None``."""
        own = self.attribute(INSTANCE_PREFIX)
        if own:
            return own
        return self.symbol.file.prefix if self.symbol is not None and self.usable else None

    @property
    def element(self) -> str:
        """The element letter the part netlists as (:func:`element_letter`)."""
        return element_letter(self._prefix, None, self.reference)

    @property
    def element_known(self) -> bool:
        """Whether :attr:`element` is decided by a ``Prefix``, the part's own or
        its usable symbol's; when neither gives one it is only a guess from the
        reference."""
        return bool(self._prefix)

    @property
    def spice_model(self) -> str:
        """The model the part's ``SpiceModel`` attribute selects, or ``""``."""
        return self.attribute("SpiceModel") or ""

    @property
    def parameters(self) -> tuple[tuple[str, str], ...]:
        """Each of :data:`PARAMETER_ATTRIBUTES` the part gives, as ``(name, text)``."""
        return tuple(
            (name, text) for name in PARAMETER_ATTRIBUTES if (text := self.attribute(name))
        )


def _numbered(document: AscDocument) -> Iterator[tuple[int, Record]]:
    """Each record with the 1-based line it starts on."""
    line = 1
    for record in document.records:
        yield line, record
        line += len(record.source or ())


def references_named(reference: str, references: Iterable[str]) -> list[str]:
    """The references among ``references`` that ``reference`` names: each spelled
    as it is, else each that differs from it only in case.

    LTspice compares references without case (recorded as
    ``connectivity/shared_reference_case``), so ``r1`` names a part ``R1``.
    Where a sheet holds both spellings, which neither build netlists, each is
    named by its own.
    """
    given = list(references)
    exact = [name for name in given if name == reference]
    if exact:
        return exact
    key = fold_case(reference)
    return [name for name in given if fold_case(name) == key]


def missing_part(
    reference: str, references: Iterable[str], sheet_path: str | Path | None
) -> NetlistError:
    """The refusal for a reference that names no part, naming the parts there
    are, and what a reading of the sheet at ``sheet_path`` as 8-bit text adds
    (``encoding.unmatched_name_note``); None for a sheet read from no file."""
    available = sorted({name for name in references if name})
    message = f"Component '{reference}' not found. Available: {', '.join(available)}"
    note = unmatched_name_note(reference, [] if sheet_path is None else [sheet_path])
    return NetlistError(message if note is None else f"{message}. {note}")


def placed_pin(
    pins: Sequence[PlacedPin], reference: str, symbol: str, pin_name: str, problem: str = ""
) -> PlacedPin:
    """Pin ``pin_name`` of part ``reference``.

    The name is matched against the pin names first, case-insensitively. Only
    when no pin carries it, and it is all digits, is it read as the pin's
    1-based SpiceOrder, the terminal number a netlist uses: some symbols name
    their pins '1', '2' in an order that need not be their SpiceOrder.
    ``problem`` says why the part has no usable symbol, when it has none.
    Raises ``NetlistError`` for that, and for a pin that is not there, naming
    the pins there are.
    """
    if problem:
        raise NetlistError(f"Cannot resolve pins for '{reference}': symbol '{symbol}' {problem}.")
    for pin in pins:
        if pin.name.upper() == pin_name.upper():
            return pin
    # A pin with no SpiceOrder line reads as order 0, which is no ordinal.
    ordinal = int(pin_name) if pin_name.isascii() and pin_name.isdigit() else 0
    if ordinal:
        for pin in pins:
            if pin.order == ordinal:
                return pin
    available = [f"{p.name} ({p.order})" if p.order else p.name for p in pins]
    raise NetlistError(
        f"Pin '{pin_name}' not found on {reference} ({symbol}). Available: "
        f"{', '.join(available)} (pin name, with its SpiceOrder in parentheses)."
    )


@dataclass(frozen=True)
class Sheet:
    """An ``.asc`` sheet: its parsed document and the parts it places, in file order."""

    document: AscDocument
    parts: tuple[SheetPart, ...]
    #: The folders the sheet's symbols were looked for in, in order, each with
    #: its tier (``SymbolResolver.precedence``).
    searched: tuple[tuple[Path, str], ...] = ()

    def unresolved(self) -> tuple[UnresolvedSymbol, ...]:
        """Each symbol of the sheet that cannot be used (not found, found and
        unreadable, or a name that could mean more than one file), once per
        name as the sheet spells it, in the order of its first part, with every
        part that places it and where the session looked for it. The one
        answer to which parts have no usable symbol; every reply that speaks
        of one says its ``detail``."""
        placed: dict[str, list[SheetPart]] = {}
        for part in self.parts:
            if not part.usable:
                placed.setdefault(part.symbol_name, []).append(part)
        return tuple(
            UnresolvedSymbol.of(
                symbol,
                parts[0].symbol,
                self.searched,
                [(part.reference or symbol or "<unnamed>", part.at) for part in parts],
            )
            for symbol, parts in placed.items()
        )

    @cached_property
    def wires(self) -> tuple[tuple[int, int, int, int], ...]:
        return tuple((w.x1, w.y1, w.x2, w.y2) for w in self.document.wires)

    @cached_property
    def labels(self) -> tuple[tuple[int, int, str], ...]:
        """Each net label and ground flag as ``(x, y, name)``."""
        return tuple((f.x, f.y, f.name) for f in self.document.flags)

    def unread_lines(self) -> dict[str, list[int]]:
        """Each keyword of a line the records do not read, with the 1-based lines it is on.

        A line no record type reads, and a line under a part that does not read
        as a window or an attribute. ``NOTHING_TO_READ`` and blank lines are left
        out, and so is a WINDOW line LTspice reads past (``window_read_past``),
        which holds nothing the sheet's reading leaves out. What reads the sheet
        does not see what any other such line holds, so it reports it.
        """
        unread: dict[str, list[int]] = {}
        for line, record in _numbered(self.document):
            if isinstance(record, Opaque):
                if record.keyword and record.keyword not in NOTHING_TO_READ:
                    unread.setdefault(record.keyword, []).append(line)
            elif isinstance(record, Symbol) and record.unread:
                pending = list(record.unread)
                for offset, text in enumerate((record.source or ())[1:], 1):
                    if pending and text.rstrip("\r\n") == pending[0]:
                        body = pending.pop(0)
                        if not window_read_past(body):
                            unread.setdefault(body.split(None, 1)[0], []).append(line + offset)
        return unread

    def unread_notes(self, reader: str, one: str, many: str) -> list[str]:
        """A note for each keyword of a line the records do not read, as ``reader`` says it.

        ``one`` and ``many`` say what not reading it leaves out, for one line and
        for several.
        """
        notes: list[str] = []
        for keyword, lines in self.unread_lines().items():
            if len(lines) == 1:
                notes.append(
                    f"line {lines[0]}: a {keyword} record, which {reader} does not read; {one}"
                )
            else:
                notes.append(
                    f"{len(lines)} {keyword} records, the first at line {lines[0]}, which "
                    f"{reader} does not read; {many}"
                )
        return notes

    def parts_named(self, reference: str) -> tuple[SheetPart, ...]:
        """Every part ``reference`` names (``references_named``); more than one
        when the sheet repeats it."""
        named = references_named(reference, (part.reference for part in self.parts))
        return tuple(part for part in self.parts if part.reference in named)

    def net_pin(self, spec: str) -> PinAt:
        """The pin ``spec`` (``'R1.A'``, or ``'X1.2'`` by SpiceOrder), as
        :attr:`nets` reads it, by ``placed_pin``.

        Raises ``NetlistError`` as ``placed_pin`` does, for a part that is not
        there, and for a reference two parts share, naming where each is.
        """
        if "." not in spec:
            raise NetlistError(
                f"Invalid pin reference '{spec}'. Use 'Reference.Pin', the pin by "
                "name or 1-based SpiceOrder (e.g., 'M1.D', 'X1.2'), or 'net:name' "
                "(e.g., 'net:VDD')."
            )
        reference, pin_name = spec.rsplit(".", 1)
        chosen = references_named(reference, (part.reference for part in self.parts))
        named = [
            (index, part) for index, part in enumerate(self.parts) if part.reference in chosen
        ]
        if not named:
            # Each caller refuses a missing part with its sheet's path first.
            raise missing_part(reference, (part.reference for part in self.parts), None)
        if len(named) > 1:
            places = ", ".join(f"({part.at[0]},{part.at[1]})" for _index, part in named)
            raise NetlistError(
                f"'{reference}' names {len(named)} parts, placed at {places}, so a pin of "
                f"'{reference}' could be on either. Give the pin's coordinate instead."
            )
        ((index, part),) = named
        pin = placed_pin(part.pins, part.reference, part.symbol_name, pin_name, part.problem)
        order = next(order for order, one in enumerate(part.pins) if one is pin)
        return next(one for one in self.net_pins if (one.part, one.order) == (index, order))

    @cached_property
    def net_pins(self) -> tuple[PinAt, ...]:
        """Every part's pins as :attr:`nets` reads them, in SpiceOrder, each
        part told by its place in ``parts``."""
        return tuple(
            PinAt((pin.x, pin.y), index, order, part.reference, pin.name, part.element)
            for index, part in enumerate(self.parts)
            for order, pin in enumerate(part.pins)
        )

    @cached_property
    def net_labels(self) -> tuple[LabelAt, ...]:
        """Every label and ground flag as :attr:`nets` reads them, each told by
        its place in ``labels``."""
        return tuple(
            LabelAt((x, y), index, name) for index, (x, y, name) in enumerate(self.labels)
        )

    @cached_property
    def nets(self) -> Nets:
        """The sheet's nets as LTspice netlists them (``connectivity.nets_by_ltspice``)."""
        wires = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in self.wires]
        return nets_by_ltspice(self.net_pins, self.net_labels, wires)

    @cached_property
    def named_nets(self) -> NamedNets:
        """:attr:`nets` folded, with the names each carries (``connectivity.NamedNets``)."""
        return NamedNets(self.nets)

    @cached_property
    def drawn_points(self) -> frozenset[Point]:
        """Every point a pin, a label or a wire's end is drawn at."""
        return frozenset(
            [pin.point for pin in self.net_pins]
            + [label.point for label in self.net_labels]
            + [end for x1, y1, x2, y2 in self.wires for end in ((x1, y1), (x2, y2))]
        )

    @cached_property
    def net_points(self) -> dict[int, tuple[Point, ...]]:
        """Each net's :attr:`drawn_points`, labels of one name as one net, by
        its ``Nets.folded`` representative: a point is on every net that
        ``Nets.nets_at`` finds there, so the inside of a dropped wire is on none."""
        nets = self.nets
        on: dict[int, set[Point]] = {}
        for point in self.drawn_points:
            for net in {nets.folded(one) for one in nets.nets_at(point)}:
                on.setdefault(net, set()).add(point)
        return {net: tuple(sorted(points)) for net, points in on.items()}


def _placed(record: Symbol, found: FoundSymbol | None) -> SheetPart:
    info = usable_symbol_info(found)
    if found is None or info is None:
        return SheetPart(record, found)
    geometry = compute_placed_geometry(info, record.x, record.y, record.rotation)
    pins = tuple(
        PlacedPin(pin["name"], pin["order"], pin["x"], pin["y"], pin["dir"])
        for pin in geometry["pins"]
    )
    box = geometry["bounding_box"]
    body = found.file.body
    return SheetPart(
        record,
        found,
        pins=pins,
        box=BBox.from_origin_size(box["x"], box["y"], box["width"], box["height"]),
        body=place_box(body, record.x, record.y, record.rotation) if body is not None else None,
    )


def sheet_of(document: AscDocument, resolver: SymbolResolver) -> Sheet:
    """The sheet ``document`` describes, with each part's symbol found by ``resolver``."""
    found: dict[str, FoundSymbol | None] = {}
    parts: list[SheetPart] = []
    for record in document.symbols:
        if record.symbol not in found:
            found[record.symbol] = resolver.load(record.symbol)
        parts.append(_placed(record, found[record.symbol]))
    return Sheet(document, tuple(parts), resolver.precedence)


def read_sheet_text(text: str, resolver: SymbolResolver) -> Sheet:
    """The sheet whose ``.asc`` text, already decoded, is ``text``."""
    return sheet_of(parse_asc_text(text), resolver)


def read_sheet(data: bytes, resolver: SymbolResolver, *, path: Path | None = None) -> Sheet:
    """The sheet whose ``.asc`` bytes are ``data`` (read from ``path``), decoded as a
    sheet's text always is, with an 8-bit reading noted for the reply
    (``encoding.decode_circuit_bytes``)."""
    return read_sheet_text(decode_circuit_bytes(data, "sheet", path)[0], resolver)


def read_sheet_file(path: Path, resolver: SymbolResolver) -> tuple[Sheet, str]:
    """The sheet at ``path``, with the SHA-256 of the bytes it was read from.

    Its symbols are found with ``resolver``, the session's for that sheet
    (``SymbolLibrary.for_sheet``). One read, so the digest is of exactly what
    the sheet holds. Blocking: call it off the event loop.
    """
    data = path.read_bytes()
    return read_sheet(data, resolver, path=path), hashlib.sha256(data).hexdigest()
