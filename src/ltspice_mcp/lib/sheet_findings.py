"""What can be said of a sheet: the rules, and one type for what they find.

A check on a sheet is a rule. ``RULES`` is the registry: for each rule its id,
what kind of thing it says, what it is about, where the claim comes from, what
a finding of it is called on a whole sheet, and which of ``verify_circuit``'s
checks reports it. ``findings`` runs them and returns :class:`Finding` values,
the same ones whichever tool asked: ``edit_schematic`` reads them off the sheet
it is about to write and ``verify_circuit`` off the file it was given, and each
words them into the rows its own reply carries.

The rules are in three families, kept apart because they are different kinds
of statement:

- *electrical*: the sheet will netlist differently from how it is drawn. The
  provenance of such a rule is the LTspice recording that shows the behaviour
  (``docs/TESTING.md``, "Recorded LTspice behaviour").
- *structural*: something is left undone, such as a pin or a label on nothing.
- *drawing*: how the sheet reads, such as one part's box over another's.

None of them is a verdict on the sheet. A finding says what is there and where.

A finding's sentence stands alone, because an edit's reply shows the sentence
and nothing else; and everything the sentence says is also in the finding's
parts, points and facts, so those three with the rule are what makes two
findings the same finding (:attr:`Finding.identity`).

The checks read a :class:`SheetView`, a plain picture of a sheet. A part whose
symbol cannot be used is in it, and is reported as that, once per symbol; its
pins and its extent are not known. Each rule that says a point meets nothing
(:data:`AT_UNKNOWN_PINS`) then gives one finding of every place it found,
saying that any of them may be on one of those pins.

Nothing here reads a file or a symbol, and nothing depends on the event loop.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal

from ltspice_mcp.lib.connectivity import (
    LabelNotKept,
    NamedNets,
    build_on_wire_predicate,
    build_wire_counter,
    crossing_points,
    fold_case,
    is_ground,
    labels_not_kept,
    name_key,
    nets_by_ltspice,
    point_on_segment,
)
from ltspice_mcp.lib.geometry import BBox
from ltspice_mcp.lib.nets import LabelAt, Nets, OpenNode, PinAt
from ltspice_mcp.lib.sheet import UNRESOLVED_REMEDY, UnresolvedSymbol, and_list, parts_named
from ltspice_mcp.lib.spice_lex import copies_by_name, key_value_tokens

Point = tuple[int, int]
Segment = tuple[Point, Point]
Family = Literal["electrical", "structural", "drawing"]
Scope = Literal["point", "wire", "part", "net", "sheet"]
Check = Literal["symbols", "layout", "quality", "export"]


@dataclass(frozen=True)
class Rule:
    """One thing that can be said of a sheet.

    ``provenance`` is the recorded behaviour an electrical rule rests on (a key
    of the recording inventory), or ``"definition"`` for a rule that says what
    is drawn and claims nothing about LTspice. ``severity`` is what a finding
    of the rule is called on a whole sheet, and ``check`` the ``verify_circuit``
    check that reports it. ``edit_schematic`` reports every rule.
    """

    rule_id: str
    family: Family
    scope: Scope
    summary: str
    check: Check
    provenance: str = "definition"
    severity: Literal["observation", "warning", "error"] = "observation"
    #: What to do about any finding of the rule, where one action does, said
    #: once in a reply's hint (``pointers.remedies``); None where the next
    #: step depends on what the sheet is meant to be.
    remedy: str | None = None


_RULES = (
    Rule(
        "unresolved_symbol",
        "structural",
        "part",
        "A part whose symbol is not found, or has a pin line that does not read, "
        "so that it has no pins.",
        check="symbols",
        severity="error",
        remedy=UNRESOLVED_REMEDY,
    ),
    Rule(
        "shared_reference",
        "electrical",
        "part",
        "Two or more parts under one reference, compared without case, which "
        "makes a sheet neither LTspice build netlists.",
        check="quality",
        provenance="shared-reference",
        severity="error",
        remedy="Give all but one of the parts a reference of its own.",
    ),
    Rule(
        "dropped_wire",
        "electrical",
        "wire",
        "A wire straight between two pins of one part, which LTspice leaves out of the netlist.",
        check="export",
        provenance="same-instance-wire",
        severity="warning",
    ),
    Rule(
        "duplicate_parameter",
        "electrical",
        "part",
        "A part that gives one parameter more than once across Value, Value2, "
        "SpiceLine and SpiceLine2, which LTspice writes onto one netlist line.",
        check="quality",
        provenance="export-attributes",
    ),
    Rule(
        "subcircuit_value_slot",
        "electrical",
        "part",
        "A Value on a subcircuit call that LTspice writes last on its line, where the "
        "subcircuit is named: an opamp's complexity level (Level.2), or any Value on a "
        "part whose model its SpiceModel attribute selects.",
        check="quality",
        provenance="export-attributes",
        severity="warning",
    ),
    Rule(
        "net_with_two_names",
        "electrical",
        "net",
        "A net carrying labels of two or more names; LTspice gives its node one of them.",
        check="export",
        provenance="net-naming",
    ),
    Rule(
        "labels_on_one_point",
        "electrical",
        "point",
        "Labels of two or more names on one point, of which LTspice 26.1.1 keeps only "
        "the last in the file when it opens the sheet.",
        check="layout",
        provenance="sheet-saved-without-what-is-lost",
        severity="warning",
        remedy="In one batch, remove the labels on the point (remove_net_label takes all "
        "of them) and add the one the net is to carry (add_net_label).",
    ),
    Rule(
        "joined_at_crossing",
        "electrical",
        "point",
        "A pin or label where wires cross, which joins nets that would be apart without it.",
        check="layout",
        provenance="wire-connectivity",
    ),
    Rule(
        "pin_inside_wire",
        "electrical",
        "point",
        "A pin inside a wire, where no wire ends, which joins the part to that wire's net.",
        check="layout",
        provenance="wire-connectivity",
    ),
    Rule(
        "unjoined_crossing",
        "electrical",
        "point",
        "Two wires crossing where neither ends and nothing sits, which LTspice leaves apart.",
        check="layout",
        provenance="wire-connectivity",
    ),
    Rule(
        "diagonal_wire",
        "electrical",
        "wire",
        "A wire neither horizontal nor vertical, which LTspice joins anywhere along it.",
        check="layout",
        provenance="wire-connectivity",
    ),
    Rule(
        "floating_pin",
        "electrical",
        "point",
        "A pin of a part other than an A-device that LTspice leaves connected to "
        "nothing: no other pin, label or wire it keeps on the pin's net.",
        check="layout",
        provenance="same-instance-wire",
    ),
    Rule(
        "a_device_open_pins",
        "electrical",
        "part",
        "An A-device with pins that have nothing on them, which LTspice writes as node 0.",
        check="layout",
        provenance="a-device-open-pin-forms",
    ),
    Rule(
        "dangling_wire_end",
        "structural",
        "point",
        "A wire end on no pin, label or other wire.",
        check="layout",
    ),
    Rule(
        "dangling_label",
        "structural",
        "point",
        "A net label on no wire and no pin.",
        check="layout",
    ),
    Rule(
        "duplicate_wire",
        "structural",
        "wire",
        "One wire drawn more than once between the same two points.",
        check="layout",
        remedy="Remove all but one of the copies; one copy draws the same connection.",
    ),
    Rule(
        "symbol_overlap",
        "drawing",
        "part",
        "Two parts whose boxes share an area.",
        check="layout",
    ),
    Rule(
        "wire_through_symbol",
        "drawing",
        "part",
        "A wire passing through what a part draws, other than out from a pin of "
        "the part that lies inside it.",
        check="layout",
    ),
    Rule(
        "attribute_text_overlap",
        "drawing",
        "part",
        "A part's attribute text drawn across a wire, another part's body, a ground, "
        "or other text.",
        check="layout",
    ),
    Rule(
        "sheet_text_overlap",
        "drawing",
        "point",
        "A comment, directive or net label drawn across another.",
        check="layout",
    ),
    Rule(
        "label_over_component",
        "drawing",
        "part",
        "A net label placed inside a part's box and on no pin.",
        check="quality",
    ),
    Rule(
        "text_in_symbol_body",
        "drawing",
        "part",
        "Text anchored inside what another part draws.",
        check="quality",
    ),
    Rule(
        "stacked_directive",
        "drawing",
        "point",
        "Two or more directives or comments at one anchor.",
        check="quality",
    ),
    Rule(
        "label_island",
        "drawing",
        "net",
        "A net joined only by labels of one name, with no wire on any of them.",
        check="quality",
    ),
)

#: Every rule made of a whole sheet, in the order ``findings`` lists them: what
#: changes the circuit or leaves it undone first, how the sheet reads after.
RULES: Mapping[str, Rule] = {rule.rule_id: rule for rule in _RULES}


@dataclass(frozen=True)
class Finding:
    """What one rule found at one place.

    ``refs`` are the parts involved and ``points`` the places to look, both in
    the order the rule gives them. ``facts`` are the rule's own named values
    (a pin, a label's text, a count). ``detail`` is one sentence saying all of
    it, for a reader who is shown nothing else.
    """

    rule: str
    detail: str
    refs: tuple[str, ...] = ()
    points: tuple[Point, ...] = ()
    facts: Mapping[str, Any] = field(default_factory=dict)
    #: What the finding is about in place of its facts, where they hold an
    #: attribute's words: so a part given a new value keeps the finding it
    #: had. Said by the other fields already, so two findings equal without it.
    about: tuple[Any, ...] | None = field(default=None, compare=False)

    @property
    def identity(self) -> tuple[Any, ...]:
        """What makes this the same finding as another, before and after an
        edit: its rule, its parts, its places and its facts. A rule whose
        findings move with the parts they name (``_finds(placeless=True)``)
        leaves the places out, as does a finding with an ``about``."""
        what = self.about if self.about is not None else tuple(sorted(self.facts.items()))
        placeless = self.about is not None or self.rule in _PLACELESS
        return (self.rule, self.refs, () if placeless else self.points, what)


@dataclass(frozen=True)
class Part:
    """A placed part as a check sees it.

    ``box`` is the part's extent with its pins, the box ``inspect`` and
    ``add_component`` report, and ``body`` the extent of what it draws alone;
    either is ``None`` when the part has none. ``at`` is where the part is
    placed. ``pins`` are ``(name, x, y)`` in SpiceOrder, the order a symbol
    gives them in, and ``texts`` the anchors of its drawn attributes as
    ``(x, y, first line)``, and ``text_extents`` where each is drawn, as
    ``(x, y, first line, extent, attribute)``, the attribute being the one the
    text shows (``schematic_scene.WINDOW_ATTRIBUTES``). ``strokes`` are the
    lines it draws, as segments, and ``areas`` the rectangles and circles it
    draws, as boxes. ``missing``
    says its symbol was not found: whatever box it carries is then a
    placeholder's, and no rule reads it.
    """

    ref: str
    symbol: str = ""
    box: BBox | None = None
    pins: tuple[tuple[str, int, int], ...] = ()
    texts: tuple[tuple[int, int, str], ...] = ()
    text_extents: tuple[tuple[int, int, str, BBox, str], ...] = ()
    strokes: tuple[tuple[Point, Point], ...] = ()
    areas: tuple[BBox, ...] = ()
    missing: bool = False
    body: BBox | None = None
    at: Point | None = None
    #: Why a symbol that was found cannot be used, as words that follow its
    #: name (``FoundSymbol.problem``); the part is then ``missing`` too.
    problem: str = ""
    #: The attributes whose text LTspice writes onto the part's netlist line,
    #: as ``(name, text)`` in that order (``sheet.PARAMETER_ATTRIBUTES``).
    parameters: tuple[tuple[str, str], ...] = ()
    #: The element letter the part netlists as (``sheet.SheetPart.element``),
    #: and the model its ``SpiceModel`` attribute selects, if any. A part
    #: always netlists as some element, so no default stands in for it.
    element: str = field(kw_only=True)
    spice_model: str = ""

    @property
    def name(self) -> str:
        """What to call the part in a finding: its reference, else its symbol."""
        return self.ref or self.symbol or "<unnamed>"

    @property
    def draws_known(self) -> bool:
        """Whether the lines, rectangles or circles it draws are known; a part
        drawn without them counts as drawing its whole body."""
        return bool(self.strokes or self.areas)

    @property
    def drawn(self) -> BBox | None:
        """The extent of what the part draws: its body where known, else its box."""
        return self.body if self.body is not None else self.box


@dataclass(frozen=True)
class UnplacedLabel:
    """A flag where no recording shows where LTspice draws it: a net label's
    text, or a ground's triangle (``ground``). ``occupied`` is the sides its
    point's wires take (``left``, ``right``, ``up``, ``down``), then
    ``diagonal`` when one of them runs diagonally."""

    x: int
    y: int
    text: str
    occupied: tuple[str, ...]
    ground: bool = False


@dataclass(frozen=True)
class SheetView:
    """A sheet as the checks read it, in file order.

    ``wires`` are ``(x1, y1, x2, y2)``, ``labels`` are ``(x, y, name)`` with
    ground among them, and ``texts`` are the sheet's directives and comments as
    ``(x, y, first line)``. ``text_extents`` are the labels', directives' and
    comments' text as drawn, as ``(x, y, first line, extent)``, and
    ``grounds`` the ground flags as drawn, as ``(x, y, corners)``, and
    ``ports`` the labels that are hierarchical ports, as ``(x, y, name)``.
    ``unplaced_labels`` are the flags no recording places, which are in
    neither ``text_extents`` nor ``grounds`` (:func:`not_compared`).
    ``unresolved`` are the symbols the sheet places that cannot be used
    (``Sheet.unresolved``), whose parts are ``missing``.
    """

    parts: tuple[Part, ...] = ()
    wires: tuple[tuple[int, int, int, int], ...] = ()
    labels: tuple[tuple[int, int, str], ...] = ()
    texts: tuple[tuple[int, int, str], ...] = ()
    text_extents: tuple[tuple[int, int, str, BBox], ...] = ()
    grounds: tuple[tuple[int, int, tuple[Point, ...]], ...] = ()
    ports: tuple[tuple[int, int, str], ...] = ()
    unplaced_labels: tuple[UnplacedLabel, ...] = ()
    unresolved: tuple[UnresolvedSymbol, ...] = ()


class _Index:
    """What several rules ask of one view, worked out once."""

    def __init__(self, view: SheetView) -> None:
        self.view = view
        every = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in view.wires]
        #: Every wire, those of no length among them.
        self.every_wire = every
        #: The wires that have a length. One of no length has no span to cross
        #: anything, no end to dangle, and connects nothing.
        self.wires = [(a, b) for a, b in every if a != b]
        self.on_a_wire = build_on_wire_predicate(self.wires)
        self.wires_through = build_wire_counter(self.wires)
        self.pins_at = {(x, y) for part in view.parts for _name, x, y in part.pins}
        #: Whether a label on a point is on a pin or a wire (``label_connects``).
        self.label_connects = label_connects(self.pins_at, every)
        self.labelled = {(x, y) for x, y, _text in view.labels}
        #: The parts whose symbols were found, by their place in the view: the
        #: only ones whose extent is known.
        found = [(index, part) for index, part in enumerate(view.parts) if not part.missing]
        #: Each of those with a box, and each with something drawn.
        self.boxed = [(index, part, part.box) for index, part in found if part.box is not None]
        self.drawn = [
            (index, part, drawn) for index, part in found if (drawn := part.drawn) is not None
        ]
        #: Every point a wire ends at.
        self.wire_ends = {end for wire in self.wires for end in wire}
        #: The labels', comments' and directives' text, each with what its
        #: glyphs surely cover.
        self.sheet_texts = [
            ((x, y), text, _core(extent)) for x, y, text, extent in view.text_extents
        ]

    @cached_property
    def pins(self) -> list[PinAt]:
        """Every part's pins in SpiceOrder, each part told by its place in the view."""
        return [
            PinAt((x, y), index, order, part.name, name, part.element)
            for index, part in enumerate(self.view.parts)
            for order, (name, x, y) in enumerate(part.pins)
        ]

    @cached_property
    def marks(self) -> list[LabelAt]:
        """Every label, ground flags among them, in the view's order."""
        return [
            LabelAt((x, y), index, text) for index, (x, y, text) in enumerate(self.view.labels)
        ]

    @cached_property
    def not_kept(self) -> list[LabelNotKept]:
        """The labels LTspice leaves out as it opens the sheet (``labels_not_kept``)."""
        return labels_not_kept(self.marks)

    @cached_property
    def nets(self) -> Nets:
        """The sheet's nets as LTspice netlists them (``connectivity.nets_by_ltspice``)."""
        return nets_by_ltspice(self.pins, self.marks, self.every_wire)

    def nets_without(self, points: Collection[Point]) -> NamedNets:
        """The sheet's nets, named, with the pins and labels on ``points`` left out."""
        return NamedNets(
            nets_by_ltspice(
                [pin for pin in self.pins if pin.point not in points],
                [label for label in self.marks if label.point not in points],
                self.every_wire,
            )
        )


def label_connects(pins: Iterable[Point], wires: Iterable[Segment]) -> Callable[[Point], bool]:
    """Whether a label on a point is on something: a pin there, or a wire through
    it, one of no length on the point included. The one test of a label on
    nothing, for the ``dangling_label`` rule and for the drawing's marker of an
    unconnected flag."""
    pin_points = set(pins)
    on_wire = build_on_wire_predicate(wires)
    return lambda point: point in pin_points or on_wire(point)


def _net_name(labels: list[tuple[Point, str]]) -> str:
    """Of labels whose names differ only in case, the spelling LTspice gives
    the node: the label lowest on the sheet, and of those the one furthest
    right (the net-naming recordings).

    A finding gives each name once, in this spelling, because it counts names
    (``net_with_two_names``) or reports one (``label_island``), and two
    spellings of one name are one name. A pin's net is named otherwise, by
    every spelling its labels carry (``NamedNets.texts``), since those say
    which labels are on it."""
    return max(labels, key=lambda label: (label[0][1], label[0][0], label[1]))[1]


_Finder = Callable[[_Index], list[Finding]]
_FINDERS: dict[str, _Finder] = {}


#: The rules whose findings move with the parts they name.
_PLACELESS: set[str] = set()


def _finds(rule_id: str, *, placeless: bool = False) -> Callable[[_Finder], _Finder]:
    """Register the function that finds ``rule_id``. A ``placeless`` rule's
    findings move with the parts they name, so a part moved keeps the finding
    it had (``Finding.identity``)."""

    def register(finder: _Finder) -> _Finder:
        _FINDERS[rule_id] = finder
        if placeless:
            _PLACELESS.add(rule_id)
        return finder

    return register


def _at(point: Point) -> str:
    return f"({point[0]},{point[1]})"


def _wire(a: Point, b: Point) -> str:
    return f"{_at(a)}->{_at(b)}"


@_finds("unresolved_symbol", placeless=True)
def _parts_without_a_symbol(ix: _Index) -> list[Finding]:
    # One finding per symbol, naming every part that places it, in its one
    # sentence (``UnresolvedSymbol.detail``).
    found: list[Finding] = []
    for symbol in ix.view.unresolved:
        facts: dict[str, Any] = {"symbol": symbol.symbol}
        if symbol.problem:
            facts["problem"] = symbol.problem
        else:
            facts["searched"] = tuple(str(folder) for folder, _tier in symbol.searched)
        found.append(
            Finding(
                "unresolved_symbol",
                symbol.detail,
                refs=symbol.references,
                points=tuple(at for _name, at in symbol.parts),
                facts=facts,
            )
        )
    return found


@_finds("shared_reference")
def _shared_references(ix: _Index) -> list[Finding]:
    # Neither build netlists a sheet that repeats a reference, in any case
    # (shared_reference, shared_reference_case): one stops with "Duplicated
    # Instance Name", the other writes no netlist.
    by_key: dict[str, list[Part]] = {}
    for part in ix.view.parts:
        if part.name:
            by_key.setdefault(fold_case(part.name), []).append(part)
    found: list[Finding] = []
    for parts in by_key.values():
        if len(parts) < 2:
            continue
        placed = ", ".join(
            part.name if part.at is None else f"{part.name} at {_at(part.at)}" for part in parts
        )
        found.append(
            Finding(
                "shared_reference",
                f"{len(parts)} parts share a reference ({placed}); LTspice compares "
                "references without case and does not netlist a sheet that repeats one",
                refs=tuple(dict.fromkeys(part.name for part in parts)),
                points=tuple(part.at for part in parts if part.at is not None),
            )
        )
    return found


@_finds("dropped_wire")
def _dropped_wires(ix: _Index) -> list[Finding]:
    # LTspice leaves out a run whose two ends both land on pins of one part,
    # with nothing on it between them (``Nets.dropped``): the pins stay on
    # separate nodes, so the sheet shows a tie the netlist does not have.
    return [
        Finding(
            "dropped_wire",
            f"Wire {_wire(*run.segment)} joins two pins of the same instance "
            f"{run.ends[0].reference} and is not exported",
            refs=(run.ends[0].reference,),
            points=run.segment,
        )
        for run in ix.nets.dropped
    ]


@_finds("duplicate_parameter", placeless=True)
def _duplicate_parameters(ix: _Index) -> list[Finding]:
    found: list[Finding] = []
    for part in ix.view.parts:
        copies = copies_by_name(
            (tok.key or "", f"{tok.key}={tok.value} in {attribute}")
            for attribute, text in part.parameters
            for tok in key_value_tokens(text)
        )
        for key, given in copies.items():
            if len(given) < 2:
                continue
            found.append(
                Finding(
                    "duplicate_parameter",
                    f"{part.name} gives {key} {len(given)} times: {'; '.join(given)}. "
                    "LTspice writes every copy onto the part's line, and which one it "
                    "reads is not known here",
                    refs=(part.name,),
                    points=(part.at,) if part.at is not None else (),
                    facts={"parameter": key, "copies": tuple(given)},
                )
            )
    return found


#: An opamp's complexity level as LTspice's symbol dialog names it.
_LEVEL_LABEL = re.compile(r"\s*level\.\d+\s*", re.IGNORECASE)


@_finds("subcircuit_value_slot")
def _subcircuit_value_slots(ix: _Index) -> list[Finding]:
    # A part that netlists as a subcircuit call (element letter X) writes its
    # Value last, after its nodes and any SpiceModel (export-attributes). A
    # library part that names its subcircuit in Value, with no SpiceModel, is
    # the ordinary case and is not said; on a transistor or diode a Value after
    # its SpiceModel is an area factor.
    found: list[Finding] = []
    for part in ix.view.parts:
        value = dict(part.parameters).get("Value", "")
        if part.element != "X" or not value.strip():
            continue
        if _LEVEL_LABEL.fullmatch(value):
            detail = (
                f"{part.name}: Value {value!r} is an opamp's complexity-level label, but "
                "LTspice writes a subcircuit call's Value last on its X line, where the "
                f"subcircuit it calls is named, so it calls one named {value!r}. Select "
                "the level through the SpiceModel attribute (or the symbol's default)"
            )
        elif part.spice_model:
            detail = (
                f"{part.name}: its model is selected by its SpiceModel attribute "
                f"({part.spice_model!r}), and LTspice writes Value {value!r} after it on "
                f"the X line, so {value!r} is named as the subcircuit and "
                f"{part.spice_model!r} as one more node. Clear the Value"
            )
        else:
            continue
        found.append(
            Finding("subcircuit_value_slot", detail, refs=(part.name,), facts={"value": value})
        )
    return found


@_finds("net_with_two_names")
def _nets_with_two_names(ix: _Index) -> list[Finding]:
    # One node per label-folded net, names compared as LTspice compares them,
    # ground no name. Each name is given in the spelling LTspice gives it. A label
    # that LTspice leaves out for a later one on its point is labels_on_one_point's.
    left_out = {lost.label for lost in ix.not_kept}
    named = [
        (label, name)
        for label in ix.marks
        if (name := label.text.strip()) and not is_ground(name) and label not in left_out
    ]
    if len({name_key(name) for _label, name in named}) < 2:
        return []
    folded = NamedNets(ix.nets)
    nets: dict[int, dict[str, list[tuple[Point, str]]]] = {}
    for label, name in named:
        by_key = nets.setdefault(folded.of_label(label), {})
        by_key.setdefault(name_key(name), []).append((label.point, name))
    found: list[Finding] = []
    for by_key in nets.values():
        if len(by_key) < 2:
            continue
        names = tuple(sorted(_net_name(labels) for labels in by_key.values()))
        points = tuple(sorted(point for labels in by_key.values() for point, _ in labels))
        found.append(
            Finding(
                "net_with_two_names",
                f"One net carries labels {list(names)}; LTspice gives the node one of these "
                "names, so a directive or probe that uses another may not find it",
                points=points,
                facts={"names": names},
            )
        )
    return found


@_finds("labels_on_one_point")
def _labels_on_one_point(ix: _Index) -> list[Finding]:
    kept = {lost.kept.point: lost.kept.text for lost in ix.not_kept}
    found: list[Finding] = []
    for point, last in kept.items():
        names = tuple(dict.fromkeys(mark.text for mark in ix.marks if mark.point == point))
        named = and_list([f"'{name}'" for name in names])
        found.append(
            Finding(
                "labels_on_one_point",
                f"Labels {named} are on one point, {_at(point)}; LTspice 26.1.1 keeps only "
                f"the last in the file, '{last}', when it opens the sheet.",
                points=(point,),
                facts={"names": names, "kept": last},
            )
        )
    return found


@_finds("joined_at_crossing")
def _joined_at_crossings(ix: _Index) -> list[Finding]:
    # Wires crossing where neither ends are apart; a pin or a label on the
    # crossing joins them (pin_at_crossing, label_at_crossing). Said only where
    # what sits there is what joins them: without the pins and labels on such
    # crossings, the wires through each would be on separate nets, nets that
    # share a name being one.
    on: dict[Point, list[str]] = {}
    refs: dict[Point, dict[str, None]] = {}
    for part in ix.view.parts:
        for name, x, y in part.pins:
            on.setdefault((x, y), []).append(f"{part.name}.{name}")
            refs.setdefault((x, y), {})[part.name] = None
    for x, y, text in ix.view.labels:
        on.setdefault((x, y), []).append(f"label '{text.strip()}'")
    # A point no wire ends at lies away from the ends of every wire through it.
    crossings = {
        point: [(a, b) for a, b in ix.wires if point_on_segment(point, a, b)]
        for point in on
        if point not in ix.wire_ends and ix.wires_through(point) > 1
    }
    if not crossings:
        return []
    apart = ix.nets_without(crossings)
    found: list[Finding] = []
    for point, through in sorted(crossings.items()):
        nets: set[int] = set().union(*apart.wired_at(point))
        if len(nets) < 2:
            continue
        what = ", ".join(on[point])
        found.append(
            Finding(
                "joined_at_crossing",
                f"{what} at {_at(point)} sits where {len(through)} wires cross, and joins "
                f"{len(nets)} nets there that are apart without it",
                refs=tuple(refs.get(point, ())),
                points=(point,),
                facts={"wires": len(through), "nets": len(nets)},
            )
        )
    return found


@_finds("pin_inside_wire")
def _pins_inside_wires(ix: _Index) -> list[Finding]:
    # A pin anywhere on a wire is joined to it, its interior included (the
    # connectivity recordings). Said where a pin lies inside a wire, no wire
    # ending on it, and that joins it to a net it is not on without the
    # contact: no label on the point carries a name the net already has. Where
    # wires of separate nets cross, the join is joined_at_crossing's to say.
    inside: dict[Point, list[tuple[str, str]]] = {}
    for part in ix.view.parts:
        for name, x, y in part.pins:
            if (x, y) not in ix.wire_ends and ix.on_a_wire((x, y)):
                inside.setdefault((x, y), []).append((part.name, name))
    found: list[Finding] = []
    for point, pins in sorted(inside.items()):
        apart = ix.nets_without([point])
        wired: set[int] = set().union(*apart.wired_at(point))
        if len(wired) > 1 and ix.wires_through(point) > 1:
            continue
        here = [text for x, y, text in ix.view.labels if (x, y) == point]
        if any(apart.net_named(text) in wired for text in here):
            continue
        a, b = next(wire for wire in ix.wires if point_on_segment(point, *wire))
        found.extend(
            Finding(
                "pin_inside_wire",
                f"{ref}.{pin} at {_at(point)} lies inside the wire {_wire(a, b)}, so it is "
                "joined to that wire's net, though no wire ends on it",
                refs=(ref,),
                points=(point,),
            )
            for ref, pin in pins
        )
    return found


@_finds("unjoined_crossing")
def _unjoined_crossings(ix: _Index) -> list[Finding]:
    # Horizontal and vertical wires through each other, at a point that is no
    # wire's end and has no pin or label on it.
    return [
        Finding(
            "unjoined_crossing",
            f"Wires cross at {_at(point)} without joining: neither ends there and "
            "nothing sits on the crossing",
            points=(point,),
        )
        for point in sorted(crossing_points(ix.wires))
        if point not in ix.wire_ends and point not in ix.pins_at and point not in ix.labelled
    ]


@_finds("diagonal_wire")
def _diagonal_wires(ix: _Index) -> list[Finding]:
    return [
        Finding(
            "diagonal_wire",
            f"Wire {_wire(a, b)} is diagonal; LTspice joins anything on it, along its "
            "length as at its ends",
            points=(a, b),
        )
        for a, b in ix.wires
        if a[0] != b[0] and a[1] != b[1]
    ]


@_finds("floating_pin", placeless=True)
def _floating_pins(ix: _Index) -> list[Finding]:
    # A pin with nothing else on its net as LTspice netlists the sheet
    # (``Nets.unconnected``): a wire straight between two pins of one part
    # joins nothing, and of one part's pins stacked on a point with nothing
    # else there only the last in SpiceOrder touches anything. A pin LTspice
    # writes as one fixed node (an A-device's, as 0) is a_device_open_pins'.
    found: list[Finding] = []
    for pin in ix.pins:
        node = ix.nets.open_node(pin)
        if node is None or node.fixed is not None:
            continue
        why = f"; {node.unknown}" if node.unknown is not None else ""
        found.append(
            Finding(
                "floating_pin",
                f"Floating pin: {pin.qualified_name} at {_at(pin.point)}{why}",
                refs=(pin.reference,),
                points=(pin.point,),
                facts={"pin": pin.qualified_name},
            )
        )
    return found


@_finds("a_device_open_pins", placeless=True)
def _a_device_open_pins(ix: _Index) -> list[Finding]:
    # One finding per part, its open pins in SpiceOrder: LTspice writes each
    # as the one node Nets.open_node names (0 for an A-device), so the part
    # is the place to look, not each pin.
    by_part: dict[int, list[PinAt]] = {}
    nodes: dict[int, str] = {}
    for pin in ix.pins:
        node = ix.nets.open_node(pin)
        if node is not None and node.fixed is not None:
            by_part.setdefault(pin.part, []).append(pin)
            nodes[pin.part] = node.fixed
    found: list[Finding] = []
    for part, pins in by_part.items():
        node, one = nodes[part], len(pins) == 1
        names = ", ".join(pin.name for pin in pins)
        places = ", ".join(_at(pin.point) for pin in pins)
        found.append(
            Finding(
                "a_device_open_pins",
                f"{pins[0].reference} has {len(pins)} "
                + ("pin with nothing on it" if one else "pins with nothing on them")
                + f" ({names} at {places}); LTspice writes "
                + ("it" if one else "each")
                + f" as node {node}, exactly as it writes a pin on ground, so "
                + ("it simulates as a pin on ground" if one else "they simulate as pins on ground")
                + ". Wire or label "
                + ("it" if one else "a pin")
                + " to give it another node.",
                refs=(pins[0].reference,),
                points=tuple(pin.point for pin in pins),
                facts={"pins": tuple(pin.qualified_name for pin in pins), "node": node},
            )
        )
    return found


@_finds("dangling_wire_end")
def _dangling_wire_ends(ix: _Index) -> list[Finding]:
    # Once per coordinate: two loose ends meeting nothing at one point are one
    # place to look, not two findings.
    seen: set[Point] = set()
    found: list[Finding] = []
    for a, b in ix.wires:
        for end in (a, b):
            if end in seen or end in ix.pins_at or end in ix.labelled:
                continue
            # Its own wire is one; a second is another wire touching it there.
            if ix.wires_through(end) > 1:
                continue
            seen.add(end)
            found.append(
                Finding(
                    "dangling_wire_end",
                    f"Wire end at {_at(end)} meets no pin, net label, or other wire",
                    points=(end,),
                )
            )
    return found


@_finds("dangling_label")
def _dangling_labels(ix: _Index) -> list[Finding]:
    names = Counter(text.casefold() for _x, _y, text in ix.view.labels)
    ports = set(ix.view.ports)

    def left_out(x: int, y: int, text: str) -> bool:
        # Both builds export a sheet with a lone plain label as they export
        # it without one: no node of its name (recorded:
        # export/label_on_nothing). A label whose name another label shares,
        # a ground flag and a port are not recorded, so nothing is claimed
        # for them.
        return names[text.casefold()] == 1 and not is_ground(text) and (x, y, text) not in ports

    return [
        Finding(
            "dangling_label",
            f"Dangling label '{text}' at {_at((x, y))}"
            + (", which LTspice leaves out of the netlist" if left_out(x, y, text) else ""),
            points=((x, y),),
            facts={"label": text},
        )
        for x, y, text in ix.view.labels
        if not ix.label_connects((x, y))
    ]


@_finds("duplicate_wire")
def _duplicate_wires(ix: _Index) -> list[Finding]:
    drawn: dict[tuple[Point, Point], int] = {}
    for v1, v2 in ix.wires:
        key = (v1, v2) if v1 <= v2 else (v2, v1)
        drawn[key] = drawn.get(key, 0) + 1
    return [
        Finding(
            "duplicate_wire",
            f"Duplicate wire ({count}×): {_wire(a, b)}",
            points=(a, b),
            facts={"count": count},
        )
        for (a, b), count in drawn.items()
        if count > 1
    ]


@_finds("symbol_overlap", placeless=True)
def _symbol_overlaps(ix: _Index) -> list[Finding]:
    found: list[Finding] = []
    for position, (_index, part_a, box_a) in enumerate(ix.boxed):
        for _other, part_b, box_b in ix.boxed[position + 1 :]:
            if not box_a.overlaps(box_b):
                continue
            ox1, oy1 = max(box_a.x1, box_b.x1), max(box_a.y1, box_b.y1)
            ox2, oy2 = min(box_a.x2, box_b.x2), min(box_a.y2, box_b.y2)
            found.append(
                Finding(
                    "symbol_overlap",
                    f"{part_a.name} and {part_b.name}: bounding boxes share a "
                    f"{ox2 - ox1}x{oy2 - oy1} region at {_at((ox1, oy1))}",
                    refs=(part_a.name, part_b.name),
                    points=((ox1, oy1), (ox2, oy2)),
                )
            )
    return found


def _through(a: Point, b: Point, box: BBox) -> bool:
    """True if segment ``a``-``b`` passes through ``box``'s interior.

    Parametric (Liang-Barsky) clip, then a strict containment test on the
    midpoint of the clipped span. Both steps matter: a segment that only
    terminates on the boundary clips to zero length, and one that runs *along*
    an edge clips to a span whose midpoint is on the boundary, not inside. So
    neither the normal way a wire meets a pin nor a wire tracking an edge counts
    as crossing. A degenerate (zero-length) segment never crosses.
    """
    (x1, y1), (x2, y2) = a, b
    # A segment whose own extent misses the interior cannot pass through it.
    if not (
        min(x1, x2) < box.x2
        and max(x1, x2) > box.x1
        and min(y1, y2) < box.y2
        and max(y1, y2) > box.y1
    ):
        return False
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return False
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x1 - box.x1), (dx, box.x2 - x1), (-dy, y1 - box.y1), (dy, box.y2 - y1)):
        if p == 0:
            if q < 0:
                return False
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    if t1 <= t0:
        return False
    tm = (t0 + t1) / 2
    return box.strictly_contains(x1 + tm * dx, y1 + tm * dy)


def _way_out_from_own_pin(a: Point, b: Point, part: Part, box: BBox) -> bool:
    """True if wire ``a``-``b`` is the way out of ``box`` from a pin of ``part`` inside it.

    A pin can lie inside the box of what its part draws: a frame drawn a unit
    outside its column of pins, a pin on the slanted side of a triangle, a box
    made larger by something drawn apart. Any wire to such a pin has a stretch
    inside the box, and that stretch is the connection, not a wire through the
    part, when the wire ends on the pin and runs level or upright from it out
    of the box by the nearer of the two edges on its line. Out by the farther
    edge is the wire running back across the body. A wire that ends inside the
    box has not left it, and a diagonal one has no line of its own to judge by;
    both stay reported.

    Which edge counts is from LTspice's own example sheets, where this
    separates every wire drawn out of a body from such a pin, some 1,300 of
    them, from the wires that end inside one.
    """
    own = {(x, y) for _name, x, y in part.pins}
    for (ex, ey), (ox, oy) in ((a, b), (b, a)):
        if (ex, ey) not in own or not box.strictly_contains(ex, ey):
            continue
        if box.strictly_contains(ox, oy):
            continue
        if oy == ey:
            ahead, behind = ex - box.x1, box.x2 - ex
            if ox > ex:
                ahead, behind = behind, ahead
        elif ox == ex:
            ahead, behind = ey - box.y1, box.y2 - ey
            if oy > ey:
                ahead, behind = behind, ahead
        else:
            continue
        if ahead <= behind:
            return True
    return False


@_finds("wire_through_symbol")
def _wires_through_symbols(ix: _Index) -> list[Finding]:
    # A wire attached to one of the part's own pins is NOT exempt for that:
    # leaving a pin and running straight back across the body is the very error
    # this looks for. Landing on a pin at the edge and heading outward clips to
    # no length, so the ordinary connection does not register, and the way out
    # from a pin that lies inside the body is told apart from a wire across it.
    return [
        Finding(
            "wire_through_symbol",
            f"Wire {_wire(a, b)} passes through {part.name}'s body",
            refs=(part.name,),
            points=(a, b),
        )
        for a, b in ix.wires
        for _index, part, box in ix.drawn
        if _through(a, b, box)
        and not _way_out_from_own_pin(a, b, part, box)
        and _meets_drawing(part, a, b)
    ]


def _side(p: Point, q: Point, r: Point) -> int:
    """Which side of the line ``p``-``q`` the point ``r`` lies on: 1, -1, or
    0 on the line."""
    cross = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (cross > 0) - (cross < 0)


def _meet(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True if segments ``a``-``b`` and ``c``-``d`` share a point, crossing or
    touching."""
    if _side(a, b, c) * _side(a, b, d) < 0 and _side(c, d, a) * _side(c, d, b) < 0:
        return True
    return (
        point_on_segment(c, a, b)
        or point_on_segment(d, a, b)
        or point_on_segment(a, c, d)
        or point_on_segment(b, c, d)
    )


def _meets_drawing(part: Part, a: Point, b: Point) -> bool:
    """True if segment ``a``-``b`` meets what ``part`` draws: crosses or
    touches one of its lines, or passes through one of its rectangles or
    circles. A part drawn without those is met anywhere."""
    if not part.draws_known:
        return True
    return any(_meet(a, b, c, d) for c, d in part.strokes) or any(
        _through(a, b, area) for area in part.areas
    )


def _encloses(part: Part, body: BBox, x: int, y: int) -> bool:
    """True if ``(x, y)`` lies within what ``part`` draws: inside one of its
    rectangles or circles, or closed in by what it draws to the left, right,
    above and below, as a point inside an amplifier's triangle or on one of
    its lines is and one in the empty corner of its body beside the triangle
    is not. A part drawn without lines or areas encloses its whole body."""
    if any(area.strictly_contains(x, y) for area in part.areas):
        return True
    beyond = ((body.x1 - 1, y), (body.x2 + 1, y), (x, body.y1 - 1), (x, body.y2 + 1))
    return all(_meets_drawing(part, (x, y), edge) for edge in beyond)


def _draws_over(part: Part, body: BBox, box: BBox) -> bool:
    """True if what ``part`` draws reaches into ``box``: one of its lines, or
    one of its rectangles or circles, rather than an empty corner of its body
    such as the space beside an amplifier's triangle. A part drawn without
    those reaches wherever its body does."""
    if not body.overlaps(box):
        return False
    if not part.draws_known:
        return True
    return any(_through(a, b, box) for a, b in part.strokes) or any(
        area.overlaps(box) for area in part.areas
    )


def _over_triangle(corners: tuple[Point, ...], box: BBox) -> bool:
    """True if ``box`` lies over the triangle ``corners``: a side passes
    through it, or it lies wholly inside, as a short text within a ground
    flag's triangle does."""
    edges = list(itertools.pairwise((*corners, corners[0])))
    if any(_through(a, b, box) for a, b in edges):
        return True
    centre = ((box.x1 + box.x2) // 2, (box.y1 + box.y2) // 2)
    sides = {_side(a, b, centre) for a, b in edges}
    return len(sides) == 1 and 0 not in sides


def _core(extent: BBox) -> BBox:
    """What a text's glyphs surely cover: its extent, which is estimated from
    its font's metrics rather than its own glyphs, less a quarter of its
    thickness all round. Two lines that only graze, one's descender band on
    the other's cap height, do not overlap."""
    return extent.expanded(-(min(extent.width, extent.height) // 4))


@_finds("attribute_text_overlap")
def _attribute_texts_across_drawing(ix: _Index) -> list[Finding]:
    # Where the text lies is LTspice's own layout of it, so a part whose symbol
    # was not found has none to report. Each text is compared with the texts
    # after it: the other attribute texts, then the sheet's own. Two attribute
    # texts at one point are compared too, unlike sheet_text_overlap's texts:
    # no other rule reports them, and both builds draw them over each other
    # (draw/value2_at_origin).
    drawn = [
        (index, part, (x, y), text, _core(extent), attribute)
        for index, part in enumerate(ix.view.parts)
        if not part.missing
        for x, y, text, extent, attribute in part.text_extents
    ]
    # Each text with the part that draws it and the attribute it shows, or no
    # part for the sheet's own text.
    texts: list[tuple[Part | None, Point, str, BBox, str]] = [
        (part, at, text, core, attribute) for _index, part, at, text, core, attribute in drawn
    ]
    texts += [(None, at, text, core, "") for at, text, core in ix.sheet_texts]
    found: list[Finding] = []
    for n, (index, part, at, text, core, attribute) in enumerate(drawn):
        # What the text is drawn across: words for it, the parts and the
        # points it names, its own facts, and what it is by name, which a move
        # of the parts it names or a new value leaves as it was.
        across: list[
            tuple[str, tuple[str, ...], tuple[Point, ...], dict[str, str], tuple[Any, ...]]
        ] = [
            (f"wire {_wire(a, b)}", (), (a, b), {"across": "wire"}, ("wire", a, b))
            for a, b in ix.wires
            if _through(a, b, core)
        ]
        across += [
            (f"{other.name}'s body", (other.name,), (), {"across": "body"}, ("body",))
            for other_index, other, body in ix.drawn
            if other_index != index and _draws_over(other, body, core)
        ]
        across += [
            (f"the ground at {_at((x, y))}", (), ((x, y),), {"across": "ground"}, ("ground", x, y))
            for x, y, corners in ix.view.grounds
            if _over_triangle(corners, core)
        ]
        across += [
            (
                (f"{owner.name}'s text" if owner else "the text")
                + f" {other_text!r} at {_at(other_at)}",
                (owner.name,) if owner else (),
                (other_at,),
                {"across": "text", "other_text": other_text},
                ("text", other_attribute) if owner else ("text", other_text, other_at),
            )
            for owner, other_at, other_text, other_core, other_attribute in texts[n + 1 :]
            if other_core.overlaps(core)
        ]
        found += [
            Finding(
                "attribute_text_overlap",
                f"{part.name}'s text {text!r} at {_at(at)} is drawn across {what}",
                refs=(part.name, *others),
                points=(at, *points),
                facts={"text": text, **facts},
                about=(attribute, *of),
            )
            for what, others, points, facts, of in across
        ]
    return found


@_finds("sheet_text_overlap")
def _sheet_texts_across_each_other(ix: _Index) -> list[Finding]:
    # Text at one anchor is stacked_directive's to say (or, for labels, the
    # net rules'), so only texts placed at different points are compared.
    # attribute_text_overlap has no such rule beside it and compares them.
    return [
        Finding(
            "sheet_text_overlap",
            f"The text {text!r} at {_at(at)} is drawn across the text {other!r} at "
            f"{_at(other_at)}",
            points=(at, other_at),
            facts={"text": text, "other_text": other},
        )
        for (at, text, core), (other_at, other, other_core) in itertools.combinations(
            ix.sheet_texts, 2
        )
        if other_at != at and other_core.overlaps(core)
    ]


@_finds("label_over_component")
def _labels_over_components(ix: _Index) -> list[Finding]:
    return [
        Finding(
            "label_over_component",
            f"Label '{text}' at {_at((x, y))} is inside {part.name}'s bounding box",
            refs=(part.name,),
            points=((x, y),),
            facts={"label": text},
        )
        for x, y, text in ix.view.labels
        # A label on any part's pin is the ordinary flag (pins sit on a box's
        # edge), even where it also lies inside another part's box.
        if (x, y) not in ix.pins_at
        # With boxes that overlap a label can be inside more than one, and each
        # is its own fact.
        for _index, part, box in ix.boxed
        if box.strictly_contains(x, y)
    ]


@_finds("text_in_symbol_body")
def _texts_in_symbol_bodies(ix: _Index) -> list[Finding]:
    anchors: list[tuple[int, int, str, int | None]] = [
        (x, y, text, index)
        for index, part in enumerate(ix.view.parts)
        for x, y, text in part.texts
    ]
    anchors += [(x, y, text, None) for x, y, text in ix.view.texts]
    return [
        Finding(
            "text_in_symbol_body",
            f"Text {text!r} at {_at((x, y))} is anchored inside {part.name}'s body",
            refs=(part.name,),
            points=((x, y),),
            facts={"text": text},
        )
        for x, y, text, owner in anchors
        for index, part, box in ix.drawn
        if owner != index and box.strictly_contains(x, y) and _encloses(part, box, x, y)
    ]


@_finds("stacked_directive")
def _stacked_directives(ix: _Index) -> list[Finding]:
    anchored: dict[Point, int] = {}
    for x, y, _text in ix.view.texts:
        anchored[(x, y)] = anchored.get((x, y), 0) + 1
    return [
        Finding(
            "stacked_directive",
            f"{count} directives/comments share anchor {_at(point)} — "
            "they render on top of each other",
            points=(point,),
            facts={"count": count},
        )
        for point, count in anchored.items()
        if count > 1
    ]


@_finds("label_island")
def _label_islands(ix: _Index) -> list[Finding]:
    # Ground, by any of its names, is exempt: joining ground by flag is the
    # ordinary practice. Names that differ only in case are one net, reported
    # under the name LTspice gives it: the label lowest on the sheet, and of
    # those the one furthest right (the net-naming recordings).
    stubs: dict[str, list[tuple[Point, str]]] = {}
    for x, y, text in ix.view.labels:
        name = text.strip()
        if name and not is_ground(name):
            stubs.setdefault(name_key(name), []).append(((x, y), name))
    islands = [
        (_net_name(labels), tuple(point for point, _name in labels))
        for labels in stubs.values()
        # A lone label is not a connection by name standing in for a wire.
        if len(labels) > 1 and not any(ix.on_a_wire(point) for point, _name in labels)
    ]
    return [
        Finding(
            "label_island",
            f"Net '{name}' is connected by {len(points)} net-label stubs and "
            "no drawn wire segment",
            points=points,
            facts={"net": name},
        )
        for name, points in sorted(islands)
    ]


assert list(_FINDERS) == list(RULES), "every rule has its finder, in the registry's order"


def findings(view: SheetView, rules: Collection[str] | None = None) -> list[Finding]:
    """What every rule finds of ``view``, or what the rules named in ``rules`` do.

    Grouped by rule in the registry's order, and within a rule in the sheet's
    own order, so the list is the same for the same sheet.

    - ``unresolved_symbol``: a symbol that cannot be used (not found, found
      and unreadable, or a name that could mean more than one file), once per
      symbol with every part that places it (``Sheet.unresolved``). No rule
      knows those parts' pins or extent, so on such a sheet each rule of
      :data:`AT_UNKNOWN_PINS` gives one finding of every place it found
      (:func:`_fold_at_unknown_pins`).
    - ``shared_reference``: two or more parts under one reference, compared
      without case. Neither LTspice build netlists such a sheet.
    - ``dropped_wire``: a wire LTspice leaves out of the netlist because its
      two ends land on pins of one part (``Nets.dropped``).
    - ``duplicate_parameter``: a part giving one parameter, in any case, more
      than once across the attributes LTspice writes onto its line.
    - ``subcircuit_value_slot``: a Value on a part that netlists as a
      subcircuit call (element letter X), where it is an opamp's complexity
      level or the part's model comes from SpiceModel.
    - ``net_with_two_names``: a net, labels of one name being one node, whose
      labels carry two or more names, compared as LTspice compares them, ground
      no name. LTspice gives the node one of them. A label that is left out for
      another on its point is ``labels_on_one_point``'s.
    - ``labels_on_one_point``: labels of two or more texts on one point, of
      which LTspice 26.1.1 keeps the last in the file when it opens the sheet
      (``connectivity.labels_not_kept``).
    - ``joined_at_crossing``: a pin or label on a point where two or more wires
      cross, none ending there, which joins nets that are apart without it,
      nets that share a name being one.
    - ``pin_inside_wire``: a pin on a wire's interior, where no wire ends,
      which joins it to that wire's net, where nothing on its point (a label
      of a name the net carries) joins them already; a crossing of separate
      nets is ``joined_at_crossing``'s.
    - ``unjoined_crossing``: a horizontal and a vertical wire through each
      other at a point no wire ends at and nothing sits on.
    - ``diagonal_wire``: a wire neither horizontal nor vertical.
    - ``floating_pin``: a pin LTspice leaves connected to nothing: no other
      pin, label or wire it keeps on the pin's net (``Nets.unconnected``),
      other than one ``a_device_open_pins`` reports. Where no recording shows
      which node LTspice writes for it, the sentence says so.
    - ``a_device_open_pins``: an A-device with pins that have nothing on them,
      once per part: LTspice writes each as node 0, exactly as a pin on
      ground (``Nets.open_node``).
    - ``dangling_wire_end``: a wire end on no pin, no label and no other wire.
    - ``dangling_label``: a label that is on no wire and at no pin.
    - ``duplicate_wire``: two wires with the same two ends, in either order.
    - ``symbol_overlap``: two parts whose boxes share an area, each box with
      its pins: the box ``inspect`` and ``add_component`` report.
    - ``wire_through_symbol``: a wire through a part's body that meets what
      the part draws: one of its lines, rectangles or circles, not an empty
      corner such as the space beside an amplifier's triangle. The body is
      without its pins: a pin drawn apart from the body leaves room between
      them that an ordinary wire to a nearer pin crosses.
    - ``attribute_text_overlap``: a part's attribute text, laid out as
      LTspice lays it out with its extent estimated from LTspice's font,
      that a wire or a line another part draws passes through, that lies over
      a ground flag's triangle, or that shares an area with a rectangle or
      circle another part draws or with other text, by more than the
      estimate's slack (:func:`_core`). The ground's triangle is
      ``schematic_scene.ground_polygon``: the one both builds draw at the
      default text size, turned as LTspice turns it.
    - ``label_over_component``: a label strictly inside a part's box and on no
      pin. A label on a pin, any part's, is the ordinary flag.
    - ``text_in_symbol_body``: text anchored inside what another part draws:
      in one of its rectangles or circles, or closed in by its lines on every
      side, not in an empty corner of its body. Only the anchor is tested, so
      the later lines of a directive that runs down into a part are not
      reported.
    - ``sheet_text_overlap``: a comment, directive or net label whose text,
      laid out and estimated as for ``attribute_text_overlap``, shares an area
      with another's by more than the estimate's slack. Texts at one anchor
      are ``stacked_directive``'s.
    - ``stacked_directive``: two or more directives or comments at exactly one
      anchor, with no guess at how far text reaches.
    - ``label_island``: a net joined only by labels of one name, with no wire
      on any of them. It is electrically sound; whether a given rail is
      acceptable drawn that way is the caller's to judge.

    A box or a body also spans leads and empty corners, so sharing an area with
    one is where something is, not proof that ink overlaps.
    """
    ix = _Index(view)
    wanted = RULES if rules is None else rules
    found = [
        found for rule_id, finder in _FINDERS.items() if rule_id in wanted for found in finder(ix)
    ]
    return _fold_at_unknown_pins(found, ix)


#: The rules that say a point meets nothing: where a part's pins are not known,
#: any point they find may be on one of those pins.
AT_UNKNOWN_PINS = (
    "unjoined_crossing",
    "floating_pin",
    "a_device_open_pins",
    "dangling_wire_end",
    "dangling_label",
)


def _places(points: list[Point]) -> str:
    return ", ".join(_at(point) for point in points)


def _fold_at_unknown_pins(found: list[Finding], ix: _Index) -> list[Finding]:
    """``found`` with the findings of each rule of :data:`AT_UNKNOWN_PINS`
    made one, when a part of the sheet has no usable symbol
    (``SheetView.unresolved``, as ``Sheet.unresolved`` names them): its pins are only
    in the symbol file, so whether a loose point is on one is not known. The
    one finding is at the first place, keeps every place in the order found,
    and names the parts whose pins are not known. On a sheet where every
    symbol is usable, ``found`` is returned as it is.
    """
    unknown = tuple(
        dict.fromkeys(name for symbol in ix.view.unresolved for name in symbol.references)
    )
    if not unknown:
        return found
    by_rule: dict[str, list[Finding]] = {}
    for one in found:
        if one.rule in AT_UNKNOWN_PINS:
            by_rule.setdefault(one.rule, []).append(one)
    folded: list[Finding] = []
    for one in found:
        if one.rule not in AT_UNKNOWN_PINS:
            folded.append(one)
        elif one is by_rule[one.rule][0]:
            folded.append(_folded(one.rule, by_rule[one.rule], unknown, ix))
    return folded


def _folded(rule: str, found: list[Finding], unknown: tuple[str, ...], ix: _Index) -> Finding:
    """The findings ``found`` of ``rule`` as one, beside the parts ``unknown``."""
    points = [point for one in found for point in one.points]
    one_place = len(points) == 1
    if len(unknown) == 1:
        clause = f"{unknown[0]} has no usable symbol, so its pins are not known"
    else:
        clause = f"{parts_named(unknown)} have no usable symbols, so their pins are not known"
    facts: dict[str, Any] = {"count": len(points), "unknown_pins": unknown}
    refs = tuple(dict.fromkeys(ref for one in found for ref in one.refs))
    if rule == "dangling_wire_end":
        detail = (
            f"{len(points)} wire end{'' if one_place else 's'} "
            f"{'meets' if one_place else 'meet'} no pin, net label or other wire: "
            f"{_places(points)}. {clause} and "
            f"{'it' if one_place else 'any of these'} may be on one of them."
        )
    elif rule == "dangling_label":
        labels = tuple(one.facts["label"] for one in found)
        facts["labels"] = labels
        named = ", ".join(
            f"'{text}' at {_at(point)}" for text, point in zip(labels, points, strict=True)
        )
        detail = (
            f"{len(points)} net label{' is' if one_place else 's are'} on no wire and no pin: "
            f"{named}. {clause} and "
            f"{'this label' if one_place else 'any of these labels'} may be on one of them."
        )
    elif rule == "unjoined_crossing":
        detail = (
            f"Wires cross without joining at {len(points)} point{'' if one_place else 's'}: "
            f"{_places(points)}. {clause}; one of them on a crossing would join the wires there."
        )
    else:
        pins = _open_pins_of(found, ix)
        facts["pins"] = tuple(pin.qualified_name for pin, _node in pins)
        if rule == "floating_pin":
            not_known = tuple(
                (pin.qualified_name, node.unknown)
                for pin, node in pins
                if node.unknown is not None
            )
            if not_known:
                facts["not_known"] = not_known
            named = ", ".join(
                f"{pin.qualified_name} at {_at(pin.point)}"
                + (f" ({node.unknown})" if node.unknown is not None else "")
                for pin, node in pins
            )
            detail = (
                f"{len(pins)} pin{' has' if len(pins) == 1 else 's have'} nothing else on "
                f"{'its net' if len(pins) == 1 else 'their nets'}: {named}. {clause} and "
                f"{'this net' if len(pins) == 1 else 'any of these nets'} may reach one of them."
            )
        else:
            facts["nodes"] = tuple((pin.qualified_name, node.fixed) for pin, node in pins)
            nodes = {node.fixed for _pin, node in pins}
            named = ", ".join(
                f"{pin.qualified_name} at {_at(pin.point)}"
                + ("" if len(nodes) == 1 else f" (node {node.fixed})")
                for pin, node in pins
            )
            written = f"as node {nodes.pop()}" if len(nodes) == 1 else "as the node given with it"
            detail = (
                f"{len(pins)} pin{' of an A-device has' if len(pins) == 1 else 's of A-devices have'} "
                f"nothing on {'it' if len(pins) == 1 else 'them'}: {named}; LTspice writes such a "
                f"pin {written}. {clause} and "
                f"{'it' if len(pins) == 1 else 'any of these'} may be on one of them."
            )
    return Finding(rule, detail, refs=refs, points=tuple(points), facts=facts)


def _open_pins_of(found: list[Finding], ix: _Index) -> list[tuple[PinAt, OpenNode]]:
    """The pins ``floating_pin`` or ``a_device_open_pins`` findings name, in
    their order, each with the node LTspice writes it as (``Nets.open_node``)."""
    named = {(pin.qualified_name, pin.point): pin for pin in ix.pins}
    pins: list[tuple[PinAt, OpenNode]] = []
    for one in found:
        for spelled, point in zip(_pins_named(one), one.points, strict=True):
            pin = named[(spelled, point)]
            node = ix.nets.open_node(pin)
            assert node is not None, pin
            pins.append((pin, node))
    return pins


def _pins_named(one: Finding) -> tuple[str, ...]:
    """The pins a ``floating_pin`` or ``a_device_open_pins`` finding names,
    one per point, each spelled as ``PinAt.qualified_name`` spells it: under
    ``pin`` for one pin, under ``pins`` for several. The one reader of those
    pins."""
    return (one.facts["pin"],) if "pin" in one.facts else tuple(one.facts["pins"])


def open_pins(found: Iterable[Finding]) -> set[str]:
    """Every pin, spelled as ``PinAt.qualified_name`` spells it, that a
    ``floating_pin`` or ``a_device_open_pins`` finding names as on nothing
    (:func:`_pins_named`)."""
    return {
        pin
        for one in found
        if one.rule in ("floating_pin", "a_device_open_pins")
        for pin in _pins_named(one)
    }


#: The rules that compare where a net label's text, or a ground's triangle, is
#: drawn: a ground's only through attribute_text_overlap.
_COMPARE_LABEL_TEXT = ("sheet_text_overlap", "attribute_text_overlap")
_COMPARE_GROUND = ("attribute_text_overlap",)
_SIDE_WORDS = {"left": "left", "right": "right", "up": "above", "down": "below"}


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _junction(label: UnplacedLabel) -> str:
    """What a flag's point is that no recording covers, in words."""
    if "diagonal" in label.occupied:
        return "a diagonal wire"
    return f"wires to its {_and([_SIDE_WORDS[side] for side in label.occupied])}"


def not_compared(
    view: SheetView,
    rules: Collection[str] | None = None,
    *,
    before: SheetView | None = None,
) -> list[str]:
    """What the drawing rules among ``rules`` (every rule when None) compared
    nothing with: one sentence naming each flag of ``view`` whose placement no
    recording establishes (``SheetView.unplaced_labels``), with its place and
    what meets it there. Empty when there is none, or no such rule ran.

    With ``before``, the sheet as it was ahead of an edit, a flag it already
    had at the same point with the same name is left out, so an edit says
    only what it placed or moved.
    """
    wanted = RULES if rules is None else rules
    known = set() if before is None else set(before.labels)
    sentences: list[str] = []
    for ground, comparing in ((False, _COMPARE_LABEL_TEXT), (True, _COMPARE_GROUND)):
        ran = _and([rule for rule in comparing if rule in wanted] or [""])
        flags = [
            label
            for label in view.unplaced_labels
            if label.ground == ground and (label.x, label.y, label.text) not in known
        ]
        if not ran or not flags:
            continue
        verb = "compares" if " and " not in ran else "compare"
        if len(flags) == 1:
            (one,) = flags
            subject = (
                f"the ground at {_at((one.x, one.y))}"
                if ground
                else f"the text of net label {one.text!r} at {_at((one.x, one.y))}"
            )
            sentences.append(
                f"Where LTspice draws {subject} is not recorded ({_junction(one)}), "
                f"so {ran} {verb} no text with it."
            )
            continue
        subject = f"{len(flags)} grounds" if ground else f"the text of {len(flags)} net labels"
        named = ", ".join(
            ("" if ground else f"{label.text!r} ")
            + f"at {_at((label.x, label.y))} ({_junction(label)})"
            for label in flags
        )
        sentences.append(
            f"Where LTspice draws {subject} is not recorded, so {ran} {verb} no text with "
            f"them: {named}."
        )
    return [" ".join(sentences)] if sentences else []
