"""Which points of a sheet are one net, by the rules LTspice's netlister applies.

``nets_by_ltspice`` takes a sheet's pins, labels and wires and returns its
nets as a :class:`~ltspice_mcp.lib.nets.Nets`, every rule below applied. This
is the one place those rules are written down, for the editor that refuses a
wrong connection, the checker that reports one, and the trace that explains
one. ``Nets`` holds no LTspice rule (``lib/nets.py``), so another schematic
tool's rules would go in a builder of their own.

The rules, each recorded from the ``-netlist`` export of LTspice 26 and of
LTspice XVII (the ``connectivity`` cases; ``docs/TESTING.md``, "Recorded
LTspice behaviour"; the sheets are also in ``tests/fixtures/t_junctions/``):

- a wire joins its two ends;
- a pin, a label or another wire's end anywhere **on** a wire, its interior
  included, is joined to that wire, and the wire is left whole;
- two wires that only cross, neither ending at the crossing, stay apart;
- a label at a crossing joins both wires, and so does a pin;
- the pins of two parts on one point are joined with no wire at all;
- of one part's pins on such a point, with no wire and no label there, only
  the one highest in SpiceOrder is: it joins the other parts' pins, and the
  part's other pins there are each connected to nothing;
- collinear wires that overlap are joined where an end of one lies on the other;
- a point on a diagonal wire is on that wire as on any other.

A pin with nothing else on its net (``Nets.unconnected``) is still written as
some node, and which one depends on the part's element letter alone
(``open_node_by_ltspice``, which ``nets_by_ltspice`` stores as
``Nets.open_node``):

- an A-device's open pin is written as node ``0``, exactly as a pin on ground
  is, whatever symbol, prefix spelling or sheet it is on (the
  ``adevice_open_pin`` recordings and the ``a-device-open-pin-forms`` cases);
- an open pin of any letter in ``NUMBERED_OPEN_PIN_LETTERS`` is written as a
  node of its own, ``NC_`` and a number (``open_pin_letters``,
  ``open_pin_controlled``, ``elements`` and the other exports with ``NC_``
  nodes);
- no recording shows what any other letter's open pin is written as.

Labels that share a name are one node as well, without any wire between them.
Names that differ only in case are one name (the ``node-name-case``
recording), and a ``GND`` label, in any case, is ground as ``0`` is (the
``gnd_label`` recordings); ``name_key`` is the one form names are compared in.
A ``Nets`` net is wiring only, because a caller often needs to tell the two
apart (a wire that would join two *named* nets is a short, two labels of one
name are not); ``Nets.folded`` applies the names on top. :class:`NamedNets`
reads a sheet's nets folded, with the names each carries, for every reader
that asks which pins or labels are one node or what a point would join
(``named_nets`` builds one from a sheet's parts, labels and wires), and
``signature`` reduces a sheet to the pin groups and names a netlist would
show, so two drawings of one circuit compare equal.

Nothing here reads a file or a symbol, and nothing depends on the event loop.
"""

from __future__ import annotations

import itertools
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from ltspice_mcp.lib.device_names import fold_name
from ltspice_mcp.lib.nets import (
    DroppedRun,
    LabelAt,
    Nets,
    OpenNode,
    PinAt,
    Point,
    Segment,
    SegmentIndex,
    point_on_segment,
)

# A point on a wire need not be at its ends, nor the wire horizontal or
# vertical: LTspice draws diagonal wires and connects a pin or label anywhere
# along one, as on any other wire (``point_on_segment``).


def build_on_wire_predicate(segments: Iterable[Segment]) -> Callable[[Point], bool]:
    """``on_wire(point)``: whether ``point`` lies on any of ``segments``, ends
    included, with each lookup reading only the wires on the point's own row
    or column (:class:`~ltspice_mcp.lib.nets.SegmentIndex`)."""
    return SegmentIndex((segment, None) for segment in segments).touches


def build_wire_counter(segments: Iterable[Segment]) -> Callable[[Point], int]:
    """``count(point)``: how many of ``segments`` the point lies on, ends
    included. A wire end that touches another wire is a point two wires pass
    through."""
    index = SegmentIndex((segment, None) for segment in segments)
    return lambda point: len(index.at(point))


def crossing_points(segments: Iterable[Segment]) -> list[Point]:
    """Where a horizontal and a vertical wire pass through each other, each
    away from its ends, in the order the pairs are met.

    Two such wires stay apart unless something on the point joins them; a
    third wire ending there, or a pin or label on it, is the caller's to ask.
    """
    wires = list(segments)
    horizontal = [(a, b) for a, b in wires if a[1] == b[1] and a[0] != b[0]]
    vertical = [(a, b) for a, b in wires if a[0] == b[0] and a[1] != b[1]]
    points: dict[Point, None] = {}
    for (hx1, y), (hx2, _y) in horizontal:
        for (x, vy1), (_x, vy2) in vertical:
            if min(hx1, hx2) < x < max(hx1, hx2) and min(vy1, vy2) < y < max(vy1, vy2):
                points[(x, y)] = None
    return list(points)


def _join(
    points: Iterable[Point], wires: list[Segment]
) -> tuple[Callable[[Point], Point], dict[Point, set[Point]]]:
    """Group ``points`` and the wires' ends by the wires that join them: each
    point's representative, and every point by representative.

    Points are indexed by row and by column, so a horizontal or vertical wire
    looks only at the points on its own line; a diagonal one, which a sheet
    rarely has, looks at all of them.
    """
    parent: dict[Point, Point] = {}

    def find(p: Point) -> Point:
        if p not in parent:
            parent[p] = p
            return p
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    def union(a: Point, b: Point) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    interest: set[Point] = set()
    for coord in points:
        interest.add(coord)
        find(coord)

    for v1, v2 in wires:
        interest.add(v1)
        interest.add(v2)
        union(v1, v2)

    rows: dict[int, list[int]] = {}
    columns: dict[int, list[int]] = {}
    for x, y in interest:
        rows.setdefault(y, []).append(x)
        columns.setdefault(x, []).append(y)
    for line in (*rows.values(), *columns.values()):
        line.sort()

    for v1, v2 in wires:
        (x1, y1), (x2, y2) = v1, v2
        if v1 == v2:
            continue  # a zero-length wire has no interior for anything to lie on
        if y1 == y2:
            xs = rows[y1]
            on_it: Iterable[Point] = (
                (x, y1) for x in xs[bisect_left(xs, min(x1, x2)) : bisect_right(xs, max(x1, x2))]
            )
        elif x1 == x2:
            ys = columns[x1]
            on_it = (
                (x1, y) for y in ys[bisect_left(ys, min(y1, y2)) : bisect_right(ys, max(y1, y2))]
            )
        else:
            on_it = (pt for pt in interest if point_on_segment(pt, v1, v2))
        for pt in on_it:
            if pt != v1 and pt != v2:
                # Always the point under the wire, never the wire under the
                # point: the wire's representative is then the same whatever
                # order its points are met in.
                union(pt, v1)

    members: dict[Point, set[Point]] = {}
    for p in parent:
        members.setdefault(find(p), set()).add(p)
    return find, members


#: The name of ground. A ground flag is a label like any other to the
#: wiring, and no name at all when asking whether two *named* nets are joined.
GROUND = "0"


def fold_case(name: str) -> str:
    """A node name in the form two names are compared in: names that differ
    only in ASCII case are one node (the ``node-name-case`` recording).

    The sheet's name for the one fold of a name (``device_names.fold_name``),
    the same on every platform, for a sheet's labels and a deck's nodes alike.
    """
    return fold_name(name)


def is_ground(name: str) -> bool:
    """True for a label LTspice exports as node ``0``: ``0`` itself, or ``GND``
    in any case (the ``gnd_label`` and ``gnd_label_lower_case`` recordings)."""
    return name == GROUND or fold_case(name) == "gnd"


def name_key(name: str) -> str:
    """A label's name as LTspice compares it: :data:`GROUND` for every ground
    flag, and otherwise the name with its case folded. Labels with one key are
    one node, and a net's names are told apart by their keys alone.

    The netlist net query compares a deck's node names the same way: the
    ``deck-structure`` recording has ``gnd`` as node 0 in a deck too.
    ``netlist_graph.canon_net``, which compares whole decks, also strips the
    name. Inside a subcircuit body a name can stand for a port or a
    ``.global`` net instead (``deck_nodes``).
    """
    return GROUND if is_ground(name) else fold_case(name)


def name_keys(names: Iterable[str]) -> set[str]:
    """The :func:`name_key` of each of ``names``."""
    return {name_key(name) for name in names}


def named_labels(labels: Iterable[str]) -> set[str]:
    """``labels`` without the ground flags among them: ground is no name when
    asking whether two *named* nets are joined."""
    return {label for label in labels if not is_ground(label)}


class LabelNotKept(NamedTuple):
    """A label LTspice leaves out as it opens a file, and the one it keeps there."""

    label: LabelAt
    kept: LabelAt


def label_as_written(name: str) -> str:
    """A label's name as LTspice writes it: ``0`` for ground however it is spelled."""
    return GROUND if is_ground(name) else name


def label_kept(labels: Iterable[LabelAt]) -> dict[Point, LabelAt]:
    """The label LTspice 26.1.1 keeps on each point when it opens a file whose
    labels are ``labels``, in file order: the last there (the ``open-window-copy``
    recording: ``labels_on_one_point``)."""
    return {label.point: label for label in labels}


def labels_not_kept(labels: Sequence[LabelAt]) -> list[LabelNotKept]:
    """The labels of a sheet, given in file order, that LTspice 26.1.1 leaves out
    when it opens the file, each with the one it keeps (``label_kept``), point by
    point in the order given.

    Ground flags count as one text (``label_as_written``). Names that differ only
    in case are one node and two texts, and the earlier is lost.
    """
    kept = label_kept(labels)
    lost: dict[Point, list[LabelNotKept]] = {point: [] for point in kept}
    for label in labels:
        last = kept[label.point]
        if label_as_written(label.text) != label_as_written(last.text):
            lost[label.point].append(LabelNotKept(label, last))
    return [each for there in lost.values() for each in there]


class Joined(NamedTuple):
    """What a pin or a label put on a point of a sheet would make one node."""

    #: The nets among them that carry a name, each as its names, ground left out.
    #: Two or more is two named nets made one: a short.
    named: tuple[frozenset[str], ...]
    #: How many separate nets the wires through the point were: more than one
    #: where wires cross and nothing has joined them.
    wired: int


class NamedNets:
    """A sheet's nets as LTspice netlists them (:class:`Nets`), each with the names it carries.

    A net here is a folded one (``Nets.folded``): nets that share a name, in
    any case, and nets that each carry a ground flag, are one net. A net's
    names are as the sheet spells them, two spellings of one name included.
    Made of the sheet as it is, without anything about to be placed;
    ``joined_at`` then asks what something put on a point would make one node.
    """

    def __init__(self, nets: Nets) -> None:
        self.nets = nets
        #: Each net's label texts, by its folded net, as ``texts`` first reads them.
        self._texts: dict[int, frozenset[str]] = {}
        #: The one net each name is on, by its key: labels of one key are one net.
        self._net_named: dict[str, int] = {}
        #: The names each net carries on its own wiring, before folding.
        self._own: dict[int, set[str]] = defaultdict(set)
        for label in nets.labels:
            self._net_named[nets.name_key(label.text)] = self.of_label(label)
            if not is_ground(label.text):
                self._own[nets.of_label(label)].add(label.text)

    @property
    def pins(self) -> tuple[PinAt, ...]:
        """The sheet's pins, each part's in SpiceOrder."""
        return self.nets.pins

    @property
    def labels(self) -> tuple[LabelAt, ...]:
        """The sheet's labels, ground flags among them."""
        return self.nets.labels

    def of_pin(self, pin: PinAt) -> int:
        """The net ``pin`` is on."""
        return self.nets.folded(self.nets.of_pin(pin))

    def of_label(self, label: LabelAt) -> int:
        """The net ``label`` is on."""
        return self.nets.folded(self.nets.of_label(label))

    def at(self, point: Point) -> frozenset[int]:
        """Every net something put on ``point`` would be one node with
        (``Nets.touched_at``); none for a point nothing is on."""
        return frozenset(self.nets.folded(net) for net in self.nets.touched_at(point))

    def wired_at(self, point: Point) -> tuple[frozenset[int], ...]:
        """The nets each run of wire through ``point`` puts it on
        (``Nets.runs_through``): more than one run of separate nets where wires
        cross and nothing has joined them."""
        return tuple(
            frozenset(self.nets.folded(net) for net in nets)
            for _run, nets in self.nets.runs_through(point)
        )

    def along(self, point: Point, wire: Segment) -> frozenset[int]:
        """The nets the run of wire that ``wire`` is drawn in puts ``point`` on:
        those of each run through the point that lies on the wire's line."""
        (x1, y1), (x2, y2) = wire
        return frozenset(
            self.nets.folded(net)
            for ((ax, ay), (bx, by)), nets in self.nets.runs_through(point)
            if (x2 - x1) * (by - ay) == (y2 - y1) * (bx - ax)
            and (x2 - x1) * (ay - y1) == (y2 - y1) * (ax - x1)
            for net in nets
        )

    def texts(self, net: int) -> frozenset[str]:
        """The text of every label on ``net``, wherever on the net it sits,
        ground flags among them.

        Each spelling of a name is one of them. Labels whose names differ only
        in case are one node (the ``node-name-case`` recording), and an export
        writes each label's own spelling (``label_case_separate_wires``), so no
        one spelling is the net's. The pin legend, the label-only pins and the
        net trace all name a net by these. A sheet finding that names a name
        (``sheet_findings._net_name``) gives each name once instead, since it
        counts names and two spellings of one are one name.
        """
        root = self.nets.folded(net)
        if root not in self._texts:
            self._texts[root] = frozenset(label.text for label in self.nets.labels_on(root))
        return self._texts[root]

    def names(self, net: int) -> frozenset[str]:
        """The names ``net`` carries: its labels' texts, ground left out."""
        return frozenset(named_labels(self.texts(net)))

    def net_named(self, name: str) -> int | None:
        """The net a label of ``name`` is on, in any case; None if no label carries it."""
        return self._net_named.get(self.nets.name_key(name))

    def own_names(
        self, point: Point, *, landing: bool = True, drawn: bool = False
    ) -> frozenset[str]:
        """The names something put on ``point`` would carry from what it
        touches (``Nets.touched_at``, or with ``landing`` false only the runs
        of wire through it): each net's own labels, ground left out.

        With ``drawn``, only what is drawn on the point counts (``Nets.nets_at``):
        a run LTspice drops that the point lies inside joins nothing. That is
        what the end of a wire laid along the run joins, since the wire merges
        into the run, which stays dropped (the ``same_instance_overlap``
        recordings), where a label, a pin or a wire leaving the run's line
        keeps it.

        A net is known across a join by those names. One whose only label is a
        ground flag carries none, so joining it to a named net grounds that
        net, which a net may be whatever else is grounded; it joins no name.
        """
        if drawn:
            touched: Iterable[int] = self.nets.nets_at(point)
        elif landing:
            touched = self.nets.touched_at(point)
        else:
            touched = [net for _run, nets in self.nets.runs_through(point) for net in nets]
        return frozenset(name for net in touched for name in self._own.get(net, ()))

    def own_names_of(self, pin: PinAt) -> frozenset[str]:
        """The names ``pin``'s net carries on its own wiring (:meth:`own_names`)."""
        return frozenset(self._own.get(self.nets.of_pin(pin), ()))

    def named_at(
        self, point: Point, *, landing: bool = True, drawn: bool = False
    ) -> frozenset[int]:
        """The named nets something put on ``point`` would join: the net each
        of its :meth:`own_names` is on."""
        return frozenset(
            self._net_named[self.nets.name_key(name)]
            for name in self.own_names(point, landing=landing, drawn=drawn)
        )

    def pins_on(self, net: int) -> list[PinAt]:
        """The pins on ``net``, in the sheet's order."""
        return [pin for pin in self.pins if self.of_pin(pin) == net]

    def labels_on(self, net: int) -> list[LabelAt]:
        """The labels on ``net``, in the sheet's order."""
        return [label for label in self.labels if self.of_label(label) == net]

    def joined_at(self, point: Point, *, landing: bool = False, name: str | None = None) -> Joined:
        """What something put on ``point`` would make one node.

        It joins every run of wire through the point, both wires where two
        cross (the ``pin_at_crossing`` and ``label_at_crossing`` recordings),
        and keeps a run LTspice would drop between two pins of one part,
        joining the two (``same_instance_label_inside`` and
        ``same_instance_pin_inside``).

        ``landing`` joins what already sits on the point too: a label is one
        node with a pin or a label on its point. A part's pin is asked without
        it.

        ``name`` is a net name the thing carries, which makes it one node with
        every net already of that name, in any case. Ground is not given as
        one. A net with a name may be grounded whatever else is: that is what a
        ground flag is for, and no join of the flag's own making. So a net
        whose only label is a ground flag joins no name either (``own_names``).
        """
        wired: set[int] = set().union(*self.wired_at(point))
        nets = set(self.named_at(point, landing=landing))
        if name is not None and (named_net := self.net_named(name)) is not None:
            nets.add(named_net)
        named = tuple(self.names(net) for net in sorted(nets))
        return Joined(named, len(wired))


def named_nets(
    parts: Iterable[tuple[str, Iterable[tuple[str, Point]], str]],
    labels: Iterable[tuple[Point, str]],
    wires: Iterable[Segment],
) -> NamedNets:
    """The nets LTspice makes of a sheet (:func:`nets_by_ltspice`), named.

    ``parts`` gives each part's reference, its pins in SpiceOrder, as
    ``(name, point)``, and its element letter; a part is told from the others
    by its place among them, two that share a reference included. ``labels``
    are ``(point, text)``, ground flags among them, and ``wires`` two points
    each.
    """
    pins = [
        PinAt(point, index, order, reference, name, element.upper())
        for index, (reference, its_pins, element) in enumerate(parts)
        for order, (name, point) in enumerate(its_pins)
    ]
    marks = [LabelAt(point, index, text) for index, (point, text) in enumerate(labels)]
    return NamedNets(nets_by_ltspice(pins, marks, list(wires)))


def _line_of(wire: Segment) -> tuple[int, int, int]:
    """The line ``wire`` lies on, as ``(dx, dy, c)``: the same for every wire on
    it, in either direction. ``dx`` and ``dy`` are its smallest whole step, down
    or, on a level line, to the right."""
    (x1, y1), (x2, y2) = wire
    step = math.gcd(x2 - x1, y2 - y1)
    dx, dy = (x2 - x1) // step, (y2 - y1) // step
    if (dy, dx) < (0, 0):
        dx, dy = -dx, -dy
    return dx, dy, dx * y1 - dy * x1


def _merge_collinear_runs(
    segments: list[tuple[int, int, int, int]],
    node_coords: set[tuple[int, int]],
) -> list[tuple[int, int, int, int]]:
    """Collapse straight runs of collinear wire segments into single segments,
    mirroring LTspice's netlist-time wire merge.

    Wires on one line, diagonal or not, that touch or overlap are one run. A
    wire end breaks the runs through it — stays its own node — when it is a
    pin or a label coordinate (``node_coords``), or when a wire off the run's
    line touches it: a corner, a T-junction, or two ends meeting on another
    wire's interior, where each end joins that wire as a single end on a
    wire's interior does (recorded: ``wire_ends_meeting_on_wire_interior``).
    The ends of wires on the run's own line break nothing, whether two meet
    end to end or one lies inside another that overlaps it (recorded: the
    ``same_instance_overlap`` sheets, whose overlapped pin-to-pin run is
    dropped). This is what makes a *collinear* waypoint disappear: an in-line
    bend leaves only bare vertices on the line, so the run collapses back to
    one segment; a bend that turns a corner leaves the corner vertices as
    breaks, so its segments stay split. Diagonal wires follow the same rules
    (recorded: ``same_instance_diagonal``). Each run is given from its upper
    end to its lower one, a level one from left to right.
    """
    wires: list[tuple[Segment, tuple[int, int, int]]] = []
    for x1, y1, x2, y2 in segments:
        if (x1, y1) != (x2, y2):  # a wire of no length (hand-corrupted) merges with nothing
            wire = ((x1, y1), (x2, y2))
            wires.append((wire, _line_of(wire)))
    lines_at = SegmentIndex(wires).at

    # A pin, a label or a ground flag on a run is a junction, and so is a wire
    # end where a second line passes. Two wires that merely cross are none: no
    # end is there.
    cuts: dict[tuple[int, int, int], set[Point]] = defaultdict(set)
    for point in node_coords:
        for line in lines_at(point):
            cuts[line].add(point)
    for point in {end for wire, _line in wires for end in wire}:
        lines = set(lines_at(point))
        if len(lines) > 1:
            for line in lines:
                cuts[line].add(point)

    def along(point: Point) -> tuple[int, int]:
        """Where a point stands among those of its line: by height, then from
        left to right on a level one."""
        return point[1], point[0]

    spans: dict[tuple[int, int, int], list[tuple[Point, Point]]] = defaultdict(list)
    for (a, b), line in wires:
        spans[line].append((a, b) if along(a) < along(b) else (b, a))
    merged: list[tuple[int, int, int, int]] = []
    for line, on_line in spans.items():
        on_line.sort(key=lambda span: along(span[0]))
        runs: list[tuple[Point, Point]] = []
        for first, last in on_line:
            if runs and along(first) <= along(runs[-1][1]):
                runs[-1] = (runs[-1][0], max(runs[-1][1], last, key=along))
            else:
                runs.append((first, last))
        for first, last in runs:
            inside = {cut for cut in cuts[line] if along(first) < along(cut) < along(last)}
            points = sorted({first, last} | inside, key=along)
            merged += [(*a, *b) for a, b in itertools.pairwise(points)]
    return merged


def _runs_and_drops(
    segments: Iterable[tuple[int, int, int, int]],
    pin_owners: Mapping[Point, Sequence[tuple[Hashable, str]]],
    labels: Iterable[Point],
) -> tuple[list[tuple[int, int, int, int]], list[dict]]:
    """The collinear-merged runs of ``segments``, cut at every pin and label,
    and the runs among them LTspice discards from the exported netlist.

    LTspice drops a wire run whose two ends both land exactly on pins of the
    SAME single component instance (recorded from the ``-netlist`` export of
    LTspice 26 and of LTspice XVII: such a run never reaches the netlist, so the
    two pins stay on separate nodes and the drawn tie has no electrical
    effect). Several runs still get kept, all in the same recordings: a run
    spanning two *different* instances, a same-instance tie that turns a corner
    OUT OF LINE with the two pins, and one with something on it between the
    pins (another part's pin, the end of a wire that leaves the line, a label
    or a ground flag, on its interior or at a vertex). A waypoint that stays
    *collinear* with the pins and has nothing on it does NOT survive — LTspice
    merges the in-line segments back into one and drops it — and neither does
    a run that a second wire on the same line overlaps, from a pin or between
    them. So the segments are collinear-merged (:func:`_merge_collinear_runs`)
    before this check, which is what catches an all-in-line waypoint route and
    an overlapped run as well as the bare direct wire. A net label on one pin
    does not rescue the run.

    Each dropped run is a dict with ``segment`` (the merged ``(x1, y1, x2,
    y2)`` tuple), ``ref`` (the shared instance), and ``pins`` (the two pin
    names on that instance), ordered deterministically. ``pin_owners`` maps each
    pin coordinate to its ``(ref, pin_name)`` owners, and ``labels`` are the
    points of the sheet's labels, ground flags among them.
    """
    runs = _merge_collinear_runs(list(segments), set(pin_owners) | set(labels))
    return runs, _dropped_among(runs, pin_owners)


def _dropped_among(
    runs: list[tuple[int, int, int, int]],
    pin_owners: Mapping[Point, Sequence[tuple[Hashable, str]]],
) -> list[dict]:
    """The runs of :func:`_runs_and_drops` LTspice drops, for runs already merged."""
    dropped: list[dict] = []
    for seg in runs:
        sx1, sy1, sx2, sy2 = seg
        if (sx1, sy1) == (sx2, sy2):
            continue  # defensive: a collapsed/zero-length run is not a tie
        owners_a = pin_owners.get((sx1, sy1), [])
        owners_b = pin_owners.get((sx2, sy2), [])
        if not owners_a or not owners_b:
            continue  # an end is a bare vertex/waypoint, not a pin — kept
        refs_a = {r for r, _ in owners_a}
        refs_b = {r for r, _ in owners_b}
        if len(refs_a | refs_b) != 1:
            continue  # the run bridges two distinct instances — kept
        ref = next(iter(refs_a))
        pin_a, pin_b = owners_a[0][1], owners_b[0][1]
        dropped.append({"segment": seg, "ref": ref, "pins": (pin_a, pin_b)})
    dropped.sort(key=lambda d: (d["ref"], d["segment"]))
    return dropped


SignatureGroup = tuple[frozenset[tuple[str, str]], frozenset[str]]


@dataclass(frozen=True)
class Signature:
    """A sheet as a netlist shows it (:func:`signature`).

    ``groups`` are the nodes, each as the ``(reference, pin name)`` pins on it
    and the names it carries. ``uncompared`` are the open pins whose node no
    recording establishes, as ``(reference, pin name, reason)``; they are in no
    group, so two signatures equal in ``groups`` say nothing about them.
    """

    groups: frozenset[SignatureGroup]
    uncompared: frozenset[tuple[str, str, str]]


def signature(
    pins: Iterable[tuple[Point, tuple[str, str], str]],
    labels: Iterable[tuple[Point, str]],
    segments: Iterable[Segment],
) -> Signature:
    """The circuit a sheet draws, as a netlist would show it: each node as the
    pins on it and the names it carries.

    Every rule above is applied (:func:`nets_by_ltspice`), same-named labels as
    one net among them. A pin with nothing on it is placed where LTspice
    writes it (``Nets.open_node``): with the net of the name it is written as
    (ground for an A-device's), or with that name alone; on a node of its own
    when the exporter numbers it; and in ``uncompared`` when no recording
    shows which. Parts are told apart by reference, which on any sheet
    LTspice netlists names one part. A net with no pin on it is left out,
    since nothing in a netlist shows it. Names are given as :func:`name_key`
    has them, so two spellings of one name, or of ground, compare equal.

    Two sheets with equal signatures connect the same pins and name the same
    nets, wherever their parts and wires are drawn, so an edit meant to change
    only the drawing can be checked by comparing the two. ``pins`` are
    ``(point, (reference, pin name), element letter)``, each part's listed in
    SpiceOrder, as a symbol gives them; ``labels`` are ``(point, text)`` and
    ``segments`` wires as two points each.
    """
    parts: dict[str, int] = {}
    placed = [
        PinAt(
            point, parts.setdefault(reference, len(parts)), order, reference, name, element.upper()
        )
        for order, (point, (reference, name), element) in enumerate(pins)
    ]
    named = [LabelAt(point, index, text) for index, (point, text) in enumerate(labels)]
    nets = nets_by_ltspice(placed, named, list(segments))
    names: dict[Hashable, set[str]] = {}
    for label in named:
        names.setdefault(nets.folded(nets.of_label(label)), set()).add(nets.name_key(label.text))
    net_named = {key: net for net, keys in names.items() for key in keys}
    on_net: dict[Hashable, set[tuple[str, str]]] = {}
    uncompared: set[tuple[str, str, str]] = set()
    for pin in placed:
        node = nets.open_node(pin)
        net: Hashable = nets.folded(nets.of_pin(pin))
        if node is not None and node.unknown is not None:
            uncompared.add((pin.reference, pin.name, node.unknown))
            continue
        if node is not None and node.fixed is not None:
            key = nets.name_key(node.fixed)
            net = net_named.get(key, ("name", key))
            names.setdefault(net, set()).add(key)
        on_net.setdefault(net, set()).add((pin.reference, pin.name))
    return Signature(
        frozenset(
            (frozenset(group), frozenset(names.get(net, ()))) for net, group in on_net.items()
        ),
        frozenset(uncompared),
    )


# ---------------------------------------------------------------------------
# LTspice's nets
# ---------------------------------------------------------------------------


def nets_by_ltspice(
    pins: Sequence[PinAt], labels: Sequence[LabelAt], wires: Sequence[Segment]
) -> Nets:
    """The nets LTspice's netlister makes of a sheet with ``pins``, ``labels``
    and ``wires``, by every rule of this module.

    Wires are merged into runs as LTspice merges them, cut at every pin, label
    and junction, and the runs it drops join nothing, though anything put
    inside one would keep it (``Nets.dropped_at``). Of
    one part's pins on a point with no wire or label there, only the last in
    SpiceOrder joins what else is on the point. Names compare as
    :func:`name_key` has them.
    """
    pins_at: dict[Point, list[PinAt]] = {}
    for pin in pins:
        pins_at.setdefault(pin.point, []).append(pin)
    labelled = {label.point for label in labels}
    owners = {point: [(pin.part, pin.name) for pin in here] for point, here in pins_at.items()}
    runs, drops = _runs_and_drops([(a[0], a[1], b[0], b[1]) for a, b in wires], owners, labelled)
    gone = {drop["segment"] for drop in drops}
    kept = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in runs if (x1, y1, x2, y2) not in gone]
    find, members = _join([*pins_at, *labelled], kept)
    point_nets = {
        point: net for net, root in enumerate(sorted(members)) for point in members[root]
    }
    fresh = itertools.count(len(members))
    by_point: dict[PinAt, int] = {}
    for point, here in pins_at.items():
        last: dict[int, PinAt] = {}
        if len(here) > 1 and point not in labelled and len(members[find(point)]) == 1:
            # Nothing but pins here: each part's last pin in SpiceOrder touches
            # the others, and its other pins on the point touch nothing.
            last = {pin.part: pin for pin in sorted(here, key=lambda one: one.order)}
        for pin in here:
            alone = bool(last) and last[pin.part] is not pin
            by_point[pin] = next(fresh) if alone else point_nets[point]
    pin_nets = {pin: by_point[pin] for pin in pins}

    def end(point: Point, part: int, name: str) -> PinAt:
        return next(pin for pin in pins_at[point] if pin.part == part and pin.name == name)

    dropped = [
        DroppedRun(
            ((x1, y1), (x2, y2)),
            (
                end((x1, y1), drop["ref"], drop["pins"][0]),
                end((x2, y2), drop["ref"], drop["pins"][1]),
            ),
        )
        for drop in drops
        for x1, y1, x2, y2 in [drop["segment"]]
    ]
    label_nets = {label: point_nets[label.point] for label in labels}
    run_nets = [(run, point_nets[run[0]]) for run in kept]
    open_nodes = {pin: open_node_by_ltspice(pin.element) for pin in pins}
    return Nets(pin_nets, label_nets, run_nets, dropped, name_key, open_nodes)


#: The element letters whose open pin LTspice writes as a node of its own,
#: ``NC_`` and a number: every letter some export shows with an ``NC_`` node.
NUMBERED_OPEN_PIN_LETTERS = frozenset("BCDEFGHIJLMOQRSTUVWXZ")


def open_node_by_ltspice(element: str) -> OpenNode:
    """The node LTspice writes for a pin with nothing on it, of a part with
    element letter ``element``: ``0`` for an A-device, exactly as for a pin on
    ground; a numbered ``NC_`` node for a letter in
    :data:`NUMBERED_OPEN_PIN_LETTERS`; else not known. The module docstring
    names the recordings."""
    letter = element.upper()
    if letter == "A":
        return OpenNode(fixed=GROUND)
    if letter in NUMBERED_OPEN_PIN_LETTERS:
        return OpenNode(numbered="NC_")
    return OpenNode(
        unknown=(
            "no recording shows which node LTspice writes for an open pin of a part"
            f" with element letter {letter or '(none)'}"
        )
    )
