"""The node LTspice's export gives each pin of a sheet.

A net with no label has no name on the sheet; LTspice's export names it
(``N001``, or ``NC_01`` for a pin on nothing). The numbering is the exporter's
own, so it is read off an export of the sheet, never predicted. Which kind of
node a pin on nothing gets (``0`` for an A-device's, a numbered ``NC_`` node
for most other letters) is ``Nets.open_node``'s answer, not this module's,
and an export agrees with it. Each part's
card is found by the name the exporter writes for it, and a card lists its
nodes in its symbol's SpiceOrder (recorded: ``symbol-orientation``,
``export-instance-names``, ``export-instance-prefix``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ltspice_mcp.lib.netlist_graph import canon_ref
from ltspice_mcp.lib.spice_lex import iter_by_kind, lex_deck
from ltspice_mcp.lib.spice_lex_views import read_instance
from ltspice_mcp.lib.trace_names import UNLABELLED_NET_RE

#: The name LTspice's export gives a pin on nothing of a part whose open pin
#: ``Nets.open_node`` says is numbered: ``NC_01``, ``NC_02``, ... (recorded:
#: ``net-naming``). An A-device's open pin is written as ``0`` instead.
UNCONNECTED_PIN_NET_RE = re.compile(r"nc_\d+", re.IGNORECASE)


def named_by_export(net: str) -> bool:
    """Whether ``net`` is a name LTspice's export gives a net the sheet names
    nowhere (``N001``, ``NC_01``), which the next export of the sheet may give
    another net. A net inside a block, ``<instance path>/<net>`` in a
    flattened netlist, is read by its own name."""
    name = net.rsplit("/", 1)[-1]
    return bool(UNLABELLED_NET_RE.fullmatch(name) or UNCONNECTED_PIN_NET_RE.fullmatch(name))


def exported_name(reference: str, letter: str) -> str:
    """The name a part's exported card carries, as ``canon_ref`` keys it.

    The exporter puts the part's element letter in front of a name that does
    not start with it (``Load`` is ``R§Load``), and a subcircuit's ``X`` in
    front of every name (``X2`` is ``X§X2`` on LTspice 26, ``XX2`` on XVII).
    """
    name = reference.casefold()
    letter = letter.casefold()
    return letter + name if letter == "x" or not name.startswith(letter) else name


@dataclass(frozen=True)
class ExportedPin:
    """One pin of a sheet's part as an export writes it: the node its card
    gives the pin, and the line that card starts on."""

    reference: str
    pin: str
    node: str
    line: int


def exported_pins(
    export_text: str, parts: Sequence[tuple[str, str, Sequence[str]]]
) -> list[ExportedPin]:
    """Each pin's node in ``export_text``, in the order of the cards, and in
    SpiceOrder on each card.

    ``parts`` are ``(reference, element letter, pin names in SpiceOrder)``. A
    card may hold more nodes than the part has pins (a three-pin MOSFET symbol
    is written with its source again as the bulk), and the first are the
    pins'. A part is left out when the export has no card of its name, or one
    with fewer nodes than pins (an ``R`` prefix on a four-pin block symbol
    writes two). A node keeps the spelling the card gives it: LTspice reads
    ``out`` and ``OUT`` as one node and writes each label's own.
    """
    wanted = {
        exported_name(reference, letter): (reference, pins) for reference, letter, pins in parts
    }
    found: list[ExportedPin] = []
    # Top-level cards only: a child sheet's parts are inside .subckt bodies.
    # The cards LTspice reads, as every reader of a deck has them: an export's
    # first line is its title.
    for card in iter_by_kind(lex_deck(export_text).cards, "instance", scope=()):
        part = wanted.get(canon_ref(card.name)) if card.name else None
        if part is None or (line := read_instance(card)) is None:
            continue
        reference, pins = part
        if len(line.nodes) < len(pins):
            continue
        found.extend(
            ExportedPin(reference, pin, node, card.line_start)
            for pin, node in zip(pins, line.nodes, strict=False)
        )
    return found


def exported_pin_nodes(
    export_text: str, parts: Sequence[tuple[str, str, Sequence[str]]]
) -> dict[tuple[str, str], str]:
    """Each pin's node in ``export_text``: ``(reference, pin name) -> node``
    (:func:`exported_pins`)."""
    return {(pin.reference, pin.pin): pin.node for pin in exported_pins(export_text, parts)}
