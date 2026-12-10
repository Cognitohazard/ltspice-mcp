"""inspect — the consolidated read-only UNDERSTAND surface.

One tool answers a batch of independent read-only ``queries`` about the server
and the circuits it can reach. Each query names one supported kind:

* ``capabilities`` — detected simulators + dialects and whether a run can
  select each (``selectable``, with the ``refusal`` when this host cannot run
  that family), exporter presence, job persistence, the sandbox
  (``allowed_paths``, null when none is set), the active
  profile and which of the two tool listings this session was served, the
  configured limits, the linter version, and ``diagnostics``: the startup
  notes (bad configured simulator path, a requested simulator that fell back, WSL
  auto-detection) that say whether this server started degraded. Pulled from
  ``state``/``config``/``lint_rules``; nothing is probed.
* ``symbols`` — the legal ``.asy`` symbol names and the resolution-order
  precedence they resolve through. A ``path`` adds that schematic's own
  directory to the front of the reported precedence.
* ``symbol`` — one symbol's pin positions per rotation (``R0``…``M270``), or
  at the one ``rotation`` names, bounding box, and origin (the ``symbol_info``
  geometry internals), with its ``SymbolType`` and every ``SYMATTR`` it carries (``Prefix``, ``SpiceModel``,
  ``Value``, ``SpiceLine``, ``ModelFile``...): the model and parameters an
  instance of it is netlisted with.
* ``net`` — everything on a net. On a ``.asc`` this is a geometric trace
  (``trace_net`` internals: pins, wire vertices, labels, shorts); an ``[x, y]``
  on a wire's interior traces that wire and reports it as ``snapped_to_wire``. On a
  ``.cir``/``.net``/``.sp`` netlist it is card-membership — which of the deck's
  own element cards (not those in a ``.subckt`` body) reference the node, its
  name compared without case and ``gnd`` read as node 0 — carrying **no
  geometry** at all.
* ``components`` — the component list (``detail:"list"``) or full per-component
  detail (``detail:"full"``) of any circuit file.
* ``hierarchy`` — bounded netlist instance expansion, scoped ports, numeric
  facts and backend addresses from captured active dependencies. See
  ``lib/hierarchy.py`` for supported grammar and explicit refusal boundaries.
  An ngspice query adds ``ngspice_check``, the resolved values compared with
  ngspice's own reading of the deck (``lib/hierarchy_check.py``).
* ``results`` — RAW plot inventory, selected signal descriptors and axisless
  quantities, or detached log measurements/native print rows. Pages bind the
  captured snapshot; RAW reads accept explicit plot/dialect selection.

On a netlist, ``net`` and ``components`` add ``warnings`` when the lexer had to
guess about the deck (an unclosed ``.SUBCKT``, an ``.ENDS`` matching nothing, a
stray continuation) — the answer was read from cards that mean something other
than the file says, and the key is absent when it read cleanly. On a netlist
``net`` also adds one when it reads ``gnd`` as node 0, which ngspice's kiltpsa
mode does not do on every version.

Both circuit kinds report the sheet's ``sha256`` when the target is a ``.asc``
— the token ``edit_schematic`` requires as ``expected_sha256``. Reading it here
is what lets a first edit commit in one call; an edit attempted without it is
refused with the current digest attached, so that path costs one retry rather
than a hunt.
* ``model`` — model/subcircuit lookup: ``search`` fuzzy-matches a ``query``
  in the given ``libs``, or in the detected simulators' own model libraries
  when ``libs`` is omitted; ``enumerate`` lists every model defined in the
  given ``libs``, narrowed to the names containing ``query`` when one is
  given. With a sandbox set, a ``libs`` file may sit inside it or inside one
  of those simulator libraries, so every ``source_path`` a search returns
  reads back.
* ``reference`` — the tools' own branch vocabulary (``tools/reference_index.py``):
  a plain-words ``query`` returns the closest analysis recipes, schematic ops,
  variation kinds, checks and job actions with their field tables (an entry
  two matches of one tool share given once, in ``shared_fields``), and no
  ``query`` returns the table of contents. It is the answer to "which recipe
  gives me phase margin" and to "what does this branch take" on the ``compact``
  tool listing, where per-argument descriptions are not on the wire at all. It
  reads no file and touches no session state.
* ``guide`` — the packaged guide (``lib/guide.py``): with no ``section``, the
  core a session reads first and the index of topic sections and task
  playbooks; with one, that section; with a ``heading`` too, that heading's
  part of it (``lib/guide.py:headings``). It records on the session that the
  guide was read, which retires the one read-the-guide reminder.
* ``simulator_docs`` — the reference documents the simulator's vendor installs
  with it (``lib/simulator_docs.py``): for LTspice 26.1 and later, its own
  account of the keyboard shortcuts, menus, schematic file format, ``.MEAS``
  and waveform viewer. With no ``name`` it lists them; with one it returns
  that document in sections, paged at its headings. They are read from the
  install, never packaged, and are the authority on the program itself where
  the guide is about this server.
* ``open_in_ltspice`` — the documents open in the LTspice windows on this
  machine, and which is in front in its window: where a request about "this
  circuit" starts when no path was given. A sheet the server may read comes
  with its ``sha256`` and with whether the window's copy differs from the file
  (unsaved changes, or a file that changed after it was opened), which is what
  ``edit_schematic`` refuses on, and where they differ, up to 25 entries a
  side. A document outside the sandbox, when one is
  set, is listed and not read. The documents are paged by ``cursor``. It is
  asked of LTspice itself, through the bridge it ships from
  26.1; where that cannot be reached the query fails, saying why, since
  "nothing is open" would be a different answer. With a ``path`` (and a
  ``pid`` where more than one window has it open) it answers for that one
  sheet instead: every entry where the window's copy differs from the file,
  paged under one cursor bound to the difference itself.

Per-item isolation is the contract: a denied path, a tampered/stale cursor, an
unknown ``kind``, or a malformed query fails **only that item** and carries a
structured ``error``; every other query in the batch still returns. The
paginated kinds (``symbols``/``net``/``components``/``model``) resume through an
opaque, checksummed ``cursor``; a ``.asc`` ``net`` pages two collections — pins
and wire-vertex coordinates — under that one cursor, each advancing by its own
offset, so paging until ``next_cursor`` is null reaches every row of both.

Concurrency discipline (see the contract in ``tools/_base.py``): reading and
parsing (an ``.asc`` read into a ``sheet.Sheet``, netlist lexing, ``.asy`` and
``.lib`` parses, symbol-directory walks) runs in a worker thread. An ``.asc`` is
read once per call, however many of its queries ask about it
(``_sheet_of_file``). Every response is built in the handler coroutine.
"""

from __future__ import annotations

import asyncio
import dataclasses
import difflib
import functools
import hashlib
import sys
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias, overload

from mcp import types
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    Field,
    SkipValidation,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from ltspice_mcp.errors import (
    InvalidCursorError,
    LTSpiceMCPError,
    NetlistError,
    compact_validation_error,
)
from ltspice_mcp.lib import (
    NETLIST_SUFFIX_TEXT,
    NETLIST_SUFFIXES,
    capabilities,
    guide,
    not_shown,
    response_budget,
    services,
    simulator_docs,
    stored_values,
)
from ltspice_mcp.lib import file_stamp as stamps
from ltspice_mcp.lib import simulator as simulator_mod
from ltspice_mcp.lib.asc_document import ROTATIONS, Rotation, is_asc
from ltspice_mcp.lib.connectivity import (
    GROUND,
    fold_case,
    is_ground,
    name_key,
    name_keys,
    named_labels,
)
from ltspice_mcp.lib.continuation import PAGE_CALL, inspect_call
from ltspice_mcp.lib.cursor_codec import canonical_hash
from ltspice_mcp.lib.deck_nodes import settled_node_kind
from ltspice_mcp.lib.decoded_raw import DecodedRaw, TraceDescriptor
from ltspice_mcp.lib.device_names import fold_name
from ltspice_mcp.lib.encoding import (
    EightBitReads,
    keeping_reads,
    note_reads,
    read_circuit_text,
    recording_reads_apart,
    unmatched_name_note,
)
from ltspice_mcp.lib.export_nets import exported_name
from ltspice_mcp.lib.format import cap_note
from ltspice_mcp.lib.hierarchy import (
    HIERARCHY_CALL,
    SUPPORTED_FAMILIES,
    SemanticProfile,
    established_modes,
    load_hierarchy,  # noqa: TID251 - another mode answers only when hierarchy_check confirms it
)
from ltspice_mcp.lib.hierarchy_check import check_hierarchy
from ltspice_mcp.lib.library_manager import (
    LibraryManager,
    model_row,
    parse_library_file_cached,
    rank_models,
)
from ltspice_mcp.lib.lint_rules import linter_version
from ltspice_mcp.lib.log_types import measurement_failed
from ltspice_mcp.lib.ltspice_bridge import BridgeError
from ltspice_mcp.lib.ltspice_window import (
    OpenDesign,
    OpenSheet,
    OpenWindows,
    WindowsUnavailable,
    file_difference,
)
from ltspice_mcp.lib.model_fields import literal_values, model_union
from ltspice_mcp.lib.montecarlo import matches_prefix
from ltspice_mcp.lib.nets import Nets, OpenNode
from ltspice_mcp.lib.ngspice_compat import mode_as_given
from ltspice_mcp.lib.pin_legend import open_node_fields
from ltspice_mcp.lib.presenter import (
    Annotate,
    Answer,
    ListCut,
    Over,
    PageOf,
    Series,
    SourceCheck,
    StoredAnswer,
    check_stamps,
    not_sent,
    present_many,
    split_pointer,
    stamp_sources,
    stored_cursor,
)
from ltspice_mcp.lib.raster import RasterSupport, raster_support
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER, rows
from ltspice_mcp.lib.response_budget import estimate_tokens
from ltspice_mcp.lib.routing import segment_json, wires_through
from ltspice_mcp.lib.schematic_ops import (
    crossing_refused,
    netlist_card_value,
    require_asc,
)
from ltspice_mcp.lib.sheet import Sheet, SheetPart, missing_part, read_sheet_file
from ltspice_mcp.lib.simulator import (
    SIMULATORS,
    current_ngbehavior,  # noqa: TID251 - shows the session's configured mode
    dialect_for_simulator_name,
    family_refusal,
    run_ngbehavior,
    selector_pattern,
    simulator_family,
    simulator_library_roots,
    simulator_remediation,
    simulator_selector,
)
from ltspice_mcp.lib.simulator_build import (
    SimulatorExecutable,
    executable_identity,
)
from ltspice_mcp.lib.spice_lex import (
    AS_WRITTEN,
    INCLUDE_HEADS,
    LexResult,
    SpiceCard,
    SpiceLexError,
    directive_head,
    lex_deck,
    subckt_definitions,
)
from ltspice_mcp.lib.spice_lex_views import (
    InstanceLine,
    SubcktCard,
    global_names,
    repeated_references,
)
from ltspice_mcp.lib.symbol_geometry import compute_placed_geometry, symbol_info_of
from ltspice_mcp.lib.symbol_library import SymbolResolver
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._base import (
    CUT_SCHEMA,
    HINT_SCHEMA,
    LTSPICE_DIFFERENCE_ENTRIES,
    LTSPICE_WINDOW_PROPERTIES,
    MAX_PAGE_SIZE,
    PAGE_OF_SCHEMA,
    PRINTED_ONCE_SCHEMA,
    REPEATED_REFERENCE_SCHEMA,
    RO_ANNOTATIONS,
    SOURCE_CHANGED_SCHEMA,
    SOURCE_NOT_CHECKED_SCHEMA,
    STORED_ANSWER_SCHEMA,
    UNREADABLE_SCHEMA,
    WARNINGS_SCHEMA,
    NotedModel,
    OptionalRawSelectionFields,
    OtherRawFields,
    StrictModel,
    ToolInput,
    caps_without_target,
    declare_output_schema,
    format_response,
    in_automatic_door,
    is_reading_observation,
    open_window_call,
    outcome_of,
    outcome_schema,
    page_answer,
    read_any_page,
    read_page,
    reading_observation,
    recovery_hint,
    refuse_another_source,
    register_page_reader,
    registry,
    reply_payload,
    resolve_response_budget,
    safe_library_path,
    safe_path,
    sandboxed,
    say_over_target,
    window_difference,
)
from ltspice_mcp.tools.reference_index import (
    build_index,
    search_branches,
    shared_view,
    table_of_contents,
)


class TraceNetInput(ToolInput):
    path: str = Field(min_length=1, description="Path to an .asc schematic")
    pin: str | None = Field(
        default=None,
        description=(
            "Pin or net reference to start from: 'Ref.Pin', the pin by name or "
            "1-based SpiceOrder (e.g. 'M1.D', 'X1.2'), 'net:NAME' (e.g. "
            "'net:VDD'), or omit and pass x/y."
        ),
    )
    x: int | None = Field(default=None, description="X coordinate (with y) to trace from")
    y: int | None = Field(default=None, description="Y coordinate (with x) to trace from")


#: The sheets one ``inspect`` call has read, by path and file stamp, each with
#: the digest of the bytes it was read from: the queries of one call on one sheet
#: read and parse it once. ``handle_inspect`` sets it for the call; with none
#: set, every read is a fresh one.
_SHEETS_READ: ContextVar[
    dict[tuple[str, object], tuple[Sheet, str, EightBitReads]] | None
] = ContextVar("_SHEETS_READ", default=None)


async def _sheet_of_file(path: Path, state: SessionState) -> tuple[Sheet, str]:
    """The sheet at ``path`` and the SHA-256 of the bytes it was read from.

    Read from the file, never from the editor an edit in progress may be
    changing, and off the event loop, with the session's symbols. The digest
    is the edit token ``edit_schematic`` takes as ``expected_sha256``, of
    exactly the bytes the answer describes.
    """
    resolver = state.symbols.for_sheet(path)
    memo = _SHEETS_READ.get()
    if memo is None:
        return await asyncio.to_thread(read_sheet_file, path, resolver)
    key = (str(path), await asyncio.to_thread(stamps.file_stamp, str(path)))
    if key not in memo:
        with keeping_reads() as reads:
            sheet, digest = await asyncio.to_thread(read_sheet_file, path, resolver)
        memo[key] = (sheet, digest, reads)
        return sheet, digest
    sheet, digest, reads = memo[key]
    # Each query that uses the sheet read it, as the first did: its 8-bit
    # reading is recorded for that query too.
    note_reads(reads)
    return sheet, digest


@declare_output_schema(
    {
        "type": "object",
        "properties": {
            "start": {
                "type": "object",
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
            },
            "labels": {"type": "array", "items": {"type": "string"}, CUT: ITEMS},
            "pins": {
                "type": "array",
                CUT: ITEMS,
                "items": {
                    "type": "object",
                    "properties": {
                        "reference": {"type": "string"},
                        "pin": {"type": "string"},
                        "x": {"type": "integer"},
                        "y": {"type": "integer"},
                        "open_node": {
                            "type": "string",
                            "description": (
                                "The node LTspice writes for this pin, which has nothing on "
                                "it: a name such as 0, or NC_nn where the exporter numbers it."
                            ),
                        },
                        "open_node_unknown": {
                            "type": "string",
                            "description": (
                                "Why the node LTspice writes for this open pin is not known."
                            ),
                        },
                    },
                },
            },
            "coordinates": {
                "type": "array",
                CUT: ITEMS,
                "items": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                },
            },
            "is_shorted": {"type": "boolean"},
            "snapped_to_wire": {
                "type": "object",
                "description": (
                    "Present when the start point lies on a wire's interior: the "
                    "wire whose net was traced."
                ),
                "properties": {
                    "from": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    },
                    "to": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    },
                },
            },
            "warnings": WARNINGS_SCHEMA,
            "hint": HINT_SCHEMA,
        },
    }
)
async def handle_trace_net(args: TraceNetInput, state: SessionState) -> types.CallToolResult:
    """Trace every pin/label/wire vertex on the net at a pin, label, or (x,y).

    The sheet is read from the file, never from the editor an edit in progress
    may be changing, so a trace shows what the file holds.
    """
    asc_path = safe_path(args.path, state)
    require_asc(asc_path)
    sheet, _digest = await _sheet_of_file(asc_path, state)
    # The nets as LTspice netlists them, labels of one name as one net, so a
    # trace answers "what's on net X" on label-wired sheets too. They are kept
    # on the sheet for the call's other queries; grouping a large sheet is
    # slow, so it runs off the event loop.
    await asyncio.to_thread(lambda: (sheet.net_points, sheet.named_nets))
    nets = sheet.nets

    if args.pin is not None and args.pin.startswith("net:"):
        # A net: reference legitimately matches many same-name FLAGs — the
        # normal case on label-wired schematics (one FLAG per pin) — and a name
        # matches its labels in any case, ground every ground flag. They are
        # one net, so seed from any matching label (lowest, for determinism).
        net_name = args.pin[4:]
        key = nets.name_key(net_name)
        first = min(
            (label for label in sheet.net_labels if nets.name_key(label.text) == key),
            key=lambda label: label.point,
            default=None,
        )
        if first is None:
            # The net query's refusal of a name on no net, in the parts and
            # order of a netlist's (_deck_node): the file is sound, the name
            # names nothing in it.
            labels = list(dict.fromkeys(label.text for label in sheet.net_labels))
            message = f"Net label '{net_name}' not found in schematic.{_did_you_mean(net_name, labels)}"
            if labels:
                shown = ", ".join(labels[:_NODES_LISTED])
                more = len(labels) - _NODES_LISTED
                message += f" Its labels are {shown}" + (f" and {more} more." if more > 0 else ".")
            message += (
                " Add it with the add_net_label op of edit_schematic first, or trace a "
                "component pin / coordinate."
            )
            note = unmatched_name_note(net_name, [asc_path])
            raise _QueryError("not_found", message if note is None else f"{message} {note}")
        x, y = first.point
        net = nets.of_label(first)
    elif args.pin is not None:
        # A pin answers its own net, which one of a part's pins stacked on a
        # point may hold alone. A part the sheet does not hold is refused as
        # not_found, as a netlist refuses a card it does not hold: the file
        # is sound.
        reference = args.pin.rsplit(".", 1)[0]
        if "." in args.pin and not sheet.parts_named(reference):
            raise _QueryError(
                "not_found",
                str(missing_part(reference, (part.reference for part in sheet.parts), asc_path)),
            )
        pin = sheet.net_pin(args.pin)
        x, y = pin.point
        net = nets.of_pin(pin)
    elif args.x is not None and args.y is not None:
        x, y = args.x, args.y
        net = _net_at(sheet, (x, y))
    else:
        raise NetlistError("A net query needs either 'pin' or both 'x' and 'y'.")

    root = nets.folded(net)
    coords = sheet.net_points.get(root, ())
    snapped: tuple[int, int, int, int] | None = None
    if (x, y) not in sheet.drawn_points:
        # A point on a wire's interior is on that wire's net, since LTspice
        # joins anything placed there; say which wire, one with an end on it.
        on_net = set(coords)
        snapped = next(
            wire
            for wire in wires_through((x, y), sheet.wires)
            if wire[:2] in on_net or wire[2:] in on_net
        )

    # The net's names as every view of a pin's net gives them: each label's
    # text, every spelling of a name among them (NamedNets.texts).
    labels = sheet.named_nets.texts(root)
    pins = sorted(
        (
            {
                "reference": pin.reference,
                "pin": pin.name,
                "x": pin.point[0],
                "y": pin.point[1],
                **open_node_fields(nets.open_node(pin)),
            }
            for pin in nets.pins_on(net)
        ),
        key=lambda p: (p["reference"], p["pin"]),
    )
    named = sorted(named_labels(labels))
    # Two spellings of one name are one name, not a short.
    is_shorted = len(name_keys(named)) > 1

    warnings = sheet.unread_notes(
        "this trace",
        "anything it connects is not followed",
        "anything they connect is not followed",
    )
    # A wire straight between two pins of one part is drawn joining them, so
    # say that LTspice drops it wherever it touches this net.
    warnings += [
        " and ".join(end.qualified_name for end in run.ends)
        + " are joined by a wire straight between two pins of the same component; "
        "LTspice drops that wire from the netlist, so it joins nothing. Reroute the "
        "wire to bend out of line with the two pins, or label both pins with the same "
        "net name."
        for run in nets.dropped
        if any(nets.folded(nets.of_pin(end)) == root for end in run.ends)
    ]

    data: dict = {
        "start": {"x": x, "y": y},
        "labels": sorted(labels),
        "pins": pins,
        "coordinates": [{"x": cx, "y": cy} for cx, cy in coords],
        "is_shorted": is_shorted,
    }
    if snapped is not None:
        data["snapped_to_wire"] = segment_json(snapped)
    if warnings:
        data["warnings"] = warnings
    hints = [
        f"{pin.qualified_name} has nothing on it on the sheet; LTspice writes it as node "
        "0, exactly as it writes a pin on ground, so it simulates as a pin on ground."
        for pin in nets.pins_on(net)
        if _written_as_ground(nets.open_node(pin))
    ]
    if any(is_ground(label) for label in labels):
        hints += _also_written_as_ground(nets)
    if hints:
        data["hint"] = " ".join(hints)

    return format_response(data)


def _written_as_ground(node: OpenNode | None) -> bool:
    return node is not None and node.fixed is not None and is_ground(node.fixed)


#: How many of the pins LTspice writes as node 0 a trace of ground names.
_GROUND_PINS_NAMED = 10


def _also_written_as_ground(nets: Nets) -> list[str]:
    """The hint of a trace of ground: the pins with nothing on them that
    LTspice writes as node 0 too, which the sheet's wiring does not join."""
    pins = sorted(
        (pin for pin in nets.pins if _written_as_ground(nets.open_node(pin))),
        key=lambda pin: (pin.reference, pin.order),
    )
    if not pins:
        return []
    named = ", ".join(pin.qualified_name for pin in pins[:_GROUND_PINS_NAMED])
    if len(pins) > _GROUND_PINS_NAMED:
        named += "; " + cap_note(
            _GROUND_PINS_NAMED,
            len(pins),
            "pins",
            'verify_circuit(path=..., checks=["layout"]) lists every one in its '
            "a_device_open_pins findings",
        )
    counted = (
        "1 A-device pin with nothing on it"
        if len(pins) == 1
        else f"{len(pins)} A-device pins with nothing on them"
    )
    return [
        f"LTspice also writes node 0 for {counted} ({named}), exactly as it writes a pin "
        "on ground; the sheet draws no connection to " + ("it." if len(pins) == 1 else "them.")
    ]


def _net_at(sheet: Sheet, point: tuple[int, int]) -> int:
    """The one net, labels of one name as one, that a trace from ``point``
    follows. Refuses a point on no net, and a point on several, saying why."""
    nets = sheet.nets
    found = {nets.folded(net) for net in nets.nets_at(point)}
    if len(found) == 1:
        return found.pop()
    x, y = point
    if not found and (dropped := nets.dropped_at(point)):
        a, b = (end.qualified_name for end in dropped[0].ends)
        raise NetlistError(
            f"({x},{y}) lies inside the wire from {a} to {b}, which runs straight between "
            f"two pins of one component; LTspice drops that wire from the netlist, so "
            f"the point is on no net. Trace {a} or {b}."
        )
    if not found:
        raise NetlistError(
            f"Nothing found at ({x},{y}): no component pin, net label or wire "
            "touches it. Use inspect(queries=[{'kind': 'components', 'path': ...}]) to "
            "inspect the layout."
        )
    here = nets.pins_at(point)
    if len({nets.folded(nets.of_pin(pin)) for pin in here}) > 1:
        raise NetlistError(
            f"({x},{y}) holds {', '.join(pin.qualified_name for pin in here)}, which "
            f"LTspice puts on {len(found)} separate nets: of a component's pins on one "
            f"point with no wire or label there, only the last in SpiceOrder joins what "
            f"else is there. Trace one of the pins by name."
        )
    raise crossing_refused(
        point, wires_through(point, sheet.wires), "Trace from an end of the wire you mean."
    )


# Every rotation LTspice can place a symbol at, in a stable reported order.


def _dwell_report() -> dict[str, float]:
    """The dwell defaults and caps, read off what enforces them: the
    run_experiments ``execution.wait_s`` and jobs ``wait`` ``timeout_s`` fields
    and the caps their handlers hold them to.

    Imported here, at report time, rather than at module load: inspect stays
    free of the run and jobs modules' import, and by the time a report is
    asked for every tool is loaded anyway.
    """
    from ltspice_mcp.tools import experiments, jobs

    return {
        "run_experiments_wait_default_s": experiments.ExperimentExecution.model_fields[
            "wait_s"
        ].default,
        "run_experiments_wait_max_s": experiments.SUBMISSION_DWELL_CAP_S,
        "jobs_wait_default_s": jobs.JobsWaitInput.model_fields["timeout_s"].default,
        "jobs_wait_max_s": experiments.JOBS_WAIT_CAP_S,
    }


# ---------------------------------------------------------------------------
# Query models — a sealed discriminated union on ``kind``
# ---------------------------------------------------------------------------


_CURSOR_DESCRIPTION = (
    "A cut's 'next' (or 'next_cursor') from an earlier reply to this same query; "
    "echo it back unmodified. It reads on in the answer stored when the query "
    "was first sent, and a page says when a file it was read from has changed."
)

#: Most rows one results page carries; a larger limit is served at it.
RESULTS_LIMIT_CAP = 100

#: The capabilities report's top-level keys, which are what ``fields`` selects.
#: ``tests/test_inspect_tools.py`` holds it equal to what ``_do_capabilities``
#: returns, so a key added to one and not the other fails there.
CapabilityField: TypeAlias = Literal[
    "config_path",
    "python",
    "simulators",
    "named_executables",
    "default_simulator",
    "exporter_available",
    "render",
    "open_window_sync",
    "dialects",
    "simulator_capabilities",
    "diagnostics",
    "ngbehavior",
    "persist_jobs",
    "allowed_paths",
    "tool_profile",
    "python_api",
    "tool_listing",
    "limits",
    "linter_version",
]


class CapabilitiesQuery(StrictModel):
    """What this server can do: detected simulators with their executables, last
    reported builds and raw dialects, which a run can select and what each can
    do here; the named executables, whether the .asc exporter is available,
    job persistence, the sandbox, the configured limits, and the linter
    version."""

    kind: Literal["capabilities"]
    fields: list[CapabilityField] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Return only these keys, e.g. ['allowed_paths', 'config_path'] after "
            "a config edit. Omit for the whole report."
        ),
    )


class SymbolsQuery(StrictModel):
    """The .asy symbol names that resolve, and the directory precedence they
    resolve through. Ask it before an add_component op to learn the name to
    place, and after a symbol_unresolved failure to see what this box has."""

    kind: Literal["symbols"]
    path: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional schematic whose own directory is put at the front of the "
            "reported precedence — pass it to see what that sheet would resolve."
        ),
    )
    filter: str | None = Field(
        default=None,
        description="Case-insensitive substring; only symbol names containing it are returned.",
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)


class SymbolQuery(StrictModel):
    """One symbol's geometry: pin positions at every rotation, or at the one
    asked for, bounding box, and origin. The pins reported for a rotation are
    where they land when the part is placed at it."""

    kind: Literal["symbol"]
    name: str = Field(
        min_length=1,
        description="Symbol name without the .asy extension, e.g. 'res', 'nmos4'.",
    )
    path: str | None = Field(
        default=None,
        min_length=1,
        description="Optional schematic whose directory is searched first, for a sheet-local symbol.",
    )
    rotation: Rotation | None = Field(
        default=None,
        description="One placement, as edit_schematic names it; omit it for all eight.",
    )


#: The circuit file a net or components query reads.
_CIRCUIT_PATH_DESCRIPTION = f"The .asc schematic, or {NETLIST_SUFFIX_TEXT} netlist, to read."


class NetQuery(StrictModel):
    """Everything on one net. On a .asc this is a geometric trace — pins, wire
    vertices, net labels, and whether two labels short the net. On a netlist it
    is card membership, with no geometry."""

    kind: Literal["net"]
    path: str = Field(min_length=1, description=_CIRCUIT_PATH_DESCRIPTION)
    at: str | list[int] = Field(
        description=(
            "Where the net is: 'REF.PIN', PIN a pin name or 1-based SpiceOrder "
            "(e.g. 'M1.D', 'X1.2'), 'net:NAME' or a bare net name, or [x, y]; "
            "on a netlist, which has no geometry, PIN is a terminal number and "
            "a coordinate is rejected."
        )
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)

    @model_validator(mode="after")
    def _valid_at(self) -> NetQuery:
        if isinstance(self.at, list):
            if len(self.at) != 2:
                raise ValueError("'at' as coordinates must be exactly [x, y]")
        elif not self.at.strip():
            raise ValueError("'at' must be 'REF.PIN', 'net:NAME', or [x, y]")
        return self


#: One filter rule for both kinds that list references. On ``hierarchy`` it
#: reads each instance's own reference, the last segment of its path.
_PREFIX_DESCRIPTION = (
    "Keep only references starting with this, case-insensitively: 'M' for "
    "every MOSFET, 'LX' for LX1, LX2…. Plain text, not a glob."
)


class ComponentsQuery(StrictModel):
    """The components of a .asc schematic or a netlist."""

    kind: Literal["components"]
    path: str = Field(min_length=1, description=_CIRCUIT_PATH_DESCRIPTION)
    prefix: str | None = Field(
        default=None,
        description=_PREFIX_DESCRIPTION
        + " On a .asc, a part's reference here is its netlist name, which starts"
        " with its element letter.",
    )
    detail: Literal["list", "full"] = Field(
        default="list",
        description=(
            "'list' returns reference and value only; 'full' adds nodes, model "
            "and params on a netlist, and symbol, position, rotation, pins and "
            "bounding box on a schematic."
        ),
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)


class HierarchyQuery(StrictModel):
    """Resolve repeated netlist instances, ports, parameters and backend device addresses."""

    kind: Literal["hierarchy"]
    path: str = Field(
        min_length=1, description=f"Netlist {NETLIST_SUFFIX_TEXT}; export a schematic first."
    )
    simulator: str = Field(
        pattern=selector_pattern(sorted(SUPPORTED_FAMILIES)),
        description=(
            "Offline semantic backend; installation is not required. 'ltspice:<name>' "
            "spells names for that named build."
        ),
    )
    ngbehavior: str | None = Field(
        default=None,
        max_length=32,
        description="ngspice compatibility mode; defaults to the configured effective mode.",
    )
    instance: list[Annotated[str, Field(min_length=1, max_length=256)]] | None = Field(
        default=None,
        min_length=1,
        max_length=33,
        description="Exact reference segments selecting a subtree, matched case-insensitively.",
    )
    prefix: str | None = Field(default=None, description=_PREFIX_DESCRIPTION)
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)

    @property
    def family(self) -> Literal["ltspice", "ngspice"]:
        return "ltspice" if self.simulator.partition(":")[0] == "ltspice" else "ngspice"

    @field_validator("ngbehavior")
    @classmethod
    def _as_given(cls, value: str | None) -> str | None:
        return None if value is None else mode_as_given(value)

    @model_validator(mode="after")
    def _profile(self) -> HierarchyQuery:
        if self.family == "ltspice" and self.ngbehavior is not None:
            raise ValueError("ngbehavior is only valid for ngspice")
        return self


class ModelQuery(StrictModel):
    """Find a .model or .subckt definition — by fuzzy name match, or by listing
    everything the given libraries define. Ask it when a run failed on a model
    the deck names, or to get a part's exact spelling before writing it in."""

    kind: Literal["model"]
    mode: Literal["search", "enumerate"] = Field(
        description=(
            "'search' fuzzy-matches 'query' and requires it; 'enumerate' lists "
            "every model in 'libs', or with 'query' those whose name contains it."
        )
    )
    query: str | None = Field(
        default=None,
        description="Part name or fragment; required by 'search', a name filter for 'enumerate'.",
    )
    libs: list[str] | None = Field(
        default=None,
        description=(
            "Library files to read: required by 'enumerate', optional for "
            "'search', which searches the simulator's own libraries when omitted."
        ),
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)

    @model_validator(mode="after")
    def _mode_requirements(self) -> ModelQuery:
        if self.mode == "search" and not self.query:
            raise ValueError("model search requires 'query'")
        if self.mode == "enumerate" and not self.libs:
            raise ValueError("model enumerate requires 'libs'")
        return self


class ResultsQuery(OptionalRawSelectionFields, OtherRawFields, NotedModel):
    """RAW inventory or detached log facts with snapshot-bound pages."""

    kind: Literal["results"]
    view: Literal["plots", "signals", "table", "measurements", "native_tables"] = "plots"
    path: str | None = Field(
        default=None,
        min_length=1,
        description="RAW path for plots/signals/table, log path for measurements/native_tables; pass this or job_id.",
    )
    job_id: str | None = Field(default=None, min_length=1)
    run_index: int = Field(default=0, strict=True, ge=0)
    case_id: str | None = None
    prefix: str | None = Field(
        default=None,
        description="Literal signal, measurement or native quantity prefix; omitted lists all.",
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)
    limit: int = Field(
        default=RESULTS_LIMIT_CAP, ge=1, description=f"Held to {RESULTS_LIMIT_CAP}."
    )

    @model_validator(mode="after")
    def _hold_limit(self) -> ResultsQuery:
        self.hold_to_cap("limit", RESULTS_LIMIT_CAP)
        return self

    @model_validator(mode="after")
    def _source(self) -> ResultsQuery:
        if (self.path is None) == (self.job_id is None):
            raise ValueError("provide exactly one of path or job_id")
        if self.path is not None and (
            refusal := services.run_selectors_beside_path(
                run_index=self.run_index, case_id=self.case_id, other_raw=self.other_raw
            )
        ):
            raise ValueError(refusal)
        if self.view == "plots" and self.prefix is not None:
            raise ValueError("prefix does not apply to plot inventory")
        if self.view in ("measurements", "native_tables") and (
            self.plot_index is not None or self.other_raw is not None
        ):
            raise ValueError("log views do not select a RAW plot or an other_raw")
        return self


class ReferenceQuery(NotedModel):
    """Look up this server's tool vocabulary — each tool's own arguments, plus
    analysis recipes, schematic ops, variation kinds, query kinds, checks and
    job actions — with every field's type, default and units."""

    kind: Literal["reference"]
    query: str | None = Field(
        default=None,
        description=(
            "What you are trying to measure or do, in plain words: 'phase "
            "margin', 'connect two pins'. Omit it for the table of contents: "
            "every branch name and one line, no fields."
        ),
    )
    limit: int = Field(
        default=5,
        ge=1,
        description=(
            "How many of the closest matches to return, with their field tables; an "
            "entry two matches of one tool share is given once, in shared_fields."
        ),
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)


class GuideQuery(StrictModel):
    """Read the guide: its core and index, or one topic section or task playbook."""

    kind: Literal["guide"]
    section: str | None = Field(
        default=None,
        description=(
            "A name from the core's index ('ltspice', 'bench-craft'). "
            "Omit it for the core and the index."
        ),
    )
    heading: str | None = Field(
        default=None,
        min_length=1,
        description="One heading of the section, in any case: returns that part alone.",
    )

    @model_validator(mode="after")
    def _heading_in_a_section(self) -> GuideQuery:
        if self.heading is not None and self.section is None:
            raise ValueError(guide.HEADING_NEEDS_SECTION)
        return self


class SimulatorDocsQuery(StrictModel):
    """The simulator vendor's own reference documents (LTspice 26.1 and later):
    keyboard shortcuts, menus, the .asc format, .MEAS, the waveform viewer."""

    kind: Literal["simulator_docs"]
    name: str | None = Field(
        default=None,
        description="A listed document, e.g. 'MEAS-REFERENCE.md'; omit it for the list.",
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)


class OpenInLtspiceQuery(StrictModel):
    """List the sheets and netlists open in LTspice windows, and which is in
    front; with a path, every entry where its window copy differs from the file."""

    kind: Literal["open_in_ltspice"]
    path: str | None = Field(
        default=None,
        min_length=1,
        description="A .asc sheet: read its window copy's difference in full, paged.",
    )
    pid: int | None = Field(
        default=None, ge=1, description="With path: the LTspice process, if several have it open."
    )
    cursor: str | None = Field(default=None, description=_CURSOR_DESCRIPTION)

    @model_validator(mode="after")
    def _sheet_named(self) -> OpenInLtspiceQuery:
        if self.path is None and self.pid is not None:
            raise ValueError("pid needs path, the sheet whose window it chooses")
        if self.path is not None and _design_kind(self.path) != "schematic":
            raise ValueError(
                "path must be a .asc sheet: only a sheet's window copy is compared with its file"
            )
        return self


class PageQuery(StrictModel):
    """A page of a cut reply of any tool: the reply's cut entry's next."""

    kind: Literal["page"]
    cursor: str = Field(min_length=1, description="A cut entry's next, from any tool's reply.")


Query: TypeAlias = Annotated[
    CapabilitiesQuery
    | SymbolsQuery
    | SymbolQuery
    | NetQuery
    | ComponentsQuery
    | HierarchyQuery
    | ModelQuery
    | ResultsQuery
    | ReferenceQuery
    | GuideQuery
    | SimulatorDocsQuery
    | OpenInLtspiceQuery
    | PageQuery,
    Field(discriminator="kind"),
]

_QUERY_ADAPTER = TypeAdapter(Query)
QUERY_MODELS: tuple[type[BaseModel], ...] = model_union(Query)
SUPPORTED_KINDS: tuple[str, ...] = tuple(
    values[0] for model in QUERY_MODELS if (values := literal_values(model, "kind"))
)
_SUPPORTED_KIND_SET = frozenset(SUPPORTED_KINDS)


class _QueryError(Exception):
    """A per-item failure carrying a structured error code (isolated to one query)."""

    def __init__(self, code: str, message: str, *, supported: list[str] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.supported = supported


def _validate_query(data: Any) -> Query:
    """Validate one query; an unknown ``kind`` raises with the supported list."""
    if isinstance(data, dict):
        kind = data.get("kind")
        if kind not in _SUPPORTED_KIND_SET:
            raise _QueryError(
                "unsupported_variant",
                f"unsupported query kind {kind!r}; supported kinds: {', '.join(SUPPORTED_KINDS)}",
                supported=list(SUPPORTED_KINDS),
            )
    return _QUERY_ADAPTER.validate_python(data)


class InspectInput(ToolInput):
    queries: list[SkipValidation[Query]] = Field(
        min_length=1,
        max_length=64,
        description=(
            "Independent read-only lookups, 1-64 per call, each tagged by its "
            "'kind'. Batch freely: they share one round trip and are isolated, "
            "so a bad path, cursor or kind fails only its own item."
        ),
    )
    budget: int | None = Field(
        default=None,
        ge=response_budget.BUDGET_MIN_TOKENS,
        description=response_budget.BUDGET_DESCRIPTION,
    )

    # SkipValidation keeps the strict discriminated union in the published JSON
    # Schema while letting the handler validate each query independently, so a
    # single malformed item fails only itself (per-item isolation).


# ---------------------------------------------------------------------------
# Whole collections — each kind computes its complete answer once; the
# presenter cuts its lists to the reply's target (``handle_inspect``).
# ---------------------------------------------------------------------------


def _whole(items: Sequence[Any]) -> dict[str, Any]:
    """``items`` as one complete collection, in the shape ``_page_meta`` reads."""
    rows = list(items)
    return {
        "items": rows,
        "total": len(rows),
        "returned": len(rows),
        "truncated": False,
        "primary_truncated": False,
    }


def _whole_pair(primary: Sequence[Any], secondary: Sequence[Any]) -> dict[str, Any]:
    """An item's two complete collections, in the shape ``_page_meta`` reads."""
    first, second = _whole(primary), _whole(secondary)
    return {
        **first,
        "secondary_items": second["items"],
        "secondary_total": second["total"],
        "secondary_returned": second["returned"],
        "secondary_truncated": False,
    }


#: Per-collection restatement keys: collection name → the ``data`` keys that
#: repeat its total, its returned count, and (where one exists) its truncation
#: flag. Declared beside the handlers that emit them so a collector recomputing
#: those counters cannot drift from what a page actually carries.
COLLECTION_COUNTERS: dict[str, tuple[str | None, str, str | None]] = {
    "symbols": ("total", "returned", None),
    "members": ("total_members", "returned", None),
    "pins": ("total_pins", "returned", None),
    "coordinates": ("total_coordinates", "returned_coordinates", "coordinates_truncated"),
    "components": ("total", "returned", None),
    "instances": ("total", "returned", None),
    "results": ("total", "returned", None),
    "docs": ("total", "returned", None),
    "sections": ("total", "returned", None),
    # A lookup's total counts every branch matched, beyond its limit: a cut
    # of the matches changes only what was sent.
    "matches": (None, "returned", None),
}


def _page_meta(page: dict[str, Any], primary: str, secondary: str | None = None) -> dict[str, Any]:
    """The paged-collection facts surfaced in each item's ``page`` field.

    ``primary`` and ``secondary`` are the data keys this page carries, named
    rather than positional so the two cannot be swapped into each other's
    counters. The top-level counters describe BOTH: a ``.asc`` net pages pins and
    wire-vertex coordinates under one cursor, and pins-only counters read
    ``returned == total`` while hundreds of coordinates are still unfetched.
    Summed instead, ``truncated`` implies ``returned < total`` on every page, and
    ``collections`` says which collection is the one that continues.

    ``collections`` is there for an item that pages one collection too: it is
    what names the data key the cursor pages, which the kind alone does not
    (a ``results`` page holds ``plots``, ``signals`` or ``table`` by view, a
    ``simulator_docs`` page ``docs`` or ``sections``), and what the Python
    API's collector joins pages by.
    """
    collections: dict[str, dict[str, Any]] = {
        primary: {
            "total": page["total"],
            "returned": page["returned"],
            "truncated": page["primary_truncated"],
        }
    }
    if secondary is not None:
        collections[secondary] = {
            "total": page["secondary_total"],
            "returned": page["secondary_returned"],
            "truncated": page["secondary_truncated"],
        }
    meta: dict[str, Any] = {
        "total": sum(c["total"] for c in collections.values()),
        "returned": sum(c["returned"] for c in collections.values()),
        "truncated": page["truncated"],
    }
    meta["collections"] = collections
    return meta


# ---------------------------------------------------------------------------
# capabilities
# ---------------------------------------------------------------------------


def _gated_tool_report(name: str, state: SessionState) -> dict[str, Any]:
    """Whether this session serves a gated tool, and the config line that
    decides it — read off the registration's own gate."""
    from ltspice_mcp.config import config_key

    gate = registry.gate_of(name)
    return {
        "enabled": name in state.tool_dispatch,
        "config_key": config_key(gate) if gate is not None else None,
        "restart_required": True,
    }


def _python_runtime_facts() -> dict[str, Any]:
    """The interpreter this server runs in, and whether it will still exist.

    An agent that wants the Python API (``from ltspice_mcp.api import
    Api``) must pick an interpreter that has the package — this one. The
    install kind is the durability fact: a uvx cache environment is rebuilt
    per invocation and may vanish, while pipx/venv/system interpreters are
    stable paths worth writing into a script.
    """
    import ltspice_mcp

    executable = sys.executable
    normalized = executable.replace("\\", "/")
    if "/pipx/venvs/" in normalized:
        kind = "pipx"
    elif "/.cache/uv/" in normalized or "/uv/cache/" in normalized or "/Caches/uv/" in normalized:
        kind = "uvx-cache"
    elif sys.prefix != sys.base_prefix:
        kind = "venv"
    else:
        kind = "system"
    return {
        "executable": executable,
        "install_kind": kind,
        "ephemeral": kind == "uvx-cache",
        "package_location": str(Path(ltspice_mcp.__file__).resolve().parent),
    }


def _build_facts(
    state: SessionState, cls: type, executable: SimulatorExecutable | None
) -> dict[str, Any]:
    """What one simulator class runs: its last reported build, its dialect, and
    the program it launches."""
    reported = services.reported_version(state, executable)
    info: dict[str, Any] = {
        # What a run on this same executable said about itself; nothing
        # is launched to ask. Null until one has run.
        "version": reported[0] if reported else None,
        "version_source": reported[1] if reported else None,
        "dialect": dialect_for_simulator_name(cls.__name__),
    }
    if executable is not None:
        # The simulator itself, not its launcher: under Wine the command
        # starts with "wine".
        info["executable"] = executable.path
        info["executable_sha256"] = executable.sha256
    return info


def _selection_facts(cls: type) -> dict[str, Any]:
    """Whether run_experiments' execution.simulator may name this simulator:
    being detected is not enough when this host cannot run its family at all,
    and then ``refusal`` says why."""
    refusal = family_refusal(simulator_family(cls))
    if refusal is None:
        return {"selectable": True}
    return {"selectable": False, "refusal": refusal}


def _do_capabilities(
    state: SessionState,
    raster: RasterSupport,
    executables: Mapping[str, SimulatorExecutable | None],
) -> dict[str, Any]:
    """The capabilities report. ``raster`` and ``executables`` (the
    ``executable_identity`` of each available simulator and named executable,
    by family name or selector) are computed off the loop by the caller."""
    simulators: dict[str, Any] = {}
    for name, cls in state.available_simulators.items():
        simulators[name] = {
            "available": True,
            **_selection_facts(cls),
            "default": cls is state.default_simulator,
            **_build_facts(state, cls, executables.get(name)),
        }
    # Every known-but-undetected simulator appears with the exact keys that
    # would turn it on — the config self-diagnosis surface. Detection runs at
    # startup, so a fix always ends in a server restart; the remediation says
    # so rather than leaving the agent to loop on the same absence.
    for name in SIMULATORS:
        if name not in simulators:
            simulators[name] = {
                "available": False,
                "selectable": False,
                "remediation": simulator_remediation(name, state.config),
            }
            refusal = family_refusal(name)
            if refusal is not None:
                simulators[name]["refusal"] = refusal

    # The other builds a run can be put on, by the selector that names one in
    # execution.simulator. A configured executable that could not be bound is
    # not here; the diagnostics below say why.
    named_executables = {
        selector: {
            "family": selector.partition(":")[0],
            **_selection_facts(cls),
            **_build_facts(state, cls, executables.get(selector)),
        }
        for selector, cls in sorted(state.named_simulators.items())
    }

    return {
        "config_path": str(state.config.config_path),
        "python": _python_runtime_facts(),
        "simulators": simulators,
        "named_executables": named_executables,
        # As the selector a run names it by, beside the keys of simulators
        # (families) and named_executables (selectors).
        "default_simulator": simulator_selector(state.default_simulator, state.offered_simulators),
        # The .asc → LTspice netlist exporter needs LTspice itself.
        "exporter_available": "ltspice" in state.available_simulators,
        # Whether verify_circuit can draw a PNG, the only format it returns
        # inline. Asked here so an agent that cannot read files knows before it
        # renders whether it will see the picture, and what to install if not.
        "render": asdict(raster),
        # Whether edit_schematic can keep a sheet that is open in an LTspice
        # window in step with the file, and if not, what is missing.
        "open_window_sync": {
            "available": state.open_windows.available,
            "reason": state.open_windows.unavailable,
            # Whether in_ltspice starts LTspice when no window is open.
            "starts_ltspice": state.open_windows.starts_ltspice,
        },
        "dialects": {
            name: dialect_for_simulator_name(cls.__name__)
            for name, cls in state.available_simulators.items()
        },
        # What each detected family can do here, from the capability table:
        # every capability's kind and status, with the reason for a gap, an
        # unverified one or one this host rules out. The evidence behind each
        # entry is served by the resource the view names.
        "simulator_capabilities": capabilities.session_view(
            simulator_mod.platform_key(), state.available_simulators
        ),
        # What went wrong at startup, verbatim: a configured simulator path
        # that does not exist, a requested simulator that fell back to another,
        # a WSL auto-detection. Otherwise these live only in the server's own
        # stderr log, which no client reads — so a session running degraded
        # looks identical to a healthy one from the outside.
        "diagnostics": list(state.diagnostics),
        "ngbehavior": (current_ngbehavior() if "ngspice" in state.available_simulators else None),
        "persist_jobs": state.config.persist_jobs,
        "allowed_paths": state.sandbox_report(),
        # One surface, and no setting selects it; the key stays because a
        # client reads it to know which one it is talking to.
        "tool_profile": "consolidated",
        # The same six ops as a library, for loops over runs and numpy on
        # samples. The interpreter that has the package is "python" above;
        # this names the import, the session on this working directory, and
        # where an op's arguments are read before they are guessed.
        "python_api": {
            "import": "from ltspice_mcp.api import Api",
            "open": f"Api(working_dir={str(state.working_dir)!r})",
            "reference": (
                "api.reference('run_experiments') lists an op's arguments; "
                "help(Api.<op>) and inspect.signature(Api.<op>) answer too"
            ),
            # The same code behind a tool call, when the operator turned it
            # on; the key and the restart are what an agent relays to them.
            "run_code": _gated_tool_report("run_code", state),
        },
        # Which of the two tool listings this session was served. The guide
        # tells a caller to reach for inspect(kind="reference") whenever the
        # listing is compact, because the per-argument descriptions are then
        # not on the wire — and this is the only place that fact is readable.
        "tool_listing": state.config.tool_listing,
        "limits": {
            "max_experiment_cases": state.config.max_experiment_cases,
            "analysis_budget_s": state.config.analysis_budget_s,
            "result_set_ttl_hours": state.config.result_set_ttl_hours,
            "max_points_returned": state.config.max_points_returned,
            "max_parallel_sims": state.config.max_parallel_sims,
            # null: a case with no execution.run_timeout_s runs until it ends.
            "run_timeout_s": state.config.run_timeout,
            "export_timeout_s": state.config.default_timeout,
            "inspect_page_size": MAX_PAGE_SIZE,
            "inspect_coordinate_page_size": _COORDINATES_WITHOUT_TARGET,
            "dwell": _dwell_report(),
        },
        "linter_version": linter_version,
    }


# ---------------------------------------------------------------------------
# symbols — legal names + resolution-order precedence
# ---------------------------------------------------------------------------


def _symbols_payload(
    resolver: SymbolResolver, name_filter: str | None
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """The folders the sheet's lookups search, in their order, the names each
    offers (``SymbolResolver.listing``), the first folder's file of a name
    standing for it, and every folder the listing read, a library's
    subfolders included, whose entries a page checks; immutable I/O.

    The sheet's own folder (when a ``path`` is given) leads, then configured
    project libraries, then the LTspice build's own, each folder once however
    it is spelled.
    """
    prec_report: list[dict[str, Any]] = []
    names: list[str] = []
    read: list[str] = []
    seen_names: set[str] = set()
    filt = name_filter.lower() if name_filter else None
    for path, tier, files in resolver.listing(read):
        prec_report.append({"dir": str(path), "tier": tier, "exists": path.is_dir()})
        for asy in files:
            stem = asy.stem
            if stem in seen_names:
                continue
            seen_names.add(stem)
            if filt is not None and filt not in stem.lower():
                continue
            names.append(stem)
    names.sort(key=str.lower)
    return prec_report, names, read


async def _do_symbols(q: SymbolsQuery, state: SessionState) -> dict[str, Any]:
    asc_path = safe_path(q.path, state) if q.path is not None else None
    resolver = state.symbols.for_sheet(asc_path)
    prec_report, names, read = await asyncio.to_thread(_symbols_payload, resolver, q.filter)

    page = _whole(names)
    return {
        "data": {
            "precedence": prec_report,
            "symbols": page["items"],
            "total": page["total"],
            "returned": page["returned"],
            "filter": q.filter,
        },
        "page": _page_meta(page, "symbols"),
        # A symbol added to or removed from any folder read moves its stamp.
        "_source": read,
    }


# ---------------------------------------------------------------------------
# symbol — pins per rotation, bbox, origin
# ---------------------------------------------------------------------------


def _symbol_geometry(
    resolver: SymbolResolver, name: str, rotation: str | None = None
) -> dict[str, Any] | None:
    """Resolve + parse a symbol and compute its geometry at every rotation, or
    at ``rotation`` alone.

    Returns ``None`` when the symbol does not resolve. Pure/immutable — safe to
    run off the event loop.
    """
    found = resolver.load(name)
    if found is None:
        return None
    if found.problem:
        raise ValueError(f"symbol '{found.name}' {found.problem}")
    sym_info = symbol_info_of(found.name, found.file)
    pins_by_rotation: dict[str, list[dict[str, Any]]] = {}
    bbox_by_rotation: dict[str, dict[str, int]] = {}
    for rot in ROTATIONS if rotation is None else (rotation,):
        geom = compute_placed_geometry(sym_info, 0, 0, rot)
        pins_by_rotation[rot] = geom["pins"]
        bbox_by_rotation[rot] = geom["bounding_box"]
    return {
        "symbol": sym_info.name,
        "description": sym_info.description,
        "symbol_type": sym_info.symbol_type or None,
        "attributes": dict(sym_info.attributes),
        "source_path": str(found.path),
        "origin": {"x": 0, "y": 0},
        "bounding_box": sym_info.bbox.to_origin_size_dict(),
        "pins_by_rotation": pins_by_rotation,
        "bbox_by_rotation": bbox_by_rotation,
    }


async def _do_symbol(q: SymbolQuery, state: SessionState) -> dict[str, Any]:
    asc_path = safe_path(q.path, state) if q.path is not None else None
    resolver = state.symbols.for_sheet(asc_path)
    payload = await asyncio.to_thread(_symbol_geometry, resolver, q.name, q.rotation)
    if payload is None:
        raise _QueryError(
            "symbol_not_found",
            f"symbol '{q.name}' did not resolve against the active symbol libraries; "
            "inspect(symbols) lists the legal names and their resolution precedence",
        )
    return {"data": payload}


# ---------------------------------------------------------------------------
# net — .asc geometric trace vs netlist card-membership
# ---------------------------------------------------------------------------


#: How many of a deck's node names a refusal of a name that is none of them lists.
_NODES_LISTED = 8


def _netlist_node_from_at(
    at: str | list[int],
    nodes_of: Sequence[tuple[SpiceCard, list[str]]],
    *,
    cards: Sequence[SpiceCard],
    unread: int,
    reader: SemanticProfile,
) -> str:
    """Resolve a netlist ``at`` to a node of the deck's own cards.

    Netlists carry no geometry, so a coordinate is rejected; ``REF.<terminal>``
    maps to the node at that 1-based terminal; ``net:NAME`` and a bare name
    are node names directly. A card has no pin names, so ``REF.NAME`` for one
    of the deck's cards is refused, unless a node is called that.

    ``nodes_of`` holds the nodes of each of the deck's own cards that read
    (``unread`` did not), in deck order, and ``cards`` all of the deck's cards.
    ``REF.<terminal>`` for a reference more than one card carries is refused
    with their lines, never answered from one of them. A name none of
    them is on is refused, as a sheet refuses a name none of its labels
    carries (:func:`handle_trace_net`): answered, it would be an empty net,
    which reads as a node with nothing on it. Ground is always a node.
    """
    if isinstance(at, list):
        raise _QueryError(
            "invalid_at",
            "coordinates address geometry; a netlist net is addressed by node name "
            "(at='net:NAME' or at='REF.<terminal>')",
        )
    spellings = _node_spellings(nodes_of)
    repeats = {
        fold_name(repeat.reference): repeat
        for repeat in repeated_references(cards)
        if not repeat.scope
    }

    def card_nodes(ref: str) -> list[str] | None:
        key = fold_name(ref)
        repeat = repeats.get(key)
        if repeat is not None:
            lines = ", ".join(str(line) for line in repeat.lines)
            raise _QueryError(
                "invalid_at",
                f"'{ref}' is the reference of {len(repeat.lines)} cards of this netlist "
                f"(lines {lines}), so a terminal of it names no one node: give each card "
                f"its own reference, or use at='net:NAME'",
            )
        return next((nodes for card, nodes in nodes_of if fold_name(card.name or "") == key), None)

    if at.startswith("net:"):
        return _deck_node(at[4:], spellings, cards=cards, unread=unread, reader=reader)
    if "." in at:
        ref, _, term = at.rpartition(".")
        if term.isdigit():
            nodes = card_nodes(ref)
            if nodes is None:
                raise _QueryError("not_found", f"component '{ref}' not found in netlist")
            index = int(term)
            if not 1 <= index <= len(nodes):
                raise _QueryError(
                    "invalid_at",
                    f"terminal {index} out of range for '{ref}' ({len(nodes)} terminals)",
                )
            return nodes[index - 1]
        nodes = card_nodes(ref)
        if nodes is not None and name_key(at) not in spellings:
            raise _QueryError(
                "invalid_at",
                f"'{ref}' is a card of this netlist, and a netlist addresses its pins by "
                f"terminal number, not by name: use at='{ref}.<terminal>' (1 to "
                f"{len(nodes)}), or at='net:NAME' for a node",
            )
    # A dotted name whose tail is not a terminal index is a node of that name.
    return _deck_node(at, spellings, cards=cards, unread=unread, reader=reader)


def _node_spellings(nodes_of: Sequence[tuple[SpiceCard, list[str]]]) -> dict[str, str]:
    """The nodes of the deck's own cards by name key, each as the deck first
    spells it, in the order the cards give them."""
    spellings: dict[str, str] = {}
    for _card, card_nodes in nodes_of:
        for node in card_nodes:
            spellings.setdefault(name_key(node), node)
    return spellings


def _deck_node(
    name: str,
    spellings: Mapping[str, str],
    *,
    cards: Sequence[SpiceCard],
    unread: int,
    reader: SemanticProfile,
) -> str:
    """``name``, when it is ground or one of the deck's own nodes
    (``spellings``, by :func:`_node_spellings`); else the refusal, which names
    the deck's nodes, says what the query did not read (a file the deck
    includes, a card that could not be read), and for a name a subcircuit's
    body or a ``.global`` card gives, the query that reads it."""
    key = name_key(name)
    if key == GROUND or key in spellings:
        return name
    message = f"Node '{name}' not found in netlist: no card of the deck's own is on it."
    globals_listed = {fold_case(text) for card in cards for text in _readable_global_names(card)}
    inside = _subcircuits_using(key, cards)
    if key in globals_listed:
        # A body whose port has the name reads it as that port to LTspice
        # (``deck_nodes``), so only the other bodies are on the global there.
        ports = _subcircuit_ports(cards, reader)
        inside = [
            name
            for name in inside
            if settled_node_kind(
                key,
                ports=ports.get(fold_case(name), ()),
                global_names=globals_listed,
                simulator=reader.simulator,
                ngbehavior=reader.ngbehavior,
            )
            == "global"
        ]
        message += (
            " It is a .global net, one node across the deck, but the net query lists "
            "only the deck's own cards"
            + (f", and only .subckt {', '.join(inside)} uses it" if inside else "")
            + f". {HIERARCHY_CALL} lists the nodes of each subcircuit instance."
        )
    elif inside:
        message += (
            f" It is a node inside .subckt {', '.join(inside)}, which the net query "
            f"does not read: it lists the deck's own cards. {HIERARCHY_CALL} "
            "lists the nodes of each subcircuit instance."
        )
    included = sum(1 for card in cards if not card.scope and directive_head(card) in INCLUDE_HEADS)
    if included:
        message += (
            f" The deck reads {included} more file{'s' if included > 1 else ''} through "
            ".include or .lib, which the net query does not read, so it may be on a "
            "card there."
        )
    if unread:
        message += (
            f" {unread} of the deck's own cards could not be read, so it may be on one of them."
        )
    # Compared as the deck spells each node, so ground spelled gnd is offered as gnd.
    message += _did_you_mean(name, spellings.values())
    known = list(spellings.values())
    route = "inspect(queries=[{'kind': 'components', 'path': ..., 'detail': 'full'}]) lists each card's nodes"
    if len(known) > _NODES_LISTED:
        shown = ", ".join(known[:_NODES_LISTED])
        message += (
            f" Its nodes include {shown}: {cap_note(_NODES_LISTED, len(known), 'nodes', route)}."
        )
    elif known:
        message += f" Its nodes are {', '.join(known)}; {route}."
    raise _QueryError("not_found", message)


def _did_you_mean(name: str, written: Iterable[str]) -> str:
    """The sentence offering the name of ``written`` (as the file spells it)
    closest to ``name``, which a net query names nothing with; empty when none
    is close."""
    by_key = {fold_case(spelling): spelling for spelling in written}
    close = difflib.get_close_matches(fold_case(name), list(by_key), n=1)
    return f" Did you mean '{by_key[close[0]]}'?" if close else ""


def _readable_global_names(card: SpiceCard) -> tuple[str, ...]:
    """The node names a ``.global`` card lists (``spice_lex_views.global_names``), none for a
    card that cannot be split into parts."""
    try:
        return global_names(card)
    except SpiceLexError:
        return ()


def _subcircuit_ports(
    cards: Sequence[SpiceCard], reader: SemanticProfile
) -> dict[str, tuple[str, ...]]:
    """The ports the header of each subcircuit's definition in force to
    ``reader`` names (``spice_lex.subckt_definitions``), by its case-folded
    name; none for a header that cannot be split into parts, or for a name
    defined more than once of which the reader keeps no definition."""
    ports: dict[str, tuple[str, ...]] = {}
    for index in subckt_definitions(cards, reader.subckt_rule).in_force.values():
        card = cards[index]
        try:
            sub = SubcktCard.from_card(card)
        except SpiceLexError:
            continue
        ports.setdefault(fold_case(sub.name), tuple(sub.ports))
    return ports


def _subcircuits_using(key: str, cards: Sequence[SpiceCard]) -> list[str]:
    """The subcircuits one of whose own body cards is on a node of name key
    ``key``, in the order the deck first gives one; a card of a nested
    subcircuit is its innermost subcircuit's."""
    found: dict[str, None] = {}
    for card in cards:
        if card.kind != "instance" or not card.scope or card.scope[-1] in found:
            continue
        try:
            nodes = InstanceLine.from_card(card).nodes
        except SpiceLexError:
            continue
        if any(name_key(node) == key for node in nodes):
            found[card.scope[-1]] = None
    return list(found)


def _route_circuit_kind(path: Path, query: str) -> Literal["asc", "netlist"]:
    """Classify a resolved circuit ``path`` as an ``.asc`` schematic or a netlist.

    Anything else fails only this item with an ``unsupported_file`` error naming
    what the ``query`` kind accepts. Shared by the ``net`` and ``components``
    paths so their file routing and error text stay identical.
    """
    suffix = path.suffix.lower()
    if is_asc(path):
        return "asc"
    if suffix in NETLIST_SUFFIXES:
        return "netlist"
    raise _QueryError(
        "unsupported_file",
        f"'{suffix}' is not a circuit file; {query} queries take a .asc "
        f"schematic or a {NETLIST_SUFFIX_TEXT} netlist",
    )


def _lex_warnings(lexed: LexResult) -> list[str]:
    """The lexer's own notes about what it had to guess, for a payload's
    ``warnings``.

    An unclosed ``.SUBCKT``, an ``.ENDS`` matching nothing, a continuation with
    no card to continue: each means the cards this answer was read from say
    something other than the file does (an unclosed subcircuit swallows every
    card after it into its scope). The lexer assigns no severity, so these are
    relayed as written. Reading only ``.cards`` dropped them and made the
    answer look authoritative.
    """
    return [f"netlist lexer: {note}" for note in lexed.warnings]


#: Said when a netlist net query joins ``gnd`` to node 0: both LTspice builds
#: read it so (the ``deck-structure`` recording), and so does ngspice in its
#: native and hsa modes, but not every ngspice version does in kiltpsa mode
#: (``hierarchy`` refuses ``gnd`` there for that reason).
_GND_IN_A_DECK = (
    "gnd is read as node 0, as LTspice and ngspice in its native and hsa modes read "
    "it; in ngspice's kiltpsa mode that differs across ngspice versions, so write "
    "node 0 in a deck that must read the same everywhere."
)


def _net_netlist_payload(
    text: str, at: str | list[int], reader: SemanticProfile
) -> dict[str, Any]:
    """Card-membership for a node in a netlist — no geometry keys (by contract).

    The members are the deck's own cards: a card in a ``.subckt`` body is on
    the subcircuit's nodes, not the deck's, and the title line and a card after
    ``.END`` are not cards the simulator reads (``spice_lex.lex_deck``). Node
    names are compared as ``connectivity.name_key`` has them, as on a sheet:
    without case (the ``node-name-case`` recording) and with ``gnd`` as node 0.
    """
    lexed = lex_deck(text)
    parsed: list[InstanceLine] = []
    nodes_of: list[tuple[SpiceCard, list[str]]] = []
    unparseable = 0
    for card in lexed.cards:
        if card.kind != "instance" or not card.name or card.scope:
            continue
        try:
            line = InstanceLine.from_card(card)
        except Exception:
            unparseable += 1
            continue
        parsed.append(line)
        nodes_of.append((card, line.nodes))

    node = _netlist_node_from_at(
        at, nodes_of, cards=lexed.cards, unread=unparseable, reader=reader
    )
    node_key = name_key(node)
    members: list[dict[str, Any]] = []
    spellings = {node}
    for line in parsed:
        for i, n in enumerate(line.nodes, start=1):
            if name_key(n) == node_key:
                members.append({"reference": line.ref, "terminal": i})
                spellings.add(n)
    # A stable sort: the members of one repeated reference stay in deck order.
    members.sort(key=lambda m: (m["reference"], m["terminal"]))
    payload: dict[str, Any] = {
        "node": node,
        "members": members,
        "unparseable_cards": unparseable,
        "repeated_references": [
            repeat.as_dict() for repeat in repeated_references(lexed.cards) if not repeat.scope
        ],
    }
    warnings = _lex_warnings(lexed)
    if node_key == GROUND and any(fold_case(spelling) == "gnd" for spelling in spellings):
        warnings.append(_GND_IN_A_DECK)
    if warnings:
        payload["warnings"] = warnings
    return payload


async def _do_net(q: NetQuery, state: SessionState) -> dict[str, Any]:
    path = safe_path(q.path, state)

    if _route_circuit_kind(path, "net") == "netlist":
        try:
            text, _ = await asyncio.to_thread(read_circuit_text, path)
        except OSError as exc:
            raise _QueryError("read_error", str(exc)) from exc
        try:
            reader = await asyncio.to_thread(services.session_reader, state)
            payload = await asyncio.to_thread(_net_netlist_payload, text, q.at, reader)
        except SpiceLexError as exc:
            raise _QueryError("parse_error", str(exc)) from exc
        except _QueryError as exc:
            # A node the deck read as Windows-1252 may be spelled otherwise
            # here; the refusal lists its nodes as read (_deck_node).
            eight_bit = unmatched_name_note(str(q.at), [path])
            if exc.code != "not_found" or eight_bit is None:
                raise
            raise _QueryError("not_found", f"{exc.message} {eight_bit}") from exc
        members = payload.pop("members")
        page = _whole(members)
        return {
            "data": {
                "source": "netlist",
                "node": payload["node"],
                "members": page["items"],
                "total_members": page["total"],
                "returned": page["returned"],
                "unparseable_cards": payload["unparseable_cards"],
                "repeated_references": payload["repeated_references"],
                # Every page carries them, as for components: they are about
                # the read every page comes from.
                **({"warnings": payload["warnings"]} if "warnings" in payload else {}),
            },
            "page": _page_meta(page, "members"),
            "_source": [str(path)],
        }

    # .asc: a geometric trace of the sheet as the file holds it.
    _sheet, digest = await _sheet_of_file(path, state)
    trace_input = _trace_input_for(q.path, q.at)
    trace = await handle_trace_net(trace_input, state)
    tdata = trace.structured_content or {}
    pins = list(tdata.get("pins", []))
    coords = list(tdata.get("coordinates", []))

    page = _whole_pair(pins, coords)
    data: dict[str, Any] = {
        "source": "schematic",
        "sha256": digest,
        "start": tdata.get("start"),
        "labels": tdata.get("labels", []),
        "pins": page["items"],
        "total_pins": page["total"],
        "returned": page["returned"],
        "is_shorted": tdata.get("is_shorted", False),
        "coordinates": page["secondary_items"],
        "total_coordinates": page["secondary_total"],
        "returned_coordinates": page["secondary_returned"],
        "coordinates_truncated": page["secondary_truncated"],
    }
    if "snapped_to_wire" in tdata:
        data["snapped_to_wire"] = tdata["snapped_to_wire"]
    if tdata.get("hint"):
        data["hint"] = tdata["hint"]
    if tdata.get("warnings"):
        data["warnings"] = tdata["warnings"]
    return {
        "data": data,
        "page": _page_meta(page, "pins", "coordinates"),
        "_source": [str(path)],
    }


def _trace_input_for(path: str, at: str | list[int]) -> TraceNetInput:
    """The trace a schematic ``at`` names. A bare name is a net label, as
    ``net:NAME`` spells it and as a netlist reads the same bare node name."""
    if isinstance(at, list):
        return TraceNetInput(path=path, x=at[0], y=at[1])
    if at.startswith("net:") or "." in at:
        return TraceNetInput(path=path, pin=at)
    return TraceNetInput(path=path, pin=f"net:{at}")


# ---------------------------------------------------------------------------
# components — list vs full, over .asc or netlist
# ---------------------------------------------------------------------------


def _check_prefix(prefix: str | None) -> str | None:
    """The validated prefix, upper-cased: references match it without regard to case.

    Refuses a prefix no reference could start with, rather than answer it with
    an empty list that reads as "no such components".
    """
    if prefix is None:
        return None
    if not prefix or any(ch.isspace() for ch in prefix):
        raise _QueryError(
            "invalid_prefix",
            f"prefix must be the start of a reference, without spaces (e.g. 'R', "
            f"'LX'), got {prefix!r}",
        )
    wildcard = next((i for i, ch in enumerate(prefix) if ch in "*?["), None)
    if wildcard is not None:
        stem = prefix[:wildcard]
        remedy = f"use prefix='{stem}'" if stem else "omit it to list every reference"
        raise _QueryError(
            "invalid_prefix",
            f"prefix matches the start of a reference as plain text and takes no "
            f"wildcards; for {prefix!r}, {remedy}",
        )
    return prefix.upper()


def _components_netlist_payload(
    text: str, prefix: str | None, detail: str
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, object]]]:
    """The component rows, the lexer's notes about how the deck read, and the
    references more than one card of a scope carries (``repeated_references``).

    There is one row per card, so a repeated reference is listed once for each
    card that carries it, in deck order.

    ``prefix`` is the upper-cased prefix :func:`_check_prefix` returns. The
    rows are the cards the simulator reads (``spice_lex.lex_deck``), as the
    net query's members are: neither the title line nor a card after ``.END``.
    The components are the top level's cards; a card of a ``.subckt`` body is
    listed after them, under the body it belongs to (``subcircuit``, the
    enclosing names outermost first), and a reference is one card only inside
    its scope. A name defined more than once in one
    scope gives each body one scope, so which card a reference names there is
    not known: those bodies' cards are left out, and a warning names them.
    """
    from ltspice_mcp.lib.spice_lex_views import body_has_stray_kv_remnant

    lexed = lex_deck(text)
    cards = lexed.cards
    definitions = subckt_definitions(cards, AS_WRITTEN)
    read = (c for i, c in enumerate(cards) if i not in definitions.aside)
    rows: list[dict[str, Any]] = []
    for card in (c for c in read if c.kind == "instance"):
        ref = card.name
        if not ref or (prefix is not None and not matches_prefix(ref, prefix)):
            continue
        entry: dict[str, Any] = {"reference": ref, "value": netlist_card_value(card)}
        if card.scope:
            entry["subcircuit"] = list(card.scope)
        if detail == "full" and not body_has_stray_kv_remnant(card.body):
            try:
                line: InstanceLine | None = InstanceLine.from_card(card)
            except Exception:
                line = None
            if line is not None:
                entry["nodes"] = list(line.nodes)
                entry["model"] = line.model
                entry["params"] = line.params
                # ``params`` holds one value per key; a key the card gives
                # more than once is listed with every copy, in card order.
                if repeated := line.repeated_params():
                    entry["repeated_params"] = repeated
        rows.append(entry)
    # A stable sort: the cards of one repeated reference stay in deck order.
    rows.sort(key=lambda r: (r.get("subcircuit", []), r["reference"]))
    unlisted = [
        f"subcircuit {'/'.join((*cards[answer.members[0]].scope, answer.name))} is defined "
        f"{len(answer.members)} times in one scope, so its bodies' cards are not "
        f"listed: which card a reference names there is not known. Rename or "
        f"delete all but one definition of {answer.name}."
        for answer in definitions.unsettled.values()
    ]
    repeats = [
        repeat.as_dict()
        for repeat in repeated_references(cards)
        if prefix is None or matches_prefix(repeat.reference, prefix)
    ]
    return rows, _lex_warnings(lexed) + unlisted, repeats


def _component_row(part: SheetPart, detail: str) -> dict[str, Any]:
    """One part of a sheet as the components listing shows it.

    ``attributes`` holds the part's ``SYMATTR`` lines other than its name and
    value, each the last of its name, and only those with a value.
    """
    row: dict[str, Any] = {"reference": part.reference, "value": part.attribute("Value") or ""}
    attributes = {
        name: value
        for name, value in part.record.attributes().items()
        if name not in ("Value", "InstName") and value
    }
    if attributes:
        row["attributes"] = attributes
    # A part with no usable symbol has no pins, and says why at every detail,
    # so it is never shown pinless without a word.
    if part.problem:
        row["symbol_problem"] = part.problem
    if detail == "full":
        row["symbol"] = part.symbol_name
        row["position"] = {"x": part.at[0], "y": part.at[1]}
        row["rotation"] = part.rotation
        if part.box is not None:
            row["pins"] = [pin.as_dict() for pin in part.pins]
            row["bounding_box"] = part.box.to_origin_size_dict()
    return row


async def _do_components(q: ComponentsQuery, state: SessionState) -> dict[str, Any]:
    prefix = _check_prefix(q.prefix)
    path = safe_path(q.path, state)
    detail = q.detail
    digest: str | None = None
    lex_notes: list[str] = []
    letter_unknown: list[str] = []
    repeats: list[dict[str, object]] = []

    if _route_circuit_kind(path, "components") == "asc":
        sheet, digest = await _sheet_of_file(path, state)
        # By reference; two parts of one reference both listed, in file order.
        parts = sorted(sheet.parts, key=lambda part: part.reference)
        if prefix is not None:
            # A part matches by the name its exported card carries, whose
            # first letter is its element letter (``Load`` on a resistor
            # symbol is ``RLoad``), as a netlist's card does; a part whose
            # letter is not known is named apart instead.
            letter_unknown = [part.reference for part in parts if not part.element_known]
            parts = [
                part
                for part in parts
                if part.element_known
                and matches_prefix(exported_name(part.reference, part.element), prefix)
            ]
        page = _whole(parts)
        rows = [_component_row(part, detail) for part in page["items"]]
        lex_notes = sheet.unread_notes(
            "this listing", "a part it holds is not listed", "a part they hold is not listed"
        )
    else:
        try:
            text, _ = await asyncio.to_thread(read_circuit_text, path)
        except OSError as exc:
            raise _QueryError("read_error", str(exc)) from exc
        try:
            all_rows, lex_notes, repeats = await asyncio.to_thread(
                _components_netlist_payload, text, prefix, detail
            )
        except SpiceLexError as exc:
            raise _QueryError("parse_error", str(exc)) from exc
        page = _whole(all_rows)
        rows = page["items"]

    data: dict[str, Any] = {
        "components": rows,
        "detail": detail,
        "prefix": q.prefix,
        "total": page["total"],
        "returned": page["returned"],
    }
    if digest is not None:
        data["sha256"] = digest
    if letter_unknown:
        data["letter_unknown"] = letter_unknown
    # Every page carries them, as it carries the warnings below.
    data["repeated_references"] = repeats
    if lex_notes:
        # Every page of this deck carries them: they describe the read the rows
        # came out of, and a caller who pages past the first one is reading the
        # same suspect scoping.
        data["warnings"] = lex_notes
    return {"data": data, "page": _page_meta(page, "components"), "_source": [str(path)]}


# ---------------------------------------------------------------------------
# model — search (fuzzy) vs enumerate (source-driven)
# ---------------------------------------------------------------------------


def _enumerate_libs(lib_paths: list[Path]) -> list[dict[str, Any]]:
    """Every model/subcircuit defined across the given library files (immutable parse)."""
    rows = [
        model_row(entry) for lib in lib_paths for entry in parse_library_file_cached(lib).models
    ]
    rows.sort(key=lambda r: (r["name"].lower(), r["source_path"]))
    return rows


def _search_libs(lib_paths: list[Path], query: str) -> list[dict[str, Any]]:
    """Fuzzy-match ``query`` against the models defined in the given library files.

    The ranking and the row are the ones a search of the simulator's own
    libraries returns, so the two routes differ only in which files they read.
    """
    return rank_models((parse_library_file_cached(lib) for lib in lib_paths), query)


def _search_simulator_libraries(
    libraries: LibraryManager, query: str
) -> tuple[list[dict], list[str]]:
    """Fuzzy-match ``query`` across the detected simulators' own libraries.

    Returns the rows and every file searched, so a page of the answer sees a
    library that changed, a row's or not."""
    rows, revisions = libraries.search(query)
    return rows, [path for path, _stamp in revisions]


async def _admit_libs(libs: list[str], state: SessionState) -> list[Path]:
    """Resolve the named library files through ``safe_library_path``, off the
    loop: a path outside the sandbox is checked against the simulators'
    library directories, which may sit on a slow WSL mount."""
    return await asyncio.to_thread(lambda: [safe_library_path(lib, state) for lib in libs])


async def _do_model(q: ModelQuery, state: SessionState) -> dict[str, Any]:
    sources: list[Path] | None = None
    searched: list[str] = []
    if q.mode == "enumerate":
        sources = await _admit_libs(q.libs or [], state)
        try:
            rows = await asyncio.to_thread(_enumerate_libs, sources)
        except OSError as exc:
            raise _QueryError("read_error", str(exc)) from exc
        if q.query:
            # A listing narrowed by name, case-insensitively: the filter the
            # response echoes is the one applied, unlike search's fuzzy score.
            needle = q.query.casefold()
            rows = [row for row in rows if needle in row["name"].casefold()]
    else:
        assert q.query is not None  # guaranteed by the model validator
        if q.libs:
            sources = await _admit_libs(q.libs, state)
            try:
                rows = await asyncio.to_thread(_search_libs, sources, q.query)
            except OSError as exc:
                raise _QueryError("read_error", str(exc)) from exc
        else:
            # No libs given: search the detected simulators' own libraries,
            # the directories _admit_libs accepts, so every source_path in the
            # rows reads back through 'libs'. Offloaded because the first search
            # parses the whole install.
            try:
                rows, searched = await asyncio.to_thread(
                    _search_simulator_libraries, state.libraries, q.query
                )
            except Exception as exc:
                raise _QueryError("search_error", str(exc)) from exc

    page = _whole(rows)
    return {
        "data": {
            "mode": q.mode,
            "query": q.query,
            "results": page["items"],
            "total": page["total"],
            "returned": page["returned"],
        },
        "page": _page_meta(page, "results"),
        # The files read: the libraries named, or every library of the
        # simulators' own that the search read.
        "_source": [str(lib) for lib in sources] if sources is not None else searched,
    }


# ---------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------

_REFERENCE_CONTENTS_HINT = (
    "Ask again with a 'query' in plain words — "
    f"{inspect_call('reference', query='phase margin')} — for a branch's fields, types, "
    "defaults and units."
)


def _do_reference(q: ReferenceQuery, served: frozenset[str]) -> dict[str, Any]:
    """Search the tools' branch vocabulary, or list it when no query is given.

    Nothing here reads a file, so there is no path to resolve and nothing to
    offload: the index is derived from the input models once per process and
    searched in memory. ``served`` is the one thing read off the session — the
    tools it dispatches — so a tool the operator did not turn on is not in the
    table a session that would refuse it hands out. The ``limit`` closest
    matches are the whole answer; a reply too long for its target cuts them
    with a cursor. A field entry two matches of one tool share is given once,
    in ``shared_fields``, and named in each match (``shared_view``).
    """
    if q.query is None:
        return {
            "data": {
                "contents": table_of_contents(served),
                "total_branches": sum(1 for entry in build_index() if entry.tool in served),
                "hint": _REFERENCE_CONTENTS_HINT,
            }
        }

    matches, total = search_branches(q.query, limit=q.limit, tools=served)
    shown, shared = shared_view(matches)
    data: dict[str, Any] = {
        "query": q.query,
        "shared_fields": shared,
        "matches": shown,
        "total_matches": total,
        "returned": len(matches),
    }
    if not matches:
        data["hint"] = (
            f"Nothing matched {q.query!r}. Call {inspect_call('reference')} "
            f"for the whole vocabulary, or read the guide: {inspect_call('guide')}."
        )
    elif total > len(matches):
        data["hint"] = (
            f"{total} branches matched; 'limit' took the {len(matches)} closest. "
            "Raise 'limit' or narrow the query."
        )
    return {"data": data}


# ---------------------------------------------------------------------------
# simulator_docs
# ---------------------------------------------------------------------------


def _reference_directory(state: SessionState) -> Path:
    """Where the detected LTspice keeps its reference documents, the default
    simulator's first. Reads the filesystem: call off the loop."""
    candidates = [
        state.default_simulator,
        *state.available_simulators.values(),
        *state.named_simulators.values(),
    ]
    for simulator in candidates:
        directory = simulator_docs.reference_directory(simulator_library_roots(simulator))
        if directory is not None:
            return directory
    raise _QueryError(
        "simulator_docs_unavailable",
        "No reference documents are installed here: LTspice 26.1 and later installs "
        "them in a 'reference' directory beside its library, and no detected simulator "
        "has one. The guide (inspect kind 'guide') is this server's own.",
    )


def _simulator_docs_page(q: SimulatorDocsQuery, state: SessionState) -> dict[str, Any]:
    """The list of reference documents, or one of them in sections. Blocking."""
    directory = _reference_directory(state)
    if q.name is None:
        rows = [
            {"name": doc.name, "title": doc.title, "description": doc.description}
            for doc in simulator_docs.documents(directory)
        ]
        page = _whole(rows)
        return {
            "data": {
                "source": str(directory),
                "docs": page["items"],
                "total": page["total"],
                "returned": page["returned"],
                "hint": (
                    "Read one with name. These are the vendor's own reference, the "
                    "authority on the program itself; the guide is about this server."
                ),
            },
            "page": _page_meta(page, "docs"),
        }
    found = simulator_docs.read(directory, q.name)
    if found is None:
        raise _QueryError(
            "unknown_document",
            f"No reference document is called {q.name!r}.",
            supported=simulator_docs.names(directory),
        )
    document, sections = found
    rows = [{"heading": section.heading, "text": section.text} for section in sections]
    page = _whole(rows)
    return {
        "data": {
            "name": document.name,
            "title": document.title,
            "sections": page["items"],
            "total": page["total"],
            "returned": page["returned"],
        },
        "page": _page_meta(page, "sections"),
        "_source": [str(document.path)],
    }


# ---------------------------------------------------------------------------
# open_in_ltspice
# ---------------------------------------------------------------------------

#: The most differing entries listed from each side of one sheet; the rest are counted.
_DIFFERENCE_ENTRIES_LIMIT = 25


def _design_kind(spelled: str) -> str:
    path = Path(spelled)
    if is_asc(path):
        return "schematic"
    return "netlist" if path.suffix.lower() in NETLIST_SUFFIXES else "other"


def _design_row(design: OpenDesign, resolved: Path | None) -> dict[str, Any]:
    """One open document as the reply lists it; ``resolved`` is its path where
    the server may read it, None outside the sandbox. Reads the file: call off
    the loop."""
    row: dict[str, Any] = {
        "path": design.path,
        "kind": _design_kind(design.path),
        "active": design.active,
        "pid": design.pid,
        "version": design.version,
        "in_sandbox": resolved is not None,
    }
    if resolved is None or design.text is None or not resolved.is_file():
        return row
    on_disk = resolved.read_bytes()
    row["sha256"] = hashlib.sha256(on_disk).hexdigest()
    row.update(window_difference(on_disk, design.text, entries=_DIFFERENCE_ENTRIES_LIMIT))
    if row.get("difference_omitted"):
        # The rest of each side is read whole by the query on this sheet and
        # window, which the presenter cuts and continues like any other list.
        difference = file_difference(on_disk, design.text)
        assert difference is not None
        sides = {
            "only_in_window": difference.only_in_window,
            "only_in_file": difference.only_in_file,
        }
        row["difference_referral"] = {
            "call": inspect_call("open_in_ltspice", path=design.path, pid=design.pid),
            "omitted": {
                side: max(0, len(entries) - _DIFFERENCE_ENTRIES_LIMIT)
                for side, entries in sides.items()
            },
        }
    return row


def _windows_error(exc: BridgeError) -> _QueryError:
    """The query's failure where LTspice cannot be asked: no bridge here, or no answer."""
    if isinstance(exc, WindowsUnavailable):
        return _QueryError(
            "open_windows_unavailable",
            f"{exc}. {capabilities.CAPABILITIES_CALL} reports this under open_window_sync.",
        )
    return _QueryError(
        "open_windows_unreachable", f"LTspice could not be asked what it has open: {exc}."
    )


#: Said of a listing in which a sheet's window differs from its file. Each
#: row carries the file's sha256, which the call that settles it quotes.
_DIFFERING_ROW_HINT = (
    "A sheet whose window differs from its file is refused by edit_schematic until "
    "the user chooses which to keep; then "
    + open_window_call("its row's path", "its row's sha256", "'save'|'discard'")
    + " saves or drops the window's copy, a save with window_pid set to its row's pid "
    "where other windows hold other copies. A run or a check reads the file, not the "
    "window. only_in_window and only_in_file list where the two differ."
)


async def _do_open_in_ltspice(q: OpenInLtspiceQuery, state: SessionState) -> dict[str, Any]:
    """What LTspice has open, asked of LTspice (``OpenWindows.designs``); or
    with ``path``, where one window's copy of that sheet differs from the file.

    A sheet's copy in the window is read only for a file the sandbox admits,
    and compared with that file by content. Both the bridge and the files are
    read off the loop.
    """
    if q.path is not None:
        return await _window_difference_page(q, safe_path(q.path, state), state)

    files_read: list[str] = []

    def read() -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
        # Where the sandbox admits each document, decided once: it says which
        # copies a window is asked for and which files are then read.
        admitted: dict[str, Path | None] = {}

        def is_readable_sheet(spelled: str) -> bool:
            admitted[spelled] = sandboxed(spelled, state)
            return admitted[spelled] is not None and _design_kind(spelled) == "schematic"

        count, designs = state.open_windows.designs(is_readable_sheet)
        page = _whole(designs)
        rows = [_design_row(d, admitted[d.path]) for d in page["items"]]
        files_read.extend(
            str(admitted[d.path])
            for d, row in zip(page["items"], rows, strict=True)
            if "sha256" in row
        )
        return count, page, rows

    try:
        count, page, rows = await asyncio.to_thread(read)
    except BridgeError as exc:
        raise _windows_error(exc) from exc
    data: dict[str, Any] = {"windows": count, "designs": rows, "total": page["total"]}
    hints: list[str] = []
    if any(row.get("differs_from_file") for row in rows):
        hints.append(_DIFFERING_ROW_HINT)
    if any(not row["in_sandbox"] for row in rows):
        hints.append(
            "A document outside the sandbox is listed and not read. " + state.sandbox_guidance()
        )
    if hints:
        data["hint"] = " ".join(hints)
    # The documents listed, and the window copies the rows were read against,
    # which a page of a stored listing asks LTspice for again.
    texts = sorted({d.path for d in page["items"] if d.text is not None})
    listing = _listing_digest(page["items"])
    return {
        "data": data,
        "page": _page_meta(page, "designs"),
        "_window": {"listing": listing, "texts": texts},
        # The files the rows were read against, so a page sees one that changed.
        "_source": files_read,
    }


def _text_digest(text: str) -> str:
    """The digest of a window's copy of a document."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _listing_digest(listed: Iterable[OpenDesign]) -> str:
    """One digest of the documents LTspice lists, by pid, path, version and
    the digest of each window copy that was read: what a stored listing keeps
    of them, whatever their number."""
    return canonical_hash(
        sorted(
            [
                design.pid,
                design.path,
                design.version,
                None if design.text is None else _text_digest(design.text),
            ]
            for design in listed
        )
    )


def _held_by(holding: Sequence[OpenSheet]) -> str:
    return ", ".join(str(sheet.pid) for sheet in holding)


async def _window_difference_page(
    q: OpenInLtspiceQuery, target: Path, state: SessionState
) -> dict[str, Any]:
    """Where one window's copy of the sheet ``target`` differs from the file:
    every entry of both sides."""

    def read() -> tuple[list[OpenSheet], bytes]:
        return state.open_windows.holding(target), target.read_bytes()

    try:
        holding, on_disk = await asyncio.to_thread(read)
    except BridgeError as exc:
        raise _windows_error(exc) from exc
    except OSError as exc:
        raise _QueryError("read_error", f"{target} could not be read: {exc}.") from exc
    chosen = [sheet for sheet in holding if q.pid is None or sheet.pid == q.pid]
    if not chosen:
        if holding:
            message = (
                f"LTspice process {q.pid} does not have {target.name} open; it is "
                f"open in process {_held_by(holding)}: pass one as pid."
            )
        else:
            message = (
                f"No LTspice window has {target.name} open; "
                "inspect(queries=[{'kind': 'open_in_ltspice'}]) lists what is open."
            )
        raise _QueryError("sheet_not_open", message)
    if len(chosen) > 1:
        raise _QueryError(
            "window_not_chosen",
            f"{len(chosen)} LTspice windows have {target.name} open (processes "
            f"{_held_by(chosen)}): pass one as pid.",
        )
    (sheet,) = chosen
    difference = file_difference(on_disk, sheet.text)
    sides = (difference.only_in_window, difference.only_in_file) if difference else ((), ())
    page = _whole_pair(*sides)
    data: dict[str, Any] = {
        "path": sheet.path,
        "pid": sheet.pid,
        "version": sheet.version,
        "sha256": hashlib.sha256(on_disk).hexdigest(),
        "differs_from_file": difference is not None,
    }
    # The window's copy the answer was read from: a page of a stored answer
    # checks that window still holds this copy.
    window = {
        "pid": sheet.pid,
        "path": str(target),
        "sha256": _text_digest(sheet.text),
    }
    if difference is None:
        return {"data": data, "_window": window, "_source": [str(target)]}
    data.update(
        difference=difference.summary(),
        only_in_window=page["items"],
        only_in_file=page["secondary_items"],
    )
    return {
        "data": data,
        "page": _page_meta(page, "only_in_window", "only_in_file"),
        "_window": window,
        "_source": [str(target)],
    }


# ---------------------------------------------------------------------------
# guide
# ---------------------------------------------------------------------------


def _do_guide(q: GuideQuery, state: SessionState) -> dict[str, Any]:
    """Serve the guide's core and index, or one section.

    The text is packaged and read once per process (``lib/guide.py``), so
    nothing is offloaded. A read here is what the session's read-the-guide
    reminder waits for, whichever section it names.
    """
    data: dict[str, Any] = {"section": q.section}
    try:
        data["title"] = guide.title_of(q.section)
        if q.section is not None and q.heading is not None:
            part = guide.find_heading(q.section, q.heading)
            data.update(heading=part.name, text=part.text)
        else:
            data["text"] = guide.read(q.section)
    except guide.UnknownGuideSection as exc:
        raise _QueryError("unknown_section", str(exc), supported=list(exc.known)) from exc
    except guide.UnknownGuideHeading as exc:
        raise _QueryError("unknown_heading", str(exc), supported=list(exc.known)) from exc
    state.guide_read = True
    return {"data": data}


# ---------------------------------------------------------------------------
# Shared per-item helpers + dispatch
# ---------------------------------------------------------------------------


def _hierarchy_simulator(selector: str, state: SessionState) -> type | None:
    """The executable a hierarchy's spellings are for: a named build, or the
    session's executable of the family, which an offline query may lack."""
    # A selector carries a ':' and a family name never does (resolve_run_simulator).
    simulator = state.named_simulators.get(selector) or state.available_simulators.get(selector)
    if simulator is None and ":" in selector:
        raise NetlistError(
            f"no executable is named {selector!r}; {capabilities.CAPABILITIES_CALL} lists them"
        )
    return simulator


def _hierarchy_page(q: HierarchyQuery, state: SessionState) -> dict[str, Any]:
    prefix = _check_prefix(q.prefix)
    family = q.family
    simulator = _hierarchy_simulator(q.simulator, state)
    profile = SemanticProfile.of(
        services.deck_producer(state, family, simulator),
        run_ngbehavior(simulator, q.ngbehavior) if family == "ngspice" else None,
    )
    sandbox = state.allowed_paths()
    hierarchy = load_hierarchy(
        q.path,
        sandbox,
        profile,
        # Roots that widen a sandbox; with none they would go unused.
        simulator_roots=(() if sandbox is None else simulator_library_roots(simulator)),
        relative_to=state.config.working_dir,
    )
    check = check_hierarchy(hierarchy, simulator) if family == "ngspice" else None
    if check is not None and not profile.established and not check.confirms_all:
        # Outside the modes the reader's rules were checked for, an answer is
        # given only where ngspice confirms every value it was asked for.
        raise NetlistError(
            f"unsupported hierarchy ngbehavior {profile.ngbehavior!r}: the reader's rules are "
            f"established for {established_modes()}, and in another mode it answers only "
            f"when ngspice confirms its values, but {check.explanation()}. Query with one of "
            "those modes, or with ngspice installed and the deck readable by it."
        )
    selected = tuple(p.casefold() for p in q.instance) if q.instance else ()
    if selected and not any(
        tuple(p.casefold() for p in row.instance) == selected for row in hierarchy.instances
    ):
        note = unmatched_name_note(q.instance or (), [file.path for file in hierarchy.inputs])
        message = f"instance segments not found: {q.instance}"
        raise NetlistError(message if note is None else f"{message}. {note}")
    rows = [
        row
        for row in hierarchy.instances
        if tuple(p.casefold() for p in row.instance[: len(selected)]) == selected
        and (prefix is None or matches_prefix(row.reference, prefix))
    ]
    inputs = hierarchy.binding()["inputs"]
    page = _whole(rows)
    metadata = _page_meta(page, "instances")
    return {
        "data": {
            "instances": [row.row() for row in page["items"]],
            "profile": hierarchy.profile.reply(),
            "inputs": inputs,
            "ngspice_check": check.payload() if check is not None else None,
            # Deck-level, carried on every page as profile and inputs are: one
            # summary per file and build, whatever the number of values.
            "values_read_otherwise": stored_values.summaries(
                hierarchy.readings, services.session_ltspice_builds(state)
            ),
            "total": page["total"],
            "returned": page["returned"],
        },
        "page": metadata,
        # Every file the deck reads, known only once it is read.
        "_source": [entry["path"] for entry in inputs],
    }


class _TableRows(Sequence[dict[str, Any]]):
    """Index resident native quantities; materialize only the requested page."""

    def __init__(self, raw: DecodedRaw, traces: Sequence[TraceDescriptor]) -> None:
        self._blocks: list[tuple[int, TraceDescriptor, NDArray]] = []
        self._ends: list[int] = []
        total = 0
        for step in raw.get_steps():
            for trace in traces:
                wave = raw.get_wave(trace.name, step=step)
                if len(wave):
                    total += len(wave)
                    self._blocks.append((step, trace, wave))
                    self._ends.append(total)

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[row] for row in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        block = bisect_right(self._ends, index)
        step, trace, wave = self._blocks[block]
        sample_index = index - (self._ends[block - 1] if block else 0)
        sample = wave[sample_index]
        number = (
            {"real": float(sample.real), "imag": float(sample.imag)}
            if wave.dtype.kind == "c"
            else float(sample)
        )
        return {
            "signal": trace.name,
            "step_index": step,
            "sample_index": sample_index,
            "value": number,
            "unit": trace.unit,
        }


class _LogRows(Sequence[dict[str, Any]]):
    """Page detached measurements or physical native print blocks lazily.

    A measurement row is one value the log printed for a ``.meas``, the
    ``value_index``-th (a stepped table's row of that step), and is marked
    ``failed`` where LTspice printed that value failed
    (:func:`~ltspice_mcp.lib.log_types.measurement_failed`), so a failed value
    reads apart from one null for another reason.
    """

    def __init__(self, facts: Any, view: str, prefix: str | None) -> None:
        self._facts = facts
        self._view = view
        self._blocks: list[tuple[dict[str, Any], list[Any]]] = []
        self._ends: list[int] = []
        if view == "measurements":
            for name, entry in (facts or {}).get("measurements", {}).items():
                if prefix is None or matches_prefix(name, prefix):
                    self._append({"measurement": name, **entry}, entry["values"])
        else:
            for block in facts or []:
                if block["layout"] == "scalar_print":
                    entries = [
                        entry
                        for entry in block["entries"]
                        if prefix is None or matches_prefix(entry["label"], prefix)
                    ]
                    self._append(
                        {key: value for key, value in block.items() if key != "entries"}, entries
                    )
                elif prefix is None or matches_prefix(block["column"]["label"], prefix):
                    self._append(
                        {key: value for key, value in block.items() if key != "rows"},
                        block["rows"],
                    )

    def _append(self, metadata: dict[str, Any], rows: list[Any]) -> None:
        if rows:
            self._blocks.append((metadata, rows))
            self._ends.append((self._ends[-1] if self._ends else 0) + len(rows))

    def __len__(self) -> int:
        return self._ends[-1] if self._ends else 0

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[row] for row in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        block = bisect_right(self._ends, index)
        metadata, rows = self._blocks[block]
        ordinal = index - (self._ends[block - 1] if block else 0)
        if self._view == "measurements":
            row = {
                "measurement": metadata["measurement"],
                "value_index": ordinal,
                "value": rows[ordinal],
            }
            for key in ("range_from", "range_to", "at"):
                value = metadata.get(key)
                row[key] = value[ordinal] if isinstance(value, list) else value
            unreadable = metadata.get("unreadable")
            if unreadable is not None and ordinal in unreadable.get("steps", (ordinal,)):
                row["unreadable"] = unreadable
            for key in ("answer", "answer_unknown", "printed_once"):
                if key in metadata:
                    row[key] = metadata[key]
            unset = metadata.get("not_established")
            if unset is not None and ordinal in unset["steps"]:
                row["not_established"] = unset["reason"]
            row["failed"] = measurement_failed(self._facts, metadata["measurement"], ordinal)
            return row
        key = "entry" if metadata["layout"] == "scalar_print" else "row"
        return {**metadata, key: rows[ordinal]}


async def _log_results_page(
    query: ResultsQuery, source: services.AnalysisSource, state: SessionState
) -> dict[str, Any]:
    artifacts = await services.load_artifacts(source, state, require_raw=False)
    logs = artifacts.logs
    section_name = "measurements" if query.view == "measurements" else "native_tables"
    section = logs.section(section_name)
    if query.view == "measurements":
        # Refused with the run row's reason where the measurements were not
        # read (a QSPICE or Xyce run, a log not captured).
        services.require_measurements_read(source, logs)
    facts = logs.value(section_name)
    if query.view == "measurements" and facts is not None:
        # Each measurement names the field holding its result.
        facts = await services.answer_measurements(source, facts)
    page = _bounded_rows(query, _LogRows(facts, query.view, _check_prefix(query.prefix)))
    data = {
        "snapshot_id": artifacts.snapshot_id,
        "capture_facts": logs.capture_facts,
        "scan": logs.scan,
        "section": {key: value for key, value in section.items() if key != "value"},
        query.view: page["items"],
    }
    if query.view == "measurements" and facts is not None:
        data.update({key: value for key, value in facts.items() if key != "measurements"})
    return _with_observations(
        {"data": data, "page": _page_meta(page, query.view), "_source": _read_from(query, source)},
        [*source.observations, *services.pairing_observations(source, logs, reads_log=True)],
    )


#: The most rows a ``results`` view is read whole into. An answer is computed
#: whole before it is presented, so a bigger view is refused, by its count,
#: before any of its rows is built.
RESULTS_VIEW_ROWS_BOUND = 100_000

_NARROWER_VIEW = {
    "measurements": (
        "Name fewer measurements with `prefix`, or read them with `analyze_results` "
        "(recipe `measurements`), or `api.measurements(path)`."
    ),
    "native_tables": (
        "Name fewer quantities with `prefix`, or read them with `api.load_raw` "
        "or the log in Python."
    ),
}
_NARROWER_SIGNALS = (
    "Name fewer signals with `prefix`, or read the values with `analyze_results` "
    "(recipe `value`), or in Python with `api.load_raw(path, signals=[...])`, "
    "which returns arrays."
)


def _bounded_rows(query: ResultsQuery, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """``rows`` whole, or ``view_too_large`` when there are more than the bound;
    counted before a row is built."""
    count = len(rows)
    if count > RESULTS_VIEW_ROWS_BOUND:
        # A job's view reads one case's files whichever case is named, so
        # naming a case is no fix.
        fixes = _NARROWER_VIEW.get(query.view, _NARROWER_SIGNALS)
        raise _QueryError(
            "view_too_large",
            f"The {query.view} view holds {count:,} rows, more than the {RESULTS_VIEW_ROWS_BOUND:,} "
            f"a results view is read whole into. {fixes}",
        )
    return _whole(rows)


def _read_from(query: ResultsQuery, source: services.AnalysisSource) -> list[str]:
    """The files a results answer was read from, which its pages are checked
    against: none for a job's results, which a job never rewrites."""
    if query.job_id is not None:
        return []
    return [str(path) for path in (source.raw, source.log) if path]


def _with_observations(
    page: dict[str, Any], observations: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    """A results page carrying what its read says of its results, if anything."""
    if observations:
        page["data"]["observations"] = list(observations)
    return page


async def _results_page(query: ResultsQuery, state: SessionState) -> dict[str, Any]:
    log_view = query.view in ("measurements", "native_tables")
    if query.path is not None:
        source = await asyncio.to_thread(
            services.resolve_analysis_source,
            state,
            raw_file=None if log_view else query.path,
            log_file=query.path if log_view else None,
            plot_index=query.plot_index or 0,
            dialect=query.dialect,
        )
    else:
        assert query.job_id is not None
        job = await services.resolve_job_async(query.job_id, state)
        run = await services.experiment_run_context(
            job,
            state,
            run_index=query.run_index,
            case_id=query.case_id,
            require_raw=not log_view,
            other_raw=query.other_raw,
        )
        source = services.source_for_run(
            run, plot_index=query.plot_index or 0, dialect=query.dialect
        )
    if log_view:
        return await _log_results_page(query, source, state)
    raw = await services.load_raw(source, state)
    descriptor = raw.descriptor
    prefix = _check_prefix(query.prefix)
    traces = [
        trace
        for trace in descriptor.signals()
        if prefix is None or matches_prefix(trace.name, prefix)
    ]
    rows: Sequence[dict[str, Any]]
    if query.view == "plots":
        rows = [asdict(plot.descriptor) for plot in raw.plots]
    elif query.view == "signals":
        rows = [
            {
                **asdict(trace),
                "axis": descriptor.axis is not None and trace.name == descriptor.axis.name,
            }
            for trace in traces
        ]
    else:
        if descriptor.axis is not None:
            raise _QueryError("no_table", "table view requires a plot with no sampled axis")

        rows = await asyncio.to_thread(_TableRows, raw, traces)
    observations = await asyncio.to_thread(services.read_observations, source, raw)
    page = await asyncio.to_thread(_bounded_rows, query, rows)
    data = {
        "snapshot_id": descriptor.snapshot_id,
        "plot_index": raw.plot_index,
        "dialect": descriptor.dialect,
        "analysis": descriptor.analysis,
        "axis": asdict(descriptor.axis) if descriptor.axis else None,
        query.view: page["items"],
    }
    return _with_observations(
        {"data": data, "page": _page_meta(page, query.view), "_source": _read_from(query, source)},
        observations,
    )


async def _dispatch(query: Query, state: SessionState) -> dict[str, Any]:
    if isinstance(query, ResultsQuery):
        return await _results_page(query, state)
    if isinstance(query, CapabilitiesQuery):
        wanted = set(query.fields) if query.fields is not None else None
        # Executables are identified only for a report that shows them. A
        # selector carries a ':' and a family name never does, so the two
        # tables share one mapping.
        simulators = {
            **(state.available_simulators if wanted is None or "simulators" in wanted else {}),
            **(state.named_simulators if wanted is None or "named_executables" in wanted else {}),
        }

        def probe() -> tuple[RasterSupport, dict[str, SimulatorExecutable | None]]:
            # Off the loop: the first successful raster probe loads the native
            # Cairo library, and the first identification of an executable
            # digests it.
            identities = {name: executable_identity(cls) for name, cls in simulators.items()}
            return raster_support(), identities

        raster, executables = await asyncio.to_thread(probe)
        report = _do_capabilities(state, raster, executables)
        if wanted is not None:
            report = {key: value for key, value in report.items() if key in wanted}
        return {"data": report}
    if isinstance(query, SymbolsQuery):
        return await _do_symbols(query, state)
    if isinstance(query, SymbolQuery):
        return await _do_symbol(query, state)
    if isinstance(query, NetQuery):
        return await _do_net(query, state)
    if isinstance(query, ComponentsQuery):
        return await _do_components(query, state)
    if isinstance(query, HierarchyQuery):
        return await asyncio.to_thread(_hierarchy_page, query, state)
    if isinstance(query, ReferenceQuery):
        return _do_reference(query, frozenset(state.tool_dispatch))
    if isinstance(query, GuideQuery):
        return _do_guide(query, state)
    if isinstance(query, SimulatorDocsQuery):
        return await asyncio.to_thread(_simulator_docs_page, query, state)
    if isinstance(query, OpenInLtspiceQuery):
        return await _do_open_in_ltspice(query, state)
    # A page is read by _answer_batch, never dispatched as a lookup.
    assert not isinstance(query, PageQuery)
    # Exhaustive over the sealed union: ModelQuery is the only remaining member.
    return await _do_model(query, state)


_ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {"type": "string"},
        "message": {"type": "string"},
        "supported": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
        "hint": HINT_SCHEMA,
    },
    "required": ["code", "message"],
}

#: The ``reference`` kind's payload, declared inside the otherwise-open per-item
#: ``data``. ``matches`` and ``contents`` are names no other kind returns, so
#: declaring them here says what a reference answer looks like without saying
#: anything about a net trace or a component list.
_REFERENCE_FIELD_ENTRY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "description": "Argument name; dotted inside a nested object."},
        "type": {
            "type": "string",
            "description": "The type, with enum members written out and any bounds appended.",
        },
        "required": {"type": "boolean", "description": "Present only when the field is required."},
        "default": {
            "type": "string",
            "description": "The default as JSON, or a word for what a factory produces.",
        },
        "description": {
            "type": "string",
            "description": "Units and conventions, where it has any.",
        },
    },
    "required": ["name", "type"],
}

#: A match's field: its entry, or, for an entry two matches of its tool carry
#: alike, its name, which names the entry in ``data.shared_fields`` of the
#: reply that gives the matches (the first reply, for a page of them).
_REFERENCE_FIELD_SCHEMA: dict[str, Any] = {
    "anyOf": [
        _REFERENCE_FIELD_ENTRY_SCHEMA,
        {
            "type": "string",
            "description": (
                "The name of an entry given once, in data.shared_fields[tool] of the "
                "first reply: two or more matches of this tool carry it alike."
            ),
        },
    ]
}

_REFERENCE_BRANCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "family": {
            "type": "string",
            "description": "What this branch is to its tool: recipe, op, check, action, ...",
        },
        "name": {"type": "string", "description": "The discriminant value to pass."},
        "summary": {"type": "string"},
        "call": {"type": "string", "description": "How the call carrying this branch is written."},
        "fields": {"type": "array", "items": _REFERENCE_FIELD_SCHEMA, CUT: ITEMS},
    },
    "required": ["tool", "family", "name", "summary"],
}

_REFERENCE_DATA_PROPERTIES: dict[str, Any] = {
    # Echoed by the 'reference' and 'model' kinds alike, and null on a 'model'
    # enumerate that lists everything rather than the names containing it.
    "query": {"type": ["string", "null"]},
    # A map, which the presenter never cuts: it is bounded by the fields of
    # the tools the matches are of, and a page of matches leaves it out.
    "shared_fields": {
        "type": "object",
        "additionalProperties": {
            "type": "object",
            "additionalProperties": _REFERENCE_FIELD_ENTRY_SCHEMA,
        },
        "description": (
            "Each field entry two or more matches of one tool carry alike, by tool and "
            "name; each such match lists the name, a string, in its place."
        ),
    },
    "matches": {
        "type": "array",
        CUT: ITEMS,
        "items": _REFERENCE_BRANCH_SCHEMA,
        "description": (
            "Best matches first, each with its field table; a field given as a bare "
            "name is in shared_fields."
        ),
    },
    "total_matches": {"type": "integer"},
    "contents": {
        "type": "array",
        CUT: ITEMS,
        "description": "The table of contents, returned when no query was given.",
        "items": {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "family": {"type": "string"},
                "branches": {
                    "type": "array",
                    CUT: ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "summary": {"type": "string"}},
                        "required": ["name", "summary"],
                    },
                },
            },
            "required": ["tool", "family", "branches"],
        },
    },
    "total_branches": {"type": "integer"},
    "hint": {
        "type": "string",
        "description": "What to ask next: how to narrow, widen, or reach the full guide.",
    },
}

#: The ``guide`` kind's payload: the text itself, and which part of the guide
#: it is. Result queries also return ``section``, as log-section metadata.
_GUIDE_DATA_PROPERTIES: dict[str, Any] = {
    "section": {
        "type": ["string", "null"],
        "description": "The section read; absent for the core and its index.",
    },
    "heading": {
        "type": "string",
        "description": "The heading read, as the section spells it; absent for a whole section.",
    },
    "title": {"type": "string"},
    "text": {"type": "string", "description": "Markdown."},
}

#: The ``simulator_docs`` kind's payload: the list, or one document's sections.
_SIMULATOR_DOCS_DATA_PROPERTIES: dict[str, Any] = {
    "source": {"type": "string", "description": "The directory the documents are read from."},
    "docs": {
        "type": "array",
        CUT: ITEMS,
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "What to pass as name."},
                "title": {"type": "string"},
                "description": {"type": "string"},
            },
            "required": ["name", "title", "description"],
        },
    },
    "sections": {
        "type": "array",
        CUT: ITEMS,
        "description": "The document in order, cut at its second-level headings.",
        "items": {
            "type": "object",
            "properties": {
                "heading": {"type": "string"},
                "text": {"type": "string", "description": "Markdown, heading line included."},
            },
            "required": ["heading", "text"],
        },
    },
}

#: A sheet open in a window, compared with its file: what a listed document
#: and the reply to a query naming the sheet both say of it.
_OPEN_SHEET_PROPERTIES: dict[str, Any] = {
    "path": {"type": "string", "description": "As LTspice spells it."},
    **LTSPICE_WINDOW_PROPERTIES,
    "sha256": {
        "type": "string",
        "description": "Of the file: what edit_schematic takes as expected_sha256.",
    },
    "differs_from_file": {
        "type": "boolean",
        "description": (
            "The window's copy is not the file's: unsaved changes, or a "
            "file that changed after it was opened. Only for a sheet the "
            "server may read."
        ),
    },
    "difference": {"type": "string"},
}

#: Where a listed document's window differs from its file: at most
#: ``_DIFFERENCE_ENTRIES_LIMIT`` entries a side, made so in ``_design_row``,
#: whose ``difference_referral`` names the call that reads every one.
_LISTED_DIFFERENCE: dict[str, Any] = {
    side: LTSPICE_DIFFERENCE_ENTRIES[side] for side in ("only_in_window", "only_in_file")
}

#: The ``open_in_ltspice`` kind's payload: the documents open, or, for a query
#: naming a sheet, that sheet with every entry where it differs.
_OPEN_DESIGNS_DATA_PROPERTIES: dict[str, Any] = {
    "windows": {"type": "integer", "description": "How many LTspice windows are running."},
    "total": {"type": "integer", "description": "How many documents they have open in all."},
    "designs": {
        "type": "array",
        CUT: rows("pid", "path"),
        "items": {
            "type": "object",
            "properties": {
                **_OPEN_SHEET_PROPERTIES,
                "kind": {"enum": ["schematic", "netlist", "other"]},
                "active": {
                    "type": "boolean",
                    "description": "The document in front in its window.",
                },
                "in_sandbox": {
                    "type": "boolean",
                    "description": "Whether this server may read and edit the file.",
                },
                **_LISTED_DIFFERENCE,
                "difference_omitted": LTSPICE_DIFFERENCE_ENTRIES["difference_omitted"],
                "hint": LTSPICE_DIFFERENCE_ENTRIES["hint"],
                "difference_referral": {
                    "type": "object",
                    "description": (
                        "Where more entries differ than the row lists: the call that "
                        "reads every one, and how many of each side the row left out."
                    ),
                    "properties": {
                        "call": {"type": "string"},
                        "omitted": {
                            "type": "object",
                            "properties": {
                                "only_in_window": {"type": "integer"},
                                "only_in_file": {"type": "integer"},
                            },
                            "required": ["only_in_window", "only_in_file"],
                        },
                    },
                    "required": ["call", "omitted"],
                },
            },
            "required": ["path", "kind", "active", "pid", "version", "in_sandbox"],
        },
    },
    **_OPEN_SHEET_PROPERTIES,
    "only_in_window": LTSPICE_DIFFERENCE_ENTRIES["only_in_window"],
    "only_in_file": LTSPICE_DIFFERENCE_ENTRIES["only_in_file"],
}

#: The ``results`` kind's ``measurements`` view: one row per value the log
#: printed for a ``.meas`` (``_LogRows``), and what LTspice printed as failed.
_MEASUREMENTS_DATA_PROPERTIES: dict[str, Any] = {
    "measurements": {
        "type": "array",
        # A row is cut whole, so its answer, failed and unreadable stay with it.
        CUT: rows("measurement", "value_index"),
        "items": {
            "type": "object",
            "properties": {
                "measurement": {"type": "string"},
                "value_index": {
                    "type": "integer",
                    "description": (
                        "Which value the log printed for this .meas, from 0; in a "
                        "stepped table, its row."
                    ),
                },
                "value": {"type": ["number", "null"]},
                "range_from": {"type": ["number", "null"]},
                "range_to": {"type": ["number", "null"]},
                "at": {"type": ["number", "null"]},
                "unreadable": UNREADABLE_SCHEMA,
                "printed_once": PRINTED_ONCE_SCHEMA,
                "answer": {
                    "type": "string",
                    "enum": ["value", "at"],
                    "description": (
                        "The field holding the measurement's result: 'at' for a "
                        "WHEN with no FIND printed on its own line, whose value is "
                        "the level it searched for; 'value' otherwise."
                    ),
                },
                "answer_unknown": {
                    "type": "string",
                    "description": "Why the field holding the result is not known.",
                },
                "not_established": {
                    "type": "string",
                    "description": (
                        "Why the value printed in this row is not established as "
                        "the result, which is then null: LTspice XVII prints 0 in "
                        "a stepped table for a step whose measurement failed."
                    ),
                },
                "failed": {
                    "type": "boolean",
                    "description": (
                        "True where LTspice printed this value failed: the .meas "
                        "FAIL'ed, or 'failed' in this row of its stepped table. "
                        "Absent where the value was taken, or is null for another "
                        "reason (see unreadable)."
                    ),
                },
            },
            "required": ["measurement", "value_index"],
        },
    },
    "failed_measurements": {
        "type": "array",
        "items": {"type": "string"},
        CUT: NEVER,
        "description": (
            "The measurements LTspice printed as failed at any step; each failed "
            "value's row is marked failed."
        ),
    },
}

#: The lists of the kinds that list rows of a circuit or of a search: each
#: declared once, with how the presenter may cut it.
_LISTING_DATA_PROPERTIES: dict[str, Any] = {
    "symbols": {
        "type": "array",
        "items": {"type": "string"},
        CUT: ITEMS,
        "description": "symbols: every symbol name found, sorted.",
    },
    "precedence": {
        "type": "array",
        "items": {"type": "object"},
        CUT: NEVER,
        "description": "symbols: the folders searched, in the order a name is looked up.",
    },
    "members": {
        "type": "array",
        CUT: rows("reference", "terminal"),
        "items": {
            "type": "object",
            "properties": {"reference": {"type": "string"}, "terminal": {"type": "integer"}},
            "required": ["reference", "terminal"],
        },
        "description": "net on a netlist: every card terminal on the node.",
    },
    "labels": {
        "type": "array",
        "items": {"type": "string"},
        CUT: ITEMS,
        "description": "net on a sheet: every net label on the trace.",
    },
    # Declared before coordinates: a net's next_cursor reads its pins.
    "pins": {
        "type": "array",
        CUT: rows("reference", "pin"),
        "items": {
            "type": "object",
            "properties": {"reference": {"type": "string"}, "pin": {"type": "string"}},
            "required": ["reference", "pin"],
        },
        "description": "net on a sheet: every pin on the trace.",
    },
    "coordinates": {
        "type": "array",
        CUT: ITEMS,
        "items": {"type": "object"},
        "description": "net on a sheet: every wire vertex on the trace.",
    },
    "components": {
        "type": "array",
        # A part inside a subcircuit also carries its subcircuit path, which
        # names it in entries_not_shown beside its reference.
        CUT: rows("reference"),
        "items": {
            "type": "object",
            "properties": {
                "reference": {"type": "string"},
                "subcircuit": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
            },
            "required": ["reference"],
        },
    },
    "instances": {
        "type": "array",
        CUT: rows("instance"),
        "items": {
            "type": "object",
            "properties": {"instance": {"type": "array", "items": {"type": "string"}, CUT: NEVER}},
            "required": ["instance"],
        },
        "description": "hierarchy: every selected instance.",
    },
    "inputs": {
        "type": "array",
        "items": {"type": "object"},
        CUT: NEVER,
        "description": "hierarchy: the files the deck reads, one each.",
    },
    "results": {
        "type": "array",
        CUT: rows("name", "source_path"),
        "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "source_path": {"type": "string"}},
            "required": ["name", "source_path"],
        },
        "description": "model: every model found.",
    },
    "pins_by_rotation": {
        "type": "object",
        "description": "symbol: the pins at each rotation asked, by rotation.",
        "additionalProperties": {
            "type": "array",
            "items": {"type": "object"},
            CUT: NEVER,
        },
    },
}

#: The ``capabilities`` report's lists: what went wrong at startup, and the
#: sandbox (null when none is set).
_CAPABILITIES_DATA_PROPERTIES: dict[str, Any] = {
    "diagnostics": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
    "allowed_paths": {"type": ["array", "null"], "items": {"type": "string"}, CUT: NEVER},
    "limits": {
        "type": "object",
        "description": "capabilities: the limits this session runs under.",
        "properties": {
            "inspect_page_size": {
                "type": "integer",
                "description": (
                    "The most entries of a list an inspect reply sends when no size "
                    "target is set; with a target, a reply holds as many as fit it."
                ),
            },
            "inspect_coordinate_page_size": {
                "type": "integer",
                "description": (
                    "The most wire vertices of a .asc net an inspect reply sends when no "
                    "size target is set; with a target, a reply holds as many as fit it."
                ),
            },
        },
    },
}

#: Every list an entry's ``data`` may hold, of every kind, in the order a
#: cut entry's ``next_cursor`` takes the first cut one.
_DATA_PROPERTIES: dict[str, Any] = {
    **_REFERENCE_DATA_PROPERTIES,
    **_GUIDE_DATA_PROPERTIES,
    **_SIMULATOR_DOCS_DATA_PROPERTIES,
    **_OPEN_DESIGNS_DATA_PROPERTIES,
    **_LISTING_DATA_PROPERTIES,
    **_CAPABILITIES_DATA_PROPERTIES,
    **_MEASUREMENTS_DATA_PROPERTIES,
    "values_read_otherwise": stored_values.SUMMARIES_SCHEMA,
    "letter_unknown": {
        "type": "array",
        "items": {"type": "string"},
        CUT: NEVER,
        "description": (
            "components with a prefix on a .asc: the parts whose "
            "element letter is not known, since neither the part nor "
            "a symbol found for it gives a Prefix. The prefix could "
            "not be applied to them, so they are not listed."
        ),
    },
    "plot_index": {"type": "integer", "minimum": 0},
    "snapshot_id": {"type": "string"},
    "dialect": {"type": "string"},
    "analysis": {"type": "string"},
    "axis": {"type": ["object", "null"]},
    "plots": {"type": "array", "items": {"type": "object"}, CUT: ITEMS},
    "signals": {"type": "array", "items": {"type": "object"}, CUT: ITEMS},
    "table": {"type": "array", "items": {"type": "object"}, CUT: ITEMS},
    "native_tables": {"type": "array", "items": {"type": "object"}, CUT: ITEMS},
    "capture_facts": {"type": "object"},
    "scan": {"type": "object"},
    "observations": {
        "type": "array",
        "items": {"type": "object"},
        CUT: NEVER,
        "description": (
            "What the results read say of themselves: partial_raw for a stopped "
            "case's kept raw; and, in a stored answer, how the files it was "
            "computed from were read (read_as_windows_1252)."
        ),
    },
    "repeated_references": {
        "type": "array",
        CUT: ITEMS,
        "description": (
            "A netlist's references that more than one card of "
            "one scope carries, each with the first line of every "
            "such card and, inside a body, its subcircuit."
        ),
        "items": REPEATED_REFERENCE_SCHEMA,
    },
    "warnings": WARNINGS_SCHEMA,
    "section": {
        "anyOf": [
            _GUIDE_DATA_PROPERTIES["section"],
            {"type": "object"},
        ]
    },
}

#: The order of an entry's lists, by name: a cut entry's ``next_cursor`` is
#: the cursor of the first cut one.
_LIST_ORDER: dict[str, int] = {name: order for order, name in enumerate(_DATA_PROPERTIES)}

#: What ``entries_not_shown`` holds: by list, the facts the entries left out carry.
_ENTRIES_NOT_SHOWN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present when entries of a list were left out and some carry a fact: by "
        "list, counts per kind ('symbol_problem', 'repeated_params', 'failed', "
        "'model.reason', ...) over the entries after those sent, and entries naming "
        "a few, each with a cursor that starts at it (pass it as the query's "
        "cursor). A kind every entry carries is given by its count. '*' sums the "
        "lists the part's bound left out. Never cut."
    ),
    "additionalProperties": {
        "type": "object",
        "properties": {
            "counts": {"type": "object", "additionalProperties": {"type": "integer"}},
            "groups": {"type": "integer", "minimum": 1},
            "entries": {
                "type": "array",
                CUT: NEVER,
                "items": {
                    "type": "object",
                    "properties": {
                        "kinds": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
                        "cursor": {"type": "string"},
                    },
                    "required": ["kinds"],
                },
            },
        },
        "required": ["counts"],
    },
}

#: One entry of ``results``: one query's answer, or its error.
_ENTRY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "index": {"type": "integer"},
        "kind": {"type": ["string", "null"]},
        "ok": {"type": "boolean"},
        "error": _ERROR_SCHEMA,
        "tool": {
            "type": "string",
            "description": "On a 'page' entry: the tool whose reply the page is of.",
        },
        "reply": {
            "type": "object",
            "description": "On a 'page' entry: the page, in that tool's output schema.",
        },
        # Kind-specific payload; its shape is documented per kind in the
        # module docstring, and every list it may hold is declared.
        "data": {"type": "object", "properties": _DATA_PROPERTIES},
        "cut": CUT_SCHEMA,
        "stored_answer": STORED_ANSWER_SCHEMA,
        "page_of": PAGE_OF_SCHEMA,
        "source_changed": SOURCE_CHANGED_SCHEMA,
        "source_not_checked": SOURCE_NOT_CHECKED_SCHEMA,
        "entries_not_shown": _ENTRIES_NOT_SHOWN_SCHEMA,
        "next_cursor": {
            "type": "string",
            "description": (
                "The cursor of the first list cut: on a page, of the list it reads; "
                "absent once that list is read whole. cut names every cut list's own."
            ),
        },
        "page": {
            "type": "object",
            "description": (
                "Counters of this entry's lists, summed over every list it cut or "
                "reads (a .asc net has pins and coordinates); cut says the same per list."
            ),
            "properties": {
                "total": {
                    "type": "integer",
                    "description": "Entries the lists hold in all.",
                },
                "returned": {"type": "integer", "description": "Entries in this reply."},
                "truncated": {
                    "type": "boolean",
                    "description": "Entries remain after those sent in a list cut.",
                },
                "collections": {
                    "type": "object",
                    "description": "Per-list counters, keyed by the data key of the list.",
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "total": {"type": "integer"},
                            "returned": {"type": "integer"},
                            "truncated": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
    "required": ["index", "kind", "ok"],
    "additionalProperties": False,
}

_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        # Call-level outcome over the per-item batch: complete when every query
        # succeeded, partial when any query failed. The shared envelope's other
        # values are absent because inspect cannot reach them: per-item
        # isolation turns every query fault into that item's error, and a
        # call-level fault raises — server.call_tool's catch-all then answers
        # with isError and no structuredContent, so it is never carried by
        # this envelope.
        "outcome": outcome_schema("complete", "partial"),
        "results": {"type": "array", CUT: NEVER, "items": _ENTRY_SCHEMA},
        "count": {"type": "integer"},
        "ok_count": {"type": "integer"},
        "error_count": {"type": "integer"},
        # Per-query faults stay on their own entry's 'error' and never surface here.
        "observations": {
            "type": "array",
            CUT: NEVER,
            "description": (
                "budget_not_met when the reply is over its target, and the 8-bit "
                "reading of the files the call read (read_as_windows_1252)."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "kind": {"type": "string"},
                    "detail": {"type": "string"},
                },
                "required": ["code", "kind", "detail"],
                "additionalProperties": True,
            },
        },
        "hint": HINT_SCHEMA,
    },
    "required": ["outcome", "results", "count"],
}

INSPECT_DESCRIPTION = (
    "Read-only lookups over the server and the circuits it can reach, batched as "
    "independent 'queries'. Kinds: 'capabilities', 'symbols', 'symbol', 'net', "
    "'components', 'hierarchy', 'model', 'results', 'reference', 'guide', 'simulator_docs', "
    "'open_in_ltspice', 'page' "
    "— each with its own arguments, "
    "described on its branch of the query schema. 'reference' searches every tool's "
    "recipes, ops, checks and their fields in plain words ('phase margin'). 'guide' "
    "returns the guide's core, one 'section' its index names, or one 'heading' of it; "
    "'symbol' every rotation or one 'rotation'. Each query's answer is computed "
    "whole; a reply too long for its target cuts the answer's lists, and 'page' "
    "with a cut entry's next reads on a cut reply of any tool. A denied path, a stale "
    "cursor, an unknown kind, or a malformed query fails only that item; every "
    "other query still returns. It is the only tool on this surface that never writes."
)

# ---------------------------------------------------------------------------
# The reply: each query's complete answer, presented under one target
# ---------------------------------------------------------------------------

#: The most wire vertices of a ``.asc`` net an MCP reply with no target
#: sends; every other list it may cut holds ``MAX_PAGE_SIZE``.
_COORDINATES_WITHOUT_TARGET = 500

#: The kinds of fact an entry of a cut list may carry, which
#: ``entries_not_shown`` counts for the entries left out (``_entry_facts``).
_FACT_KINDS: tuple[str, ...] = (
    "symbol_problem",
    "repeated_params",
    "repeated_reference",
    "only_in_window",
    "only_in_file",
    "connectivity_reason",
    "model.reason",
    "address.reason",
    "failed",
    "unreadable",
    "not_established",
    "differs_from_file",
    "not_in_sandbox",
)

#: The most ``entries_not_shown`` takes, in estimated tokens: every kind
#: counted in one list and in the lists summed after it, and three entries
#: named by an identity and a cursor of ordinary length (``lib/not_shown.py``).
_NOT_SHOWN_BOUND_TOKENS: int = not_shown.worst_bound(
    _FACT_KINDS,
    identity={"reference": "r" * 32, "subcircuit": ["s" * 16, "s" * 16]},
    cursor="c" * 160,
    field="entries_not_shown",
    entries="entries",
    group="repeated_references",
    folded=True,
)


def _entry_facts(name: str, row: Any) -> tuple[str, ...]:
    """The facts one entry of the list ``name`` carries: what it states of a
    problem, which a reply that leaves the entry out counts
    (``entries_not_shown``). The one place that says it, for every kind; a
    list whose rows state no problem gives none."""
    if name in ("repeated_references", "only_in_window", "only_in_file"):
        # Each entry of these is itself the fact.
        return ("repeated_reference",) if name == "repeated_references" else (name,)
    if not isinstance(row, Mapping):
        return ()
    if name == "components":
        return tuple(kind for kind in ("symbol_problem", "repeated_params") if row.get(kind))
    if name == "instances":
        facts = ["connectivity_reason"] if row.get("connectivity_reason") else []
        for part in ("model", "address"):
            held = row.get(part)
            if isinstance(held, Mapping) and held.get("reason"):
                facts.append(f"{part}.reason")
        return tuple(facts)
    if name == "measurements":
        return tuple(kind for kind in ("failed", "unreadable", "not_established") if row.get(kind))
    if name == "designs":
        facts = ["differs_from_file"] if row.get("differs_from_file") else []
        if row.get("in_sandbox") is False:
            facts.append("not_in_sandbox")
        return tuple(facts)
    return ()


def _entry_identity(name: str, index: int, row: Any) -> dict[str, Any]:
    """What names an entry of the list ``name`` in ``entries_not_shown``."""
    keys = (_DATA_PROPERTIES.get(name) or {}).get(CUT)
    if isinstance(keys, Mapping) and isinstance(row, Mapping):
        named = (*keys.get("rows", ()), "subcircuit")
        return {key: row[key] for key in named if key in row}
    return {"index": index}


def _last(pointer: str) -> str:
    return split_pointer(pointer)[-1]


#: What a cut entry adds to ask for less, by kind, after the call that reads on.
_NARROWER_COMPONENT_LIST = "Or ask for fewer rows with a prefix."
_NARROWER: dict[str, str] = {
    "components": "Or ask for fewer rows with a prefix, or detail='list'.",
    "symbols": "Or ask for fewer names with a filter.",
    "hierarchy": "Or ask for fewer instances with an instance path or a prefix.",
    "model": "Or ask for fewer models with a narrower query, or libs.",
    "results": "Or ask for fewer rows with a prefix.",
    "simulator_docs": "Or read one document with name.",
    "open_in_ltspice": "Or read one sheet with path.",
    "reference": "Or ask for fewer matches with a smaller limit or a narrower query.",
    "net": "No narrower query of one net can be asked: read on with the cursor.",
}

#: What a last page of a sheet net's pins adds where the first reply cut the
#: coordinates, which the stored answer keeps (``StoredAnswer.first_cut``).
_COORDINATES_CUT = (
    "Every pin is read. The coordinates continue from the first reply's "
    "cut['/data/coordinates'].next."
)

#: The same, for an answer stored before it kept what its first reply cut.
_EVERY_PIN_READ = (
    "Every pin is read. Where the first reply cut the coordinates, they continue "
    "from its cut['/data/coordinates'].next."
)

_SHARED_IN_FIRST_REPLY = (
    "A field given as a bare name is in data.shared_fields[tool][name] of the "
    "first reply; a page does not repeat it."
)


def _holds_a_shared_stub(held: ListCut, whole: Mapping) -> bool:
    """Whether the matches a page of a reference answer holds list a field
    by its name alone, naming an entry of ``data.shared_fields``, which the
    page leaves out."""
    matches = (whole.get("data") or {}).get("matches") or []
    return any(
        isinstance(field, str)
        for match in matches[held.offset : held.offset + held.returned]
        for field in match.get("fields") or ()
    )


def _old_page_fields(
    entry: dict[str, Any], cut: Mapping[str, ListCut], paged: str | None, whole: Mapping
) -> None:
    """Fill the page fields an entry carried before replies were cut by size,
    from ``cut``: ``page`` with its ``collections``, the counters in ``data``
    (``COLLECTION_COUNTERS``) and ``next_cursor``, the cursor of the first
    cut list (on a page, of the list it reads). ``whole`` is the complete
    answer. The one place they are filled, kept until the next breaking release."""
    data = entry["data"]
    if paged is None:
        collections = {
            name: {"truncated": False, **counts}
            for name, counts in ((entry.get("page") or {}).get("collections") or {}).items()
        }
    else:
        # A page holds one list: the counters of the others say nothing of it.
        collections = {}
        own = COLLECTION_COUNTERS.get(_last(paged), (None, None, None))
        for name, (_total, returned, truncated) in COLLECTION_COUNTERS.items():
            if name == _last(paged) or name not in (whole.get("data") or {}):
                continue
            for key in (returned, truncated):
                if key is not None and key not in own:
                    data.pop(key, None)
    for pointer, held in cut.items():
        name = _last(pointer)
        collections[name] = {
            "total": held.total,
            "returned": held.returned,
            "truncated": held.left_out,
        }
        counters = COLLECTION_COUNTERS.get(name)
        if counters is not None:
            total, returned, truncated = counters
            if total is not None:
                data[total] = held.total
            data[returned] = held.returned
            if truncated is not None:
                data[truncated] = held.left_out
    entry["page"] = {
        "total": sum(counts["total"] for counts in collections.values()),
        "returned": sum(counts["returned"] for counts in collections.values()),
        "truncated": any(counts["truncated"] for counts in collections.values()),
        "collections": collections,
    }
    if paged is not None:
        entry["next_cursor"] = cut[paged].next if paged in cut else None
        return
    ordered = sorted(
        cut.items(), key=lambda item: _LIST_ORDER.get(_last(item[0]), len(_LIST_ORDER))
    )
    entry["next_cursor"] = next((held.next for _pointer, held in ordered if held.next), None)


def _cut_sentences(
    kind: str,
    asked: Mapping[str, Any],
    cut: Mapping[str, ListCut],
    paged: str | None,
    whole: Mapping,
    stored: StoredAnswer | None,
) -> list[str]:
    """What a cut entry's ``data.hint`` says first: for each list cut, what
    it holds, then the call that reads the rest; then how to ask for less."""
    said: list[str] = []
    for pointer, held in cut.items():
        name = _last(pointer)
        if held.next is not None:
            sent = (
                f"{held.returned} of {held.total}"
                if not held.offset
                else f"{held.offset + 1}-{held.offset + held.returned} of {held.total}"
            )
            said.append(f"{name}: {sent} sent.")
        elif held.left_out:
            said.append(f"{name}: {not_sent({name: held.after}, kept=False)}")
    if any(held.next is not None for held in cut.values()):
        said.append(f"Read the rest with {PAGE_CALL}.")
    pins = cut.get("/data/pins")
    if (
        paged == "/data/pins"
        and pins is not None
        and pins.next is None
        and (whole.get("data") or {}).get("coordinates")
    ):
        first_cut = None if stored is None else stored.first_cut
        if first_cut is None:
            said.append(_EVERY_PIN_READ)
        elif "/data/coordinates" in first_cut:
            said.append(_COORDINATES_CUT)
    matches = cut.get("/data/matches")
    if paged == "/data/matches" and matches is not None and _holds_a_shared_stub(matches, whole):
        said.append(_SHARED_IN_FIRST_REPLY)
    if any(held.left_out for held in cut.values()):
        narrower = _NARROWER.get(kind)
        # A lever the query already pulled is no way to ask for less.
        if kind == "components" and asked.get("detail") != "full":
            narrower = _NARROWER_COMPONENT_LIST
        if (
            (kind == "open_in_ltspice" and asked.get("path") is not None)
            or (kind == "simulator_docs" and asked.get("name") is not None)
            or (kind == "reference" and asked.get("query") is None)
        ):
            narrower = None
        if narrower:
            said.append(narrower)
    return said


def _say_how_to_read_on(
    kind: str, asked: Mapping[str, Any], index: int, whole: Mapping[str, Any]
) -> tuple[Annotate, dict[str, int]]:
    """The words a cut of ``whole``, one query's complete answer, adds to its
    entry at ``index`` of the batch, and the bound ``entries_not_shown``
    reserves of the target. ``asked`` is the query as the caller sent it,
    without its cursor: the call that reads on is that query with the cut
    list's cursor."""
    lists = {
        f"/data/{name}": entries
        for name, entries in (whole.get("data") or {}).items()
        if isinstance(entries, list)
    }
    facts = {
        pointer: table
        for pointer, entries in lists.items()
        if (
            table := not_shown.Facts.of(
                entries,
                functools.partial(_entry_facts, _last(pointer)),
                functools.partial(_entry_identity, _last(pointer)),
            )
        ).entries
    }

    def left_out(cut: Mapping[str, ListCut], stored: StoredAnswer | None) -> dict[str, Any]:
        groups: dict[str, not_shown.LeftOut] = {}
        for pointer, table in facts.items():
            held = cut.get(pointer)
            if held is None or not held.left_out:
                continue
            groups[_last(pointer)] = not_shown.LeftOut(
                table,
                held.offset + held.returned,
                (lambda at, pointer=pointer: stored_cursor(stored, pointer, at))
                if stored is not None
                else (lambda _at: None),
            )
        return not_shown.not_shown(
            groups, bound=_NOT_SHOWN_BOUND_TOKENS, field="entries_not_shown", entries="entries"
        )

    # The presenter builds the reply once per step of its fit, and a step
    # changes the cut of one list: an entry whose cut is as before is
    # annotated as before, so its fields are kept by the cut they follow from.
    made: dict[tuple[Any, ...], dict[str, Any]] = {}

    def annotate(
        node: dict[str, Any],
        cut: Mapping[str, ListCut],
        stored: StoredAnswer | None,
        paged: str | None,
    ) -> None:
        key = (
            tuple(sorted((p, c.total, c.returned, c.offset, c.next) for p, c in cut.items())),
            paged,
            None if stored is None else stored.id,
        )
        if key in made:
            node.clear()
            node.update(made[key])
            return
        annotate_afresh(node, cut, stored, paged)
        made[key] = dict(node)

    def annotate_afresh(
        node: dict[str, Any],
        cut: Mapping[str, ListCut],
        stored: StoredAnswer | None,
        paged: str | None,
    ) -> None:
        node["index"] = index
        if not cut:
            # Sent whole beside entries that were cut: as computed.
            node.pop("cut", None)
            return
        data = node["data"] = dict(node.get("data") or {})
        _old_page_fields(node, cut, paged, whole)
        said = _cut_sentences(kind, asked, cut, paged, whole, stored)
        if said:
            hint = data.get("hint")
            data["hint"] = " ".join([*said, *([hint] if hint else [])])
        part = left_out(cut, stored)
        if part:
            node["entries_not_shown"] = part

    reserve = 0
    first = left_out(
        {pointer: ListCut(len(entries), 1) for pointer, entries in lists.items()}, None
    )
    if first:
        reserve = min(
            estimate_tokens({"entries_not_shown": first}) + not_shown.RESERVE_MARGIN,
            _NOT_SHOWN_BOUND_TOKENS,
        )
    return annotate, ({"entries_not_shown": reserve} if reserve else {})


def _over_target(queries: Sequence[Query]) -> Over:
    """What a reply over its target says, beside what it cut: the argument
    that narrows each answer of the batch the presenter cannot cut."""
    more: list[str] = []
    if any(isinstance(q, GuideQuery) and q.section and q.heading is None for q in queries):
        more.append("A guide section reads one part at a time with heading.")
    if any(isinstance(q, SymbolQuery) and q.rotation is None for q in queries):
        more.append("A symbol reads at one rotation with rotation.")
    if any(isinstance(q, ReferenceQuery) and q.query is not None for q in queries):
        more.append("A reference search sends fewer matches with a smaller limit.")
    return functools.partial(say_over_target, more=" ".join(more))


def _as_asked(raw: Any) -> dict[str, Any]:
    """A query as the caller sent it, without its cursor: the call that reads
    on from a cut of its answer is this with the cut list's cursor."""
    if isinstance(raw, BaseModel):
        raw = raw.model_dump(mode="json", exclude_unset=True)
    asked = dict(raw) if isinstance(raw, Mapping) else {}
    asked.pop("cursor", None)
    return asked


def _question(query: Query) -> dict[str, Any]:
    """What a stored answer was computed for: the query's fields as given,
    without the cursor, and without a results view's limit, which says only
    how many rows a reply sends. A lookup's limit is how many matches the
    answer holds, so it stays."""
    left_out = {"cursor", "limit"} if isinstance(query, ResultsQuery) else {"cursor"}
    return query.model_dump(mode="json", exclude_defaults=True, exclude=left_out) | {
        "kind": query.kind
    }


def _asked_of(stored: StoredAnswer) -> dict[str, Any]:
    """The query a stored inspect answer was computed for, without its kind."""
    asked = dict(stored.snapshot.get("query") or {})
    asked.pop("kind", None)
    return asked


def _again(stored: StoredAnswer) -> str | None:
    """The call that gives the current answer of a stored inspect answer."""
    asked = dict(stored.snapshot.get("query") or {})
    kind = asked.pop("kind", None)
    return inspect_call(kind, **asked) if isinstance(kind, str) else None


def _cursor_asks_the_stored_question(
    query: Query, stored: StoredAnswer, state: SessionState
) -> None:
    """Refuse a page asked by a query other than the one whose answer is
    stored: its kind, and every field of its question (``_question``) must be
    the stored query's, its path the same file however spelled. Blocking."""
    again = "Send the query that gave the cursor, or this one without a cursor."
    asked = _question(query)
    held = dict(stored.snapshot.get("query") or {})
    if held.get("kind") != query.kind:
        raise InvalidCursorError(
            f"The cursor reads the answer to a {held.get('kind')} query, not a "
            f"{query.kind} query. {again}",
            show_hint=False,
        )
    path = asked.get("path")
    if isinstance(path, str):
        refuse_another_source(stored, path, state, "The cursor", again=again)
    elif isinstance(held.get("path"), str):
        raise InvalidCursorError(
            f"The cursor reads the answer to the query with path {held['path']}. {again}",
            show_hint=False,
        )
    for key in sorted((asked.keys() | held.keys()) - {"path", "kind"}):
        if asked.get(key) != held.get(key):
            raise InvalidCursorError(
                f"The cursor reads the answer to the query with {key} {held.get(key)!r}, "
                f"not {asked.get(key)!r}. {again}",
                show_hint=False,
            )


def _page_caps(stored: StoredAnswer, target: int | None) -> dict[str, int]:
    """The most entries a page of a stored inspect answer sends of each list
    at ``target``: with none, on an MCP reply, as a first reply holds them."""
    if target is not None or in_automatic_door():
        return {}
    return caps_without_target(
        stored.answer, _ENTRY_SCHEMA, named={"/data/coordinates": _COORDINATES_WITHOUT_TARGET}
    )


def _window_check(window: Mapping[str, Any], windows: OpenWindows) -> SourceCheck:
    """Whether the LTspice windows a stored answer was read from hold what
    they held: the documents listed, or one window's copy of a sheet.
    Blocking: asks the bridge once."""
    try:
        if "listing" in window:
            texts = set(window.get("texts") or ())
            _count, designs = windows.designs(lambda spelled: spelled in texts)
            now = _listing_digest(designs)
            if now == window["listing"]:
                return SourceCheck()
            return SourceCheck(
                ("the documents open in LTspice",),
                "This page is of the answer computed before the documents open in LTspice changed.",
            )
        path, pid = str(window["path"]), window["pid"]
        held = [sheet for sheet in windows.holding(Path(path)) if sheet.pid == pid]
    except WindowsUnavailable as exc:
        reason, why = "bridge_unavailable", f"LTspice cannot be asked here ({exc})"
    except BridgeError as exc:
        reason, why = "unreadable", f"LTspice did not answer ({exc})"
    else:
        if not held:
            reason, why = "window_closed", f"no window of LTspice process {pid} has it open now"
        elif _text_digest(held[0].text) == window["sha256"]:
            return SourceCheck()
        else:
            named = f"the window of LTspice process {pid} holding {path}"
            return SourceCheck(
                (named,), f"This page is of the answer computed before {named} changed."
            )
    subject = "the documents open in LTspice" if "listing" in window else window.get("path")
    return SourceCheck(
        reason=reason,
        unchecked_detail=(
            f"Whether {subject} changed since this answer was computed was not checked: {why}."
        ),
    )


#: The session's LTspice windows while a page of an inspect answer is read:
#: what its source check asks (``_sources_of``). Set by ``_answer_batch``.
_WINDOWS: ContextVar[OpenWindows | None] = ContextVar("_WINDOWS", default=None)


def _sources_of(stored: StoredAnswer) -> SourceCheck:
    """Whether the files and windows a stored inspect answer was read from
    are as they were: one stat per file, and the bridge asked once for a
    window. A job's results are not stamped, so not checked."""
    files = check_stamps(stored.stamps)
    window = (stored.snapshot.get("source") or {}).get("window")
    if not isinstance(window, Mapping):
        return files
    windows = _WINDOWS.get()
    seen = (
        _window_check(window, windows)
        if windows is not None
        else SourceCheck(
            reason="bridge_unavailable",
            unchecked_detail="Whether the window changed was not checked: no bridge was asked.",
        )
    )
    changed = (*files.changed, *seen.changed)
    detail = " ".join(part for part in (files.changed_detail, seen.changed_detail) if part)
    return SourceCheck(
        changed,
        detail,
        files.reason or seen.reason,
        files.unchecked_detail or seen.unchecked_detail,
    )


register_page_reader(
    "inspect",
    schema=_ENTRY_SCHEMA,
    gone="Send the query again without its cursor to read it afresh.",
    again=_again,
    # Each page's words are its call's: a query sent with its cursor places
    # the page at its own index (_page_of_query), the page call at the index of
    # the entry it continues (_page_of_any_tool).
    annotate=lambda _stored: (None, None),
    caps=_page_caps,
    sources=_sources_of,
)


def _page_of_query(
    found: Answer, query: Query, asked: Mapping[str, Any], index: int, state: SessionState
) -> Answer:
    """The page ``found`` placed as entry ``index`` of the batch, after its
    query is checked against the stored one; a results page holds at most the
    query's limit. Blocking."""
    assert isinstance(found.page, PageOf)
    stored = found.page.stored
    _cursor_asks_the_stored_question(query, stored, state)
    page = found.page
    if isinstance(query, ResultsQuery):
        page = dataclasses.replace(page, cap=query.limit)
    annotate, apart = _say_how_to_read_on(query.kind, asked, index, stored.answer)
    return dataclasses.replace(
        found, root=f"/results/{index}", annotate=annotate, apart=apart, page=page
    )


async def _fresh_answer(
    query: Query,
    asked: Mapping[str, Any],
    index: int,
    state: SessionState,
    target: int | None,
) -> tuple[dict[str, Any], Answer]:
    """One query's complete answer, as entry ``index`` of the batch, and what
    presenting it needs: its snapshot, the stamps of the files it was read
    from, its caps and its words about a cut."""
    # The files the query names are stamped before it reads them, so a write
    # made while it reads is a change its pages report; a file found only by
    # reading (an include, a simulator library) is stamped once found.
    named = [
        p
        for p in (getattr(query, "path", None), *(getattr(query, "libs", None) or ()))
        if isinstance(p, str)
    ]
    before = await asyncio.to_thread(
        lambda: {
            stamp[0]: stamp
            for stamp in stamp_sources(
                found for found in (sandboxed(p, state) for p in named) if found is not None
            )
        }
    )
    with recording_reads_apart() as reading:
        outcome = await _dispatch(query, state)
        statement = reading()
    entry: dict[str, Any] = {"index": index, "kind": query.kind, "ok": True}
    entry.update((key, value) for key, value in outcome.items() if not key.startswith("_"))
    data = entry.setdefault("data", {})
    # A value served at its cap rather than as asked says so on its item.
    held = query.argument_notes() if isinstance(query, NotedModel) else []
    if held:
        data["warnings"] = [*data.get("warnings", []), *held]
    if statement is not None:
        # Kept with a stored answer; the reply states it once, in the envelope.
        data["observations"] = [*data.get("observations", []), reading_observation(statement)]
    files = [str(path) for path in outcome.get("_source") or ()]
    window = outcome.get("_window")
    path = getattr(query, "path", None)
    automatic = in_automatic_door()

    def prepared() -> tuple[Answer, dict[str, Any]]:
        # Off the loop: a stat per file, and the facts over every row.
        taken = tuple(before.get(stamp[0], stamp) for stamp in stamp_sources(files))
        resolved = sandboxed(path, state) if isinstance(path, str) else None
        snapshot = {
            "path": None if resolved is None else str(resolved),
            "query": _question(query),
            # What the answer was read from, kept small: the files are in its
            # stamps, which no reply sends.
            "source": {
                **({"sha256": data["sha256"]} if isinstance(data.get("sha256"), str) else {}),
                **({"window": window} if window else {}),
            },
        }
        caps: dict[str, int] = {}
        if not automatic:
            if target is None:
                caps = caps_without_target(
                    entry,
                    _ENTRY_SCHEMA,
                    named={"/data/coordinates": _COORDINATES_WITHOUT_TARGET},
                )
            if isinstance(query, ResultsQuery):
                caps[f"/data/{query.view}"] = query.limit
        annotate, apart = _say_how_to_read_on(query.kind, asked, index, entry)
        answer = Answer(
            f"/results/{index}",
            _ENTRY_SCHEMA,
            "inspect",
            snapshot,
            annotate,
            None,
            caps or None,
            apart,
            stamps=taken,
        )
        return answer, entry

    answer, entry = await asyncio.to_thread(prepared)
    return entry, answer


def _failure(index: int, raw: Any, exc: BaseException, state: SessionState) -> dict[str, Any]:
    """The entry of a query that failed, isolated from the rest of the batch."""
    if isinstance(exc, _QueryError):
        error: dict[str, Any] = {"code": exc.code, "message": exc.message}
        if exc.supported is not None:
            error["supported"] = exc.supported
    elif isinstance(exc, ValidationError):
        error = {"code": "invalid_query", "message": compact_validation_error(exc)}
    elif isinstance(exc, LTSpiceMCPError):
        # The error's own code (errors.py) and its kind's recovery step, as
        # every other tool reports it: a refused path's, whichever resolver
        # raised it (the hierarchy loader checks each file it opens), is the
        # sandbox guidance; an invalid cursor's sends it back to its own.
        error = {"code": exc.code, "message": str(exc)}
        if (hint := recovery_hint(exc, state)) is not None:
            error["hint"] = hint
    else:
        # Last-resort isolation: an unexpected fault in one query must not
        # sink the batch — the per-item contract is that others still return.
        error = {"code": "internal_error", "message": str(exc)}
    return {"index": index, "kind": _kind_of(raw), "ok": False, "error": error}


async def _page_of_any_tool(
    query: PageQuery, index: int, state: SessionState, target: int | None
) -> tuple[dict[str, Any], Answer, Series | None]:
    """A page of a cut reply of any tool, as entry ``index`` of the batch: the
    page sits under the entry's ``reply``, in its tool's output schema."""
    found = await read_any_page(query.cursor, state, target=target)
    entry = {"index": index, "kind": "page", "ok": True, "tool": found.tool}
    answer = dataclasses.replace(found.answer, root=f"/results/{index}/reply")
    if found.tool == "inspect":
        assert isinstance(answer.page, PageOf)
        stored = answer.page.stored
        annotate, apart = await asyncio.to_thread(
            _say_how_to_read_on,
            stored.answer["kind"],
            _asked_of(stored),
            stored.answer["index"],
            stored.answer,
        )
        answer = dataclasses.replace(answer, annotate=annotate, apart=apart)
    return entry, answer, found.series


async def _answer_batch(args: InspectInput, state: SessionState) -> dict[str, Any]:
    """Every query of the batch answered, isolated from each other, and
    presented under one target: the call's budget, else the session's
    default (``reply_target``), none in the Python API's automatic mode.

    A query with a cursor reads a page of the answer stored by the call that
    gave the cursor (``read_page``), checked against that call's query; a
    ``page`` query reads a page of any tool's cut reply (``read_any_page``);
    any other is computed once, whole. One ``present_many`` places every entry
    at ``/results/<index>`` and cuts the lists of every answer together, each
    cut answer stored under its own id. The one function of this tool that
    opens a cursor or reads the budget.
    """
    target = resolve_response_budget(args.budget, state).tokens
    entries: list[dict[str, Any]] = []
    answers: list[Answer] = []
    queries: list[Query] = []
    # How the pages of another tool's reply redraw a series it declares
    # (only analyze_results declares one).
    series: Series | None = None
    sheets = _SHEETS_READ.set({})
    windows = _WINDOWS.set(state.open_windows)
    try:
        for index, raw in enumerate(args.queries):
            try:
                query = _validate_query(raw)
                asked = _as_asked(raw)
                given: str | None = getattr(query, "cursor", None)
                if isinstance(query, PageQuery):
                    entry, answer, redraw = await _page_of_any_tool(query, index, state, target)
                    series = series or redraw
                elif given is None:
                    entry, answer = await _fresh_answer(query, asked, index, state, target)
                else:
                    found = page_answer(
                        await read_page(given, state, target=target), given, tool="inspect"
                    )
                    answer = await asyncio.to_thread(
                        _page_of_query, found, query, asked, index, state
                    )
                    entry = {"index": index, "kind": query.kind, "ok": True}
            except Exception as exc:  # isolated: see _failure
                entries.append(_failure(index, raw, exc, state))
                continue
            entries.append(entry)
            answers.append(answer)
            queries.append(query)
    finally:
        _WINDOWS.reset(windows)
        _SHEETS_READ.reset(sheets)

    def presented() -> dict[str, Any]:
        # Off the loop: the reply rule walks every complete answer, up to a
        # results view's bound of rows, before the presenter sizes it.
        shown = present_many(
            reply_payload(inspect_envelope(entries)),
            answers,
            target=target,
            store=state.store,
            ttl_hours=state.config.result_set_ttl_hours,
            max_stored_mb=state.config.max_stored_answers_mb,
            over=_over_target(queries),
            series=series,
        )
        return _without_entry_readings(shown.reply)

    # The thread runs in a copy of this context, so the reply rule sees the
    # tool replying and the files the call read.
    return await asyncio.to_thread(presented)


def _without_entry_readings(reply: dict[str, Any]) -> dict[str, Any]:
    """``reply`` with each entry's statement of its 8-bit reading left out:
    a stored answer keeps it, and the envelope states the call's once."""
    results = []
    for entry in reply.get("results") or []:
        data = entry.get("data") if isinstance(entry, dict) else None
        notes = data.get("observations") if isinstance(data, dict) else None
        if (
            isinstance(data, dict)
            and isinstance(notes, list)
            and any(is_reading_observation(note) for note in notes)
        ):
            kept = [note for note in notes if not is_reading_observation(note)]
            entry = {**entry, "data": {**data, "observations": kept}}
        results.append(entry)
    return {**reply, "results": results}


@registry.tool(
    name="inspect",
    title="Inspect Circuit",
    description=INSPECT_DESCRIPTION,
    input_model=InspectInput,
    annotations=RO_ANNOTATIONS,
    output_schema=_OUTPUT_SCHEMA,
)
async def handle_inspect(args: InspectInput, state: SessionState) -> types.CallToolResult:
    """Answer a batch of read-only queries with per-item success/failure isolation."""
    return format_response(await _answer_batch(args, state))


async def evaluate_inspect(args: InspectInput, state: SessionState) -> dict[str, Any]:
    """The batch's complete answers, as the Python API returns them: each
    query computed once, and, in the automatic mode, every list whole."""
    return await _answer_batch(args, state)


def inspect_envelope(results: list[dict[str, Any]]) -> dict[str, Any]:
    """The shared envelope over an answered batch."""
    error_count = sum(1 for item in results if not item["ok"])
    data: dict[str, Any] = {
        # Per-item failures isolate to their result and never fail the call, so
        # the batch is "partial" when any query failed and "complete" otherwise.
        "outcome": outcome_of(error_count),
        "results": results,
        "count": len(results),
        "ok_count": len(results) - error_count,
        "error_count": error_count,
    }
    if error_count:
        data["hint"] = (
            f"{error_count} of {len(results)} queries failed; see each result's "
            "'error.code'. Other queries returned normally."
        )
    return data


def _kind_of(raw: Any) -> str | None:
    kind = raw.get("kind") if isinstance(raw, dict) else getattr(raw, "kind", None)
    return kind if isinstance(kind, str) else None
