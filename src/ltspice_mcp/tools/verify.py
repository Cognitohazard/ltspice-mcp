"""verify_circuit — the non-mutating AUTHOR gate over any circuit file.

One tool checks a ``.asc`` schematic or a ``.cir``/``.net``/``.sp`` netlist and,
optionally, renders it and compares it to a reference. Every checkable-and-
fixable condition is reported in the shared findings shape
(``{rule_id, severity, ok, evidence, at, subject}``); the reference comparison
keeps its own rich, per-mode structure in ``comparison``; the render metadata is
its own ``render`` object.

Checks by file kind:

* ``.asc`` — ``symbols`` (resolution against the configured/stock ``.asy``
  paths), ``export`` (the authoritative LTspice netlist export, plus the wires
  LTspice silently drops and the value suffixes the exported netlist spells
  outside ASCII), ``layout`` (geometric placement facts), ``quality``
  (label-island and text-in-body hygiene, and a leading byte order mark
  LTspice does not read), and ``compare``.
* netlist — ``syntax`` (directive + element arity, and a non-ASCII character
  where a value's scale suffix goes), ``quality`` (nodes wired to
  a single terminal, directives naming something no element declares, nets with
  no DC path to ground), and ``compare``. No layout, symbol, or export claim is
  made on a text deck: it carries no geometry and no symbol library.

``compare`` runs in one of two modes: ``equivalence`` graph-compares through the
netlist graph (every include/lib open gated by ``safe_path``, so with a
sandbox set an in-deck include that escapes it is denied and never read), and
compares each scope's directives (the top level's, and those of each subcircuit
definition an instance both circuits have calls) with ``structural_diff``'s
reader; ``structural_diff`` lexes both decks and reports an added/removed/changed
delta over the parsed cards, each in its scope (``netlist_diff``), leaving out
the boilerplate LTspice's netlister adds to every export. Both modes compare netlists: an ``.asc`` under test is compared
as its export, so an ``.asc`` reference is exported the same way, and with no
exporter the compare fails rather than diff a schematic's attributes against a
netlist's cards.

The three channels stay separate. ``observations`` are facts about what the checks
could see — an unresolved symbol drawn as a placeholder, the layout scan's stated
blind spot — each weighed by the caller, none with a single required action. A
reply too long to send whole is stored and its findings cut by the presenter
(``lib/presenter.py``); ``findings_omitted`` counts, by rule, the findings it
left out. ``warnings`` are the assumptions a check had to make
for its result to exist: today, a deck in a comparison that could not be parsed and
was therefore diffed as an empty circuit, which makes the other side's whole content
read as added or removed. Those warnings have one home, the top-level channel:
nested inside ``comparison`` they were invisible to the schema, so a structured-only
client read the bogus delta as fact. A render ``scale`` above its cap is drawn at
the cap and said there too, as every tool says an argument it held.

An unparsed deck sits in ``warnings`` rather than ``observations`` deliberately. The
rules in ``lib/result_observations.py`` route a *run-level solve failure* to
``observations`` where a tool has that channel, but that rule is about a fact the
simulator produced about a solve; verify_circuit never solves. What it reports here
is its own substitution — it could not read a deck, so it stood an empty circuit in
its place and carried on — which is the ``warnings`` question verbatim ("did this
have to make assumptions?"), free-text with one thing to fix. It also keeps the
channel consistent with ``diff_circuit``, which has surfaced these same messages,
from this same helper, in ``warnings`` all along.

``export_to`` is ``managed`` by default: it stages the schematic with its
project-local files in the store's scratch and exports there, writing nothing
beside the caller's file, as ``run_experiments`` exports a copy. ``sidecar``
overwrites the schematic's conventional ``<name>.net`` under the export lock,
the file LTspice itself writes beside a schematic it runs. Both report the
structural delta from the schematic's previous export: sidecar from the file it
replaces, managed from the copy the store kept of the previous managed export.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import os
import re
import shutil
import uuid
from collections import Counter
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, TypeAlias

from mcp import types
from pydantic import BeforeValidator, Field

from ltspice_mcp.errors import (
    CircuitNotFoundError,
    LTSpiceMCPError,
    NetlistError,
    PathSecurityError,
    SimulationError,
    UnreadableCardError,
    UnsupportedFileError,
    recovery_hint,
)
from ltspice_mcp.lib import (
    NETLIST_SUFFIX_TEXT,
    NETLIST_SUFFIXES,
    atomic_write_bytes,
    capabilities,
)
from ltspice_mcp.lib.asc_document import is_asc
from ltspice_mcp.lib.circuit_checks import RULES_OF_CHECK as _RULES_OF_CHECK
from ltspice_mcp.lib.circuit_checks import (
    SheetCheck,
    export_findings,
    netlist_findings,
    sheet_findings_of,
)
from ltspice_mcp.lib.circuit_checks import check_findings as _check_findings
from ltspice_mcp.lib.circuit_checks import finding as _finding
from ltspice_mcp.lib.circuit_checks import rule_finding as _rule_finding
from ltspice_mcp.lib.circuit_file import existing_circuit
from ltspice_mcp.lib.continuation import PAGE_CALL
from ltspice_mcp.lib.deck_prep import (
    asc_export_lock,
    runnable_export,
    sheet_export_failure_code,
    sheet_export_refusal,
    stage_sheet_copy,
)
from ltspice_mcp.lib.encoding import (
    exported_from_sheet,
    read_spice_text,
    read_spice_text_with_encoding,
    refused_sheet_mark_note,
)
from ltspice_mcp.lib.families import DISPLAY
from ltspice_mcp.lib.filelock import circuit_file_lock, path_lock
from ltspice_mcp.lib.hierarchy import SemanticProfile
from ltspice_mcp.lib.lint_rules import (
    deck_generator,
    definition_sites,
    export_writer,
    finding_rule_id,
    meas_angle_sites,
    rule_severity,
    unreadable_card_sites,
    value_suffix_evidence,
)
from ltspice_mcp.lib.ltspice_bridge import BridgeError
from ltspice_mcp.lib.ltspice_window import LackedWire, compare_with_file
from ltspice_mcp.lib.netlist_diff import (
    CONNECTIONS_NOT_COMPARED,
    Deck,
    circuit_directive_delta,
    connection_delta,
    left_uncompared,
    read_deck,
    structural_delta,
)
from ltspice_mcp.lib.netlist_graph import (
    IncludeResolver,
    NetlistGraph,
    NetlistGraphError,
    compare_graphs,
    parse_netlist_graph,
)
from ltspice_mcp.lib.pointers import remedies, say
from ltspice_mcp.lib.presenter import SourceStamp, stamp_sources
from ltspice_mcp.lib.raster import RenderedImage
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER
from ltspice_mcp.lib.rule_ids import rules_named
from ltspice_mcp.lib.run_preflight import Preflight, Refusal, preflight_deck
from ltspice_mcp.lib.schematic_scene import (
    WINDOW_ATTRIBUTES,
    Scene,
    sheet_view,
)
from ltspice_mcp.lib.services import (
    cp1252_ltspice,
    deck_producer,
    request_ltspice,
    session_ltspice_builds,
    session_reader,
)
from ltspice_mcp.lib.sheet_findings import RULES, Finding
from ltspice_mcp.lib.simulator import (
    DEFAULT_FAMILY,
    family_for,
    run_ngbehavior,
    simulator_dialect,
    simulator_selector,
)
from ltspice_mcp.lib.simulator_build import (
    Producer,
    executable_identity,
    is_cp1252_ltspice_build,
)
from ltspice_mcp.lib.spice_lex import DefinitionRule, SpiceCard, SpiceLexError, lex_deck
from ltspice_mcp.lib.spice_lex_ops import (
    MICRO_SIGN_READERS,
    ValueSuffixSite,
    value_suffix_sites,
)
from ltspice_mcp.lib.spice_lex_views import card_as_written
from ltspice_mcp.lib.spice_validator import (
    validate_directive_card,
    validate_netlist_arity,
)
from ltspice_mcp.lib.stored_values import (
    CP1252_BUILD,
    NOT_CHECKED_SCHEMA,
    SHEET_UNREAD,
    SUMMARIES_SCHEMA,
    OtherReading,
    SessionBuilds,
    StoredDeck,
    read_stored_deck,
    readings_of_sheet,
    readings_of_sites,
    summaries,
    value_readings,
)
from ltspice_mcp.lib.sweep_utils import sanitize_stem
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._base import (
    CUT_SCHEMA,
    ENVELOPE_ERROR_SCHEMA,
    FINDING_LIST_CUT,
    FINDING_SCHEMA,
    HINT_SCHEMA,
    LTSPICE_SHOWN_PROPERTIES,
    NOT_IN_WINDOW_SCHEMA,
    PAGE_OF_SCHEMA,
    REPEATABLE_CHANGE_ANNOTATIONS,
    REPEATED_REFERENCE_SCHEMA,
    RULES_RUN_SCHEMA,
    SOURCE_CHANGED_SCHEMA,
    SOURCE_NOT_CHECKED_SCHEMA,
    STORED_ANSWER_SCHEMA,
    WARNINGS_SCHEMA,
    CallOutcome,
    CompareSpec,
    ListCut,
    RenderPolicy,
    StoredAnswer,
    ToolInput,
    coerce_render_policy,
    comparison_mismatch,
    difference_in_full,
    failures_schema,
    format_response,
    image_content,
    make_include_resolver,
    not_in_window_note,
    not_sent,
    open_window_call,
    outcome_of,
    outcome_schema,
    present_reply,
    register_page_reader,
    registry,
    render_scene_artifact,
    resolve_reference,
    resolve_run_simulator,
    safe_path,
    sandboxed,
    sha256_from_open_in_ltspice,
    shown_in_window,
    window_difference,
)

# The wiring geometry comes from lib/schematic_ops.py rather than a second copy,
# so a refusal the editor enforces and a finding this tool reports cannot drift.


# The added/removed/changed delta both structural comparisons in this codebase
# produce from ``netlist_diff.structural_delta``: verify_circuit's structural_diff
# (which edit_schematic's reference stage runs too) and the sidecar export's
# diff_vs_prior. One payload, one schema, declared here where it is published.
#
# "baseline" is the first deck given (verify's reference, the prior sidecar);
# "compared" is the second (the circuit under test, the fresh export).
_SCOPE_FIELD: dict[str, Any] = {
    "type": "string",
    "description": (
        "The .subckt definition it is in, nested ones joined with '/' "
        "('OUTER/INNER'); absent at the top level."
    ),
}

STRUCTURAL_DELTA_PROPS: dict[str, Any] = {
    "components_added": {
        "type": "array",
        CUT: ITEMS,
        "items": {"type": "string"},
        "description": (
            "References present in the compared deck but absent from the baseline, "
            "each in its scope: one inside a definition is followed by "
            "'(in .subckt NAME)'."
        ),
    },
    "components_removed": {
        "type": "array",
        CUT: ITEMS,
        "items": {"type": "string"},
        "description": (
            "References present in the baseline but absent from the compared deck, "
            "each in its scope, as components_added."
        ),
    },
    "components_renamed": {
        "type": "array",
        CUT: ITEMS,
        "items": {
            "type": "object",
            "properties": {
                "before": {"type": "string", "description": "Its reference in the baseline."},
                "after": {"type": "string", "description": "Its reference in the compared deck."},
                "subckt": _SCOPE_FIELD,
            },
            "required": ["before", "after"],
        },
        "description": (
            "Subcircuit instances matched across the X LTspice puts before an instance "
            "name on export (Xd as X§Xd or XXd). Not a difference."
        ),
    },
    "components_ambiguous": {
        "type": "array",
        CUT: ITEMS,
        "items": {
            "type": "object",
            "properties": {
                "before": {
                    "type": "array",
                    "items": {"type": "string"},
                    CUT: NEVER,
                    "description": "The parts in the baseline, as written.",
                },
                "after": {
                    "type": "array",
                    "items": {"type": "string"},
                    CUT: NEVER,
                    "description": "The parts in the compared deck, as written.",
                },
                "subckt": _SCOPE_FIELD,
            },
            "required": ["before", "after"],
        },
        "description": (
            "Parts not compared because their name without LTspice's § stands for "
            "more than one part on a side (R§Load and RL§oad against RLoad), so which "
            "is which is not known. A difference."
        ),
    },
    "components_changed": {
        "type": "array",
        CUT: ITEMS,
        "items": {
            "type": "object",
            "properties": {
                "reference": {"type": "string", "description": "Component reference, e.g. 'R1'."},
                "subckt": _SCOPE_FIELD,
                "before": {"type": "string", "description": "Its signature in the baseline."},
                "after": {"type": "string", "description": "Its signature in the compared deck."},
            },
            "required": ["reference", "before", "after"],
        },
        "description": (
            "Components in the same scope of both decks whose model/value or instance "
            "parameters differ."
        ),
    },
    "directives_added": {
        "type": "array",
        CUT: ITEMS,
        "items": {"type": "string"},
        "description": (
            "SPICE directives in the compared deck and not the baseline, each "
            "with its continuation lines joined and compared in its scope: one in "
            "a subcircuit's definition is followed by '(in .subckt NAME)'."
        ),
    },
    "directives_removed": {
        "type": "array",
        CUT: ITEMS,
        "items": {"type": "string"},
        "description": "SPICE directives in the baseline and not the compared deck.",
    },
    "connections_changed": {
        "type": "array",
        CUT: ITEMS,
        "items": {
            "type": "object",
            "properties": {
                "reference": {
                    "type": "string",
                    "description": "The part, by its path in the circuit ('X1.M2' inside a block).",
                },
                "pin": {
                    "type": "integer",
                    "description": "The pin's position on the part's card, from 1.",
                },
                "before": {
                    "type": "string",
                    "description": "Its net in the previous export, in lower case.",
                },
                "after": {
                    "type": "string",
                    "description": "Its net in this export, in lower case.",
                },
            },
            "required": ["reference", "pin", "before", "after"],
        },
        "description": (
            "diff_vs_prior only: each pin of a part both exports have that moved onto or "
            "off a net both exports name (ground included). Nets the exporter numbers "
            "(N001) are matched by the parts on them; a move between two of them is "
            "stated in not_compared, not named."
        ),
    },
    "not_compared": {
        "type": "array",
        CUT: NEVER,
        "items": {"type": "string"},
        "description": (
            "What the delta did not compare, so an empty list above says nothing "
            "about it: connections (always, in structural_diff mode), a definition "
            "a deck gives more than once in one scope, included files' cards, and in "
            "equivalence mode a file ngspice may read in another mode."
        ),
    },
}

#: The delta's lists a structural diff always fills in; the rest are present
#: only where they say something.
_STRUCTURAL_DELTA_REQUIRED = [
    "components_added",
    "components_removed",
    "components_renamed",
    "components_changed",
    "directives_added",
    "directives_removed",
]


def parse_failure_warnings(pairs: Sequence[tuple[str, str | None]]) -> list[str]:
    """Structured warnings for the decks a structural diff could not parse.

    ``pairs`` is ``(display name, parse error or None)`` per side. An unparsed
    deck is diffed as an EMPTY circuit, so the other side's whole content reads
    as added or removed. That interpretation has to ride in the structured
    channel, not only the text one: structured-aware clients never see the text
    caveat, and the bogus added/removed lists look trustworthy without it.

    Returns the interpretation first, then one message per unparsed deck.
    """
    errors = [err for _name, err in pairs if err]
    if not errors:
        return []
    unparsed = " and ".join(name for name, err in pairs if err)
    return [
        f"{unparsed} could not be parsed; the diff treats it as empty, so its "
        "components/directives appear as added/removed. Fix the file before "
        "trusting this comparison.",
        *errors,
    ]


CHECK_ORDER = ("syntax", "symbols", "export", "layout", "quality", "preflight", "compare")

# Applicable checks per file kind. A netlist carries no geometry and no symbol
# library, so it gets only the text-deck checks — claiming a layout/symbol/export
# result for it would be manufacturing a finding out of an absent capability.
# ``quality`` means different things on the two kinds because the two files hold
# different evidence: geometry hygiene on a sheet, connectivity on a deck.
# ``preflight`` reads a sheet through its export, as a run does.
_ASC_CHECKS = frozenset({"symbols", "export", "layout", "quality", "preflight", "compare"})
_NETLIST_CHECKS = frozenset({"syntax", "quality", "preflight", "compare"})

FINDINGS_OMITTED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "Present when the reply cut its findings: by rule_id, the findings of that "
        "rule it left out; cut says where to read them."
    ),
    "additionalProperties": {
        "type": "object",
        "properties": {
            "omitted": {
                "type": "integer",
                "minimum": 1,
                "description": "Findings of this rule after the ones this reply lists.",
            },
            "total": {"type": "integer", "description": "Every finding of this rule."},
        },
        "required": ["omitted", "total"],
    },
}


# The attributes the scene lays out, as the notes below name them.
*_FIRST, _LAST = WINDOW_ATTRIBUTES.values()
_LAID_OUT = f"{', '.join(_FIRST)} and {_LAST}"
# Stated inline so an empty findings list is not read as a clean drawing. Kept
# to the one fact that changes what a caller concludes — the scan's blind spot,
# not how bounding boxes are built.
LAYOUT_COVERAGE = (
    "Layout scan checks text by extents estimated from LTspice's font: a part's "
    f"{_LAID_OUT} text against what it crosses, and comments, directives and "
    "labels against each other. It does not read a symbol's own text, its pin "
    "names or an attribute in any other window."
)
# Stated beside every render, so a word missing from the picture is not read
# as missing from the sheet.
RENDER_COVERAGE = (
    f"The render draws a part's {_LAID_OUT} text, and not a symbol's own text, "
    "its pin names or an attribute in any other window."
)


# ---------------------------------------------------------------------------
# Response fragments
# ---------------------------------------------------------------------------

_CHECK_SKIPPED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"check": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["check", "reason"],
}

#: A verify failure names the stage that failed, not a case (see Envelope).
_STAGE_FAILURE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "stage": {"type": "string"},
        "error": {"type": "string"},
        "where": {"type": ["string", "null"]},
        "remedy": {"type": ["string", "null"]},
        "code": {"type": "string"},
    },
    "required": ["stage", "error"],
}

_EXPORT_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "properties": {
        "ok": {"type": "boolean"},
        "netlist": {"type": ["string", "null"]},
        "sha256": {"type": ["string", "null"]},
        "components": {"type": ["integer", "null"]},
        "nets": {"type": ["integer", "null"]},
        "destination": {"type": "string"},
        "diff_vs_prior": {
            "type": "object",
            "properties": dict(STRUCTURAL_DELTA_PROPS),
            "required": list(_STRUCTURAL_DELTA_REQUIRED),
            "description": (
                "What changed since the previous export of this schematic: in "
                "sidecar mode the .net it replaced beside the schematic, in managed "
                "mode the previous managed export, which the server keeps. Parts and "
                "directives each in its scope, and each pin moved to another net "
                "(connections_changed); not_compared says what it did not compare. "
                "No difference lists when nothing changed; absent when there was no "
                "previous export."
            ),
        },
    },
    "required": ["ok", "destination"],
}

_RENDER_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "properties": {
        "path": {"type": ["string", "null"]},
        "sha256": {"type": ["string", "null"]},
        "source_sha256": {"type": ["string", "null"]},
        "width": {"type": ["integer", "null"]},
        "height": {"type": ["integer", "null"]},
        "downscaled": {"type": "boolean"},
        "image_format": {"type": "string"},
        "scale": {"type": ["number", "null"]},
        "bytes": {"type": "integer"},
        "estimated_tokens": {"type": ["integer", "null"]},
        "returned_inline": {"type": "boolean"},
        "delivery": {"type": "string"},
        "svg": {
            "type": "string",
            "description": (
                "The SVG markup, when an inline or both delivery returned an SVG; "
                "absent otherwise."
            ),
        },
        "note": {
            "type": ["string", "null"],
            "description": (
                "What was delivered instead of what was asked for, and why: a PNG "
                "that fell back to SVG, and how to get the PNG."
            ),
        },
    },
    "required": ["path", "sha256", "source_sha256", "width", "height", "downscaled"],
}

_SCENE_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "properties": {
        "symbols": {"type": "integer"},
        "wires": {"type": "integer"},
        "flags": {"type": "integer"},
        "directives": {"type": "integer"},
        "bbox": {"type": ["array", "null"], "items": {"type": "integer"}, CUT: NEVER},
    },
}

# Equivalence-mode difference records — the JSON projection of the matching
# lib.netlist_graph dataclasses (see GraphComparison.as_dict).
_REF: dict[str, Any] = {
    "type": "string",
    "description": (
        "Component reference, hierarchical inside a subcircuit ('X1.M2'); a "
        "subcircuit instance itself in param_mismatches ('X1')."
    ),
}

# The delta's lists that are differences; ``components_renamed`` is a fact.
STRUCTURAL_DIFFERENCE_KEYS: tuple[str, ...] = tuple(
    key for key in STRUCTURAL_DELTA_PROPS if key not in ("components_renamed", "not_compared")
)

_COMPONENT_DELTA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": _REF,
        "type_letter": {"type": "string", "description": "SPICE element letter (R, C, M, X, …)."},
        "detail": {"type": "string", "description": "What the component is, in words."},
    },
    "required": ["ref", "type_letter", "detail"],
}

_RENAMED_INSTANCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reference_ref": _REF,
        "candidate_ref": _REF,
    },
    "required": ["reference_ref", "candidate_ref"],
}

_RETYPE_DIFF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": _REF,
        "reference_type": {
            "type": "string",
            "description": "Element type / model name on the reference side.",
        },
        "candidate_type": {
            "type": "string",
            "description": "Element type / model name on this circuit's side.",
        },
    },
    "required": ["ref", "reference_type", "candidate_type"],
}

_VALUE_DIFF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": _REF,
        "reference_value": {
            "type": ["string", "null"],
            "description": "Primary value on the reference side.",
        },
        "candidate_value": {
            "type": ["string", "null"],
            "description": "Primary value on this circuit's side.",
        },
    },
    "required": ["ref", "reference_value", "candidate_value"],
}

_PARAM_DIFF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": _REF,
        "key": {"type": "string", "description": "The key=value parameter name that differs."},
        "reference_value": {
            "type": ["string", "null"],
            "description": "Its value on the reference side.",
        },
        "candidate_value": {
            "type": ["string", "null"],
            "description": "Its value on this circuit's side.",
        },
    },
    "required": ["ref", "key", "reference_value", "candidate_value"],
}

_NODE_PARTITION_DIFF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "One connectivity collision: one reference net forced onto several candidate "
        "nets (a fan-out) or several reference nets merged onto one (a short). Both "
        "sides are named, so the other end never has to be reconstructed."
    ),
    "properties": {
        "reference_nets": {
            "type": "array",
            CUT: ITEMS,
            "items": {"type": "string"},
            "description": "The reference-side nets in the collision.",
        },
        "candidate_nets": {
            "type": "array",
            CUT: ITEMS,
            "items": {"type": "string"},
            "description": "The candidate-side nets they could not be reconciled with.",
        },
        "involved": {
            "type": "array",
            CUT: ITEMS,
            "items": {"type": "string"},
            "description": "Device pins ('R1.2') that witness the constraint.",
        },
    },
    "required": ["reference_nets", "candidate_nets", "involved"],
}

_ANCHOR_VIOLATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "anchor": {"type": "string", "description": "The anchor net name that is misplaced."},
        "detail": {"type": "string", "description": "How its structural position differs."},
    },
    "required": ["anchor", "detail"],
}

_ARITY_ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ref": _REF,
        "reference_arity": {
            "type": "integer",
            "description": (
                "Terminal count on the reference side; with 'side' set, the instance's node count."
            ),
        },
        "candidate_arity": {
            "type": "integer",
            "description": (
                "Terminal count on this circuit's side; with 'side' set, the "
                "subcircuit's port count."
            ),
        },
        "detail": {
            "type": "string",
            "description": "What disagrees, naming the nodes and ports.",
        },
        "side": {
            "type": ["string", "null"],
            "description": (
                "Set when one netlist's subcircuit instance does not match its own "
                "subcircuit's ports; the arities are then its node and port counts."
            ),
        },
    },
    "required": ["ref", "reference_arity", "candidate_arity", "detail"],
}

_UNRESOLVED_SUBCKT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "An X instance whose .subckt definition was found nowhere, left as a black "
        "box. A fact, not a difference: it does not change 'equivalent'."
    ),
    "properties": {
        "name": {"type": "string", "description": "The subcircuit name that was asked for."},
        "side": {
            "type": "string",
            "description": "Which deck asked for it: 'reference' or 'candidate'.",
        },
        "missing_includes": {
            "type": "array",
            CUT: ITEMS,
            "items": {"type": "string"},
            "description": (
                "That side's unusable include targets — empty means the library was "
                "never referenced, non-empty means the definition file is missing."
            ),
        },
    },
    "required": ["name", "side", "missing_includes"],
}

_DUPLICATE_SUBCKT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "A subcircuit defined more than once, read as the session's simulator "
        "reads it: ngspice keeps the first, LTspice XVII the last of two in one deck. "
        "A fact, not a difference: it does not change 'equivalent'."
    ),
    "properties": {
        "name": {"type": "string", "description": "The duplicated subcircuit name."},
        "used": {
            "type": "string",
            "description": "The source whose definition is read; absent when none is.",
        },
        "ignored": {
            "type": "array",
            CUT: ITEMS,
            "items": {"type": "string"},
            "description": "The sources whose definitions were not read.",
        },
        "reason": {
            "type": "string",
            "description": (
                "Why no definition was read, its instances compared as black boxes: "
                "the simulator refuses the deck, or what it does is not recorded."
            ),
        },
    },
    "required": ["name", "ignored"],
}

_REPEATED_REFERENCE_SCHEMA: dict[str, Any] = {
    **REPEATED_REFERENCE_SCHEMA,
    "properties": {
        **REPEATED_REFERENCE_SCHEMA["properties"],
        "side": {"type": "string", "description": "'reference' or 'candidate'."},
        "file": {
            "type": "string",
            "description": "The included file whose definition holds it; absent for the deck.",
        },
    },
    "required": [*REPEATED_REFERENCE_SCHEMA["required"], "side"],
}

_DUPLICATE_PARAM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": (
        "A card that gives one parameter more than once, named once however many "
        "instances use it. A fact, not a difference: 'equivalent' holds only if it "
        "holds whichever copy is read."
    ),
    "properties": {
        "ref": {"type": "string", "description": "The card's reference as written ('M1')."},
        "subckt": {
            "type": ["string", "null"],
            "description": "The subcircuit the card is in; null at the top level.",
        },
        "side": {"type": "string", "description": "'reference' or 'candidate'."},
        "key": {"type": "string", "description": "The parameter, case-folded."},
        "values": {
            "type": "array",
            CUT: ITEMS,
            "items": {"type": "string"},
            "description": "Every copy, in card order.",
        },
    },
    "required": ["ref", "side", "key", "values"],
}

# One flat object over both compare modes rather than a nested oneOf: strict MCP
# clients handle a plain properties map everywhere, and 'mode' says which subset
# is populated. Only 'mode' and 'equivalent' are emitted by both modes.
COMPARISON_SCHEMA: dict[str, Any] = {
    "type": ["object", "null"],
    "description": (
        "The reference comparison, present when compare ran (checks_run lists it); "
        "otherwise checks_skipped or failures says why it did not. 'mode' selects "
        "which keys are present."
    ),
    "properties": {
        "values_read_otherwise": SUMMARIES_SCHEMA,
        "values_read_otherwise_not_checked": NOT_CHECKED_SCHEMA,
        "mode": {
            "type": "string",
            "enum": ["equivalence", "structural_diff"],
            "description": (
                "'equivalence' populates the graph-comparison keys "
                "(structurally_equivalent, added/removed/retyped, the mismatch lists, "
                "the subckt and parameter facts) and the directive keys "
                "(directives_equivalent, directives_added/removed); 'structural_diff' "
                "populates the components_*/directives_* delta, each element and "
                "directive in its scope, and not_compared."
            ),
        },
        "equivalent": {
            "type": ["boolean", "null"],
            "description": (
                "The overall verdict. In equivalence mode: structurally isomorphic, "
                "no component, value, parameter, anchor or arity difference, and the "
                "same directives; null when a file was not compared in the mode ngspice "
                "reads it in (not_compared). In structural_diff mode: the delta is empty; null "
                "when a deck could not be parsed or a definition or reference was not "
                "compared (not_compared), and never a statement about connections."
            ),
        },
        "structurally_equivalent": {
            "type": ["boolean", "null"],
            "description": (
                "equivalence mode only: the wiring-only verdict, ignoring values and "
                "anchor placement. Can be true while 'equivalent' is false."
            ),
        },
        "directives_equivalent": {
            "type": "boolean",
            "description": (
                "equivalence mode only: whether the directives match, the top "
                "level's and each called subcircuit's own, each read as "
                "structural_diff reads it; directives_added/removed list the "
                "difference. Can be true while 'equivalent' is false."
            ),
        },
        "added": {
            "type": "array",
            CUT: ITEMS,
            "items": _COMPONENT_DELTA_SCHEMA,
            "description": "equivalence: components present only in this circuit.",
        },
        "removed": {
            "type": "array",
            CUT: ITEMS,
            "items": _COMPONENT_DELTA_SCHEMA,
            "description": "equivalence: components present only in the reference.",
        },
        "renamed": {
            "type": "array",
            CUT: ITEMS,
            "items": _RENAMED_INSTANCE_SCHEMA,
            "description": (
                "equivalence: subcircuit instances matched across the X LTspice puts "
                "before an instance name on export (Xe as X§Xe or XXe). Not a "
                "difference."
            ),
        },
        "ambiguous": {
            "type": "array",
            CUT: ITEMS,
            "items": {
                "type": "object",
                "properties": {
                    "reference_refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        CUT: NEVER,
                        "description": "The parts in the reference, as written.",
                    },
                    "candidate_refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        CUT: NEVER,
                        "description": "The parts in this circuit, as written.",
                    },
                },
                "required": ["reference_refs", "candidate_refs"],
            },
            "description": (
                "equivalence: parts not compared because their name without LTspice's § "
                "stands for more than one part on a side, so which is which is not "
                "known. Makes 'equivalent' false."
            ),
        },
        "retyped": {
            "type": "array",
            CUT: ITEMS,
            "items": _RETYPE_DIFF_SCHEMA,
            "description": "equivalence: matched components whose type or model changed.",
        },
        "value_mismatches": {
            "type": "array",
            CUT: ITEMS,
            "items": _VALUE_DIFF_SCHEMA,
            "description": "equivalence: matched components whose value differs beyond rtol.",
        },
        "param_mismatches": {
            "type": "array",
            CUT: ITEMS,
            "items": _PARAM_DIFF_SCHEMA,
            "description": (
                "equivalence: matched components, subcircuit instances among them, "
                "whose key=value parameter differs; an instance's as it runs, its "
                "own value else its definition's default."
            ),
        },
        "node_partition_mismatches": {
            "type": "array",
            CUT: ITEMS,
            "items": _NODE_PARTITION_DIFF_SCHEMA,
            "description": "equivalence: the wiring collisions — where a miswire shows up.",
        },
        "anchor_violations": {
            "type": "array",
            CUT: ITEMS,
            "items": _ANCHOR_VIOLATION_SCHEMA,
            "description": "equivalence: anchor nets not in corresponding positions.",
        },
        "arity_errors": {
            "type": "array",
            CUT: ITEMS,
            "items": _ARITY_ERROR_SCHEMA,
            "description": "equivalence: matched components whose terminal count differs.",
        },
        "unresolved_subckts": {
            "type": "array",
            CUT: ITEMS,
            "items": _UNRESOLVED_SUBCKT_SCHEMA,
            "description": "equivalence: subcircuits left as black boxes on either side.",
        },
        "duplicate_subckts": {
            "type": "array",
            CUT: ITEMS,
            "items": _DUPLICATE_SUBCKT_SCHEMA,
            "description": "equivalence: subcircuits defined more than once.",
        },
        "duplicate_params": {
            "type": "array",
            CUT: ITEMS,
            "items": _DUPLICATE_PARAM_SCHEMA,
            "description": "equivalence: cards that give a parameter more than once.",
        },
        "repeated_references": {
            "type": "array",
            CUT: ITEMS,
            "items": _REPEATED_REFERENCE_SCHEMA,
            "description": (
                "equivalence: a reference more than one card of one scope carries; "
                "which card stands for which is not known, so 'equivalent' is false."
            ),
        },
        **STRUCTURAL_DELTA_PROPS,
    },
    "required": ["mode", "equivalent"],
}

_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "kind": {"type": "string"},
        "outcome": outcome_schema("complete", "partial", "failed"),
        "checks_run": {"type": "array", "items": {"type": "string"}, CUT: NEVER},
        "rules_run": RULES_RUN_SCHEMA,
        "checks_skipped": {"type": "array", "items": _CHECK_SKIPPED_SCHEMA, CUT: NEVER},
        "findings": {"type": "array", "items": FINDING_SCHEMA, CUT: FINDING_LIST_CUT},
        "findings_omitted": FINDINGS_OMITTED_SCHEMA,
        "cut": CUT_SCHEMA,
        "stored_answer": STORED_ANSWER_SCHEMA,
        "page_of": PAGE_OF_SCHEMA,
        "source_changed": SOURCE_CHANGED_SCHEMA,
        "source_not_checked": SOURCE_NOT_CHECKED_SCHEMA,
        "comparison": COMPARISON_SCHEMA,
        "export": _EXPORT_SCHEMA,
        "render": _RENDER_SCHEMA,
        "scene": _SCENE_SCHEMA,
        "ltspice": {
            "type": "object",
            "description": "Present with in_ltspice: what happened in the LTspice window.",
            "properties": {
                **LTSPICE_SHOWN_PROPERTIES,
                "path": {"type": "string", "description": "The file opened."},
                "already_open": {
                    "type": "boolean",
                    "description": (
                        "The window had it open, and shows the copy it holds: "
                        "LTspice does not read the file again."
                    ),
                },
                "differs_from_file": {
                    "type": "boolean",
                    "description": "That copy is not the file's. A sheet already open only.",
                },
                "difference": {"type": "string"},
                "not_in_window": NOT_IN_WINDOW_SCHEMA,
                "reason": {"type": "string", "description": "Why it was not shown."},
            },
            "required": ["shown", "path"],
        },
        "observations": {
            **WARNINGS_SCHEMA,
            "description": (
                "What the checks could and could not see: a symbol that resolved "
                "only to a placeholder, the layout scan's stated blind spot, a "
                "render that was skipped. Facts to weigh — none carries a single "
                "required action."
            ),
        },
        "library_files_read": {
            "type": ["object", "null"],
            "description": (
                "preflight: the cards whose bare name was found in LTspice's library or "
                "its Library Search Path folders and not beside the file holding them, "
                "as a run's library_file_read observation gives them in its evidence."
            ),
            "properties": {
                "build": {"type": "string", "description": "The LTspice that reads them."},
                "read": {
                    "type": "array",
                    CUT: ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "description": "Holds the card."},
                            "line": {"type": "integer"},
                            "reference": {"type": "string", "description": "As written."},
                            "path": {"type": "string", "description": "The file read."},
                            "looked": {
                                "type": "array",
                                CUT: NEVER,
                                "items": {"type": "string"},
                                "description": "The folders looked in, in order.",
                            },
                            "others": {
                                "type": "array",
                                CUT: NEVER,
                                "items": {"type": "string"},
                                "description": "Other files of the name, not read.",
                            },
                        },
                        "required": ["file", "line", "reference", "path", "looked"],
                    },
                },
                "not_searched": {"type": "array", CUT: NEVER, "items": {"type": "string"}},
            },
            "required": ["build", "read"],
        },
        "warnings": {
            **WARNINGS_SCHEMA,
            "description": (
                "Assumptions a check had to make for its result to exist at all — "
                "a deck in a comparison that could not be parsed and was diffed as "
                "an empty circuit — and a render scale held at its cap. Each names "
                "one thing to fix, so read these before trusting 'comparison' or "
                "'export.diff_vs_prior'."
            ),
        },
        "failures": failures_schema(_STAGE_FAILURE_SCHEMA),
        "error": ENVELOPE_ERROR_SCHEMA,
        "hint": HINT_SCHEMA,
    },
    "required": ["path", "kind", "outcome", "checks_run", "findings", "failures"],
}


def _failure(
    stage: str,
    error: str,
    *,
    where: str | None = None,
    remedy: str | None = None,
    code: str | None = None,
) -> dict[str, Any]:
    """One requested stage that did not produce its result; ``code`` is the
    failure's code where it has one of the shared table."""
    return {"stage": stage, "error": error, "where": where, "remedy": remedy, "code": code}


# ---------------------------------------------------------------------------
# Input models
# ---------------------------------------------------------------------------


# ``mode`` and ``delivery`` are here rather than on ``RenderPolicy`` because
# they are decisions only this tool has to make: which checks to skip, and
# which channel the image goes out on. The base stays what any renderer could
# honour, so a second one would not inherit choices it cannot make.
class VerifyRenderPolicy(RenderPolicy):
    """The shared render policy, plus what only this tool can decide."""

    mode: Literal["with_checks", "only"] = Field(
        default="with_checks",
        description=(
            "'with_checks' renders the drawing in addition to running the checks; "
            "'only' renders and skips every check, which is faster."
        ),
    )
    delivery: Literal["artifact", "inline", "both"] = Field(
        default="artifact",
        description=(
            "'artifact' (default) writes the image and returns its path; "
            "'inline' and 'both' also return it in the reply: a PNG as image "
            "content (about 3k tokens at the default scale), an SVG as its "
            "markup in render.svg, charged as text. Either stays in context."
        ),
    )


class VerifyCompareSpec(CompareSpec):
    """The shared comparison spec, plus the two comparisons only this tool runs."""

    mode: Literal["equivalence", "structural_diff"] = Field(
        default="equivalence",
        description=(
            "'equivalence' compares wiring (parts, values, parameters, nets, arity, "
            "'anchors') and top-level directives, and returns no 'comparison' if a "
            "deck is unreadable; 'structural_diff' reports a node-blind "
            "added/removed/changed delta and still returns one, 'equivalent' null."
        ),
    )


#: The checks that are asked for by filling in an argument object of their own,
#: and the object each one's arguments live on. A check is otherwise a name in
#: the ``CHECK_ORDER`` list and has no fields, so the reference index reads this
#: instead of special-casing one name — a new check with its own object is
#: declared here, in the module that owns checks.
CHECK_ARGUMENT_MODELS: dict[str, type[CompareSpec]] = {"compare": VerifyCompareSpec}


RenderArgument: TypeAlias = Annotated[
    VerifyRenderPolicy | None,
    BeforeValidator(
        functools.partial(coerce_render_policy, policy=VerifyRenderPolicy),
        json_schema_input_type=VerifyRenderPolicy | bool | None,
    ),
]
"""``VerifyRenderPolicy | None`` that also takes ``True``/``False``."""


class VerifyCircuitInput(ToolInput):
    path: str = Field(
        min_length=1, description=f"Circuit to check: .asc or {NETLIST_SUFFIX_TEXT}."
    )
    checks: (
        list[Literal["syntax", "symbols", "export", "layout", "quality", "preflight", "compare"]]
        | None
    ) = Field(
        default=None,
        description=(
            "Narrow the checks. Default is every check applicable to the "
            "file type, plus compare whenever 'compare' is given. Use it "
            "to skip something expensive — 'export' runs LTspice. "
            "'preflight' stages and lints the deck as a run with no execution does."
        ),
    )
    compare: VerifyCompareSpec | None = Field(
        default=None,
        description=(
            "Compare this circuit against a reference netlist. Omit when there is "
            "no reference; no other check needs one."
        ),
    )
    render: RenderArgument = Field(
        default=None,
        description=(
            "Draw the .asc alongside (or instead of) the checks. true takes the "
            "defaults below; omitted or false draws nothing."
        ),
    )

    in_ltspice: bool = Field(
        default=False,
        description=(
            "Also open the file in the user's LTspice window (26.1+), in front; "
            "LTspice is started if none is open."
        ),
    )

    export_to: Literal["sidecar", "managed"] = Field(
        default="managed",
        description=(
            "'managed' exports a copy in the server's scratch; 'sidecar' "
            "overwrites <name>.net next to the schematic, as LTspice does. "
            "Both report what changed since the last export."
        ),
    )


VERIFY_DESCRIPTION = (
    "Check a circuit file, and optionally render it. It does not change the file, "
    "or write next to it unless export_to='sidecar'. For a "
    "netlist: SPICE syntax, directive and element arity, non-ASCII "
    "value suffixes such as µ, and connectivity "
    "facts — nodes wired to one terminal, V()/I() naming something no element "
    "declares, nets with no DC path to ground, a parameter given twice. For an .asc: symbol "
    "and pin resolution, the authoritative LTspice netlist export (which silently "
    "drops wires the file appears to contain), geometric layout facts (overlapping "
    "bodies, wires through a body, floating pins, open A-device pins, dangling wire "
    "ends and labels, a wire drawn twice), and quality facts (net connected only by "
    "label stubs with no drawn wire; text or a label anchored inside a symbol; "
    "stacked directives; a part giving a parameter twice; a byte order mark LTspice rejects). Supply "
    "'compare' to compare against a known-good netlist: wiring, values and "
    "directives (equivalence), or a node-blind delta (structural_diff). "
    "Every fixable finding carries its location and subject. in_ltspice also "
    "opens the file in the user's LTspice window."
)


# ---------------------------------------------------------------------------
# Scene + resolver helpers
# ---------------------------------------------------------------------------


def _analyze_scene(asc_path: Path, state: SessionState, *, checks: Collection[str]) -> SheetCheck:
    """Build the scene and what the sheet rules of ``checks`` find of it.

    Only the rules a requested check reports are run, so a pure render does not
    pay for any.
    """
    wanted = {rule for check in checks for rule in _RULES_OF_CHECK.get(check, ())}
    return sheet_findings_of(
        asc_path.read_bytes(), asc_path, state.symbols.for_sheet(asc_path), wanted
    )


def _scratch_dir(state: SessionState, name: str) -> Path:
    """A server-owned scratch subdirectory (created on demand)."""
    path = state.store.verify_artifact(name)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _is_schematic_text(text: str) -> bool:
    """Whether reference text is an ``.asc`` schematic rather than a netlist.

    An ``.asc`` opens with its ``Version`` line and the ``SHEET`` line after it;
    a netlist's first line is a free-text title, so both are required.
    """
    lines = text.lstrip().split("\n", 3)[:3]
    return re.match(r"Version\s+\d", lines[0]) is not None and any(
        line.startswith("SHEET ") for line in lines[1:]
    )


@dataclass(frozen=True)
class ReferenceNetlist:
    """A compare reference in the form both comparison modes read.

    ``source`` is netlist text or a netlist path — for an ``.asc`` reference, its
    LTspice export. It is None when the reference could not be made a netlist,
    and ``error`` (with ``remedy`` when there is one) says why. ``base_dir`` is
    where its relative includes resolve when that is not ``source``'s own
    directory: for an export, the schematic's folder, not the scratch copy's.
    """

    source: str | Path | None
    error: str = ""
    remedy: str | None = None
    observations: tuple[str, ...] = ()
    base_dir: Path | None = None


def reference_as_given(reference: str | Path) -> ReferenceNetlist | None:
    """The reference when it already is a netlist; None for an ``.asc`` path.

    Both tools compare the circuit under test as its LTspice export, so an
    ``.asc`` reference has to reach the comparison the same way: read through the
    schematic editor, its SYMATTRs and TEXT blocks are a different representation
    of the same circuit, and every difference in representation reads as a
    change. None tells the caller to export it with the exporter its own circuit
    under test went through. Schematic *text* has no path to export from, so it
    is refused.
    """
    if isinstance(reference, Path):
        return None if is_asc(reference) else ReferenceNetlist(reference)
    if _is_schematic_text(reference):
        return ReferenceNetlist(
            None,
            "compare.reference is .asc schematic text, which has no netlist to compare "
            "until LTspice exports it; pass the schematic's path instead",
        )
    return ReferenceNetlist(reference)


@contextlib.asynccontextmanager
async def reference_netlist(
    reference: str | Path, state: SessionState
) -> AsyncIterator[ReferenceNetlist]:
    """The reference as a netlist; an ``.asc`` is exported the way a managed export is.

    The export runs on a staged copy (with the project-local files a managed
    export stages), so nothing is written beside the caller's file. The staging
    directory is this call's alone and is removed on exit.
    """
    given = reference_as_given(reference)
    if given is not None:
        yield given
        return
    assert isinstance(reference, Path)  # only an .asc path needs exporting
    staging = state.store.verify_artifact("reference-export") / (
        f"{reference.stem}.{uuid.uuid4().hex[:12]}"
    )
    try:
        yield await _export_reference(reference, staging, state)
    finally:
        await asyncio.to_thread(shutil.rmtree, staging, True)


async def _export_reference(
    reference: Path, staging: Path, state: SessionState
) -> ReferenceNetlist:
    """Stage an ``.asc`` reference in ``staging`` and export it with LTspice."""
    simulator_cls = request_ltspice(state)
    if simulator_cls is None:
        return ReferenceNetlist(
            None,
            f"the reference {reference.name} is an .asc schematic, which is compared "
            "as its LTspice netlist export, and LTspice is not detected",
            remedy="pass the reference's exported netlist (.net) or its netlist text",
        )
    staged_asc, note = await stage_sheet_copy(reference, staging)
    observations = (note,) if note else ()
    try:
        # The staging folder is this call's alone, so no export lock is needed.
        net_path = await asyncio.to_thread(
            _export_if_written, simulator_cls, staged_asc, state.config.default_timeout
        )
    except Exception as exc:  # the simulator is a subprocess; any failure is data
        error = f"LTspice netlist export of the reference {reference.name} failed: {exc}"
        return ReferenceNetlist(None, error, observations=observations)
    if net_path is None:
        error = f"LTspice exported the reference {reference.name} but produced no .net file"
        return ReferenceNetlist(None, error, observations=observations)
    return ReferenceNetlist(net_path, observations=observations, base_dir=reference.parent)


# ---------------------------------------------------------------------------
# syntax
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _LexedDeck:
    """One lex of a netlist, shared by the syntax and quality checks.

    ``cards`` are the cards the simulator reads (``spice_lex.lex_deck``): not
    the title on line 1, which is free text whatever it says, nor a card after
    ``.END``, so no rule reports a card the simulator never sees.

    ``notes`` are the lexer's own remarks about what it had to guess — an
    unclosed ``.SUBCKT``, an ``.ENDS`` that matches nothing, a continuation with
    no card to continue. They are facts about the read, not rule violations, and
    the lexer assigns them no severity, so they are relayed as observations
    rather than promoted to findings — but relayed they must be, since the deck
    they describe parsed into cards that mean something other than what the file
    says.
    """

    cards: list[SpiceCard]
    notes: list[str]


def _lexed_deck(text: str) -> _LexedDeck:
    """Lex a netlist once for every check that reads its cards.

    ``lex`` reads any text into cards, a malformed card included, and says what
    it had to guess in its warnings, so there is no deck it refuses.
    """
    result = lex_deck(text)
    return _LexedDeck(
        cards=result.cards,
        notes=[f"netlist lexer: {note}" for note in result.warnings],
    )


#: The value-suffix rules: one deck can spell every value of a sheet with the
#: same character.
_VALUE_SUFFIX_RULES = ("value_suffix_micro_sign", "value_suffix_mojibake", "value_suffix_nonascii")


def check_reporting(rule: str, kind: str) -> str:
    """The check that reports ``rule``'s findings on a file of ``kind``: the
    registry's for a sheet rule; a value-suffix rule is the syntax check's on a
    netlist, and read off the export of a sheet."""
    if rule in _VALUE_SUFFIX_RULES:
        return "syntax" if kind == "netlist" else "export"
    return RULES[rule].check


def _micro_sign_observation(
    sites: list[ValueSuffixSite],
    path: Path,
    encoding: str,
    generated_by: str | None,
) -> dict[str, Any]:
    """One file's micro-sign suffixes as a single fact, for a reader known to read them."""
    readers = (
        # Every recorded build reads these signs as micro (stored_values), as
        # LTspice XVII does a cp1252 B5 or a UTF-16 sign.
        f"Every recorded LTspice build reads them as micro in {encoding}, and 'u' is "
        "micro in every encoding and to every simulator."
        if not readings_of_sites(sites, encoding)
        else MICRO_SIGN_READERS
    )
    evidence: dict[str, Any] = {
        "count": len(sites),
        "lines": [site.line for site in sites],
        "tokens": [site.token for site in sites],
        "encoding": encoding,
        "reason": (
            f"{len(sites)} value(s) spell the micro suffix as a micro sign in this "
            f"{encoding} file. {readers}"
        ),
    }
    if generated_by is not None:
        evidence["generated_by"] = generated_by
    return _finding(
        rule_id="value_suffix_micro_sign",
        severity="observation",
        at={"file": str(path), "line": sites[0].line},
        subject=path.name,
        evidence=evidence,
    )


def _value_suffix_findings(
    cards: list[SpiceCard],
    path: Path,
    text: str,
    encoding: str,
    *,
    cp1252_reader: str | None,
    exported: bool = False,
    builds: SessionBuilds | None = None,
) -> list[dict[str, Any]]:
    """Numbers whose scale-suffix position holds a non-ASCII character.

    One scan and one evidence builder with the ``run_experiments`` linter's
    ``value-suffix-*`` rules, so both surfaces say the same thing. A suffix
    that shows the file was decoded in an encoding it was not written in
    (``Âµ``) is an error per value: the deck runs at the bare number, and a
    micro sign lost that way is a factor of 1e6. Any other symbol (``10Ω``) is
    a warning per value: it is read as the bare number, which is usually what
    it means.

    A micro sign is micro to a reader that decodes the file in the encoding it
    was written in. It is a warning per value only when a reader this server
    knows of decodes it otherwise: an LTspice XVII the session drives
    (``cp1252_reader``, from ``services.cp1252_ltspice``) or the one the deck
    shows exported it (``export_writer``), where ``stored_values`` says that
    build reads the value otherwise or that no recording shows how it reads
    it. Otherwise
    the file's micro signs are one observation, with their count and lines,
    which leaves the outcome alone, except in an ``exported`` netlist: both
    builds write a part's ``u`` suffix as a micro sign there whatever the
    sheet spells, so the sheet cannot change it, and only a reader that
    misreads it is worth a finding. ``encoding`` is the codec the file decoded
    as. ``cards`` has its title card dropped already.
    """
    sites = value_suffix_sites(cards)
    if not sites:
        return []
    generated_by = deck_generator(text)
    writer = export_writer(text)
    if cp1252_reader is None and writer and is_cp1252_ltspice_build(writer):
        cp1252_reader = writer
    # Which builds read each micro sign otherwise is stored_values' answer,
    # from the recordings; each value's finding gives its reading by every
    # build the session may run (``builds``), and a value the cp1252 reader
    # reads otherwise is a warning, as before.
    by_site: dict[tuple[int, int], list[OtherReading]] = {}
    for reading in readings_of_sites([site for site in sites if site.micro], encoding, file=path):
        by_site.setdefault((reading.line, reading.offset), []).append(reading)
    session = dict(builds or {})
    findings: list[dict[str, Any]] = []
    micro: list[ValueSuffixSite] = []
    for site in sites:
        readings = by_site.get((site.line, site.offset), []) if site.micro else []
        misread = cp1252_reader is not None and any(
            reading.build == CP1252_BUILD for reading in readings
        )
        if site.micro and not misread:
            micro.append(site)
            continue
        evidence = value_suffix_evidence(site, generated_by=generated_by)
        evidence["card"] = site.card.body
        evidence["encoding"] = encoding
        if misread:
            evidence["reader"] = cp1252_reader
            evidence["read_otherwise"] = value_readings(readings, {CP1252_BUILD: None, **session})
            rule_id, severity = "value_suffix_micro_sign", "warning"
        elif site.mojibake:
            rule_id, severity = "value_suffix_mojibake", rule_severity("value-suffix-mojibake")
        else:
            rule_id, severity = "value_suffix_nonascii", rule_severity("value-suffix-nonascii")
        findings.append(
            _finding(
                rule_id=rule_id,
                severity=severity,
                at={"file": str(path), "line": site.line},
                subject=site.token,
                evidence=evidence,
            )
        )
    if micro and not exported:
        observation = _micro_sign_observation(micro, path, encoding, generated_by)
        stated = value_readings(
            (r for site in micro for r in by_site.get((site.line, site.offset), [])), session
        )
        if stated:
            observation["evidence"]["read_otherwise"] = stated
        findings.append(observation)
    return findings


def _syntax_findings(
    text: str,
    path: Path,
    deck: _LexedDeck,
    encoding: str,
    *,
    cp1252_reader: str | None,
    family: str,
    definitions: DefinitionRule,
    builds: SessionBuilds | None = None,
) -> list[dict[str, Any]]:
    """Directive, unreadable-card, element-arity, value-suffix, .meas angle
    and subcircuit-defined-twice findings in a netlist.

    Everything here changes what the simulator reads, or what it computes from
    it: LTspice takes a trig function's angle in a .meas in degrees. A finding
    is an error unless its rule says the deck still runs as meant: an
    element-arity issue carries the severity its validator check declares, and
    a suffix finding is an error only for a mis-decoded file (see
    ``_value_suffix_findings``).
    ``family`` is the simulator family the session runs decks on, ``ltspice``
    or ``ngspice``: some directive and element forms are a fault for one and
    valid for the other. ``definitions`` is which definition of a subcircuit
    defined twice the session's reader keeps (``services.session_reader``). The facts that are legal-but-notable live in the
    quality check.
    """
    simulator = DISPLAY[family]
    findings: list[dict[str, Any]] = []
    # The deck's cards, as the linter reads them: a directive continued on a
    # ``+`` line is checked whole, and the title and the cards after ``.END``
    # are not checked at all.
    for card in deck.cards:
        err = validate_directive_card(card, simulator)
        if err is None:
            continue
        line = " ".join(card.body.split())
        detail = err.message + (f" {err.suggestion}" if err.suggestion else "")
        findings.append(
            _finding(
                rule_id="directive_syntax",
                severity="error",
                at={"file": str(path), "line": card.line_start},
                subject=line,
                evidence={"detail": detail, "card": line},
            )
        )

    # A card no rule could split into its parts is left out by every rule
    # below and by the quality check, so the reply says which, as the
    # linter's unreadable-card rule does. A .meas LTspice refuses for a
    # parenthesis left open is the directive_syntax error above instead.
    findings.extend(
        _finding(
            rule_id="unreadable_card",
            severity=rule_severity("unreadable-card"),
            at={"file": str(path), "line": site.card.line_start},
            subject=" ".join(site.card.body.split()),
            evidence={"detail": site.detail},
        )
        for site in unreadable_card_sites(deck.cards, family)
        if site.rule_id == "unreadable-card"
    )
    findings.extend(
        _rule_finding(issue, path, rule_id="element_arity", severity=str(issue["severity"]))
        for issue in validate_netlist_arity(deck.cards, simulator=simulator)
    )
    findings.extend(
        _value_suffix_findings(
            deck.cards, path, text, encoding, cp1252_reader=cp1252_reader, builds=builds
        )
    )
    if simulator == "LTspice":
        findings.extend(_meas_angle_findings(deck.cards, path))
    # The linter's subckt-defined-twice rules: the same sites, severity and
    # reason, so both surfaces say the same thing.
    findings.extend(
        _finding(
            rule_id=finding_rule_id(site.rule_id),
            severity=rule_severity(site.rule_id),
            at={"file": str(path), "line": site.card.line_start},
            subject=site.card.name or ".subckt",
            evidence={"lines": list(site.lines), "reason": site.reason},
        )
        for site in definition_sites(deck.cards, definitions)
    )
    return findings


def _meas_angle_findings(cards: list[SpiceCard], path: Path) -> list[dict[str, Any]]:
    """``.meas`` cards that call a trig function, which LTspice reads in degrees there.

    The ``run_experiments`` linter's ``meas-trig-degrees`` rule: the same
    cards, severity and reason, so both surfaces say the same thing.
    """
    return [
        _finding(
            rule_id="meas_trig_degrees",
            severity=rule_severity("meas-trig-degrees"),
            at={"file": str(path), "line": card.line_start},
            subject=card.name or ".meas",
            evidence={"functions": functions, "card": card.body},
        )
        for card, functions in meas_angle_sites(cards)
    ]


# ---------------------------------------------------------------------------
# symbols / layout / quality (scene-derived)
# ---------------------------------------------------------------------------


def _byte_order_mark_findings(scene: Scene, path: Path) -> list[dict[str, Any]]:
    """A byte order mark at the start of the sheet, which LTspice does not read past.

    The drawing decodes past it, so every other check passes such a sheet.
    """
    mark = scene.byte_order_mark
    if mark is None:
        return []
    return [
        _finding(
            rule_id="byte_order_mark",
            severity="error",
            at={"file": str(path), "line": 1},
            subject=path.name,
            evidence={"mark": mark, "detail": f"the sheet {refused_sheet_mark_note(mark)}"},
        )
    ]


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------


def _create_netlist(simulator_cls: Any, asc_path: Path, timeout: float) -> Path:
    """Drive LTspice to export ``asc_path`` to a sibling ``.net``."""
    net_path = Path(simulator_cls.create_netlist(str(asc_path), timeout=timeout))
    exported_from_sheet(net_path)
    return net_path


def _export_if_written(simulator_cls: Any, asc_path: Path, timeout: float) -> Path | None:
    """``_create_netlist``, or None when LTspice exited without writing the ``.net``."""
    net_path = _create_netlist(simulator_cls, asc_path, timeout)
    return net_path if net_path.exists() else None


def _netlist_counts(net_path: Path, reader: SemanticProfile) -> tuple[int | None, int | None]:
    """Component and net counts of an exported netlist as ``reader`` reads
    it, or ``(None, None)``."""
    try:
        graph = parse_netlist_graph(net_path, reader=reader)
    except (NetlistGraphError, OSError, SpiceLexError):
        return (None, None)
    nets = {node for comp in graph.components for node in comp.nodes}
    return (len(graph.components), len(nets))


def _file_digest(path: Path, length: int | None = None) -> str | None:
    """Hex SHA-256 of ``path``'s bytes, truncated to ``length`` characters.

    Returns ``None`` when the file can't be read and no ``length`` is requested —
    a full content hash has no meaningful fallback. When a truncated digest is
    requested (a scratch-name stamp), an unreadable file falls back to hashing the
    path string so a stable name is always available.
    """
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        if length is None:
            return None
        digest = hashlib.sha256(str(path).encode()).hexdigest()
    return digest[:length] if length is not None else digest


def _exported_value_suffix_findings(
    net_path: Path, *, cp1252_reader: str | None
) -> list[dict[str, Any]]:
    """Value-suffix findings over an exported netlist.

    Both builds write a part's value suffix ``u`` as a micro sign in the
    export (the recorded ``benchmark/nmos_mirror_drawn`` export of a sheet
    whose value is ``100u``), LTspice 24 and later in UTF-8 (C2 B5), which
    they read back as micro. Those micro signs are reported only as a warning
    per value for a reader that misreads them, an LTspice XVII decoding a
    UTF-8 export as cp1252; the build that wrote them reads them as meant.
    """
    try:
        text, encoding = read_spice_text_with_encoding(net_path)
    except OSError:
        return []
    return _value_suffix_findings(
        _lexed_deck(text).cards,
        net_path,
        text,
        encoding,
        cp1252_reader=cp1252_reader,
        exported=True,
    )


class _MeasuredNetlist(NamedTuple):
    """What ``_measure_netlist`` read off a just-exported netlist."""

    components: int | None
    nets: int | None
    sha256: str | None
    findings: list[dict[str, Any]]


def _measure_netlist(
    net_path: Path, *, cp1252_reader: str | None, reader: SemanticProfile
) -> _MeasuredNetlist | None:
    """Component count, net count, digest and value-suffix findings of a
    just-exported netlist.

    Returns ``None`` when the exporter wrote no file at all.

    Call this while the export lock that produced ``net_path`` is still held.
    ``create_netlist`` writes a shared ``<stem>.net``, so the moment the lock is
    released a second export of the same schematic reopens that path in write
    mode and truncates it. Counts and a digest read after that describe a
    netlist no export ever produced — and they would be reported as a success,
    with the SHA-256 of an empty file standing in as this export's provenance.
    """
    if not net_path.exists():
        return None
    components, nets = _netlist_counts(net_path, reader)
    return _MeasuredNetlist(
        components,
        nets,
        _file_digest(net_path),
        _exported_value_suffix_findings(net_path, cp1252_reader=cp1252_reader),
    )


class _ExportOutcome(NamedTuple):
    """What the export stage hands back to the evaluator."""

    payload: dict[str, Any]
    failure: dict[str, Any] | None
    observations: list[str]
    warnings: list[str]
    # About the exported netlist's text: value suffixes spelled outside ASCII.
    findings: Sequence[dict[str, Any]] = ()
    # The deck a run on ``for_run`` reads of the export
    # (deck_prep.runnable_export), or the error of an export that failed.
    runnable: Path | SimulationError | None = None


# What every failed export can fall back to: the checks that need no LTspice.
_OFFLINE_REMEDY = "drop 'export' from checks to run the offline checks only"


def _failed_for_run(
    error: str, for_run: type | None, run_meets_it: bool
) -> SimulationError | None:
    """The error a run on ``for_run`` meets when it exports the sheet, from
    the export check's failure ``error``; None when a run would not meet it
    (``run_meets_it`` false) or no run was asked about."""
    if for_run is None or not run_meets_it:
        return None
    return SimulationError(error)


async def _run_export(
    asc_path: Path,
    state: SessionState,
    export_to: str,
    simulator_cls: Any,
    *,
    cp1252_reader: str | None,
    for_run: type | None = None,
) -> _ExportOutcome:
    """Export a schematic to a netlist, managed (scratch copy) or sidecar (in place).

    With ``for_run``, the deck a run on that simulator reads of the export
    (``deck_prep.runnable_export``) is read too, inside the export's lock, as
    ``runnable``.

    The ``sidecar`` mode runs under the export lock (it overwrites ``<name>.net``);
    ``managed`` stages the schematic with its project-local assets and exports
    there, touching none of the caller's files. Both record a structural
    ``diff_vs_prior``: sidecar against the ``.net`` it replaces, managed against
    the store's copy of the schematic's previous managed export.

    Both modes measure the netlist they just wrote *inside* their own export
    lock (see ``_measure_netlist``): the file is a shared path a peer export
    reopens for writing, so a digest taken after the lock is released can
    describe the peer's truncation instead of this export's output.
    """
    observations: list[str] = []
    warnings: list[str] = []
    timeout = state.config.default_timeout
    # The export's nets are counted as the deck's reader reads them, the one
    # the compare and quality checks of the same call ask.
    reader = await asyncio.to_thread(session_reader, state)
    payload: dict[str, Any] = {
        "ok": False,
        "netlist": None,
        "sha256": None,
        "components": None,
        "nets": None,
        "destination": export_to,
    }

    measured: _MeasuredNetlist | None = None
    runnable: Path | None = None
    # Whether LTspice failed the managed export: a run exports a staged copy
    # as the managed mode does, so only that failure is one a run meets. A
    # sidecar export, or a step around the export, fails here alone.
    ltspice_failed = False
    try:
        if export_to == "sidecar":
            net_path = asc_path.with_suffix(".net")
            async with asc_export_lock(asc_path):
                prior = net_path.read_bytes() if net_path.exists() else None
                new_path = await asyncio.to_thread(
                    _create_netlist, simulator_cls, asc_path, timeout
                )
                if prior is not None and new_path.exists():
                    payload["diff_vs_prior"], diff_warnings = await asyncio.to_thread(
                        _diff_vs_prior, prior, new_path, state
                    )
                    warnings.extend(diff_warnings)
                net_path = new_path
                measured = await asyncio.to_thread(
                    _measure_netlist, net_path, cp1252_reader=cp1252_reader, reader=reader
                )
                if measured is not None and for_run is not None:
                    runnable = await asyncio.to_thread(runnable_export, net_path, state, for_run)
        else:
            scratch = (
                _scratch_dir(state, "export") / f"{asc_path.stem}.{_file_digest(asc_path, 8)}"
            )
            staged_asc, note = await stage_sheet_copy(asc_path, scratch)
            if note:
                observations.append(note)
            async with asc_export_lock(staged_asc):
                try:
                    net_path = await asyncio.to_thread(
                        _create_netlist, simulator_cls, staged_asc, timeout
                    )
                except Exception:
                    ltspice_failed = True
                    raise
                measured = await asyncio.to_thread(
                    _measure_netlist, net_path, cp1252_reader=cp1252_reader, reader=reader
                )
                if measured is not None and for_run is not None:
                    runnable = await asyncio.to_thread(runnable_export, net_path, state, for_run)
                if measured is not None:
                    delta, diff_warnings = await _diff_vs_last_managed(asc_path, net_path, state)
                    if delta is not None:
                        payload["diff_vs_prior"] = delta
                    warnings.extend(diff_warnings)
    except Exception as exc:  # the simulator is a subprocess; any failure is data
        error = f"LTspice netlist export failed: {exc}"
        return _ExportOutcome(
            payload,
            _failure(
                "export",
                error,
                where=str(asc_path),
                remedy=(
                    f"pass export_to='managed' if the schematic's folder cannot be "
                    f"written, or {_OFFLINE_REMEDY}"
                    if export_to == "sidecar"
                    else _OFFLINE_REMEDY
                ),
            ),
            observations,
            warnings,
            runnable=_failed_for_run(error, for_run, ltspice_failed),
        )

    if measured is None:
        error = "LTspice exited without an error but produced no .net file"
        return _ExportOutcome(
            payload,
            _failure("export", error, where=str(net_path)),
            observations,
            warnings,
            runnable=_failed_for_run(error, for_run, export_to == "managed"),
        )

    payload.update(
        {
            "ok": True,
            "netlist": str(net_path),
            "sha256": measured.sha256,
            "components": measured.components,
            "nets": measured.nets,
        }
    )
    return _ExportOutcome(payload, None, observations, warnings, measured.findings, runnable)


# The in-process half of the lock on a schematic's kept managed export; the
# cross-process half is ``circuit_file_lock``.
_last_export_locks: dict[Path, asyncio.Lock] = {}


def _last_managed_export(state: SessionState, asc_path: Path) -> Path:
    """Where the store keeps the last managed export of ``asc_path``.

    Keyed by the schematic's path, not its content, so each export is compared
    with the one before it whatever changed in between. The path is case-folded
    where the platform folds it, so two spellings of one Windows path share it.
    """
    key = hashlib.sha256(os.path.normcase(str(asc_path)).encode("utf-8")).hexdigest()[:16]
    return _scratch_dir(state, "last-export") / f"{asc_path.stem}.{key}.net"


def _read_if_present(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


async def _diff_vs_last_managed(
    asc_path: Path, net_path: Path, state: SessionState
) -> tuple[dict[str, Any] | None, list[str]]:
    """The delta from the schematic's previous managed export, which this one replaces.

    A managed export writes nothing beside the schematic, so what it is compared
    with is the copy the store kept of the previous one: None when there was
    none. Keeping the copy is bookkeeping, so a failure to keep it leaves the
    export standing and says the next one will have nothing to compare with.
    """
    last = _last_managed_export(state, asc_path)
    async with path_lock(_last_export_locks, last), circuit_file_lock(last):
        prior = await asyncio.to_thread(_read_if_present, last)
        delta: dict[str, Any] | None = None
        warnings: list[str] = []
        if prior is not None:
            delta, warnings = await asyncio.to_thread(_diff_vs_prior, prior, net_path, state)
        try:
            exported = await asyncio.to_thread(net_path.read_bytes)
            await asyncio.to_thread(atomic_write_bytes, last, exported, durable=False)
        except OSError as exc:
            warnings.append(
                f"This export was not kept, so the next one has nothing to compare with: {exc}"
            )
    return delta, warnings


def _diff_vs_prior(
    prior_bytes: bytes, new_path: Path, state: SessionState
) -> tuple[dict[str, Any], list[str]]:
    """Structural delta between a previous export's content and the fresh one.

    The staged copy of the prior content is named for what it is, not for its
    digest alone, so a parse warning naming that file still identifies it.
    """
    scratch = _scratch_dir(state, "prior")
    stamp = hashlib.sha256(prior_bytes).hexdigest()[:12]
    prior_path = scratch / f"prior-{new_path.stem}.{stamp}.net"
    prior_path.write_bytes(prior_bytes)
    # A previous export of the same sheet: its reading is the sheet's.
    exported_from_sheet(prior_path)
    try:
        delta, warnings, _both_parsed, _unread, _readings = _structural_diff(prior_path, new_path)
        moved, not_compared = _connections_since(prior_path, new_path, state)
        delta["connections_changed"] = moved
        delta["not_compared"] = [*not_compared, *delta["not_compared"]]
        return delta, warnings
    finally:
        with contextlib.suppress(OSError):
            prior_path.unlink()


def _connections_since(
    prior_path: Path, new_path: Path, state: SessionState
) -> tuple[list[dict[str, Any]], list[str]]:
    """Each pin the fresh export puts on another net than the previous one
    did, and what about connections was not compared (``connection_delta``).

    Both exports are read as the session's reader reads a deck, their
    includes resolved beside the fresh export, where the sheet's own files
    are, so the two read the same files and differ only in what the sheet
    wrote. One that cannot be read as a circuit leaves connections not
    compared, and the reply says so.
    """
    resolver = make_include_resolver(state)
    reader = session_reader(state)
    try:
        prior, fresh = (
            parse_netlist_graph(
                path, reader=reader, base_dir=new_path.parent, include_resolver=resolver
            )
            for path in (prior_path, new_path)
        )
        return connection_delta(prior, fresh)
    except Exception as exc:  # the export stands; what was not compared is said
        return [], [
            f"{CONNECTIONS_NOT_COMPARED}: an export could not be read as a circuit ({exc})"
        ]


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------


def _denied_include_findings(graph: NetlistGraph, source: Path, hint: str) -> list[dict[str, Any]]:
    """path_denied findings for includes the resolver refused (never read).

    ``hint`` is the sandbox guidance: the refusal is the sandbox's, so its
    remedy is the same config line as any other refused path.
    """
    findings: list[dict[str, Any]] = []
    for missing in graph.missing_includes:
        if "denied" not in missing.reason.lower():
            continue
        # At the directive that names it: in the deck, or in the included file
        # that holds it.
        at: dict[str, Any] = {"file": missing.source or str(source)}
        if missing.line is not None:
            at["line"] = missing.line
        findings.append(
            _finding(
                rule_id="path_denied",
                severity="error",
                at=at,
                subject=missing.target,
                evidence={
                    "target": missing.target,
                    "reason": missing.reason,
                    "detail": (
                        f"include '{missing.target}' resolves outside the allowed roots; "
                        "it was denied and never read"
                    ),
                    "hint": hint,
                },
            )
        )
    return findings


def _parse_side_or_fail(
    source: str | Path | StoredDeck,
    label: str,
    where: Path,
    resolver: IncludeResolver,
    *,
    reader: SemanticProfile,
    base_dir: Path | None = None,
) -> tuple[NetlistGraph | None, dict[str, Any] | None]:
    """Parse one side of an equivalence compare, or produce a ``compare`` failure.

    Returns ``(graph, None)`` on success and ``(None, failure)`` on a parse
    error, naming ``label`` (e.g. "reference netlist") and locating it at
    ``where``. The graph holds each scope's directives beside its wiring.
    """
    try:
        graph = parse_netlist_graph(
            source, reader=reader, base_dir=base_dir, include_resolver=resolver
        )
    except (NetlistGraphError, SpiceLexError, OSError) as exc:
        return None, _failure(
            "compare", f"the {label} could not be parsed: {exc}", where=str(where)
        )
    return graph, None


# Both compare modes return this, in this order, so the call site destructures
# one shape regardless of mode: (comparison, findings, failure, warnings). Each
# mode leaves the channel it does not use empty — equivalence fails hard on a
# parse error rather than warning, structural_diff routes everything through
# warnings rather than findings.
CompareResult = tuple[
    dict[str, Any] | None, list[dict[str, Any]], dict[str, Any] | None, list[str]
]


def compare_equivalence(
    reference: str | Path,
    candidate: str | Path | StoredDeck,
    ref_source: Path,
    cand_source: Path,
    anchors: list[str] | None,
    rtol: float,
    resolver: IncludeResolver,
    *,
    denied_hint: str,
    ref_base_dir: Path | None,
    reader: SemanticProfile,
    readings_out: list[OtherReading] | None = None,
) -> CompareResult:
    """Graph-compare candidate against reference through the safe_path resolver,
    and compare their directives scope by scope (``circuit_directive_delta``).

    ``candidate`` may be the already-read netlist text or a path. ``cand_source``
    is the file the caller named: findings and failures point at it, and the
    candidate's relative includes resolve in its directory, not in the store
    scratch an export was made in. ``ref_base_dir`` is the reference's
    (``ReferenceNetlist.base_dir``). ``denied_hint`` is the sandbox guidance
    each refused include's finding carries. ``reader`` is who reads both
    decks (``services.session_reader``).
    """
    findings: list[dict[str, Any]] = []
    ref_graph, failure = _parse_side_or_fail(
        reference, "reference netlist", ref_source, resolver, reader=reader, base_dir=ref_base_dir
    )
    if failure is not None:
        return None, findings, failure, []
    cand_graph, failure = _parse_side_or_fail(
        candidate,
        "netlist under test",
        cand_source,
        resolver,
        reader=reader,
        base_dir=cand_source.parent,
    )
    if failure is not None:
        return None, findings, failure, []
    assert ref_graph is not None and cand_graph is not None  # failure is None ⇒ both parsed
    findings.extend(_denied_include_findings(ref_graph, ref_source, denied_hint))
    findings.extend(_denied_include_findings(cand_graph, cand_source, denied_hint))
    try:
        comparison = compare_graphs(ref_graph, cand_graph, reader=None, anchors=anchors, rtol=rtol)
    except NetlistGraphError as exc:  # a recursive subcircuit: nothing to flatten
        return (
            None,
            findings,
            _failure(
                "compare",
                f"the netlists could not be compared: {exc}",
                remedy=(
                    "A subcircuit that calls itself, directly or through another, has "
                    "no circuit to flatten: remove the call that closes the loop."
                ),
            ),
            [],
        )
    added, removed = circuit_directive_delta(ref_graph, cand_graph, comparison.calls)
    directives_equivalent = not added and not removed
    # A file ngspice may read in another mode was compared as the server reads
    # it, so neither a match nor a difference is known to be the simulator's.
    not_compared = [
        f"In the {side}, {why}. So {file} was not compared as ngspice reads it."
        for side, graph in (("reference", ref_graph), ("netlist under test", cand_graph))
        for file, why in graph.other_mode
    ]
    payload: dict[str, Any] = {
        "mode": "equivalence",
        **comparison.as_dict(),
        "equivalent": None if not_compared else comparison.equivalent and directives_equivalent,
        "directives_equivalent": directives_equivalent,
        "directives_added": added,
        "directives_removed": removed,
        **({"not_compared": not_compared} if not_compared else {}),
    }
    warnings = (
        [
            "ngspice may read a file that one of the decks includes in another mode than "
            "the server compared it in, so 'equivalent' is null; comparison.not_compared "
            "names the file and the mode. Name the file with .include to have it read in "
            "the run's mode."
        ]
        if not_compared
        else []
    )
    if readings_out is not None:
        readings_out.extend((*ref_graph.readings, *cand_graph.readings))
    return payload, findings, None, warnings


def _read_side(
    source: str | Path | StoredDeck, label: str, family: str | None
) -> tuple[str, Deck, str | None]:
    """``(name, deck, parse_error)`` for one side of a structural diff.

    ``label`` names a side given as text. An unreadable side is an empty deck and
    a short message, so the diff can flag it rather than treat it as an empty
    circuit (which would report every component of the other side as a removal).
    """
    where = source.path if isinstance(source, StoredDeck) else source
    name = where.name if isinstance(where, Path) else label
    try:
        return name, read_deck(source, family), None
    except Exception as e:  # unreadable for any reason: reported, never raised
        return name, Deck(), f"{name} could not be parsed ({e})"


def _structural_diff(
    reference: str | Path | StoredDeck,
    candidate: str | Path | StoredDeck,
    family: str | None = None,
) -> tuple[dict[str, Any], list[str], bool, bool, tuple[OtherReading, ...]]:
    """Added/removed/changed component and directive delta between two netlists.

    Returns ``(delta, warnings, both_parsed, left_uncompared, readings)``,
    ``readings`` being each side's ``Deck.readings`` (``stored_values``). A deck that could not be parsed is
    diffed as an empty circuit, which makes every component of the other side look
    added or removed — so the caveat rides out as a warning rather than inside the
    delta, where the caller browsing the difference lists would never look for it.

    ``both_parsed`` is reported separately rather than inferred from an empty
    ``warnings`` list, so a future warning of some other kind cannot silently be
    read as a parse failure. ``left_uncompared`` is whether a definition
    either deck gives twice in one scope, or a reference more than one card
    of one scope carries, was left out (``read_deck``), which the delta's
    ``not_compared`` states.
    """
    name_a, ref, err_a = _read_side(reference, "the reference netlist text", family)
    name_b, cand, err_b = _read_side(candidate, "the netlist under test", family)
    warnings = parse_failure_warnings([(name_a, err_a), (name_b, err_b)])
    both_parsed = err_a is None and err_b is None
    return (
        structural_delta(ref, cand),
        warnings,
        both_parsed,
        left_uncompared(ref, cand),
        (*ref.readings, *cand.readings),
    )


def compare_structural(
    reference: str | Path | StoredDeck,
    candidate: str | Path | StoredDeck,
    *,
    family: str | None = None,
    readings_out: list[OtherReading] | None = None,
) -> CompareResult:
    """structural_diff mode over two netlists, each given as a path or as text,
    which the simulator ``family`` reads.

    A schematic path is refused rather than read: its attributes and TEXT blocks
    are not the cards its export holds, so diffing one against a netlist reports
    the difference in representation as a difference in circuit. The tools export
    an ``.asc`` before they get here.
    """
    for side in (reference, candidate):
        if isinstance(side, Path) and is_asc(side):
            error = (
                f"{side.name} is an .asc schematic; a structural diff compares "
                "netlists, so compare its LTspice export"
            )
            return None, [], _failure("compare", error, where=str(side)), []
    try:
        diff, warnings, both_parsed, unread, readings = _structural_diff(
            reference, candidate, family
        )
        # The readings of the two sides' stored bytes (a side given as text has
        # none), for the caller to state; diff_vs_prior compares server
        # exports and states none.
        if readings_out is not None:
            readings_out.extend(readings)
    except (OSError, ValueError) as exc:
        where = str(candidate) if isinstance(candidate, Path) else None
        return None, [], _failure("compare", f"structural diff failed: {exc}", where=where), []
    # An unparsed deck is diffed as an empty circuit, so the delta describes a
    # circuit nothing read. Two decks that both failed then produce an EMPTY
    # delta, and an empty delta otherwise means "these match" — success reported
    # for a comparison that compared nothing. The verdict is not derivable from a
    # fabricated side in either direction, so it is null and the warning says why.
    #
    # Keyed on the delta's own difference lists rather than ``any(diff.values())``:
    # a fact the delta carries, such as a rename, must not read as a difference.
    #
    # Likewise a definition or a repeated reference left out of both sides was
    # compared with nothing, so an empty delta does not say it matches. Connections are never
    # compared here, and the reply's not_compared says so.
    equivalent = (
        not any(diff.get(key) for key in STRUCTURAL_DIFFERENCE_KEYS)
        if both_parsed and not unread
        else None
    )
    diff["not_compared"] = [CONNECTIONS_NOT_COMPARED, *diff["not_compared"]]
    if both_parsed and unread:
        warnings = [
            *warnings,
            "A subcircuit defined more than once in one scope, or a reference more "
            "than one card carries, was not compared, so 'equivalent' is null; "
            "comparison.not_compared names it. Give each definition and each card "
            "its own name to compare it.",
        ]
    return {"mode": "structural_diff", "equivalent": equivalent, **diff}, [], None, warnings


def compare_netlists(
    spec: VerifyCompareSpec,
    reference: str | Path,
    candidate: str | Path | StoredDeck,
    ref_source: Path,
    cand_source: Path,
    state: SessionState,
    *,
    ref_base_dir: Path | None,
) -> CompareResult:
    """Compare two netlists the way ``spec`` asks (blocking CPU/IO).

    ``reference`` and ``candidate`` are netlist text or paths, or for the
    candidate the deck already read (``StoredDeck``); ``ref_source`` and
    ``cand_source`` are where a finding about each side points (the caller's own
    file, even when what was compared is its export). ``cand_source``'s
    directory and ``ref_base_dir`` are where each side's relative includes
    resolve; a structural diff opens no includes.

    The comparison states each value of a stored file that an LTspice build
    the session runs reads as another number (``stored_values``): a side's own
    files as read, and a side compared as the server's export of a sheet by
    the sheet's own bytes, since the export is not a file the caller stored.
    """
    readings: list[OtherReading] = []
    if spec.mode == "structural_diff":
        compared = compare_structural(
            reference,
            candidate,
            family=session_reader(state).library_reader.family,
            readings_out=readings,
        )
    else:
        compared = compare_equivalence(
            reference,
            candidate,
            ref_source,
            cand_source,
            spec.anchors,
            spec.rtol,
            make_include_resolver(state),
            denied_hint=state.sandbox_guidance(),
            ref_base_dir=ref_base_dir,
            reader=session_reader(state),
            readings_out=readings,
        )
    comparison = compared[0]
    if comparison is not None:
        stated, unchecked = _sheet_readings(
            readings, reference, candidate, ref_source, cand_source
        )
        comparison["values_read_otherwise"] = summaries(stated, session_ltspice_builds(state))
        comparison["values_read_otherwise_not_checked"] = unchecked
    return compared


def _sheet_readings(
    readings: list[OtherReading],
    reference: str | Path,
    candidate: str | Path | StoredDeck,
    ref_source: Path,
    cand_source: Path,
) -> tuple[list[OtherReading], list[dict[str, str]]]:
    """A comparison's readings with each side compared as the server's export
    of a sheet read by the sheet's own bytes (``stored_values.readings_of_sheet``),
    and the sheets that could not be read.

    A side is such an export where it is a file other than its own source,
    and the candidate also where it is text standing for a sheet (the edited
    sheet ``edit_schematic`` compares). A reference given as text is the
    caller's own text, with no file behind it.
    """
    exports: list[tuple[str | Path, Path]] = []
    if isinstance(reference, Path) and reference != ref_source:
        exports.append((reference, ref_source))
    where = candidate.path if isinstance(candidate, StoredDeck) else candidate
    if (isinstance(where, Path) and where != cand_source) or (
        isinstance(where, str) and is_asc(cand_source)
    ):
        exports.append((where, cand_source))
    exported = {str(side) for side, _sheet in exports if isinstance(side, Path)}
    stated = [reading for reading in readings if reading.file not in exported]
    unchecked: list[dict[str, str]] = []
    for side, sheet in exports:
        try:
            cards = (
                read_stored_deck(side).lexed.cards
                if isinstance(side, Path)
                else lex_deck(side).cards
            )
        except OSError:
            cards = []
        found = readings_of_sheet(cards, sheet)
        if found is None:
            unchecked.append({"file": str(sheet), "reason": SHEET_UNREAD})
        else:
            stated.extend(found)
    return stated, unchecked


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def _render_scene(
    scene: Scene,
    state: SessionState,
    *,
    image_format: Literal["png", "svg"],
    scale: float,
    max_pixels: int | None,
) -> tuple[RenderedImage, Path, bool]:
    """Render a scene into the per-user render folder. Returns (image, path,
    downscaled)."""
    rendered = render_scene_artifact(
        scene,
        state.store.renders_dir(),
        image_format=image_format,
        scale=scale,
        max_pixels=max_pixels,
    )
    state.store.delete_old_renders()
    return rendered


#: What the render check produces: ``(payload, inline image, failures,
#: observations)``.
_RenderResult = tuple[
    dict[str, Any] | None, "RenderedImage | None", list[dict[str, Any]], list[str]
]


async def _do_render(
    scene: Scene | None,
    kind: str,
    policy: VerifyRenderPolicy,
    path: Path,
    state: SessionState,
) -> _RenderResult:
    """The render check, factored like the other checks.

    Returns ``(render_payload, inline_image, failures, observations)``. Only .asc
    schematics render; a missing scene is a per-item failure.
    """
    if kind != "asc":
        return None, None, [], ["render skipped: only .asc schematics can be rendered"]
    if scene is None:
        return (
            None,
            None,
            [_failure("render", "the schematic could not be parsed", where=str(path))],
            [],
        )
    try:
        image, out_path, downscaled = await asyncio.to_thread(
            _render_scene,
            scene,
            state,
            image_format=policy.format,
            scale=policy.scale,
            max_pixels=policy.max_pixels,
        )
    except (OSError, ValueError) as exc:
        return None, None, [_failure("render", str(exc), where=str(path))], []

    failures: list[dict[str, Any]] = []
    unavailable = image.png_unavailable
    # A PNG the caller named and did not get is a shortfall. The default format
    # falling back is not: nothing was asked for, and the note says why and how
    # to get a PNG.
    if unavailable is not None and "format" in policy.model_fields_set:
        failures.append(
            _failure(
                "render",
                f"PNG was requested and SVG returned instead: {unavailable.reason}",
                remedy=unavailable.remedy,
            )
        )
    inline = policy.delivery in ("inline", "both")
    payload = _render_payload(
        image,
        out_path,
        downscaled=downscaled,
        delivery=policy.delivery,
        returned_inline=inline,
        source_sha256=scene.source_sha256,
    )
    if inline and not image.is_raster:
        # SVG is markup, not an image a client shows. A structured-aware
        # client reads only the structured payload, so the drawing rides
        # there, once.
        payload["svg"] = image.data.decode("utf-8")
    return payload, (image if inline and image.is_raster else None), failures, [RENDER_COVERAGE]


def _render_note(image: RenderedImage, returned_inline: bool) -> str | None:
    """The render's own explanation: what was delivered in place of the request."""
    note = image.note
    if note is not None and returned_inline:
        note += ". The SVG markup is returned inline in render.svg in place of the PNG"
    return note


def _render_payload(
    image: RenderedImage,
    path: Path,
    *,
    downscaled: bool,
    delivery: str,
    returned_inline: bool,
    source_sha256: str | None,
) -> dict[str, Any]:
    return {
        "path": str(path),
        "sha256": hashlib.sha256(image.data).hexdigest(),
        # The digest of the SHEET this drew, not of the image and not of any
        # exported netlist — read off the scene, so it is the hash of the bytes
        # that were actually parsed rather than of whatever a later re-read
        # would find. Comparing it with the sha256 edit_schematic returned is
        # how a caller knows the picture is of the revision it wrote, and a
        # peer committing mid-call shows up as a mismatch instead of hiding
        # behind a fresh hash of the new file.
        "source_sha256": source_sha256,
        "width": image.width,
        "height": image.height,
        "downscaled": downscaled,
        "image_format": image.image_format,
        "scale": image.scale,
        "bytes": len(image.data),
        "estimated_tokens": image.estimated_tokens,
        "returned_inline": returned_inline,
        "delivery": delivery,
        "note": _render_note(image, returned_inline),
    }


# ---------------------------------------------------------------------------
# outcome + hint
# ---------------------------------------------------------------------------


@dataclass
class _PreflightOutcome:
    """What the ``preflight`` check hands back to the evaluator: its
    findings, observations and failures; the reason it did not run, when it
    did not; and the coverage pointer, when its answer rests on the session's
    simulator."""

    findings: list[dict[str, Any]]
    observations: list[str]
    failures: list[dict[str, Any]]
    skipped: str | None = None
    coverage: str | None = None
    #: The evidence of staging's ``library_file_read`` observation, whose
    #: sentence is in ``observations``.
    library_files_read: dict[str, Any] | None = None


#: The staging refusals that are faults of the store rather than of the
#: deck: a failure of the check, not a finding.
_STORE_FAULTS = frozenset({"staging_collision", "windows_native_storage_unavailable"})


def _run_simulator(state: SessionState) -> tuple[type | None, str | None]:
    """The simulator a run with no ``execution`` runs on
    (``resolve_run_simulator``), or why such a run is refused here."""
    try:
        return resolve_run_simulator(None, state), None
    except SimulationError as exc:
        if state.default_simulator is None:
            return None, "no simulator is detected; a run is refused here"
        return None, f"a run is refused here: {exc}"


def _coverage(state: SessionState, simulator: type, reader: Producer, mode: str | None) -> str:
    """The session pointer that says what a preflight read a deck as: the
    simulator by the selector a run names it by (``simulator_selector``), with
    the build the reader identified when the selector does not name one."""
    selector = simulator_selector(simulator, state.offered_simulators) or "the simulator"
    return say(
        "preflight_coverage",
        simulator=selector,
        build=None if ":" in selector else reader.build,
        mode=mode or None,
    )


def _refusal_finding(preflight: Preflight, refusal: Refusal) -> dict[str, Any]:
    """A staging refusal as a finding of the card it is about, at the
    user's file (``Preflight.place``)."""
    if isinstance(refusal, UnreadableCardError):
        file: Path | str | None = refusal.source
        line: int | None = refusal.card.line_start
        subject = card_as_written(refusal.card)
    else:
        file, line = refusal.file, refusal.line
        subject = refusal.reference or str(preflight.origin)
    at, extra = (
        preflight.place(file, line)
        if file is not None
        else (
            {"file": str(preflight.origin)},
            {},
        )
    )
    return _finding(
        rule_id=refusal.code,
        severity="error",
        at=at,
        subject=subject,
        evidence={"detail": str(refusal), **extra},
    )


def _not_repeated(
    findings: list[dict[str, Any]], others: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The lint findings no other check of the call reports: the same fact
    under an id naming the same rule (``rule_ids.rules_named``) at the same
    file and line."""
    reported = {
        (rule, other["at"].get("file"), other["at"].get("line"))
        for other in others
        for rule in rules_named(other["rule_id"])
    }
    return [
        finding
        for finding in findings
        if not any(
            (rule, finding["at"].get("file"), finding["at"].get("line")) in reported
            for rule in rules_named(finding["rule_id"])
        )
    ]


def _sheet_finding(path: Path, error: SimulationError) -> dict[str, Any]:
    """A sheet whose export a run cannot read, as the error finding of the
    code the run fails it with (``deck_prep.sheet_export_failure_code``)."""
    code = sheet_export_failure_code(path, error)
    assert code is not None  # a sheet and a SimulationError
    return _finding(
        rule_id=code,
        severity="error",
        at={"file": str(path)},
        subject=path.name,
        evidence={"detail": str(error)},
    )


def _preflight_once(state: SessionState, deck: Path, staging: Path, **asked: Any) -> Preflight:
    """``preflight_deck`` into the folder ``staging``, removed when it returns
    or raises. It runs on the worker thread, so the folder is removed after
    the staging has ended, also when the call that started it was cancelled
    while it ran. Blocking."""
    try:
        return preflight_deck(state, deck, staging_root=staging, **asked)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


async def _preflight(
    path: Path,
    kind: str,
    state: SessionState,
    *,
    simulator: type,
    export: Path | SimulationError | None,
    no_export: str,
) -> _PreflightOutcome:
    """Whether a run with no ``execution`` and default options starts the
    circuit at ``path``: ``run_preflight.preflight_deck``, asked as such a run
    asks it (``lint: "block"``, no ``suppress``, ``allow_live_includes``
    false). A sheet is read through ``export``, the deck a run reads of the
    export the ``export`` check wrote, or the error of that export; with
    neither, ``no_export`` says why. Every answer the check gives names the
    simulator and mode it read the deck as (the ``preflight_coverage``
    pointer)."""
    reader = await asyncio.to_thread(deck_producer, state, simulator_dialect(simulator), simulator)
    mode = run_ngbehavior(simulator) or None
    coverage = _coverage(state, simulator, reader, mode)
    if kind == "asc":
        refusal = sheet_export_refusal(path, state, simulator)
        if refusal is not None:
            # The export was not read, so no lint rule ran: the row says so.
            return _PreflightOutcome(
                [_sheet_finding(path, refusal)],
                [],
                [],
                skipped="no export to read: "
                + (
                    "LTspice not detected"
                    if request_ltspice(state, simulator) is None
                    else "the session's simulator does not read a sheet's export"
                ),
                coverage=coverage,
            )
        if isinstance(export, SimulationError):
            # A run fails the sheet as this answers; the export check's own
            # failure row says what the export met.
            return _PreflightOutcome([_sheet_finding(path, export)], [], [], coverage=coverage)
        if export is None:
            return _PreflightOutcome([], [], [], skipped=f"no export to read: {no_export}")
    deck = export if isinstance(export, Path) else path
    # Both paths are absolute: ``path`` is the resolved argument, and an
    # export is a deck the store wrote.
    staging = state.store.preflight_staging(
        f"{sanitize_stem(path.stem) or 'deck'}.{uuid.uuid4().hex[:12]}"
    )
    try:
        preflight = await asyncio.to_thread(
            _preflight_once,
            state,
            deck,
            staging,
            origin=path,
            simulator=simulator,
            reader=reader,
            ngbehavior=mode,
        )
    except (NetlistError, OSError, ValueError) as exc:
        failure = _failure("preflight", str(exc), where=str(path), code=getattr(exc, "code", None))
        return _PreflightOutcome([], [], [failure], coverage=coverage)
    observations = [
        f"preflight: {item.get('detail') or item.get('code')}" for item in preflight.observations
    ]
    refusal = preflight.refusal
    if refusal is not None:
        if refusal.code in _STORE_FAULTS:
            failure = _failure("preflight", str(refusal), where=str(path), code=refusal.code)
            return _PreflightOutcome([], observations, [failure], coverage=coverage)
        found = _refusal_finding(preflight, refusal)
        line = found["at"].get("line", found["evidence"].get("export_line"))
        observations.append(
            f"preflight: staging refused line {line}, so no lint rule ran."
            if line is not None
            else "preflight: staging refused the deck, so no lint rule ran."
        )
        return _PreflightOutcome([found], observations, [], coverage=coverage)
    findings = [
        _finding(
            rule_id=finding_rule_id(found["rule_id"]),
            severity=found["severity"],
            at=found["at"],
            subject=found["subject"],
            evidence=found["evidence"],
        )
        for found in preflight.findings
    ]
    library = [one for one in preflight.observations if one["code"] == "library_file_read"]
    return _PreflightOutcome(
        findings,
        observations,
        [],
        coverage=coverage,
        library_files_read=library[0]["evidence"] if library else None,
    )


def _comparison_unverified(comparison: dict[str, Any] | None) -> bool:
    """The comparison ran but could not reach a verdict (a side was unparseable)."""
    return comparison is not None and comparison.get("equivalent") is None


def _checks_asked_for(args: VerifyCircuitInput, kind: str) -> frozenset[str]:
    """The checks the caller asked for: one that does not run is a shortfall.

    The ``checks`` list when one is given, which with the export below are
    then the only checks that run; otherwise the comparison, when a reference
    is supplied. A sheet is
    compared, and its preflight read, as its LTspice export, so asking to
    compare an ``.asc`` or for its preflight asks for the export it reads
    too, either way. The default list means "every check
    that applies", so a check it holds that cannot run here (``export``
    without LTspice, with no comparison) is reported as skipped without being
    a shortfall. ``render.mode='only'`` asks for no check at all.
    """
    if args.render is not None and args.render.mode == "only":
        return frozenset()
    asked = set(args.checks) if args.checks is not None else set()
    if args.checks is None and args.compare is not None:
        asked.add("compare")
    if kind == "asc" and "compare" in asked and args.compare is not None:
        asked.add("export")
    # A run reads a sheet through its export, and so does the preflight.
    if kind == "asc" and "preflight" in asked:
        asked.add("export")
    return frozenset(asked)


def _asked_for_not_run(data: Mapping[str, Any], asked: Collection[str]) -> list[str]:
    """The checks the caller asked for that did not run, in check order."""
    ran = set(data["checks_run"])
    return [check for check in CHECK_ORDER if check in asked and check not in ran]


def _outcome(data: Mapping[str, Any], asked: Collection[str]) -> CallOutcome:
    """This tool's shortfalls, handed to the shared outcome rule.

    A check that failed to run, a check the caller asked for that did not run, a
    finding at error or warning severity, and a comparison that came back
    non-equivalent are each a reason the caller did not get the clean answer
    they asked for. The call fails only when nothing it asked for came back:
    no check ran and no drawing was returned. Otherwise what did run still
    reported, and the outcome is ``partial``.
    """
    return outcome_of(
        data["failures"] or _asked_for_not_run(data, asked),
        partial=any(f["severity"] in ("error", "warning") for f in data["findings"])
        or comparison_mismatch(data.get("comparison")),
        delivered=bool(data["checks_run"]) or data.get("render") is not None,
    )


def _open_in_ltspice(
    state: SessionState, path: Path
) -> tuple[dict[str, Any], tuple[LackedWire, ...]]:
    """Open ``path`` in an LTspice window, in front, and say what happened, with
    the wires the reply's ``not_in_window`` lists, for the hint. Blocking.

    Nothing here fails the checks: they are made, and what happened in LTspice
    is a fact beside them. A sheet the window already had open is shown as the
    window holds it, so that copy is compared with the file and the reply says
    when the person is looking at something else than was checked.
    """
    report: dict[str, Any] = {"shown": False, "path": str(path)}
    symbols = state.symbols.for_sheet(path) if is_asc(path) else None
    try:
        shown = state.open_windows.open_sheet(path, symbols)
    except BridgeError as error:
        report["reason"] = str(error)
        return report, ()
    report.update(shown_in_window(shown), already_open=shown.held is not None)
    if shown.held is None or symbols is None:
        return report, ()
    compared = compare_with_file(path.read_bytes(), shown.held, symbols, shown.earlier)
    report.update(window_difference(compared))
    return report, compared.undecided


#: The call that settles the window's copy of the checked sheet, once the
#: user has chosen. The reply names the sheet and not its sha256, which the
#: open_in_ltspice query gives.
_SETTLE_THIS_PATH = open_window_call("this path", sha256_from_open_in_ltspice("this path"), None)


def _ltspice_hint(
    shown: Mapping[str, Any] | None, lacked: Sequence[LackedWire] = ()
) -> str | None:
    """What the caller should know about the LTspice window, if it was asked for.
    ``lacked`` are the wires ``shown`` lists under ``not_in_window``."""
    if shown is None:
        return None
    if not shown["shown"]:
        return f"Not opened in LTspice: {shown['reason']}."
    if shown.get("differs_from_file"):
        return (
            "LTspice already had the sheet open and shows a different one from the file "
            f"that was checked ({shown['difference']}). {difference_in_full()} "
            "Ask the user whether to keep the window's copy, then call "
            f"{_SETTLE_THIS_PATH}: 'save' writes it to the file and 'discard' opens the "
            "file there."
        )
    if shown.get("started"):
        return "LTspice was started, with it in front."
    if lacked:
        return f"In front in LTspice. {not_in_window_note(lacked, listed=True)}"
    return "In front in LTspice."


def _hint(
    data: dict[str, Any],
    asked: Collection[str],
    *,
    coverage: str | None = None,
    lacked: Sequence[LackedWire] = (),
) -> str:
    """The headline (:func:`_headline`), then the remedy of each rule the
    findings name (:func:`pointers.remedies`), then what the preflight read
    the deck as (``coverage``, the ``preflight_coverage`` pointer) when it
    answered."""
    parts = [_headline(data, asked, lacked), *remedies(data["findings"])]
    if coverage:
        parts.append(coverage)
    return " ".join(parts)


def _headline(
    data: dict[str, Any], asked: Collection[str], lacked: Sequence[LackedWire] = ()
) -> str:
    """One concrete thing the caller most needs to know, about every finding
    the checks found. ``lacked`` is as ``_ltspice_hint`` takes it."""
    # A check the caller asked for that did not run is why the outcome is not
    # complete, so the headline names it beside a failure or the findings.
    not_run = set(_asked_for_not_run(data, asked))
    unmet = [row for row in data["checks_skipped"] if row["check"] in not_run]
    unmet_text = ", ".join(f"{row['check']} ({row['reason']})" for row in unmet)
    failures = data["failures"]
    if failures:
        first = failures[0]
        remedy = first.get("remedy")
        headline = f"{first['stage']} failed: {first['error']}" + (
            f" — {remedy}" if remedy else ""
        )
        if unmet:
            headline = f"{headline}. Asked for but not run: {unmet_text}."
        return headline
    parts: list[str] = []
    # A warning says a result exists only because something was assumed, so it
    # leads: without it "no problems found" reads as a clean bill of health over a
    # comparison that was built on a deck nothing could parse.
    warnings_channel = data.get("warnings") or []
    if warnings_channel:
        parts.append(warnings_channel[0].rstrip("."))
    if unmet:
        lead = "no check asked for ran" if data["outcome"] == "failed" else "asked for but not run"
        parts.append(f"{lead}: {unmet_text}")
    errors = [f for f in data["findings"] if f["severity"] == "error"]
    # Findings of warning severity — a different thing from the top-level
    # warnings channel read above, which is why neither is just "warnings".
    warning_findings = [f for f in data["findings"] if f["severity"] == "warning"]
    if errors:
        parts.append(
            f"{len(errors)} error finding(s): " + ", ".join(sorted({f["rule_id"] for f in errors}))
        )
    if warning_findings:
        parts.append(
            f"{len(warning_findings)} warning(s): "
            + ", ".join(sorted({f["rule_id"] for f in warning_findings}))
        )
    comparison = data.get("comparison")
    if _comparison_unverified(comparison):
        # Not the same news as a mismatch: nothing was compared, so telling the
        # caller the decks "did not match" would invent a difference.
        parts.append("reference comparison reached no verdict — see warnings")
    elif comparison_mismatch(comparison):
        parts.append("reference comparison did not match — see comparison")
    observations = [f for f in data["findings"] if f["severity"] == "observation"]
    if observations and not parts:
        parts.append(
            f"{len(observations)} observation(s): "
            + ", ".join(sorted({f["rule_id"] for f in observations}))
            + " (facts, not a verdict)"
        )
    # A caller that left the format to a default that fell back to SVG has
    # nothing to fix, but is not holding a PNG either, so the headline says so.
    delivery_note = (data.get("render") or {}).get("note")
    # With no part, the checks that did not run, and why, are in
    # ``checks_skipped``.
    headline = "; ".join(parts) + "." if parts else "No finding in the checks that ran."
    if delivery_note:
        headline = f"{headline.rstrip('.')}. {delivery_note}"
    in_ltspice = _ltspice_hint(data.get("ltspice"), lacked)
    if in_ltspice:
        headline = f"{headline.rstrip('.')}. {in_ltspice}"
    return headline


# ---------------------------------------------------------------------------
# handler
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifyCircuitEvaluation:
    """The complete answer of a check, before any reply presents it.

    ``data["findings"]`` holds every finding. The inline image is held apart
    because it is MCP content rather than structured data.
    """

    data: dict[str, Any]
    inline_image: RenderedImage | None = None
    is_error: bool = False
    #: The checks the caller asked for (``_checks_asked_for``), which the
    #: outcome holds the evaluation to.
    checks_asked_for: frozenset[str] = frozenset()


def _planned_checks(
    args: VerifyCircuitInput, kind: str, *, has_reference: bool
) -> tuple[dict[str, bool], list[dict[str, str]]]:
    """Which checks a call runs on a file of ``kind``, and a ``checks_skipped``
    row with the reason for each it does not. A check that is chosen and then
    cannot run, such as an export with no LTspice, adds its own row later."""
    applicable = _ASC_CHECKS if kind == "asc" else _NETLIST_CHECKS
    asked = _checks_asked_for(args, kind)
    wanted: dict[str, bool] = {}
    skipped: list[dict[str, str]] = []
    for check in CHECK_ORDER:
        if args.render is not None and args.render.mode == "only":
            reason = "render.mode='only'"
        elif check == "compare" and not has_reference:
            reason = "no reference supplied"
        elif check not in applicable:
            reason = f"not applicable to a {'.asc' if kind == 'asc' else 'netlist'} file"
        elif args.checks is not None and check not in asked:
            reason = "not requested"
        else:
            wanted[check] = True
            continue
        wanted[check] = False
        skipped.append({"check": check, "reason": reason})
    return wanted, skipped


def _base_data(path: str) -> dict[str, Any]:
    """The payload every path starts from.

    Its outcome is the verdict for a call that refuses before any check runs —
    something is wrong and nothing came back with it — and ``_outcome`` decides
    it again the moment the checks report.
    """
    return {
        "path": path,
        "kind": "unknown",
        "outcome": outcome_of(True, delivered=False),
        "checks_run": [],
        "checks_skipped": [],
        "findings": [],
        "comparison": None,
        "export": None,
        "render": None,
        "scene": None,
        "observations": [],
        "warnings": [],
        "failures": [],
    }


def _error_evaluation(
    data: dict[str, Any], exc: LTSpiceMCPError, state: SessionState
) -> VerifyCircuitEvaluation:
    """The refusal of a call whose circuit could not be read: the envelope's
    ``error``, as every enveloped tool reports a refused call, and its
    recovery step where it has one (``errors.recovery_hint``)."""
    data["error"] = {
        "code": exc.code,
        "message": str(exc),
        "stage": "read",
        "retryable": False,
        "commit_state": "not_started",
    }
    data["hint"] = recovery_hint(exc, state.sandbox_guidance)
    return VerifyCircuitEvaluation(data=data, is_error=True)


async def evaluate_verify_circuit(
    args: VerifyCircuitInput, state: SessionState
) -> VerifyCircuitEvaluation:
    """Run every requested check and return the complete answer."""
    data = _base_data(args.path)
    compare = args.compare
    render = args.render

    # The finding is filed under the file that was refused: the circuit, or the
    # comparison's reference.
    refused = args.path
    reference = None
    missing_reference: dict[str, Any] | None = None
    try:
        path = safe_path(args.path, state)
        if compare:
            refused = compare.reference
            try:
                reference = await asyncio.to_thread(resolve_reference, compare.reference, state)
            except CircuitNotFoundError as exc:
                # A check keeps the checks it can run and states the one it
                # could not: a reference that names no file is a failure row
                # of the compare stage, never an empty deck to diff.
                # edit_schematic refuses it instead, since an edit validates
                # its arguments before it writes.
                reference = safe_path(compare.reference, state)
                missing_reference = _failure(
                    "compare", str(exc), where=str(reference), code=exc.code
                )
    except PathSecurityError as exc:
        data["findings"] = [
            _finding(
                rule_id="path_denied",
                severity="error",
                at={"file": refused},
                subject=refused,
                evidence={"detail": str(exc), "hint": state.sandbox_guidance()},
            )
        ]
        return _error_evaluation(data, exc, state)

    data["path"] = str(path)
    try:
        await asyncio.to_thread(existing_circuit, path, args.path, state.relative_base(), "`path`")
    except CircuitNotFoundError as exc:
        return _error_evaluation(data, exc, state)

    suffix = path.suffix.lower()
    if not is_asc(path) and suffix not in NETLIST_SUFFIXES:
        return _error_evaluation(
            data,
            UnsupportedFileError(
                f"'{suffix}' is not a circuit file this tool can check; pass a .asc "
                f"schematic or a {NETLIST_SUFFIX_TEXT} netlist as `path`"
            ),
            state,
        )

    kind = "asc" if is_asc(path) else "netlist"
    data["kind"] = kind
    asked = _checks_asked_for(args, kind)
    wanted, skipped = _planned_checks(args, kind, has_reference=reference is not None)

    findings: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    warnings: list[str] = []
    checks_run: list[str] = []
    observations: list[str] = []

    def skip(check: str, reason: str) -> None:
        skipped.append({"check": check, "reason": reason})

    # --- netlist text (syntax, quality) -------------------------------------
    # The text and the codec it decoded as, which the syntax check reports.
    decoded: tuple[str, str] | None = None
    # The candidate as read, which the comparison is given so that both read
    # the same bytes.
    stored: StoredDeck | None = None
    if kind == "netlist" and (
        wanted.get("syntax") or wanted.get("quality") or wanted.get("compare")
    ):
        try:
            stored = await asyncio.to_thread(read_stored_deck, path)
        except OSError as exc:
            failures.append(_failure("read", str(exc), where=str(path)))
        else:
            decoded = (stored.text, stored.encoding)
    text = decoded[0] if decoded is not None else None

    # One lex serves both text-deck checks, and its notes are relayed once
    # whichever of the two asked for it.
    deck: _LexedDeck | None = None
    if text is not None and (wanted.get("syntax") or wanted.get("quality")):
        deck = await asyncio.to_thread(_lexed_deck, text)
        observations.extend(deck.notes)

    # The LTspice this session drives, when it decodes decks as cp1252: the one
    # reader known to misread a UTF-8 micro sign. Identified off the loop (the
    # first identification in a process digests the executable), and only for
    # a check that reads value suffixes.
    cp1252_reader: str | None = None
    ltspice = request_ltspice(state)
    if ltspice is not None and (wanted.get("syntax") or wanted.get("export")):
        executable = await asyncio.to_thread(executable_identity, ltspice)
        # Off the loop: it may read the program file (its version resource).
        cp1252_reader = await asyncio.to_thread(cp1252_ltspice, state, executable)

    if wanted.get("syntax") and decoded is not None and deck is not None:
        text, encoding = decoded
        # The simulator a run_experiments call with no override would use, by
        # the display name the validator keys its rules on. With none detected
        # the deck is checked as the default family reads it, and the reply
        # says so; a family the capability table declares no validator rules
        # for gets the dialect-neutral checks only, and the reply says that.
        family = family_for(None, state.default_simulator)
        if family is None:
            family = DEFAULT_FAMILY
            observations.append(
                "syntax: no simulator is detected; the deck was checked as "
                f"{DISPLAY[family]} reads it."
            )
        gap = capabilities.gap_reason(family, "validator_rules")
        if gap is not None:
            observations.append(f"syntax: {gap}")
        reader = await asyncio.to_thread(session_reader, state)
        findings.extend(
            await asyncio.to_thread(
                _syntax_findings,
                text,
                path,
                deck,
                encoding,
                cp1252_reader=cp1252_reader,
                family=family,
                definitions=reader.subckt_rule,
                builds=await asyncio.to_thread(session_ltspice_builds, state),
            )
        )
        checks_run.append("syntax")

    if wanted.get("quality") and deck is not None and kind == "netlist":
        reader = await asyncio.to_thread(session_reader, state)
        # One file is read: a subcircuit whose body is in an include is stated
        # not read, where a run reads its staged includes (lib/circuit_checks).
        findings.extend(await asyncio.to_thread(netlist_findings, path, deck.cards, reader))
        checks_run.append("quality")

    # --- scene-derived checks (symbols, layout, quality, dropped wires) -----
    scene: Scene | None = None
    sheet_found: list[Finding] = []
    unplaced: list[str] = []
    # The sheet rules that ran, each with its count before any cap: a rule
    # that found nothing is listed with zero, so it is told from one not run.
    rules_run: dict[str, int] = {}
    needs_scene = kind == "asc" and (
        wanted.get("symbols")
        or wanted.get("layout")
        or wanted.get("quality")
        or wanted.get("export")
        or render is not None
    )
    if needs_scene:
        try:
            read = await asyncio.to_thread(
                _analyze_scene, path, state, checks=[name for name, on in wanted.items() if on]
            )
            scene, sheet_found, unplaced = read.scene, read.findings, read.not_compared
        except (OSError, ValueError) as exc:
            failures.append(_failure("scene", str(exc), where=str(path)))

    if scene is not None:
        observations.extend(scene.diagnostics)
        if not wanted.get("symbols"):
            # Without the symbols check no finding names a symbol that cannot
            # be used, so the reply says which parts nothing could look at.
            observations.extend(symbol.detail for symbol in scene.unresolved)
        bbox = scene.content_bbox()
        data["scene"] = {
            "symbols": len(scene.symbols),
            "wires": len(scene.wires),
            "flags": len(scene.flags),
            "directives": len(scene.directives),
            "bbox": [bbox.x1, bbox.y1, bbox.x2, bbox.y2] if bbox is not None else None,
        }
        if wanted.get("symbols"):
            symbol_findings, totals = _check_findings(sheet_found, path, "symbols")
            findings.extend(symbol_findings)
            rules_run |= dict.fromkeys(_RULES_OF_CHECK["symbols"], 0) | totals
            checks_run.append("symbols")
        if wanted.get("layout"):
            layout_findings, totals = _check_findings(sheet_found, path, "layout")
            findings.extend(layout_findings)
            rules_run |= dict.fromkeys(_RULES_OF_CHECK["layout"], 0) | totals
            observations.append(LAYOUT_COVERAGE)
            observations.extend(unplaced)
            checks_run.append("layout")
        if wanted.get("quality"):
            quality_findings, totals = _check_findings(sheet_found, path, "quality")
            quality_findings.extend(_byte_order_mark_findings(scene, path))
            findings.extend(quality_findings)
            rules_run |= dict.fromkeys(_RULES_OF_CHECK["quality"], 0) | totals
            checks_run.append("quality")

    # --- render (started here, collected below) -----------------------------
    # It reads the scene that is already parsed, so nothing it needs comes from
    # the export — and the export shells out to LTspice for seconds. Only
    # `compare` consumes the export's output, so the picture is drawn in
    # parallel and costs no wall time of its own.
    render_task: asyncio.Task[_RenderResult] | None = None
    # A scale held at its cap, said once the drawing made at it is returned.
    render_notes: list[str] = []
    if render is not None:
        render_task = asyncio.create_task(_do_render(scene, kind, render, path, state))
        render_notes = [f"render.{note}" for note in render.argument_notes()]

    # The simulator a run with no ``execution`` runs on, which the preflight
    # reads the deck as; or why such a run is refused here.
    run_simulator: type | None = None
    if wanted.get("preflight"):
        run_simulator, refused_run = await asyncio.to_thread(_run_simulator, state)
        if refused_run is not None:
            wanted["preflight"] = False
            skip("preflight", refused_run)
    # A run's deck of the sheet's export, or the export's error, for the
    # preflight; and why there is neither when the export check did not run.
    runnable: Path | SimulationError | None = None
    no_export = "the export did not run"
    coverage: str | None = None

    try:
        # --- export ---------------------------------------------------------
        candidate: Path | None = path if kind == "netlist" else None
        if wanted.get("export"):
            simulator_cls = request_ltspice(state)
            if simulator_cls is None:
                skip("export", "LTspice not detected")
                no_export = "LTspice not detected"
            else:
                export = await _run_export(
                    path,
                    state,
                    args.export_to,
                    simulator_cls,
                    cp1252_reader=cp1252_reader,
                    for_run=run_simulator if wanted.get("preflight") else None,
                )
                runnable = export.runnable
                if export.failure is not None and runnable is None:
                    # A failure a run would not meet: no deck to read.
                    no_export = "the export failed"
                observations.extend(export.observations)
                warnings.extend(export.warnings)
                findings.extend(export.findings)
                if scene is not None:
                    dropped, _ = _check_findings(sheet_found, path, "export")
                    findings.extend(dropped)
                    rules_run["dropped_wire"] = len(dropped)
                data["export"] = export.payload
                checks_run.append("export")
                if export.failure is not None:
                    failures.append(export.failure)
                elif export.payload.get("netlist"):
                    candidate = Path(export.payload["netlist"])
                    if wanted.get("quality") and scene is not None:
                        # The deck checks of the sheet's export, placed on
                        # the sheet, as a run reports them (lib/circuit_checks).
                        reader = await asyncio.to_thread(session_reader, state)
                        findings.extend(
                            await asyncio.to_thread(
                                export_findings,
                                path,
                                await asyncio.to_thread(read_spice_text, candidate),
                                sheet_view(scene),
                                sheet_found,
                                reader,
                            )
                        )

        # --- preflight ----------------------------------------------------
        if wanted.get("preflight") and run_simulator is not None:
            preflight = await _preflight(
                path,
                kind,
                state,
                simulator=run_simulator,
                export=runnable,
                no_export=no_export,
            )
            findings.extend(_not_repeated(preflight.findings, findings))
            observations.extend(preflight.observations)
            failures.extend(preflight.failures)
            coverage = preflight.coverage
            data["library_files_read"] = preflight.library_files_read
            if preflight.skipped is not None:
                skip("preflight", preflight.skipped)
            else:
                checks_run.append("preflight")

        # --- compare ------------------------------------------------------------
        if wanted.get("compare") and missing_reference is not None:
            failures.append(missing_reference)
        elif wanted.get("compare") and reference is not None:
            if candidate is None:
                # Two different facts, so two reasons: an export that ran and
                # wrote no netlist has its own failure row beside this one.
                skip(
                    "compare",
                    "the export ran and wrote no netlist to compare"
                    if "export" in checks_run
                    else "the exported netlist is required and the export did not run",
                )
            else:
                assert compare is not None  # guarded by `reference is not None`
                ref_source = reference if isinstance(reference, Path) else path
                # The candidate is read from its file, as the reference is, so the
                # comparison knows its stored bytes and states each value a
                # recorded build reads otherwise (stored_values).
                cand_input: Path | StoredDeck = stored if stored is not None else candidate
                compared: CompareResult
                async with reference_netlist(reference, state) as ref_netlist:
                    observations.extend(ref_netlist.observations)
                    if ref_netlist.source is None:
                        failure = _failure(
                            "compare",
                            ref_netlist.error,
                            where=str(ref_source),
                            remedy=ref_netlist.remedy,
                        )
                        compared = None, [], failure, []
                    else:
                        compared = await asyncio.to_thread(
                            compare_netlists,
                            compare,
                            ref_netlist.source,
                            cand_input,
                            ref_source,
                            path,
                            state,
                            ref_base_dir=ref_netlist.base_dir,
                        )
                comparison, cmp_findings, cmp_failure, cmp_warnings = compared
                findings.extend(cmp_findings)
                warnings.extend(cmp_warnings)
                if cmp_failure is not None:
                    failures.append(cmp_failure)
                else:
                    data["comparison"] = comparison
                    checks_run.append("compare")

    except BaseException:
        # The picture is worthless once the call is failing, and an abandoned
        # task would report its own failure to nobody.
        if render_task is not None:
            render_task.cancel()
        raise

    # --- render -------------------------------------------------------------
    inline_image: RenderedImage | None = None
    if render_task is not None:
        render_payload, inline_image, render_failures, render_obs = await render_task
        if render_payload is not None:
            data["render"] = render_payload
            warnings.extend(render_notes)
        failures.extend(render_failures)
        observations.extend(render_obs)

    # --- shown in LTspice ---------------------------------------------------
    lacked: tuple[LackedWire, ...] = ()
    if args.in_ltspice:
        data["ltspice"], lacked = await asyncio.to_thread(_open_in_ltspice, state, path)

    data.update(
        {
            "checks_run": checks_run,
            "rules_run": rules_run,
            "checks_skipped": skipped,
            "findings": findings,
            "observations": observations,
            "warnings": warnings,
            "failures": failures,
        }
    )
    data["outcome"] = _outcome(data, asked)
    data["hint"] = _hint(data, asked, coverage=coverage, lacked=lacked)
    return VerifyCircuitEvaluation(
        data=data,
        inline_image=inline_image,
        checks_asked_for=asked,
    )


#: How a caller whose stored answer is gone gets a fresh one.
_CHECK_AGAIN = "Call verify_circuit again to check the file afresh."


def _answer_snapshot(args: VerifyCircuitInput, state: SessionState) -> dict[str, Any]:
    """What a check's answer is computed from, as a stored answer records it:
    the circuit's path and sha256, and the reference's when one is compared.
    A file that cannot be read has no digest; the check says why.

    Read after the check, when the answer is stored: a file written between
    the check's read and this one is stamped with its new digest. The
    symbols, includes, libraries and export the findings also depend on are
    not in it, and a page's hint says so."""
    snapshot: dict[str, Any] = {"path": args.path}
    path, reference = _checked_files(args, state)
    if path is not None:
        snapshot["path"] = str(path)
        with contextlib.suppress(OSError):
            snapshot["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if reference is not None:
        if isinstance(reference, Path):
            with contextlib.suppress(OSError):
                snapshot["reference_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
        else:
            snapshot["reference_sha256"] = hashlib.sha256(reference.encode("utf-8")).hexdigest()
    return snapshot


def _say_how_to_read_the_rest(
    reply: dict[str, Any],
    cut: Mapping[str, ListCut],
    stored: StoredAnswer | None,
    paged: str | None,
) -> None:
    """Add to a cut reply ``findings_omitted``, counted from the stored
    findings, and to its hint which entries a page holds and the three ways
    to read the rest: the stored file, the call, and its Python form."""
    # Every list verify_circuit cuts is stored: it names no record.
    assert stored is not None
    findings = cut.get("/findings")
    if findings is not None and findings.left_out:
        every = Counter(str(f["rule_id"]) for f in stored.answer.get("findings", ()))
        after = Counter(
            str(f["rule_id"])
            for f in stored.answer.get("findings", ())[findings.offset + findings.returned :]
        )
        reply["findings_omitted"] = {
            rule: {"omitted": count, "total": every[rule]} for rule, count in sorted(after.items())
        }
    said: list[str] = []
    if paged is not None:
        entry = cut[paged]
        digest = stored.snapshot.get("sha256")
        when = f" when it had sha256 {digest[:12]}…" if isinstance(digest, str) else ""
        said.append(
            f"{paged} entries {entry.offset + 1} to {entry.offset + entry.returned} of "
            f"{entry.total}, read from the answer stored for {stored.snapshot.get('path')}"
            f"{when}; compare stored_answer.snapshot with the file to see whether it changed "
            "since. The snapshot does not cover the symbols, includes, libraries or "
            "export the findings also read."
        )
    more = {pointer: entry.after for pointer, entry in cut.items() if entry.left_out}
    if more and stored.not_kept is not None:
        said.append(not_sent(more, kept=False))
    elif more:
        said.append(
            f"{not_sent(more, kept=True)} The complete answer is in {stored.path} (under "
            f"'answer'); or read on with {PAGE_CALL}."
        )
    if said:
        hint = reply.get("hint")
        reply["hint"] = " ".join([*([hint.rstrip(".") + "."] if hint else []), *said])


async def _present_answer(
    evaluation: VerifyCircuitEvaluation,
    snapshot: Callable[[], dict[str, Any]],
    state: SessionState,
    stamps: tuple[SourceStamp, ...] = (),
) -> types.CallToolResult:
    """The reply for a complete answer: whole when it fits the reply target,
    else stored and cut by the presenter, with ``stamps``, the source files'
    stamps taken before it was computed, which its pages check."""
    if evaluation.is_error:
        result = format_response(evaluation.data)
        result.is_error = True
    else:
        result = await present_reply(
            evaluation.data,
            tool="verify_circuit",
            schema=_OUTPUT_SCHEMA,
            snapshot=snapshot,
            state=state,
            annotate=_say_how_to_read_the_rest,
            stamps=stamps,
            delivery="check",
        )
    if evaluation.inline_image is not None:
        result.content.append(image_content(evaluation.inline_image))
    return result


@registry.tool(
    name="verify_circuit",
    title="Check Circuit",
    description=VERIFY_DESCRIPTION,
    input_model=VerifyCircuitInput,
    # Not read-only: export writes a file on every path, by default in the
    # store's scratch (export_to:sidecar writes the .net beside the schematic).
    # The annotation states the worst case; the description carries the nuance.
    annotations=REPEATABLE_CHANGE_ANNOTATIONS,
    output_schema=_OUTPUT_SCHEMA,
)
async def handle_verify_circuit(
    args: VerifyCircuitInput, state: SessionState
) -> types.CallToolResult:
    """Check (and optionally render/compare) a circuit file without changing it."""
    # Taken before the check reads the files, so a change made while it runs
    # is seen by the answer's pages.
    stamps = await asyncio.to_thread(lambda: stamp_sources(_source_files(args, state)))
    evaluation = await evaluate_verify_circuit(args, state)
    # Read only when the answer is stored, after the check read the files.
    return await _present_answer(
        evaluation, functools.partial(_answer_snapshot, args, state), state, stamps
    )


def _checked_files(
    args: VerifyCircuitInput, state: SessionState
) -> tuple[Path | None, Path | str | None]:
    """The circuit a check of ``args`` reads and its compare reference (a
    path, or the reference's text), as the sandbox resolves them: ``None``
    for one it refuses, or no reference when none is compared. The one
    resolution that both the answer's snapshot and its stamps read; the
    check itself refuses what the sandbox refuses."""
    circuit = sandboxed(args.path, state)
    if args.compare is None:
        return circuit, None
    try:
        return circuit, resolve_reference(args.compare.reference, state)
    except (PathSecurityError, CircuitNotFoundError):
        return circuit, None


def _source_files(args: VerifyCircuitInput, state: SessionState) -> list[Path]:
    """The files a check of ``args`` reads that its pages check for a change:
    the circuit and a compare reference given as a path."""
    circuit, reference = _checked_files(args, state)
    return [file for file in (circuit, reference) if isinstance(file, Path)]


def _check_again(stored: StoredAnswer) -> str:
    """The call that gives the current answer for a page of ``stored``."""
    path = json.dumps(stored.snapshot.get("path"))
    return (
        f"verify_circuit(path={path}) with the arguments of the "
        "call that gave the cursor gives the current answer."
    )


def _admits(stored: StoredAnswer, state: SessionState) -> None:
    """Refuse a page of ``stored`` when the sandbox now refuses the circuit or
    the compare reference its check read: the circuit is the snapshot's
    ``path``, and a reference given as a path is stamped beside it
    (:func:`_source_files`)."""
    paths = [stored.snapshot.get("path"), *(stamp[0] for stamp in stored.stamps or ())]
    for path in dict.fromkeys(paths):
        if isinstance(path, str):
            safe_path(path, state)


register_page_reader(
    "verify_circuit",
    schema=_OUTPUT_SCHEMA,
    gone=_CHECK_AGAIN,
    again=_check_again,
    annotate=lambda stored: (_say_how_to_read_the_rest, None),
    admits=_admits,
)
