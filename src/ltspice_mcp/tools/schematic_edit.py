"""edit_schematic — transactional, revision-guarded ``.asc`` mutation (AUTHOR).

One input language: a typed op batch applied to a sheet that is either blank
(the whole-plan compile) or an existing file (deltas preserving untouched
content). The whole transaction — revision check, editor load, geometry
resolution, mutation, staged write, and the atomic rename onto the target — runs
inside the shared per-file edit guard, so a parallel session that committed
first turns a stale ``expected_sha256`` into a ``revision_conflict`` with nothing
written.

The op models and their in-place applier are reused verbatim from
``lib/schematic_ops.py``. One op, ``set_plot_panes``, writes the plot settings
file beside the sheet instead of the sheet: that file is read and replaced in
the same transaction, under a file lock of its own taken after the sheet's. It
is renamed into place before the sheet is, and its old bytes are put back if
the sheet's rename fails; a batch of nothing else leaves the sheet as it is.
Post-commit, an optional compare stage exports the committed sheet on a COPY
and compares it to a reference — a netlist, or an ``.asc`` exported the same
way — the way verify_circuit does; a mismatch or an export failure there is
reported but never un-commits the sheet.
"""

# The op models, the in-place applier and the sheet's nets are the
# shared schematic editor in lib/schematic_ops.py, imported rather than duplicated.
from __future__ import annotations

import asyncio
import codecs
import contextlib
import functools
import hashlib
import io
import os
import shutil
import stat
import tempfile
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, TypeVar, cast, get_args

from mcp import types
from pydantic import Field
from spicelib import AscEditor  # noqa: TID251 - the .asc editor type the edit handlers pass

from ltspice_mcp.errors import InvalidCursorError, NetlistError
from ltspice_mcp.lib import O_BINARY, fsync_dir, fsync_fd, replace_file
from ltspice_mcp.lib.asc_document import sheet_newline
from ltspice_mcp.lib.circuit_checks import plain, sheet_findings_of
from ltspice_mcp.lib.connectivity import build_on_wire_predicate
from ltspice_mcp.lib.cursor_codec import canonical_json
from ltspice_mcp.lib.deck_prep import export_netlist_text, stage_sheet
from ltspice_mcp.lib.encoding import (
    WHOLE_BYTE_CP1252,
    leading_byte_order_mark,
    note_reading,
)
from ltspice_mcp.lib.export_nets import exported_pin_nodes
from ltspice_mcp.lib.ltspice_bridge import BridgeError
from ltspice_mcp.lib.ltspice_window import (
    ChooseWindow,
    Comparison,
    Difference,
    Lacked,
    LackedWire,
    NothingDiffers,
    OpenSheet,
    OpenWindows,
    Saved,
    WindowUpdate,
    copies_by_process,
    lacked_since,
)
from ltspice_mcp.lib.nets import OpenNode
from ltspice_mcp.lib.pin_legend import (
    PageCursorError,
    build_pin_legend,
    decode_page_cursor,
    encode_page_cursor,
    find_label_only_pins,
    paginate_view,
)
from ltspice_mcp.lib.pointers import remedies
from ltspice_mcp.lib.reply_cuts import CUT, ITEMS, NEVER
from ltspice_mcp.lib.schematic_ops import (
    COORDINATE_DESCRIPTION,
    KEEPS_WIRING,
    OP_RESULT_FACTS,
    GridPoint,
    OpMove,
    OpSetPlotPanes,
    SchematicOp,
    SheetPlotSettings,
    attach_symbols,
    blank_sheet,
    collect_component_geometry,
    edit_guard,
    export_parts,
    files_written_beside,
    get_asc_editor,
    make_editor,
    placed_geometry,
    require_asc,
    run_op_batch,
    sheet_nets,
    symbols_of,
    wire_segments_of,
    wiring_profile,
)
from ltspice_mcp.lib.sheet_findings import RULES, Finding, not_compared
from ltspice_mcp.lib.sweep_utils import generate_id
from ltspice_mcp.lib.symbol_library import SymbolResolver
from ltspice_mcp.state import SessionState
from ltspice_mcp.tools._base import (
    ENVELOPE_ERROR_SCHEMA,
    LTSPICE_WINDOW_PROPERTIES,
    NOT_IN_WINDOW_SCHEMA,
    OUTCOME_SCHEMA,
    RULES_RUN_SCHEMA,
    VALIDATION_WARNINGS_SCHEMA,
    StrictModel,
    ToolInput,
    changed_wires_note,
    comparison_mismatch,
    difference_in_full,
    format_response,
    given_back_note,
    lines_of,
    not_in_window_note,
    open_window_call,
    outcome_of,
    page_schema,
    registry,
    resolve_reference,
    safe_path,
    said_once_applied,
    window_copy_notes,
)
from ltspice_mcp.tools.verify import (
    COMPARISON_SCHEMA,
    ReferenceNetlist,
    VerifyCompareSpec,
    compare_netlists,
    reference_as_given,
)

# The blank-sheet template — identical to what ``create_schematic`` writes.
_BLANK_TEMPLATE = blank_sheet()

_DEFAULT_VIEW_LIMIT = 100


# The op union for this surface.
#
# Discriminated on ``op``. Without the discriminator pydantic tries every branch
# and reports each one's complaint, so a single mistyped op produced 30-odd
# errors that the compact renderer cut off at "… and 23 more" — the caller
# learned neither which kinds exist nor what their own payload was missing. With
# it, an unknown op is one error naming every accepted kind, and a known op with
# a bad field reports against that kind alone.
#
# The members are the editor's own op list, so an op the editor applies is one
# the tool accepts, and the reverse.
ConsolidatedOp = Annotated[SchematicOp, Field(discriminator="op")]


# The views return_views can name, each resumable through its own field of
# EditViewCursors.
ViewName = Literal["touched", "pin_legend", "preexisting"]
_VIEWS: tuple[str, ...] = get_args(ViewName)


class EditViewCursors(StrictModel):
    """Resumption cursors for the paginated views, each a page's ``next_cursor``."""

    label_only_pins: str | None = Field(
        default=None, description="next_cursor from a previous wiring.label_only_pins page."
    )
    pin_legend: str | None = Field(
        default=None, description="next_cursor from a previous views.pin_legend page."
    )
    touched: str | None = Field(
        default=None, description="next_cursor from a previous views.touched page."
    )
    preexisting: str | None = Field(
        default=None,
        description="preexisting.cursor, or a views.preexisting page's next_cursor.",
    )


class EditSchematicInput(ToolInput):
    path: str = Field(min_length=1, description="Path to the .asc schematic (created if absent).")
    base: Literal["existing", "blank"] = Field(
        default="existing",
        description=(
            "'existing' (default) applies the ops as deltas onto the current "
            "file; 'blank' treats the sheet as empty first (a whole-circuit "
            "one-call build)."
        ),
    )
    expected_sha256: str | None = Field(
        default=None,
        description=(
            "Required to commit over an existing file: the SHA-256 you edited "
            "against ('sha256' from inspect or a reply). A mismatch is "
            "revision_conflict, writing nothing; dry runs only report it."
        ),
    )
    open_window: Literal["save", "discard"] | None = Field(
        default=None,
        description=(
            "With ops=[], once the user chooses: 'save' has LTspice save its unsaved copy "
            "of the sheet, 'discard' drops it. Guide section 'schematics'."
        ),
    )
    window_pid: int | None = Field(
        default=None,
        description=(
            "With open_window='save': the process of the LTspice window whose copy the "
            "user keeps, where several differ."
        ),
    )
    ops: list[ConsolidatedOp] = Field(
        description=(
            "Typed edit ops, each tagged by its 'op' field, applied in order "
            "and committed atomically: the first failure aborts the batch and "
            "nothing is written. " + COORDINATE_DESCRIPTION
        )
    )
    compare: VerifyCompareSpec | None = Field(
        default=None,
        description=(
            "Check the sheet against a reference as verify_circuit does (same "
            "modes, anchors and tolerance), on an exported copy. After a commit a "
            "mismatch is reported, not undone; a dry run checks the sheet it would write."
        ),
    )
    dry_run: bool = Field(
        default=False,
        description=(
            "Resolve, validate, and compute geometry without writing. Every op "
            "is attempted, so all problems surface at once."
        ),
    )
    return_views: list[ViewName] = Field(
        default_factory=lambda: ["touched"],
        description=(
            "Which pin/net table to return: 'touched' (default) covers the "
            "parts this batch rewired, 'pin_legend' the whole sheet. "
            "'preexisting' lists the findings and label-only pins counted "
            "under preexisting. To draw the sheet, call verify_circuit."
        ),
    )
    view_cursors: EditViewCursors | None = Field(
        default=None,
        description=(
            "Resume a paginated view by echoing back that page's next_cursor "
            "unmodified; it returns that view even if return_views omits it. "
            "Checked before any work runs, so a bad one cannot surface after "
            "the sheet is committed."
        ),
    )
    view_limit: int = Field(
        default=_DEFAULT_VIEW_LIMIT,
        description="Page size for every views page and for wiring.label_only_pins.",
    )


# ---------------------------------------------------------------------------
# Output schema
# ---------------------------------------------------------------------------

_PAGE_SCHEMA: dict[str, Any] = page_schema(
    primary_truncated={
        "type": "boolean",
        "description": (
            "Whether this collection has more rows. Equal to 'truncated' here; the "
            "two differ only on a page that carries a second collection."
        ),
    },
)

# One pin_legend / touched row: a placed part and each of its pins.
_LEGEND_PAGE_SCHEMA: dict[str, Any] = page_schema(
    items={
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"},
                "pins": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                            "dir": {"type": "string"},
                            "net": {"type": ["string", "null"]},
                            "net_export": {"type": "string"},
                            "open_node": {
                                "type": "string",
                                "description": (
                                    "The node LTspice writes for this pin, which has nothing "
                                    "on it: a name such as 0, or NC_nn where the exporter "
                                    "numbers it."
                                ),
                            },
                            "open_node_unknown": {
                                "type": "string",
                                "description": (
                                    "Why the node LTspice writes for this open pin is not known."
                                ),
                            },
                        },
                        "required": ["name", "x", "y", "net"],
                    },
                    CUT: NEVER,
                },
            },
            "required": ["ref", "pins"],
        },
        CUT: ITEMS,
    },
    primary_truncated=_PAGE_SCHEMA["properties"]["primary_truncated"],
)

_POINT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
    "required": ["x", "y"],
}
_SEGMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"from": _POINT_SCHEMA, "to": _POINT_SCHEMA},
    "required": ["from", "to"],
}

# One wiring.label_only_pins row, tagged with its kind where it shares a page
# with the validation pass's findings.
_LABEL_ONLY_ROW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "kind": {"const": "label_only_pin"},
        "ref": {"type": "string"},
        "pin": {"type": "string"},
        "net": {"type": ["string", "null"]},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
    },
    "required": ["kind", "ref", "pin", "net", "x", "y"],
}

_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "outcome": OUTCOME_SCHEMA,
        # Edit-specific: the write state of the target sheet, kept at the top
        # level (and mirrored into error.commit_state on failure envelopes).
        "commit_state": {"type": "string", "enum": ["committed", "not_committed"]},
        "path": {"type": "string"},
        "sha256": {"type": ["string", "null"]},
        "build_id": {"type": "string"},
        "base": {"type": "string"},
        "error": ENVELOPE_ERROR_SCHEMA,
        "stages": {
            "type": "array",
            "description": (
                "The commit-protocol stages that did not complete (revision_check, "
                "apply_ops, stage_asc, stage_plot_settings, rename, then the post-commit "
                "views, reference and response); absent when every stage did."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "stage": {"type": "string"},
                    "ok": {"type": "boolean"},
                    "error": {"type": ["string", "null"]},
                },
                "required": ["stage", "ok"],
            },
        },
        "netlist": {
            "type": ["string", "null"],
            "description": (
                "The edited sheet's exported netlist text. Present only when a "
                "reference comparison did not confirm equivalence: a mismatch, a "
                "compare error, or no verdict."
            ),
        },
        "verification": {
            "type": "object",
            "description": (
                "Reference-compare result: equivalent is the overall verdict, and "
                "the difference lists explain a false one. Present only when a reference "
                "was supplied. 'export_error' means the sheet could not be exported."
            ),
            "properties": {
                "reference": {"type": "string"},
                "equivalent": {"type": ["boolean", "null"]},
                "structurally_equivalent": {"type": ["boolean", "null"]},
                "directives_equivalent": {"type": ["boolean", "null"]},
                "export_error": {"type": ["string", "null"]},
                "compare_error": {"type": ["string", "null"]},
                "comparison": COMPARISON_SCHEMA,
            },
        },
        "wiring": {
            "type": "object",
            "description": (
                "Connectivity counts over components with resolvable geometry: of "
                "pins_total pins, pins_wired have a wire through them and "
                "pins_label_only carry a net-label but no wire. The counts are "
                "whole-sheet; label_only_pins pages the label-only pins this batch "
                "introduced or rewired, and preexisting.label_only_pins counts the "
                "rest, so the two sum to pins_label_only."
            ),
            "properties": {
                "wire_segments": {"type": "integer"},
                "pins_total": {"type": "integer"},
                "pins_wired": {"type": "integer"},
                "pins_label_only": {"type": "integer"},
                "label_only_pins": _PAGE_SCHEMA,
            },
            "required": ["pins_total", "pins_wired", "pins_label_only", "label_only_pins"],
        },
        "rules_run": RULES_RUN_SCHEMA,
        "preexisting": {
            "type": "object",
            "description": (
                "What the sheet already had that this batch left as it was: findings "
                "it neither made nor changed, and label-only pins of parts it did not "
                "rewire or name. Counted here, left out of 'warnings' and "
                "wiring.label_only_pins. count = findings + "
                "label_only_pins. Echo cursor as view_cursors.preexisting, or ask "
                "return_views ['preexisting'], to list them."
            ),
            "properties": {
                "count": {"type": "integer"},
                "findings": {
                    "type": "integer",
                    "description": "Sheet findings (floating pins, dangling labels, ...).",
                },
                "label_only_pins": {"type": "integer"},
                "cursor": {
                    "type": ["string", "null"],
                    "description": "Starts the views.preexisting page; absent when count is 0.",
                },
            },
            "required": ["count", "findings", "label_only_pins", "cursor"],
        },
        "views": {
            "type": "object",
            "properties": {
                "touched": _LEGEND_PAGE_SCHEMA,
                "pin_legend": _LEGEND_PAGE_SCHEMA,
                "preexisting": page_schema(
                    items={
                        "type": "array",
                        "items": {
                            "anyOf": [
                                VALIDATION_WARNINGS_SCHEMA["items"],
                                _LABEL_ONLY_ROW_SCHEMA,
                            ]
                        },
                        "description": (
                            "Sheet findings as the validation pass reports them, then "
                            "label-only pins with kind 'label_only_pin'."
                        ),
                    },
                    primary_truncated=_PAGE_SCHEMA["properties"]["primary_truncated"],
                ),
            },
        },
        "applied": {
            "type": "integer",
            "description": (
                "How many ops applied, in order: every op of a committed batch. An "
                "op with nothing to report has no results entry; this counts it."
            ),
        },
        "results": {
            "type": "array",
            "description": (
                "What each op found on the sheet, by op index; an op with nothing "
                "to report has no entry, and 'applied' counts it. wire_pins reports already_present "
                "(requested segments already on the sheet, not redrawn) and "
                "junctions (where the route joined existing wiring off its "
                "endpoints, or an endpoint ended on a wire's interior). Removals "
                "report how much they took, or already_removed_by when an earlier op of "
                "the batch took their target; remove_wire names each wire it cut a stretch "
                "out of in cut_wires; remove_component with cleanup_wires names "
                "each wire and label it took and each wire it kept, with why; remove_directive names each text it "
                "removed in removed_texts, with its kind and place, and replace_directive "
                "gives the text it changed, with what it was and what it is now; "
                "with find, was and now hold only the lines it touched, from line. "
                "set_component_value and "
                "set_component_attribute report each attribute they changed, with "
                "what it was and what it is now (no was or now where the attribute is absent). set_plot_panes "
                "reports the plot_settings file it writes and the replaced_panes it "
                "held before, which passed back as panes restore them."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "op": {"type": "string"},
                    "already_present": {"type": "array", "items": _SEGMENT_SCHEMA},
                    "junctions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                                "via": {"type": "string"},
                                "wire": _SEGMENT_SCHEMA,
                                "label": {"type": "string"},
                                "pin": {"type": "string"},
                            },
                            "required": ["x", "y", "via"],
                        },
                    },
                    "removed": {"type": "integer"},
                    "removed_texts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "kind": {"type": "string", "enum": ["directive", "comment"]},
                                "text": {"type": "string"},
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                            },
                            "required": ["kind", "text", "x", "y"],
                        },
                    },
                    "removed_wires": {
                        "type": "array",
                        "items": _SEGMENT_SCHEMA,
                        CUT: NEVER,
                        "description": "Each wire record remove_component's cleanup took.",
                    },
                    "cut_wires": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "wire": _SEGMENT_SCHEMA,
                                "left": {
                                    "type": "array",
                                    "items": _SEGMENT_SCHEMA,
                                    "description": (
                                        "What the sheet still draws of it; absent when "
                                        "nothing is left."
                                    ),
                                },
                            },
                            "required": ["wire"],
                        },
                        CUT: NEVER,
                        "description": (
                            "Each wire remove_wire cut the named stretch out of, one "
                            "between two pins of one part."
                        ),
                    },
                    "removed_labels": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string"},
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                            },
                            "required": ["text", "x", "y"],
                        },
                        CUT: NEVER,
                        "description": (
                            "Each label or ground flag the cleanup took: on the sheet "
                            "left it sat on no pin and no wire."
                        ),
                    },
                    "kept_wires": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "wire": _SEGMENT_SCHEMA,
                                "joins": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": (
                                        "One member of each piece of the net this wire "
                                        "holds together: its first pin in sheet order, "
                                        "else its first label."
                                    ),
                                },
                                "on_pin": {
                                    "type": "string",
                                    "description": "Another part's pin on the removed pin's point.",
                                },
                            },
                            "required": ["wire"],
                        },
                        CUT: NEVER,
                        "description": "Each wire the cleanup reached and kept, with why.",
                    },
                    "already_removed_by": {
                        "type": "integer",
                        "description": (
                            "The index of the earlier op of this batch that already took "
                            "what this removal names."
                        ),
                    },
                    "text": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string", "enum": ["directive", "comment"]},
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                            "line": {"type": "integer"},
                            "was": {"type": "string"},
                            "now": {"type": "string"},
                        },
                        "required": ["kind", "x", "y", "was", "now"],
                    },
                    "undo": {
                        "type": "object",
                        "description": (
                            "After a find edit: the replace_directive op that puts the words back."
                        ),
                        "properties": {
                            "op": {"type": "string", "const": "replace_directive"},
                            "x": {"type": "integer"},
                            "y": {"type": "integer"},
                            "find": {"type": "string"},
                            "instruction": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["op", "x", "y", "text"],
                    },
                    "undo_refused": {
                        "type": "string",
                        "description": (
                            "After a find edit whose old words a write would refuse: "
                            "why no undo is given. The old words are in the text's was."
                        ),
                    },
                    "changed": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "object",
                            "properties": {
                                "was": {"type": ["string", "null"]},
                                "now": {"type": ["string", "null"]},
                            },
                            "required": ["was", "now"],
                        },
                    },
                    "plot_settings": {"type": "string"},
                    "replaced_panes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "traces": {"type": "array", "items": {"type": "string"}},
                                "x_scale": {"type": "string"},
                                "y_scale": {"type": "string"},
                            },
                            "required": ["traces"],
                        },
                    },
                },
                "required": ["index", "op"],
            },
        },
        "open_in_ltspice": {
            "type": "array",
            "description": (
                "Present when an LTspice window had this sheet open: one entry "
                "per window, saying whether it now shows the committed sheet. "
                "A window that was not updated still shows the sheet as it was, "
                "and a save from it would overwrite this edit."
            ),
            "items": {
                "type": "object",
                "properties": {
                    **LTSPICE_WINDOW_PROPERTIES,
                    "shown": {"type": "boolean"},
                    "reopened": {
                        "type": "boolean",
                        "description": (
                            "The sheet was closed there and opened again from the "
                            "file: the window did not take the edit, or open_window "
                            "'discard' dropped its copy."
                        ),
                    },
                    "saved": {
                        "type": "boolean",
                        "description": "With open_window 'save': the file now holds this window's copy.",
                    },
                    "removed_from_file": {
                        "type": "array",
                        "items": {"type": "string"},
                        CUT: ITEMS,
                        "description": (
                            "With saved: what the file had until then and the window did "
                            "not show, as its .asc lines."
                        ),
                    },
                    "not_in_window": NOT_IN_WINDOW_SCHEMA,
                    "reason": {
                        "type": "string",
                        "description": (
                            "Why the window was not updated, or with reopened why it was "
                            "not handed the edit."
                        ),
                    },
                },
                "required": ["pid", "version", "shown"],
            },
        },
        "warnings": {"type": "array", "items": {"type": "string"}},
        "failures": {"type": "array", "items": {"type": "object"}},
        "observations": {"type": "array", "items": {"type": "string"}},
        "hint": {"type": "string"},
    },
    "required": ["outcome", "commit_state", "path", "build_id", "stages"],
}


# ---------------------------------------------------------------------------
# Commit protocol helpers (seams for crash-injection tests)
# ---------------------------------------------------------------------------


def _target_mode(target: Path) -> int:
    """The mode bits to stage with: the target's own when it pre-exists, else 0o644.

    Preserving an existing file's permissions keeps a committed edit from silently
    widening/narrowing access that a caller set on the sheet.
    """
    try:
        return stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return 0o644


def _stage_bytes(data: bytes, target: Path, build_id: str) -> Path:
    """Write ``data`` to a fsync'd temp sibling of ``target`` (pre-rename)."""
    tmp = target.with_name(f"{target.name}.staging-{build_id}")
    # Binary, or Windows turns every "\n" into "\r\n" and the bytes on disk stop
    # matching the sha the reply reports: every later expected_sha256 conflicts.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | O_BINARY, _target_mode(target))
    try:
        os.write(fd, data)
        fsync_fd(fd)
    finally:
        os.close(fd)
    return tmp


class _SheetEncoding(NamedTuple):
    """How an edited sheet's text is written back: its codec and line ending.

    spicelib renders a sheet with ``"\n"`` line ends (docs/spicelib_bugs.md,
    Bug 46), so a sheet that had another ending gets it back here, and every
    line an edit did not change keeps its bytes.
    """

    codec: str
    newline: str = "\n"

    def encode(self, text: str) -> bytes:
        if self.newline != "\n":
            text = text.replace("\n", self.newline)
        try:
            return text.encode(self.codec)
        except UnicodeEncodeError as exc:
            shown = "Windows-1252" if self.codec == WHOLE_BYTE_CP1252 else self.codec
            raise NetlistError(
                f"The sheet is written in {shown}, which has no {exc.object[exc.start]!r} "
                "(an edit keeps a sheet's encoding, so every other line keeps its "
                "bytes). Use characters it has, or save the sheet as UTF-16 LE "
                "in LTspice first.",
                show_hint=False,
            ) from exc


def _stage_asc(text: str, target: Path, build_id: str, encoding: _SheetEncoding) -> Path:
    """Write ``text`` to a fsync'd temp sibling of ``target`` (pre-rename)."""
    return _stage_bytes(encoding.encode(text), target, build_id)


def _commit_rename(tmp: Path, target: Path) -> None:
    """Atomically move the staged file onto the target — the LAST commit step."""
    replace_file(tmp, target)
    with contextlib.suppress(OSError):
        fsync_dir(target.parent)


class _CommitOutcome(NamedTuple):
    """Result of the offloaded commit-write function: the stage that failed, if any."""

    failed_stage: str | None = None
    error: str | None = None


def _write_beside(path: Path, data: bytes | None, build_id: str) -> None:
    """Replace ``path`` with ``data`` the way the sheet is replaced; None removes it."""
    if data is None:
        path.unlink(missing_ok=True)
        return
    tmp = _stage_bytes(data, path, build_id)
    try:
        replace_file(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    with contextlib.suppress(OSError):
        fsync_dir(path.parent)


def _commit_asc(
    text: str | None,
    target: Path,
    build_id: str,
    encoding: _SheetEncoding,
    plot: SheetPlotSettings | None = None,
) -> _CommitOutcome:
    """The whole commit write path (stage + fsync + atomic rename + dir fsync).

    Run as one blocking unit off the event loop and under ``asyncio.shield`` so a
    transport cancel can't abandon a half-commit. On a failure it removes the
    orphaned staging temp itself (the target is left untouched either way).

    A batch that set plot panes replaces the plot settings file between the
    sheet's staging and its rename, so the rename is still the last step; a
    rename that fails puts the file's old bytes back. ``text`` is None when
    the batch leaves the sheet as it is, and only the plot settings file is
    written.
    """
    tmp = None
    if text is not None:
        try:
            tmp = _stage_asc(text, target, build_id, encoding)
        except Exception as exc:  # broad by design — pre-rename failure; target untouched
            return _CommitOutcome("stage_asc", str(exc))
    replacing = plot if plot is not None and plot.changed else None
    if replacing is not None:
        try:
            _write_beside(replacing.path, replacing.contents(), build_id)
        except Exception as exc:  # broad by design — the .plt and the target are unchanged
            if tmp is not None:
                with contextlib.suppress(OSError):
                    tmp.unlink()
            return _CommitOutcome("stage_plot_settings", f"{replacing.path.name}: {exc}")
    if tmp is None:
        return _CommitOutcome()
    try:
        _commit_rename(tmp, target)
    except Exception as exc:  # broad by design — pre-commit rename failure; target untouched
        with contextlib.suppress(OSError):
            tmp.unlink()
        error = str(exc)
        if replacing is not None:
            try:
                _write_beside(replacing.path, replacing.original, build_id)
            except Exception as restore:  # broad by design — reported, not raised
                error += (
                    f"; {replacing.path.name} keeps the new panes, putting it back "
                    f"failed: {restore}"
                )
        return _CommitOutcome("rename", error)
    return _CommitOutcome()


async def _export_asc_to_netlist(asc_copy: Path, state: SessionState) -> str:
    """Export a committed-sheet COPY to a netlist and return its text (seam).

    Uses ``export_netlist_text``, which takes no lock (the copy is in the
    build's own folder, so there is no reentrancy with the guard-held target
    lock) and keeps no snapshot: the copy and its export are removed with the
    build's export directory. Isolated as its own function so tests can substitute a
    netlist without a real LTspice binary.
    """
    return await export_netlist_text(asc_copy, state)


# ---------------------------------------------------------------------------
# Geometry / view builders
# ---------------------------------------------------------------------------


def _pin_tables(editor, *, include_legend: bool) -> tuple[list[dict], list[dict]]:
    """The pin legend (only when ``include_legend``) and the label-only pins of a placed editor.

    Both name a pin's net with one answer: the text of every label on the net
    LTspice makes of the sheet (``sheet_nets``, ``NamedNets.texts``), wherever
    on the net it sits, each spelling of a name among them. Names that differ
    only in case are one node (the ``node-name-case`` recording) and an export
    keeps each label's own spelling (``label_case_separate_wires``), so no one
    spelling is the net's. A label-only pin is named so too, not by the labels
    on its own point. The nets are worked out once, and only when a pin is to
    be named. The plain results go to the pure ``lib/pin_legend`` builders.
    """
    geometry = collect_component_geometry(editor)
    segments = [((x1, y1), (x2, y2)) for x1, y1, x2, y2 in wire_segments_of(editor)]
    labelled = {(int(lbl.coord.X), int(lbl.coord.Y)) for lbl in editor.labels}

    @functools.cache
    def pins() -> dict[tuple[str, int], tuple[str | None, OpenNode | None]]:
        nets = sheet_nets(editor, geometry=geometry)
        return {
            (pin.reference, pin.order): (
                "/".join(sorted(nets.texts(nets.of_pin(pin)))) or None,
                nets.nets.open_node(pin),
            )
            for pin in nets.pins
        }

    def net_name_of(reference: str, index: int) -> str | None:
        return pins()[reference, index][0]

    def open_node_of(reference: str, index: int) -> OpenNode | None:
        return pins()[reference, index][1]

    label_only = find_label_only_pins(
        geometry,
        is_wired=build_on_wire_predicate(segments),
        is_labeled=labelled.__contains__,
        net_name_of=net_name_of,
    )
    if not include_legend:
        return [], label_only
    return build_pin_legend(geometry, net_name_of, open_node_of), label_only


async def _name_nets_as_exported(legend: list[dict], editor: AscEditor, netlist: str) -> None:
    """Give each legend pin on a net no label names the node ``netlist``, the
    committed sheet's export, puts it on (``net_export``: ``N001``, ``NC_01``).

    The numbering is the exporter's own, so it comes from an export, never a
    guess. Where the pin has nothing on it, the node agrees with the legend's
    ``open_node`` (``Nets.open_node``), which says the same without an export.
    Only the parts with such a pin are looked up, on the loop as the editor
    must be; the export is read in a thread.
    """
    unnamed = [row["ref"] for row in legend if any(pin["net"] is None for pin in row["pins"])]
    if not unnamed:
        return
    geometry = [
        {"ref": ref, "pins": placed["pins"]}
        for ref in unnamed
        if (placed := placed_geometry(editor, ref)) is not None
    ]
    nodes = await asyncio.to_thread(exported_pin_nodes, netlist, export_parts(editor, geometry))
    for row in legend:
        for pin in row["pins"]:
            if pin["net"] is None and (node := nodes.get((row["ref"], pin["name"]))):
                pin["net_export"] = node


# The ``kind`` a label-only pin carries in the preexisting view, beside the
# validation pass's own finding kinds.
_LABEL_ONLY_KIND = "label_only_pin"


def _findings_before_and_after(
    before: str | None, after: str, target: Path, resolver: SymbolResolver
) -> tuple[list[Finding], list[Finding], list[str]]:
    """The findings of a sheet's text before a batch and after it, and what
    the drawing rules compared nothing with that the batch placed or moved
    (``sheet_findings.not_compared``).

    Both are the editor's own rendering, the one before taken ahead of the ops.
    spicelib does not write a sheet back as it read it, so the file itself
    would differ from the rendering in ways no op made. ``before`` is ``None``
    for a sheet that starts from nothing. One resolver serves both, so each
    symbol is read once.
    """
    read = sheet_findings_of(after, target, resolver)
    if before is None:
        return [], read.findings, read.not_compared
    earlier = read if before == after else sheet_findings_of(before, target, resolver)
    return earlier.findings, read.findings, not_compared(read.view, before=earlier.view)


def finding_row(finding: Finding) -> dict[str, Any]:
    """A finding as the ``preexisting`` view lists it: a kind, a place, a sentence.

    A wire's two ends are ``from`` and ``to``; anything else is at its first
    point, with all of them under ``points`` when it has more. ``ref`` is the
    first part and ``refs`` all of them when there are several. The rule's own
    facts (a pin, a label, a count) ride beside them.
    """
    row: dict[str, Any] = {"kind": finding.rule}
    points = [{"x": x, "y": y} for x, y in finding.points]
    if finding.refs:
        row["ref"] = finding.refs[0]
    if len(finding.refs) > 1:
        row["refs"] = list(finding.refs)
    if RULES[finding.rule].scope == "wire":
        row["from"], row["to"] = points
    elif points:
        row["x"], row["y"] = finding.points[0]
        if len(points) > 1:
            row["points"] = points
    row.update(plain(finding.facts))
    row["message"] = finding.detail
    return row


_Item = TypeVar("_Item")


def _split(
    after: Sequence[_Item],
    before: Sequence[_Item],
    key: Callable[[_Item], Hashable],
    named: Callable[[_Item], bool] = lambda _item: False,
) -> tuple[list[_Item], list[_Item]]:
    """``(reported, preexisting)``: the items of ``after`` this batch accounts for, and the rest.

    An item is reported when ``before`` had none of its ``key`` left to match,
    or when ``named`` says the batch named it. Keys are counted, not merely
    matched, so a second copy of an item that was there once is new.
    """
    remaining = Counter(map(key, before))
    reported: list[_Item] = []
    preexisting: list[_Item] = []
    for item in after:
        found = key(item)
        was_there = remaining[found] > 0
        if was_there:
            remaining[found] -= 1
        (preexisting if was_there and not named(item) else reported).append(item)
    return reported, preexisting


def _names_ref(row: Mapping[str, Any], refs: set[str]) -> bool:
    """Whether a row's ``ref`` is one of ``refs`` (casefolded references)."""
    ref = row.get("ref")
    return isinstance(ref, str) and ref.casefold() in refs


def _row_coords(row: dict[str, Any]) -> list[tuple[int, int]]:
    """The coordinates a row names: its anchor, or a wire's two ends."""
    coords = []
    if isinstance(row.get("x"), int) and isinstance(row.get("y"), int):
        coords.append((row["x"], row["y"]))
    for end in ("from", "to"):
        point = row.get(end)
        if isinstance(point, dict):
            coords.append((point["x"], point["y"]))
    return coords


@dataclass(frozen=True)
class EditSchematicViews:
    """Complete pin/net views tied to the bytes produced by one transaction.

    ``label_only_pins`` holds the label-only pins this batch introduced or
    named; ``preexisting`` holds the sheet findings and label-only pins it left
    out (see ``_split``), each row tagged with its ``kind``.

    Drawing the sheet is not among them: ``verify_circuit`` owns rendering, and
    its policy is the more capable one (a pixel cap, inline delivery, and
    render-only mode), so an edit that also wants a picture is one call away
    from it.
    """

    sha256: str
    wiring_profile: dict[str, int]
    pin_legend: tuple[dict[str, Any], ...]
    label_only_pins: tuple[dict[str, Any], ...]
    preexisting: tuple[dict[str, Any], ...]


def _build_edit_views(
    profile: dict[str, int],
    legend: list[dict],
    label_only: list[dict],
    preexisting: list[dict],
    sheet_sha256: str,
) -> EditSchematicViews:
    """Package the transaction's own views.

    ``sheet_sha256`` is the digest of the same bytes the commit protocol writes;
    the caller already has it, so the sheet is encoded and hashed once per edit.
    """
    return EditSchematicViews(
        sha256=sheet_sha256,
        wiring_profile=profile,
        pin_legend=tuple(legend),
        label_only_pins=tuple(label_only),
        preexisting=tuple(preexisting),
    )


def _preexisting_block(findings: int, label_only_pins: int) -> dict[str, Any]:
    """The count of what was left out, by collection, and where listing it starts."""
    count = findings + label_only_pins
    return {
        "count": count,
        "findings": findings,
        "label_only_pins": label_only_pins,
        "cursor": encode_page_cursor("preexisting", 0) if count else None,
    }


def _dry_run_hint(has_ops: bool, exists: bool) -> str:
    """The route from a dry run or an op-less read to the commit that follows.

    A sheet that exists needs its digest, which the reply carries as ``sha256``;
    a create needs no token.
    """
    lead = "Dry run — resubmit without dry_run to commit" if has_ops else "Read only"
    if not exists:
        return f"{lead}."
    return f"{lead}; quote this reply's sha256 as expected_sha256 to commit."


def _preexisting_hint(block: dict[str, Any], *, listed: bool) -> str | None:
    """One sentence on what was left out, or None when nothing was.

    ``listed`` is whether this reply already carries the preexisting view.
    """
    if not block["count"]:
        return None
    where = (
        "listed in views.preexisting"
        if listed
        else "counted in preexisting, not listed; add 'preexisting' to return_views, "
        "or echo preexisting.cursor as view_cursors.preexisting, to list them"
    )
    return (
        f"{block['findings']} sheet finding(s) and {block['label_only_pins']} label-only "
        f"pin(s) predate this batch, which left them as they were, so they are {where}."
    )


def touched_refs(ops: Sequence[ConsolidatedOp]) -> set[str]:
    """Component references this op batch named, casefolded.

    Reads the ops' own addressing rather than diffing the sheet: an op names
    the component it acts on (``move`` the ones it lists), and a pin endpoint
    (``M1.D``) names one too. A ``net:NAME`` endpoint and the coordinate forms
    name no component and contribute nothing.
    """
    refs: set[str] = set()

    def add_pin(pin: object) -> None:
        if isinstance(pin, str) and not pin.lower().startswith("net:") and "." in pin:
            refs.add(pin.split(".", 1)[0].casefold())

    for op in ops:
        reference = getattr(op, "reference", None)
        if isinstance(reference, str) and reference:
            refs.add(reference.casefold())
        refs.update(ref.casefold() for ref in getattr(op, "references", None) or ())
        add_pin(getattr(op, "from_pin", None))
        add_pin(getattr(op, "to_pin", None))
        add_pin(getattr(op, "pin", None))
    return refs


def rewiring_ops(ops: Sequence[ConsolidatedOp]) -> list[ConsolidatedOp]:
    """The ops that may rewire what they name: all but ``KEEPS_WIRING``'s, after
    which every pin is where it was and joined as it was."""
    return [op for op in ops if op.op not in KEEPS_WIRING]


def rewired_refs(ops: Sequence[ConsolidatedOp]) -> set[str]:
    """The references of ``touched_refs`` that a rewiring op names: a part whose
    value or attributes alone changed is joined as it was."""
    return touched_refs(rewiring_ops(ops))


def touched_coords(ops: list[ConsolidatedOp]) -> set[tuple[int, int]]:
    """Sheet coordinates this op batch named.

    An op's own ``x``/``y`` (a label, a directive anchor, a component origin,
    a wire's incident point), both ends of an exact wire segment, every
    routing waypoint and ``{x, y}`` endpoint, and the labels and wire ends a
    ``move`` names, where they were and where they went. A pin endpoint names
    a component, not a coordinate; see ``touched_refs``.
    """
    coords: set[tuple[int, int]] = set()
    for op in ops:
        for xname, yname in (("x", "y"), ("x1", "y1"), ("x2", "y2")):
            x, y = getattr(op, xname, None), getattr(op, yname, None)
            if isinstance(x, int) and isinstance(y, int):
                coords.add((x, y))
        points = [*(getattr(op, "waypoints", None) or ())]
        points += [getattr(op, "from_pin", None), getattr(op, "to_pin", None)]
        coords.update((point.x, point.y) for point in points if isinstance(point, GridPoint))
        if isinstance(op, OpMove):
            moved = [(label.x, label.y) for label in op.labels]
            moved += [end for w in op.wires for end in ((w.x1, w.y1), (w.x2, w.y2))]
            coords.update(moved)
            coords.update((x + op.dx, y + op.dy) for x, y in moved)
    return coords


def _requested_views(args: EditSchematicInput) -> list[str]:
    """The views to return: those in return_views, then any whose cursor was echoed.

    Echoing a page's cursor is itself the request for that page, so it never
    needs a second spelling in return_views to take effect.
    """
    cursors = args.view_cursors or EditViewCursors()
    echoed = [view for view in _VIEWS if getattr(cursors, view)]
    return list(dict.fromkeys([*args.return_views, *echoed]))


def _present_edit_views(
    args: EditSchematicInput,
    neutral: EditSchematicViews,
    *,
    complete: bool = False,
) -> tuple[dict, dict]:
    """Apply MCP paging, or build the same page shapes without omissions."""
    cursors = args.view_cursors or EditViewCursors()

    def page(rows: Sequence[dict[str, Any]], kind: str) -> dict[str, Any]:
        if complete:
            return paginate_view(rows, kind, limit=max(len(rows), 1))
        return paginate_view(rows, kind, cursor=getattr(cursors, kind), limit=args.view_limit)

    views: dict[str, Any] = {}
    for view in _requested_views(args):
        rows = neutral.preexisting if view == "preexisting" else neutral.pin_legend
        if view == "touched":
            wanted = rewired_refs(args.ops)
            rows = [row for row in rows if _names_ref(row, wanted)]
        views[view] = page(rows, view)
    return page(neutral.label_only_pins, "label_only_pins"), views


def _paged_edit_views(
    args: EditSchematicInput,
    profile: dict[str, int],
    neutral: EditSchematicViews,
    *,
    present_mcp_views: bool,
) -> tuple[dict | None, dict | None]:
    """The wiring block and view pages an MCP response carries, or both absent."""
    if not present_mcp_views:
        return None, None
    label_only_page, views = _present_edit_views(args, neutral)
    return _wiring_dict(profile, label_only_page), views


# ---------------------------------------------------------------------------
# Reference stage (post-commit)
# ---------------------------------------------------------------------------


async def _exported_reference(
    ref: Path, export_root: Path, state: SessionState
) -> ReferenceNetlist:
    """An ``.asc`` reference exported the way the committed sheet is: a copy
    staged with what its own folder holds (``stage_sheet``), through
    ``_export_asc_to_netlist``. No lock is taken: the reference may be the
    sheet whose lock this edit holds."""
    ref_copy, note = await asyncio.to_thread(stage_sheet, ref, export_root / "reference")
    observations = (note,) if note else ()
    try:
        return ReferenceNetlist(
            await _export_asc_to_netlist(ref_copy, state),
            base_dir=ref.parent,
            observations=observations,
        )
    except Exception as exc:  # broad by design — export failure is a reported fact
        return ReferenceNetlist(
            None,
            f"the reference {ref.name} could not be exported to a netlist: {exc}",
            observations=observations,
        )


async def _run_reference_stage(
    committed_text: str,
    encoding: _SheetEncoding,
    ref: str | Path,
    spec: VerifyCompareSpec,
    build_id: str,
    state: SessionState,
    target: Path,
) -> dict:
    """Export a copy of the sheet ``committed_text`` holds (committed, or on a
    dry run the one the batch would write) and compare it to ``ref`` (a path or
    netlist text).

    Runs entirely on a COPY under the build's own export directory, so the
    export takes no lock (no reentrancy with the guard-held target lock). Each
    copy is staged with the symbols and model files of its
    original's folder, so it exports as the file would where it stands. The
    reference path is already resolved — the handler validates it in
    pre-flight, so no path rejection can land here, after the commit. An
    export failure is captured into the returned dict; anything else escapes to
    the handler, which reports it on a committed envelope after a commit and
    as the call's error on a dry run. Either way the target is as the commit,
    or the dry run, left it.
    """
    verification: dict[str, Any] = {"reference": _reference_label(ref)}
    export_root = state.store.edit_export(build_id)
    # Filled in place: the early returns below carry what is in it by then.
    notes: list[str] = []
    verification["_warnings"] = notes
    try:
        copy_asc, note = await asyncio.to_thread(
            lambda: stage_sheet(target, export_root / "sheet", encoding.encode(committed_text))
        )
        notes.extend([note] if note else [])
        try:
            netlist_text = await _export_asc_to_netlist(copy_asc, state)
        except Exception as exc:  # broad by design — export failure is a reported fact
            verification["export_error"] = str(exc)
            verification["equivalent"] = None
            return verification
        verification["_netlist"] = netlist_text
        ref_netlist = reference_as_given(ref)
        if ref_netlist is None:
            assert isinstance(ref, Path)  # only an .asc path needs exporting
            ref_netlist = await _exported_reference(ref, export_root, state)
            notes.extend(ref_netlist.observations)
        if ref_netlist.source is None:
            verification["compare_error"] = ref_netlist.error
            verification["equivalent"] = None
            return verification
        ref_source = ref if isinstance(ref, Path) else target
        payload, findings, failure, cmp_warnings = await asyncio.to_thread(
            compare_netlists,
            spec,
            ref_netlist.source,
            netlist_text,
            ref_source,
            target,
            state,
            ref_base_dir=ref_netlist.base_dir,
        )
        notes.extend(cmp_warnings)
        notes.extend(
            f"{f.get('rule_id')}: {(f.get('evidence') or {}).get('detail') or f.get('subject')}"
            for f in findings
        )
        if failure is not None:
            remedy = failure.get("remedy")
            verification["compare_error"] = (
                f"{failure['error']}. {remedy}" if remedy else failure["error"]
            )
            verification["equivalent"] = None
            return verification
        assert payload is not None  # a compare without a failure carries its payload
        verification["equivalent"] = payload.get("equivalent")
        # The partial verdicts only the equivalence mode gives.
        for partial in ("structurally_equivalent", "directives_equivalent"):
            if partial in payload:
                verification[partial] = payload[partial]
        verification["comparison"] = payload
        return verification
    finally:
        await asyncio.to_thread(shutil.rmtree, export_root, ignore_errors=True)


def _reference_label(ref: str | Path) -> str:
    """How the verification block names the reference: its path, or that it
    was netlist text."""
    return str(ref) if isinstance(ref, Path) else "inline netlist"


async def _reference_verdict(
    sheet_text: str,
    encoding: _SheetEncoding,
    ref: str | Path,
    spec: VerifyCompareSpec,
    build_id: str,
    state: SessionState,
    target: Path,
    *,
    legend: list[dict],
    editor: AscEditor,
    warnings: list[str],
) -> tuple[dict[str, Any], str | None]:
    """The reference check of the sheet ``sheet_text`` holds, as a commit and a
    dry run both report it: the verification block, and the exported netlist
    when the check did not confirm equivalence (a confirmed match only
    restates the reference the caller supplied). The export names the
    legend's unlabelled nets, and its notes join ``warnings``."""
    verification = await _run_reference_stage(
        sheet_text, encoding, ref, spec, build_id, state, target
    )
    exported = verification.pop("_netlist", None)
    warnings.extend(verification.pop("_warnings", []))
    if exported:
        await _name_nets_as_exported(legend, editor, exported)
    return verification, exported if comparison_mismatch(verification) else None


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


def _build_editor(target: Path, use_template: bool, state: SessionState) -> AscEditor:
    """Return the editor to mutate: a fresh blank-template one, or the cached target."""
    if not use_template:
        return get_asc_editor(target, state)
    # Construct an AscEditor from a throwaway blank template; it parses on init,
    # so the temp file can go away immediately and all mutation is in-memory.
    tmp_dir = Path(tempfile.mkdtemp(prefix="ltspice-blank-"))
    try:
        tmp_asc = tmp_dir / "blank.asc"
        tmp_asc.write_text(_BLANK_TEMPLATE, encoding="utf-8")
        # The template is .asc, so make_editor always yields an AscEditor here.
        editor = cast(AscEditor, make_editor(tmp_asc))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    # The editor stands for the target from here on. Its path is where a symbol
    # saved beside the sheet is looked up, by spicelib and by the pin geometry,
    # and nothing re-reads the sheet through it.
    editor.asc_file_path = target
    return attach_symbols(editor, state.symbols.for_sheet(target))


def _apply_ops(
    editor, ops, target: Path, dry_run: bool, plot: SheetPlotSettings
) -> tuple[list[dict], list[dict], str | None]:
    """Apply every op in order. Returns (results, failures, abort_reason).

    Delegates the loop to the shared ``run_op_batch`` runner (abort-on-first-
    failure unless ``dry_run``), then splits its unified entries into this
    surface's separate success/failure lists. ``plot`` takes the batch's plot
    panes, for the commit to write beside the sheet.
    """
    entries, abort_reason = run_op_batch(editor, ops, target, stop_on_error=not dry_run, plot=plot)
    results = [e for e in entries if e["ok"]]
    failures = [
        {"index": e["index"], "op": e["op"], "error": e["error"]} for e in entries if not e["ok"]
    ]
    return results, failures, abort_reason


def _op_results(results: list[dict]) -> list[dict]:
    """What each op found on the sheet: its result's ``OP_RESULT_FACTS`` keys.

    The rest of a runner entry restates the op or rides on the views. An op
    with no fact to report has no entry, so a large build
    pays for what its ops found, not a line per op.
    """
    relayed: list[dict] = []
    for entry in results:
        facts = {key: entry[key] for key in OP_RESULT_FACTS.get(entry["op"], ()) if key in entry}
        if facts:
            relayed.append({"index": entry["index"], "op": entry["op"], **facts})
    return relayed


def _mirror_commit_state(commit_state: str) -> Literal["not_started", "committed", "unknown"]:
    """Project the top-level commit_state onto the error envelope's enum.

    The top-level field uses ``committed``/``not_committed``; the shared error
    envelope uses ``not_started``/``committed``/``unknown``. A not-yet-written
    sheet mirrors to ``not_started``.
    """
    return "committed" if commit_state == "committed" else "not_started"


def _envelope(
    *,
    delivered: bool,
    commit_state: str,
    target: Path,
    build_id: str,
    base: str,
    stages: list[dict],
    partial: bool = False,
    sha256: str | None = None,
    error: dict | None = None,
    wiring: dict | None = None,
    views: dict | None = None,
    preexisting: dict | None = None,
    rules_run: dict[str, int] | None = None,
    verification: dict | None = None,
    netlist: str | None = None,
    results: list[dict] | None = None,
    applied: int | None = None,
    warnings: list[str] | None = None,
    failures: list[dict] | None = None,
    observations: list[str] | None = None,
    open_in_ltspice: list[dict[str, object]] | None = None,
    hint: str | None = None,
) -> dict[str, Any]:
    """Build one response payload; the shared rule decides its outcome.

    Every exit from this tool comes through here, so no call site names an
    outcome. A call site states what happened — whether anything usable came
    back (``delivered``) and whether the call fell short of what was asked for
    (``partial``) — and the one rule in ``_base`` turns that into the verdict.
    A failure lives in ``failures`` or in ``error`` depending on the path;
    either one is the same signal here.
    """
    data: dict[str, Any] = {
        "outcome": outcome_of(failures or error, partial=partial, delivered=delivered),
        "commit_state": commit_state,
        "path": str(target),
        "build_id": build_id,
        "base": base,
        "stages": stages,
        "sha256": sha256,
        "results": results or [],
        "warnings": warnings or [],
        "failures": failures or [],
        "observations": observations or [],
    }
    if applied is not None:
        data["applied"] = applied
    if error is not None:
        # Mirror the top-level commit_state into the error object so a failure
        # envelope is self-describing without cross-referencing the top level.
        error.setdefault("commit_state", _mirror_commit_state(commit_state))
        data["error"] = error
    if wiring is not None:
        data["wiring"] = wiring
    if preexisting is not None:
        data["preexisting"] = preexisting
    if rules_run is not None:
        data["rules_run"] = rules_run
    if views:
        data["views"] = views
    if verification is not None:
        data["verification"] = verification
    if netlist is not None:
        data["netlist"] = netlist
    if open_in_ltspice:
        data["open_in_ltspice"] = open_in_ltspice
    if hint is not None:
        data["hint"] = hint
    return data


def _compared(
    windows: OpenWindows, sheets: Sequence[OpenSheet], on_disk: bytes, symbols: SymbolResolver
) -> list[tuple[OpenSheet, Comparison]]:
    """Each window's copy against the file. Reads symbols: call off the loop."""
    return [(each, windows.compare(on_disk, each.text, symbols, each.earlier)) for each in sheets]


def _window_differs(differing: Sequence[tuple[OpenSheet, Difference]]) -> str:
    """Which LTspice windows hold a different sheet from the file, and how."""
    if len(differing) > 1:
        return (
            f"{len(differing)} LTspice windows have this sheet open and each holds a "
            f"different one from the file ({copies_by_process(differing)})."
        )
    ((sheet, difference),) = differing
    return (
        f"LTspice {sheet.version} (process {sheet.pid}) has this sheet open and holds "
        f"a different one from the file ({difference.summary()}): either it has changes "
        "nobody saved, or the file changed after it was opened."
    )


# ``_window_differs`` names a difference by a few first lines a side; these
# name the call that reads every entry of it, for one window and for several.
_DIFFERENCE_IN_ONE = difference_in_full()
_DIFFERENCE_IN_EACH = difference_in_full(window="a window's process")

#: Where a refusal's reader finds the sheet's sha256 for ``open_window_call``:
#: the call they sent quoted the file's, or it would have been refused before
#: any window was asked.
_SENT_SHA256 = "the expected_sha256 this call sent"
#: The same for the reply to a commit: its own sha256 is the file's, which a
#: window left showing the sheet as it was differs from.
_REPLY_SHA256 = "this reply's sha256"
_SAVE, _DISCARD = "save", "discard"
_WINDOW_REMEDY = (
    "Ask the user whether to keep the changes in their LTspice window; "
    f"{_DIFFERENCE_IN_ONE} Then call "
    f"{open_window_call('this path', _SENT_SHA256, None)}, "
    "'save' to keep them or 'discard' to drop them, read the sheet again, and resubmit."
)
_WINDOWS_REMEDY = (
    f"Ask the user which window's copy to keep; {_DIFFERENCE_IN_EACH} Then call "
    + open_window_call("this path", _SENT_SHA256, _SAVE, window_pid="that window's process")
    + " to keep that copy, or "
    + open_window_call("this path", _SENT_SHA256, _DISCARD)
    + " to drop every copy, read the sheet again, and resubmit."
)


#: Said on a dry run that finds a window's copy differing. Its reply carries
#: the file's sha256, which the call quotes.
_DRY_RUN_WINDOW_CALL = (
    "Ask the user whether to keep the changes in their LTspice window; then "
    f"{open_window_call('this path', _REPLY_SHA256, None)} "
    "saves or drops the window's copy."
)
_DRY_RUN_WINDOWS_CALL = (
    "Ask the user which window's copy to keep; then "
    + open_window_call("this path", _REPLY_SHA256, _SAVE, window_pid="that window's process")
    + " keeps that copy, or "
    + open_window_call("this path", _REPLY_SHA256, _DISCARD)
    + " drops every copy."
)


_WINDOW_ARGUMENTS = frozenset({"path", "expected_sha256", "open_window", "window_pid", "ops"})


def _set_besides_open_window(args: EditSchematicInput) -> list[str]:
    """The arguments given a value other than their default beside open_window."""
    return sorted(
        name
        for name in args.model_fields_set - _WINDOW_ARGUMENTS
        if getattr(args, name)
        != EditSchematicInput.model_fields[name].get_default(call_default_factory=True)
    )


def _settled_reply(
    target: Path,
    build_id: str,
    stages: list[dict],
    current: str,
    *,
    open_window: Literal["save", "discard"],
    settled: Saved | Sequence[tuple[OpenSheet, WindowUpdate]] | NothingDiffers,
) -> EditSchematicEvaluation:
    """The reply to open_window once LTspice saved the sheet from a window or
    dropped each window's different copy, or once no window held one."""
    sha256 = current
    if isinstance(settled, Saved):
        others = [_window_row(*other) for other in settled.others]
        hint = " ".join(
            [
                f"LTspice saved {target.name}: the file now holds the sheet as the window "
                "had it. Read it again before editing it.",
                *(
                    ["removed_from_file lists what the window did not show and the save removed."]
                    if settled.removed
                    else []
                ),
                *_window_notes(others),
                *_lacks_notes(settled.others),
            ]
        )
        sha256 = hashlib.sha256(settled.data).hexdigest()
        update = WindowUpdate(saved=True, removed=settled.removed)
        rows = [_window_row(settled.window, update), *others]
    elif isinstance(settled, NothingDiffers) or not settled:
        done = "saved" if open_window == "save" else "dropped"
        lacking = [
            (sheet, WindowUpdate(lacks=lacked))
            for sheet, lacked in (settled.lacking if isinstance(settled, NothingDiffers) else ())
        ]
        hint = " ".join(
            [
                f"No LTspice window holds a sheet different from the file, so nothing was {done}.",
                *_lacks_notes(lacking),
            ]
        )
        rows = [_window_row(*each) for each in lacking]
    else:
        hint = " ".join(
            [
                f"LTspice closed {target.name} without saving and opened it again from the "
                "file, so the changes made in the window are gone.",
                *_lacks_notes(settled),
            ]
        )
        rows = [_window_row(*each) for each in settled]
    return EditSchematicEvaluation(
        data=_envelope(
            delivered=True,
            commit_state="committed" if isinstance(settled, Saved) else "not_committed",
            target=target,
            build_id=build_id,
            base="existing",
            stages=stages,
            sha256=sha256,
            applied=0,
            open_in_ltspice=rows,
            hint=hint,
        ),
    )


def _lacks_notes(updates: Iterable[tuple[OpenSheet, WindowUpdate]]) -> list[str]:
    """What the reply says of what each window does not show of the file, which
    its row lists under ``not_in_window``."""
    return [
        not_in_window_note(
            update.lacks, listed=True, pid=sheet.pid, takes_an_edit=not update.reopened
        )
        for sheet, update in updates
        if update.lacks
    ]


def _after_commit_notes(
    updates: Sequence[tuple[OpenSheet, WindowUpdate]],
    before: Mapping[int, Sequence[Lacked]],
    committed: str,
    symbols: SymbolResolver,
    *,
    moved: bool,
) -> list[str]:
    """What the reply to a commit says of what each window does not show of the
    sheet now, and of what it was without ``before`` (by process). ``moved`` is
    as in ``lacked_since``. Reads symbols: call off the loop.

    A window that could not be updated is as it was, and refuses the next edit
    until it is settled as its row of ``open_in_ltspice`` says, so no edit is
    named for it.
    """
    notes: list[str] = []
    for sheet, update in updates:
        pid, updated = sheet.pid, update.refusal is None
        shown = updated and not update.reopened
        since = lacked_since(before.get(pid, ()), committed, symbols, moved=moved)
        if updated:
            # What the window shows now is what its copy says, whatever LTspice
            # was expected to leave out. A wire it lacked before may be one the
            # user deleted there; it lacks the rest since it opened the file.
            still = set(lines_of(update.lacks))
            before_too = [
                each
                for each in since.left_out
                if isinstance(each, LackedWire) and still.intersection(each.lines)
            ]
            named = set(lines_of(before_too))
            now = [each for each in update.lacks if not named.issuperset(each.lines)]
            if now:
                listed = not before_too
                notes.append(not_in_window_note(now, listed=listed, pid=pid, takes_an_edit=False))
            if before_too:
                notes.append(not_in_window_note(before_too, listed=not now, pid=pid))
            has = [
                each
                for each in (*since.left_out, *since.kept)
                if not still.intersection(each.lines)
            ]
            if has:
                notes.append(given_back_note(has, pid=pid))
        elif lacks := (*since.left_out, *since.kept):
            notes.append(not_in_window_note(lacks, pid=pid, takes_an_edit=False))
        if since.changed:
            notes.append(
                changed_wires_note(since.changed, pid=pid, shown=shown, takes_an_edit=updated)
            )
    return notes


def _window_row(sheet: OpenSheet, update: WindowUpdate) -> dict[str, object]:
    """What a window that had the sheet open shows now, as the reply lists it."""
    row: dict[str, object] = {
        "pid": sheet.pid,
        "version": sheet.version,
        "shown": update.refusal is None,
    }
    if update.reopened:
        row["reopened"] = True
    if update.saved:
        row["saved"] = True
    if update.removed:
        row["removed_from_file"] = lines_of(update.removed)
    if update.lacks:
        row["not_in_window"] = lines_of(update.lacks)
    reason = update.refusal or update.because
    if reason is not None:
        row["reason"] = reason
    return row


def _window_notes(shown: Sequence[Mapping[str, object]]) -> list[str]:
    """One sentence per window on what it shows now, for the hint."""
    notes: list[str] = []
    for row in shown:
        if row.get("reopened") and "reason" in row:
            notes.append(
                f"The LTspice window that has this sheet open was {row['reason']}, and "
                "LTspice 26.1.1 ends when it is handed a part whose symbol it has not "
                "loaded. The sheet was closed there and opened again from the file, so its "
                "undo history in LTspice is gone."
            )
        elif row.get("reopened"):
            notes.append(
                "The LTspice window that has this sheet open did not take the edit, so "
                "the sheet was closed there and opened again from the file: it shows "
                "the edit, and its undo history in LTspice is gone."
            )
        elif row["shown"]:
            notes.append(
                "The LTspice window that has this sheet open now shows it; undo there "
                "steps back to the sheet before this edit, which the file no longer holds."
            )
        else:
            notes.append(
                f"An LTspice window (process {row['pid']}) has this sheet open and could "
                f"not be updated ({row.get('reason')}): it still shows the sheet as it "
                "was, and saving from it would overwrite this edit. Ask the user, then "
                f"call {open_window_call('this path', _REPLY_SHA256, _DISCARD)} to "
                "open the file there."
            )
    return notes


@dataclass(frozen=True)
class EditSchematicEvaluation:
    """One mutation result plus its complete transaction-bound in-memory views."""

    data: dict[str, Any]
    views: EditSchematicViews | None = None
    mcp_result: types.CallToolResult | None = None


def _finish_edit_evaluation(
    evaluation: EditSchematicEvaluation,
    *,
    present_mcp_views: bool,
    state: SessionState | None = None,
) -> EditSchematicEvaluation:
    """Optionally format inside the transaction's guarded error boundary, with
    a remedy already sent in full in this session left out of the hint.
    ``state`` is None for a failure reply, whose hint says no remedy."""
    if not present_mcp_views:
        return evaluation
    data = evaluation.data
    if state is not None:
        data = said_once_applied(data, state=state, delivery="check")
    return replace(evaluation, mcp_result=format_response(data))


def _with_remedies(hint: str, reported: Sequence[Finding], listed: Sequence[dict]) -> str:
    """``hint`` followed by the remedy of each rule of the sheet findings this
    reply carries: those the batch is told of, and ``listed``, the rows of
    what the sheet had before when the call asked for that view
    (``views.preexisting``)."""
    rows = [*({"rule_id": one.rule} for one in reported), *listed]
    return " ".join(filter(None, (hint, *remedies(rows))))


async def _evaluate_edit_schematic(
    args: EditSchematicInput,
    state: SessionState,
    *,
    present_mcp_views: bool = False,
) -> EditSchematicEvaluation:
    """Implementation shared by the neutral seam and guarded MCP presentation."""
    target = safe_path(args.path, state)
    require_asc(target)
    views = _requested_views(args)
    if not args.ops and not views:
        raise NetlistError(
            "ops list is empty — pass at least one op, or name return_views to "
            "read the sheet's pin table without changing it."
        )
    if args.open_window is not None and (args.ops or _set_besides_open_window(args)):
        raise NetlistError(
            "open_window takes only path and expected_sha256, with ops=[]: settle the "
            "window, read the sheet again, then edit it in another call."
        )
    if args.window_pid is not None and args.open_window != "save":
        raise NetlistError(
            "window_pid goes with open_window='save': it names the window whose copy "
            "the user keeps."
        )
    # An op-less batch is a read: nothing to commit, so it runs as a dry run.
    dry_run = args.dry_run or not (args.ops or args.open_window)
    _validate_view_cursors(args.view_cursors)
    # A reference that names no file refuses the edit here, before anything is
    # written; verify_circuit states it as a failure row of its compare stage
    # instead, since a check keeps the checks it can run.
    # Resolve the optional reference here, with the rest of the argument checks:
    # a path outside allowed_paths is an argument fault the caller fixes by
    # resending, not a property of the sheet. Resolving it in the post-commit
    # stage instead would reject the call after the target was already written.
    compare = args.compare
    reference_path = (
        await asyncio.to_thread(resolve_reference, compare.reference, state)
        if compare is not None
        else None
    )

    build_id = generate_id("build")
    stages: list[dict] = []

    def finish(evaluation: EditSchematicEvaluation) -> EditSchematicEvaluation:
        return _finish_edit_evaluation(
            evaluation,
            present_mcp_views=present_mcp_views,
            state=state,
        )

    def _failed(name: str, error: str | None = None) -> None:
        """Record a commit-protocol stage that did not complete.

        A stage that completed adds nothing a caller acts on: the protocol's
        order is fixed and ``commit_state`` says how far it got, so ``stages``
        lists only the stage that failed (or the reference check that found a
        mismatch).
        """
        entry: dict[str, Any] = {"stage": name, "ok": False}
        if error is not None:
            entry["error"] = error
        stages.append(entry)

    async with edit_guard(target, *files_written_beside(target, args.ops)):
        # --- revision guard (inside the guard so a peer's committed write is seen)
        exists = target.exists()
        expected = args.expected_sha256.lower() if args.expected_sha256 else None
        # One read: the digest the token is checked against is of the bytes an
        # open window is compared with and the commit's codec is chosen from.
        on_disk = target.read_bytes() if exists else None
        current = hashlib.sha256(on_disk).hexdigest() if on_disk is not None else None

        def refused(
            *, code: str, stage: str, failure: str, message: str, hint: str
        ) -> EditSchematicEvaluation:
            """The reply to a call refused before anything was written."""
            _failed(stage, failure)
            return finish(
                EditSchematicEvaluation(
                    data=_envelope(
                        delivered=False,
                        commit_state="not_committed",
                        target=target,
                        build_id=build_id,
                        base=args.base,
                        stages=stages,
                        sha256=current,
                        error={
                            "code": code,
                            "message": message,
                            "stage": stage,
                            "retryable": True,
                        },
                        hint=hint,
                    ),
                )
            )

        # The token guards against a lost update, which only a write can cause:
        # a dry run or an op-less read checks one it is given and reports a
        # mismatch, but does not need one.
        if current is not None and not dry_run:
            if expected is None:
                # The guard stands — nothing is written without the token — but
                # the refusal hands the token over rather than sending the
                # caller off to fetch it. A digest read here is a fact about
                # the file as it is right now, under the same edit guard the
                # write would take, so a retry that quotes it is exactly as
                # safe as one quoting a prior read: a peer's write between the
                # two still loses the race and comes back as revision_conflict.
                return refused(
                    code="expected_sha256_required",
                    stage="revision_check",
                    failure="expected_sha256 missing",
                    message=(
                        f"{target.name} already exists, so expected_sha256 is "
                        "required — it is what keeps a concurrent edit from "
                        f"being lost. Its current sha256 is {current}; resubmit "
                        "with that if it is the revision you edited against."
                    ),
                    hint=(
                        "Nothing was written. Resubmit the same ops with "
                        f"expected_sha256={current}."
                    ),
                )
            if current != expected:
                return refused(
                    code="revision_conflict",
                    stage="revision_check",
                    failure="sha mismatch",
                    message=(
                        f"expected_sha256 {expected} does not match the current "
                        f"file ({current}); nothing was written."
                    ),
                    hint="Re-read the target, then resubmit with its current sha256.",
                )
        revision_notes: list[str] = []
        if current is not None and expected is not None and current != expected:
            # Only a dry run reaches here with a stale token: a write refused above.
            _failed("revision_check", "sha mismatch")
            revision_notes.append(
                f"expected_sha256 {expected} does not match the current file "
                f"({current}); a commit quoting it would return revision_conflict."
            )

        # What the sheet's symbols are found with, for reading a window's copy
        # of it against the file.
        symbols = state.symbols.for_sheet(target)
        if args.open_window is not None:
            if on_disk is None or current is None:
                raise NetlistError(
                    f"{target.name} does not exist, so no window can hold a copy of it."
                )

            def unsettled(
                *, code: str, stage: str, failure: str, said: str
            ) -> EditSchematicEvaluation:
                """The reply when LTspice did not settle the window as the user chose."""
                message = f"{said}. Read the sheet again before editing it."
                return refused(
                    code=code,
                    stage=stage,
                    failure=failure,
                    message=message,
                    hint=message,
                )

            if args.open_window == "discard":
                try:
                    settled = await asyncio.to_thread(
                        state.open_windows.discard, target, on_disk, symbols
                    )
                except BridgeError as exc:
                    left, settled = str(exc), []
                else:
                    updates = [] if isinstance(settled, NothingDiffers) else settled
                    left = "; ".join(update.refusal for _, update in updates if update.refusal)
                if left:
                    said = f"LTspice did not drop the changes to {target.name}: {left}"
                    return unsettled(
                        code="window_not_discarded",
                        stage="window_discard",
                        failure=left,
                        said=said,
                    )
                return finish(
                    _settled_reply(
                        target,
                        build_id,
                        stages,
                        current,
                        open_window="discard",
                        settled=settled,
                    )
                )
            try:
                settled = await asyncio.to_thread(
                    state.open_windows.save, target, on_disk, symbols, args.window_pid
                )
            except ChooseWindow as exc:
                message = f"Nothing was saved: {exc}."
                return refused(
                    code="window_not_chosen",
                    stage="window_save",
                    failure=str(exc),
                    message=message,
                    hint=_WINDOWS_REMEDY,
                )
            except BridgeError as exc:
                state.editors.invalidate(target)
                return unsettled(
                    code="window_not_saved", stage="window_save", failure=str(exc), said=str(exc)
                )
            if isinstance(settled, Saved):
                state.editors.invalidate(target)
            return finish(
                _settled_reply(
                    target, build_id, stages, current, open_window="save", settled=settled
                )
            )

        use_template = args.base == "blank" or not exists
        # A batch of nothing but plot panes (or no ops at all) leaves an
        # existing sheet as it is: nothing in it is read twice or written.
        sheet_kept = not use_template and all(isinstance(op, OpSetPlotPanes) for op in args.ops)

        # --- the sheet as an LTspice window holds it. LTspice never reads the
        # file again, so a window with it open has a copy of its own: one that
        # differs from the file may hold unsaved work, and committing under it
        # would leave two sheets each missing the other's changes. Inside the
        # guard, so the window is read against the file this commit replaces.
        # A call that leaves the sheet as it is has nothing to ask a window.
        open_sheets: list[OpenSheet] = []
        lacking: dict[int, tuple[Lacked, ...]] = {}
        window_notes: list[str] = []
        if on_disk is not None and not sheet_kept and state.open_windows.available:
            try:
                open_sheets = await asyncio.to_thread(state.open_windows.holding, target, symbols)
            except BridgeError as exc:
                window_notes.append(
                    f"LTspice could not be asked whether {target.name} is open in a window "
                    f"({exc}); one that has it open still shows the sheet as it was."
                )
            copies = await asyncio.to_thread(
                _compared, state.open_windows, open_sheets, on_disk, symbols
            )
            lacking = {sheet.pid: compared.not_in_window for sheet, compared in copies}
            differing = [
                (sheet, compared.difference)
                for sheet, compared in copies
                if compared.difference is not None
            ]
            sent = _REPLY_SHA256 if dry_run else _SENT_SHA256
            of_windows = [
                note
                for sheet, compared in copies
                if dry_run or compared.difference is not None
                for note in window_copy_notes(
                    compared, sheet="this path", sha256=sent, listed=False, pid=sheet.pid
                )
            ]
            if dry_run:
                window_notes += of_windows
            differs = _window_differs(differing) if differing else None
            one = len(differing) == 1
            remedy = _WINDOW_REMEDY if one else _WINDOWS_REMEDY
            if differs is not None and dry_run:
                window_notes.append(
                    f"{differs} A commit is refused until the window's copy is saved or "
                    "dropped, or the sheet is closed. "
                    + (_DRY_RUN_WINDOW_CALL if one else _DRY_RUN_WINDOWS_CALL)
                    + " "
                    + (_DIFFERENCE_IN_ONE if one else _DIFFERENCE_IN_EACH)
                )
            elif differs is not None:
                return refused(
                    code="open_window_differs",
                    stage="window_check",
                    failure="the open LTspice window differs from the file",
                    message=" ".join([differs, "Nothing was written.", *of_windows]),
                    hint=remedy,
                )

        plot = SheetPlotSettings.beside(target)
        # The sheet as it was before the ops run (None for a blank base): what
        # the commit's codec turns on, and the records spicelib does not keep.
        original = None if use_template else on_disk
        editor = _build_editor(target, use_template, state)
        loaded_as = getattr(editor, "encoding", "utf-8") or "utf-8"
        data_flags = _data_flag_lines(original, loaded_as)
        newline = (
            "\n" if original is None else sheet_newline(original.decode(loaded_as, "replace"))
        )
        reading_notes = list(
            filter(None, [note_reading(original or b"", loaded_as, "sheet", target)])
        )
        # Set once the atomic rename lands. From that point every escape must be
        # reported on a committed envelope instead of re-raised (see the except
        # clauses below); post_commit_stage names the stage that was in flight,
        # and "response" means none is — the failure is in assembling the reply.
        committed_sha: str | None = None
        post_commit_stage = "response"
        try:
            # The sheet as it was, rendered and its label-only pins read before
            # the ops run, so the reply can tell what this batch introduced from
            # what it found. A blank base starts from nothing; a batch that
            # keeps the sheet changes nothing in it, so its "before" is its
            # "after". A sheet the editor cannot render yet has no "before" to
            # read either: everything said of it then counts as the batch's, and
            # the render after the ops raises what there is to raise. A batch
            # that rewires nothing (``KEEPS_WIRING``) has the same pins before
            # and after, so it reads them once, after the ops.
            before_text: str | None = None
            before_pins: list[dict] | None = [] if use_template else None
            if not use_template and not sheet_kept:
                with contextlib.suppress(NetlistError):
                    before_text = _render_editor_text(editor, data_flags)
                if rewiring_ops(args.ops):
                    before_pins = _pin_tables(editor, include_legend=False)[1]
            results, failures, abort_reason = _apply_ops(editor, args.ops, target, dry_run, plot)

            # --- op failure → transactional abort (nothing written)
            if abort_reason is not None:
                state.editors.invalidate(target)
                _failed("apply_ops", abort_reason)
                return finish(
                    EditSchematicEvaluation(
                        data=_envelope(
                            delivered=False,
                            commit_state="not_committed",
                            target=target,
                            build_id=build_id,
                            base=args.base,
                            stages=stages,
                            failures=failures,
                            error={
                                "code": "op_failed",
                                "message": abort_reason,
                                "stage": "apply_ops",
                                "retryable": False,
                            },
                            hint="Fix the failing op and resubmit with the same expected_sha256.",
                        ),
                    )
                )

            profile = wiring_profile(editor)
            legend, label_only = _pin_tables(
                editor, include_legend=bool({"pin_legend", "touched"} & set(views))
            )
            committed_text = _render_editor_text(editor, data_flags)
            # The sheet's findings are read off its scene, as verify_circuit
            # reads a file's, and off the loop: only text and the symbols the
            # edit found, which the loop does not touch meanwhile, go to the
            # thread.
            found_before, found, unplaced = await asyncio.to_thread(
                _findings_before_and_after,
                committed_text if sheet_kept else before_text,
                committed_text,
                target,
                symbols_of(editor),
            )
            # A finding is the batch's when the batch made or changed it: the same
            # ``Finding.identity`` before and after, which a part moved or given a
            # new value keeps where the rule says what it is about apart from
            # where, is the sheet's, whichever part or point the batch named.
            findings_reported, findings_left_out = _split(
                found, found_before, key=lambda finding: finding.identity
            )
            # A pin is listed when it changed, or for the parts the batch rewired
            # and the points it named; one whose value alone changed is joined as
            # it was, and is counted, not listed.
            rewired = rewired_refs(args.ops)
            coords = touched_coords(args.ops)
            pins_reported, pins_left_out = _split(
                label_only,
                label_only if before_pins is None else before_pins,
                key=canonical_json,
                named=lambda row: (
                    _names_ref(row, rewired) or any(coord in coords for coord in _row_coords(row))
                ),
            )
            preexisting_rows = [finding_row(one) for one in findings_left_out] + [
                {"kind": _LABEL_ONLY_KIND, **row} for row in pins_left_out
            ]
            preexisting = _preexisting_block(len(findings_left_out), len(pins_left_out))
            # Every rule, with what it found of the sheet as it now is: what
            # the batch is told of and what is counted as there before.
            rules_run = dict.fromkeys(RULES, 0) | Counter(one.rule for one in found)
            left_out_hint = _preexisting_hint(preexisting, listed="preexisting" in views)
            # What the finished sheet reports about itself that this batch
            # accounts for; the rest is counted under preexisting. An op says
            # what it did in ``results``, and judges nothing.
            warnings = [one.detail for one in findings_reported]
            op_results = _op_results(results)
            encoding = _SheetEncoding(_commit_codec(loaded_as, original, committed_text), newline)

            # --- dry run: validate-only, nothing written, target dir untouched
            if dry_run:
                state.editors.invalidate(target)
                # The reference check works on a copy of the sheet the batch
                # would write, so it runs here as after a commit. With an op
                # failed the batch would write nothing, so there is nothing to
                # compare, and the block says so.
                verification: dict[str, Any] | None = None
                netlist: str | None = None
                if reference_path is not None:
                    assert compare is not None  # reference_path implies it
                    if failures:
                        verification = {
                            "reference": _reference_label(reference_path),
                            "equivalent": None,
                            "compare_error": (
                                "an op failed, so this batch would write nothing to compare"
                            ),
                        }
                    else:
                        verification, netlist = await _reference_verdict(
                            committed_text,
                            encoding,
                            reference_path,
                            compare,
                            build_id,
                            state,
                            target,
                            legend=legend,
                            editor=editor,
                            warnings=warnings,
                        )
                    if comparison_mismatch(verification):
                        _failed("reference")
                neutral_views = _build_edit_views(
                    profile,
                    legend,
                    pins_reported,
                    preexisting_rows,
                    hashlib.sha256(encoding.encode(committed_text)).hexdigest(),
                )
                wiring, presented_views = _paged_edit_views(
                    args,
                    profile,
                    neutral_views,
                    present_mcp_views=present_mcp_views,
                )
                return finish(
                    EditSchematicEvaluation(
                        data=_envelope(
                            delivered=True,
                            partial=comparison_mismatch(verification),
                            commit_state="not_committed",
                            target=target,
                            build_id=build_id,
                            base=args.base,
                            stages=stages,
                            sha256=current,
                            wiring=wiring,
                            views=presented_views,
                            preexisting=preexisting,
                            rules_run=rules_run,
                            verification=verification,
                            netlist=netlist,
                            results=op_results,
                            applied=len(results),
                            warnings=warnings,
                            failures=failures,
                            observations=revision_notes + reading_notes + window_notes + unplaced,
                            hint=_with_remedies(
                                " ".join(
                                    filter(
                                        None,
                                        (
                                            _dry_run_hint(bool(args.ops), current is not None),
                                            left_out_hint,
                                            _verification_hint(verification),
                                        ),
                                    )
                                ),
                                findings_reported,
                                preexisting_rows if "preexisting" in views else (),
                            ),
                        ),
                        views=neutral_views,
                    )
                )

            # --- commit protocol: stage → rename LAST.
            # The whole write path runs off the loop as one shielded unit so a
            # transport cancel can't abandon a half-commit while the guard releases.
            outcome = await asyncio.shield(
                asyncio.to_thread(
                    _commit_asc,
                    None if sheet_kept else committed_text,
                    target,
                    build_id,
                    encoding,
                    plot,
                )
            )
            state.editors.invalidate(target)
            if outcome.failed_stage is not None:
                _failed(outcome.failed_stage, outcome.error)
                return _commit_failure_response(
                    args,
                    target,
                    build_id,
                    stages,
                    outcome.error or "",
                    present_mcp_views=present_mcp_views,
                )
            # The bytes we just staged and renamed ARE the file — hash them in
            # memory instead of re-reading the target back off disk. A kept
            # sheet is the file the revision check hashed.
            committed_sha = (
                current
                if sheet_kept and current is not None
                else hashlib.sha256(encoding.encode(committed_text)).hexdigest()
            )

            # --- post-commit: everything below keeps commit_state='committed'
            # Each post-commit stage names itself while it runs and hands back
            # to "response" when it is over.
            shown: list[dict[str, object]] = []
            if open_sheets:
                # First of the post-commit stages: a window left on the old
                # sheet can save it back over this commit, whatever happens
                # to the stages after this one.
                post_commit_stage = "open_window"
                assert on_disk is not None  # a window is asked only about a sheet on disk
                updates = await asyncio.to_thread(
                    state.open_windows.show_each, open_sheets, committed_text, symbols
                )
                settled_now = list(zip(open_sheets, updates, strict=True))
                shown = [_window_row(*each) for each in settled_now]
                window_notes += await asyncio.to_thread(
                    _after_commit_notes,
                    settled_now,
                    lacking,
                    committed_text,
                    symbols,
                    moved=any(op.op == "move" for op in args.ops),
                )
            verification = None
            netlist = None
            if reference_path is not None:
                post_commit_stage = "reference"
                assert compare is not None  # reference_path implies it
                verification, netlist = await _reference_verdict(
                    committed_text,
                    encoding,
                    reference_path,
                    compare,
                    build_id,
                    state,
                    target,
                    legend=legend,
                    editor=editor,
                    warnings=warnings,
                )
                # The stage is over: a later failure is the response's, never
                # a second verdict on the reference.
                post_commit_stage = "response"
                if comparison_mismatch(verification):
                    _failed("reference")

            # After the reference stage, whose export names the legend's
            # unlabelled nets.
            post_commit_stage = "views"
            neutral_views = _build_edit_views(
                profile, legend, pins_reported, preexisting_rows, committed_sha
            )
            wiring, presented_views = _paged_edit_views(
                args,
                profile,
                neutral_views,
                present_mcp_views=present_mcp_views,
            )
            post_commit_stage = "response"

            hint = _with_remedies(
                " ".join([_commit_hint(verification, left_out_hint), *_window_notes(shown)]),
                findings_reported,
                preexisting_rows if "preexisting" in views else (),
            )
            return finish(
                EditSchematicEvaluation(
                    data=_envelope(
                        delivered=True,
                        partial=comparison_mismatch(verification),
                        commit_state="committed",
                        target=target,
                        build_id=build_id,
                        base=args.base,
                        stages=stages,
                        sha256=committed_sha,
                        wiring=wiring,
                        views=presented_views,
                        preexisting=preexisting,
                        rules_run=rules_run,
                        verification=verification,
                        netlist=netlist,
                        results=op_results,
                        applied=len(results),
                        warnings=warnings,
                        observations=reading_notes + window_notes + unplaced,
                        open_in_ltspice=shown,
                        hint=hint,
                    ),
                    views=neutral_views,
                )
            )
        except Exception as exc:
            # Any escape leaves the cached editor dirty — evict so the next read
            # re-parses from disk (the on-disk file is intact or already renamed).
            state.editors.invalidate(target)
            if committed_sha is None:
                raise
            failed_stage = post_commit_stage
            _failed(failed_stage, str(exc))
            return _post_commit_failure_response(
                args,
                target,
                build_id,
                stages,
                committed_sha,
                failed_stage,
                str(exc),
                present_mcp_views=present_mcp_views,
            )
        except BaseException:
            # Cancellation (and any other non-Exception escape) still propagates
            # unchanged — it is not ours to convert into a response.
            state.editors.invalidate(target)
            raise


async def evaluate_edit_schematic(
    args: EditSchematicInput,
    state: SessionState,
) -> EditSchematicEvaluation:
    """Execute one transaction and retain its full views without replaying it."""
    return await _evaluate_edit_schematic(args, state, present_mcp_views=False)


def complete_edit_schematic_data(
    evaluation: EditSchematicEvaluation,
    args: EditSchematicInput,
) -> dict[str, Any]:
    """Return the existing response shape with every in-memory view row included.

    The envelope was built for this evaluation and nothing else reads it, so the
    complete views replace keys on a shallow copy of it.
    """
    data = dict(evaluation.data)
    if evaluation.views is None:
        return data
    label_only_page, views = _present_edit_views(
        args,
        evaluation.views,
        complete=True,
    )
    data["wiring"] = _wiring_dict(evaluation.views.wiring_profile, label_only_page)
    if views:
        data["views"] = views
    return data


@registry.tool(
    name="edit_schematic",
    title="Edit Schematic",
    description=(
        "Apply a typed op batch to an LTspice .asc schematic in one revision-"
        "guarded, transactional call. base='blank' builds a whole circuit from an "
        "empty sheet; base='existing' applies deltas. Pass expected_sha256 of the "
        "file you edited against (required when the target exists) — a peer that "
        "committed first yields revision_conflict with nothing written. Returns "
        "geometry facts (pin/net table, wiring metric) and an optional "
        "post-commit netlist verification against a reference. To draw the "
        "sheet, call verify_circuit with a render policy."
    ),
    input_model=EditSchematicInput,
    annotations=types.ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    ),
    output_schema=_OUTPUT_SCHEMA,
)
async def handle_edit_schematic(
    args: EditSchematicInput, state: SessionState
) -> types.CallToolResult:
    """Transactional .asc mutation with revision guard, commit protocol, and views."""
    evaluation = await _evaluate_edit_schematic(args, state, present_mcp_views=True)
    if evaluation.mcp_result is None:  # pragma: no cover - enforced by the call above
        raise RuntimeError("edit_schematic MCP presentation was not produced")
    return evaluation.mcp_result


def _validate_view_cursors(cursors: EditViewCursors | None) -> None:
    """Reject a malformed / cross-view resumption cursor before any work runs.

    Decoding up front (outside the edit guard) keeps a bad cursor from surfacing
    after the sheet is already committed.
    """
    if cursors is None:
        return
    for kind, cursor in (
        ("label_only_pins", cursors.label_only_pins),
        ("pin_legend", cursors.pin_legend),
        ("touched", cursors.touched),
        ("preexisting", cursors.preexisting),
    ):
        if cursor is None:
            continue
        try:
            decode_page_cursor(cursor, kind)
        except PageCursorError as exc:
            raise InvalidCursorError(f"invalid view_cursors.{kind}: {exc}") from exc


def _commit_codec(loaded_as: str, original: bytes | None, text: str) -> str:
    """The codec an edited sheet is committed in; ``original`` is the sheet as read.

    A sheet is written back in the encoding it was read in, with two
    exceptions. The loader names a sheet that holds only ASCII "utf-8", and
    LTspice does not read a sheet as UTF-8: it decodes cp1252 (or UTF-16), so
    a micro sign stored as the two UTF-8 bytes comes out of its netlister as
    ``Âµ``. The first non-ASCII character an edit adds to such a sheet is
    therefore written in cp1252 (the whole-byte table ``lib/encoding.py``
    reads 8-bit sheets with), where cp1252 has it. A sheet that already
    held non-ASCII text keeps the encoding it came in.

    A UTF-16 sheet that starts with a byte order mark is written as UTF-16 LE
    without it. Neither LTspice build reads a sheet that starts with one, and
    both read UTF-16 LE without it (``export/micro_utf16le_bom`` and
    ``export/micro_utf16le``). A UTF-16 LE sheet stored without a mark keeps
    none: the loader names it ``utf-16-le``, whose encoder writes no mark.
    """
    if leading_byte_order_mark(original or b"") in ("utf-16-le", "utf-16-be"):
        return "utf-16-le"
    try:
        loaded_as_utf8 = codecs.lookup(loaded_as).name == "utf-8"
    except LookupError:
        return loaded_as
    sheet_was_ascii = original is None or original.isascii()
    if not (loaded_as_utf8 and sheet_was_ascii) or text.isascii():
        return loaded_as
    try:
        text.encode(WHOLE_BYTE_CP1252)
    except UnicodeEncodeError:
        return loaded_as
    return WHOLE_BYTE_CP1252


def _render_editor_text(editor: AscEditor, data_flags: tuple[str, ...] = ()) -> str:
    """Render this sheet with its ports and ``data_flags``, saving no loaded child sheet."""
    _refuse_pending_child_edits(editor)
    label_counts = Counter(id(label) for label in editor.labels)
    port_directions: dict[int, str] = {}
    for port in editor.ports:
        label_id = id(port.text)
        if label_counts[label_id] != 1 or label_id in port_directions:
            raise NetlistError("Each hierarchical port must belong to exactly one unique label.")
        port_directions[label_id] = port.direction

    buf = io.StringIO()
    editor.save_netlist(buf)
    lines = buf.getvalue().splitlines(keepends=True)
    if port_directions:
        lines = _with_ports(lines, editor.labels, port_directions)
    return "".join(_with_data_flags(lines, data_flags))


def _with_ports(
    rendered: list[str], labels: Iterable[Any], port_directions: dict[int, str]
) -> list[str]:
    """Put back each port's IOPIN record, which spicelib 1.5.1 omits, after its FLAG.

    spicelib emits FLAGs in label order. Occurrences are matched, since
    different label objects may have identical text.
    """
    remaining = iter(labels)
    lines: list[str] = []
    for line in rendered:
        lines.append(line)
        if not line.startswith("FLAG "):
            continue
        label = next(remaining, None)
        if label is None or line.rstrip("\r\n") != (
            f"FLAG {label.coord.X} {label.coord.Y} {label.text}"
        ):
            raise NetlistError("Cannot preserve hierarchical ports: serialized labels changed.")
        direction = port_directions.get(id(label))
        if direction is not None:
            ending = line[len(line.rstrip("\r\n")) :]
            lines.append(f"IOPIN {label.coord.X} {label.coord.Y} {direction}{ending}")
    if next(remaining, None) is not None:
        raise NetlistError("Cannot preserve hierarchical ports: serialized labels are missing.")
    return lines


def _data_flag_lines(original: bytes | None, encoding: str) -> tuple[str, ...]:
    """The sheet's DATAFLAG lines, which spicelib 1.5.1 skips when it reads one
    (docs/spicelib_bugs.md, Bug 25): decoded the way spicelib read the sheet,
    in its codec with universal newlines, and picked by its test."""
    if original is None:
        return ()
    text = io.StringIO(original.decode(encoding, errors="replace"), newline=None)
    return tuple(line.removesuffix("\n") for line in text if line.startswith("DATAFLAG"))


# What spicelib writes ahead of a sheet's first symbol, text or drawing: the
# header, then the wires, then each label with its port record.
_AHEAD_OF_SYMBOLS = ("Version ", "SHEET ", "WIRE ", "FLAG ", "IOPIN ")


def _with_data_flags(lines: list[str], records: tuple[str, ...]) -> list[str]:
    """Put back the sheet's DATAFLAG records, which spicelib 1.5.1 drops on save.

    Each is a standalone point record, so they go together after the labels
    and their ports and ahead of the first symbol: never between a FLAG and
    its IOPIN, and never inside a symbol's block of WINDOW and SYMATTR lines.
    That is where the example sheets LTspice 26 and LTspice XVII install have
    theirs, and both builds read a sheet that has them there (recorded as
    ``export/data_flags``).
    """
    if not records:
        return lines
    at = 0
    while at < len(lines) and lines[at].startswith(_AHEAD_OF_SYMBOLS):
        at += 1
    ending = lines[0][len(lines[0].rstrip("\r\n")) :]
    return [*lines[:at], *(f"{record}{ending}" for record in records), *lines[at:]]


def _refuse_pending_child_edits(editor: AscEditor) -> None:
    """StringIO does not stop spicelib from writing modified descendants."""
    pending = [editor]
    visited: set[int] = set()
    while pending:
        sheet = pending.pop()
        if id(sheet) in visited:
            continue
        visited.add(id(sheet))
        for component in sheet.components.values():
            child = component.attributes.get("_SUBCKT")
            if child is None:
                continue
            if getattr(child, "updated", False):
                raise NetlistError(
                    "Cannot save a parent sheet with pending child edits; "
                    "save or discard those child edits separately."
                )
            if isinstance(child, AscEditor):
                pending.append(child)


def _wiring_dict(profile: dict[str, int], label_only_page: dict) -> dict:
    return {
        "wire_segments": profile["wire_segments"],
        "pins_total": profile["pins_total"],
        "pins_wired": profile["pins_wired"],
        "pins_label_only": profile["pins_label_only"],
        "label_only_pins": label_only_page,
    }


def _commit_failure_response(
    args: EditSchematicInput,
    target: Path,
    build_id: str,
    stages: list[dict],
    error: str,
    *,
    present_mcp_views: bool,
) -> EditSchematicEvaluation:
    """Envelope for a commit failure before the rename; the target is untouched.

    Nothing is quarantined. The batch that failed is the caller's own ops plus
    the sheet it named, both of which it still holds, and the response says
    which stage failed and why — so a copy of the would-be bytes on disk beside
    the target added a file to clean up rather than a fact to act on.
    """
    return _finish_edit_evaluation(
        EditSchematicEvaluation(
            data=_envelope(
                delivered=False,
                commit_state="not_committed",
                target=target,
                build_id=build_id,
                base=args.base,
                stages=stages,
                error={
                    "code": "commit_failed",
                    "message": error,
                    # The failed commit phase is the last stage recorded before the abort.
                    "stage": stages[-1]["stage"] if stages else "commit",
                    "retryable": True,
                },
                hint="The sheet was not modified; retry with the same expected_sha256.",
            ),
        ),
        present_mcp_views=present_mcp_views,
    )


def _post_commit_failure_response(
    args: EditSchematicInput,
    target: Path,
    build_id: str,
    stages: list[dict],
    committed_sha: str,
    stage: str,
    error: str,
    *,
    present_mcp_views: bool,
) -> EditSchematicEvaluation:
    """Envelope for a failure AFTER the atomic rename — the sheet stays committed.

    The rename is the irreversible step: once it lands the caller MUST learn the
    new sha256, or its next edit sends the stale expected_sha256 and gets a
    revision_conflict on a file it just wrote successfully. So a post-commit
    escape is reported as a partial outcome carrying commit_state and the real
    sha, never re-raised — a raise returns no structuredContent at all, which is
    exactly the state the caller cannot recover from.
    """
    return _finish_edit_evaluation(
        EditSchematicEvaluation(
            data=_envelope(
                delivered=True,
                commit_state="committed",
                target=target,
                build_id=build_id,
                base=args.base,
                stages=stages,
                sha256=committed_sha,
                error={
                    "code": "post_commit_failed",
                    "message": error,
                    "stage": stage,
                    "retryable": False,
                },
                hint=(
                    f"The edit committed: {target.name} is now sha256 {committed_sha} — use that "
                    f"as expected_sha256 for your next edit. Only the post-commit {stage} stage "
                    "failed; re-run it separately if you need it."
                ),
            ),
        ),
        present_mcp_views=present_mcp_views,
    )


def _verification_hint(verification: dict | None) -> str | None:
    """What the reference check found, in one sentence; None with no check."""
    if verification is None:
        return None
    if verification.get("export_error"):
        return f"Reference check could not export: {verification['export_error']}."
    if verification.get("compare_error"):
        return f"Reference check could not compare: {verification['compare_error']}."
    if verification.get("equivalent"):
        return "Reference netlist verified: equivalent."
    return "Reference netlist differs — see verification.comparison."


def _commit_hint(verification: dict | None, left_out: str | None) -> str:
    """What a committed batch leaves the caller to act on; ``wiring`` has the counts."""
    return " ".join(filter(None, ["Committed.", left_out, _verification_hint(verification)]))
